"""Dispatch asymmetric verification stages while V1 owns the request slots."""

import torch

from .config import clipped
from .runners import Runner


class VarSplit(Runner):
    def init(self):
        self.roles = self.method == "relayloop"
        if self.roles:
            from . import scheduler

            self.op = scheduler
            self.e = scheduler.RelayLoop(self.cap, self.n)
        else:
            from .ssd import build

            self.e = build(self.n, self.cap)
            self.e.prepare()
        for k in (64, 128, 192, 256):
            self.e.admit([(i, dict(id=str(i), ids=[1] * k)) for i in range(min(2, self.n))])

    def reset(self):
        super().reset()
        self.boot = True
        self.i = 0
        self.stayed = False
        self.ready = set()
        self.hits = set()
        self.pos = [0] * self.n
        self.last = [1] * self.n
        self.rem = [0] * self.n

    def prefill(self, jobs):
        slots = [i for i, _ in jobs]
        if self.roles:
            self.e.invalidate_old_owners(slots)
        val, _ = self.e.admit(jobs)
        self.ready.difference_update(slots)
        self.hits.difference_update(slots)
        for i, r in jobs:
            self.pos[i] = len(r["ids"])
            self.last[i] = int(val[i] if self.roles else val[i][1])
            self.rem[i] = self.limit - 1
        return {i: [self.last[i]] for i in slots}

    def decode(self, slots):
        live = set(slots)
        if self.roles:
            return self.swap_tick(live)
        return self.fixed_tick(live)

    def verdict(self, r, ids, logits, w, pred, commits, hits, done):
        assert self.last[r] == ids[0], (r, self.last[r], ids[0])
        k = next((j for j in range(w - 1) if ids[j + 1] != logits[j]), w - 1)
        token = logits[k]
        delta = clipped(ids[1 : k + 1] + [token], self.rem[r], self.eos)
        self.rem[r] -= len(delta)
        self.pos[r] += k + 1
        self.last[r] = token
        commits[r] = delta
        if pred == [k, token]:
            hits.add(r)
        if not self.rem[r] or delta[-1] in self.eos:
            done.add(r)

    def fixed_tick(self, live):
        e = self.e

        if self.boot:
            with torch.cuda.device(1):
                e.GF[e.all]()
            self.ready = live.copy()
        s = tuple(sorted(self.ready & live))
        fresh = tuple(sorted(live - self.ready))
        if fresh:
            with torch.cuda.device(1):
                e.Gctx()
                e.commit(self.hits)
                e.GF[fresh]()
            s = tuple(sorted(live))
        e._ship_sub(s, e.GA.get(s))
        with torch.cuda.device(1):
            if not fresh:
                e.Gctx()
                e.commit(self.hits)
            e.GB[s]()
        final, ids, pred = e.read_verdict(s)
        hits = set()
        done = set()
        commits = {}
        for r in s:
            self.verdict(r, ids[r], final[r], 8, pred[r], commits, hits, done)
            if r not in hits:
                e.gd.p[r].fill_(self.pos[r])
                e.gd.bonus[r].fill_(self.last[r])
        with torch.cuda.device(1):
            e.featR_B.copy_(e.featR_A, non_blocking=True)
            for r in s:
                e.ctx_pos[r].copy_(e.B[r].pos)
        self.hits = hits - done
        self.ready = (hits | (live - set(s))) - done
        self.boot = live == done
        self.finished = bool(done)
        if done:
            self.drain()
        return commits

    def swap_tick(self, live):
        e = self.e
        op = self.op
        i = self.i
        j = 1 - i
        f, d = e.nodes[i], e.nodes[j]
        wf, wd = e.wires[i], e.wires[j]
        if self.boot:
            self.stayed = False
            self.ready = live.copy()
            with torch.cuda.device(i):
                f.cpu[0] = self.pos
                f.cpu[1] = self.last
                f.gd.p.copy_(f.host_args[0], non_blocking=True)
                f.gd.bonus.copy_(f.host_args[1], non_blocking=True)
                f.gd.span_n.zero_()
                f.graphs["draft"]()
                f.graphs["first"]()
                wf["one"].publish(f.ones)
                f.graphs["second"]()
                wf["two"].publish(f.ones)
        s = tuple(sorted(self.ready & live))
        stayed = self.stayed
        if stayed:
            with torch.cuda.device(j):
                d.valid.fill_(8)
                wf["deep"].install()
        with torch.cuda.device(i):
            f.select(s)
            f.valid.fill_(8)
            if not self.boot:
                wf["deep"].protect_source()
                if stayed:
                    wf["two"].protect_source()
                    wf["one"].protect_source()
                    op.install_new(f, wd["one"])
                    if s:
                        f.graphs["narrow", len(s)]()
                        wf["two"].publish(f.static[s][1])
                    wd["shallow"].install()
                else:
                    wd["deep"].install()
            f.entry.record()
        with torch.cuda.device(j):
            d.select(s)
            wd["shallow"].protect_source()
            if stayed:
                wd["one"].protect_source()
                d.keep()
            else:
                if not self.boot:
                    wf["shallow"].install()
                wf["one"].install()
            d.cpu[0] = self.pos
            d.cpu[1] = self.last
            d.gd.p.copy_(d.host_args[0], non_blocking=True)
            d.gd.bonus.copy_(d.host_args[1], non_blocking=True)
            if s:
                d.graphs["shallow", len(s)]()
            else:
                d.gd.span_n.zero_()
            d.read_pred()
            wd["shallow"].publish(d.static[s][1])
            d.graphs["draft"]()
            for ch in ("one", "two", "deep"):
                wd[ch].protect_source()
            d.graphs["first"]()
            d.first_done.record()
            wd["one"].publish(d.ones)
            if s:
                wf["two"].install()
        with torch.cuda.device(i):
            widths, _, _, route = op.prune(f, d, s)
            op.commit_f(f, wf, s)
        swap = bool(s) and not op.first_wins(f.f_done, d.first_done)
        if swap:
            with torch.cuda.device(j):
                d.graphs["second"]()
                wd["two"].publish(d.ones)
        f.f_done.synchronize()
        d.p_done.synchronize()
        if self.audit:
            self.stats["switch" if swap else "keep"] += 1
            self.stats[str(route)] += 1
        got = f.host_final.tolist()
        pred = d.host_pred.tolist()
        done = set()
        hits = set()
        commits = {}
        for r in s:
            self.verdict(r, got[0][r], got[1][r], widths[r], pred[r], commits, hits, done)
        self.ready = (hits | (live - set(s))) - done
        self.boot = live == done
        self.stayed = not swap
        if swap:
            self.i = j
        self.finished = bool(done)
        if done:
            self.drain()
        return commits
