"""Single-step V1 runners: never drive admissions or EOS scheduling here."""

import os
from collections import Counter

import torch

from .config import DRAFT, TARGET, clipped, configure, eos_ids


class Runner:
    def __init__(self, n, m, limit, pads, audit):
        self.n = n
        self.method = m
        self.limit = limit
        self.audit = audit
        self.pads = pads
        self.stats = Counter()

    def prepare(self, c):
        configure()
        self.s = c.early
        self.R = c.passes
        self.cap = c.max_model_len
        self.dual = self.method not in ("ar", "plain")
        self.ncard = 2 if self.dual else 1
        assert torch.cuda.device_count() == self.ncard
        self.eos = {2, 11} if self.R == 4 else eos_ids()
        self.init()
        for i in range(self.ncard):
            torch.cuda.synchronize(i)
        self.reset()

    def reset(self):
        self.stats.clear()

    def drain(self):
        for i in range(self.ncard):
            torch.cuda.synchronize(i)

    def info(self):
        return dict(self.stats)


class Dory(Runner):
    def init(self):
        os.environ.update(DORY_CAP=str(self.cap), DORY_PREFILL=",".join(map(str, self.pads)))
        if self.audit:
            os.environ["DORY_AUDIT"] = "1"
        from .dory.common import Card

        if self.dual:
            from .dory.relay import Relay

            self.net = Relay(self.n, self.method, self.s)
            self.net.warm()
        else:
            self.net = Card(0, self.n, draft=self.method != "ar")
            self.net.warm(self.method)
            self.net.prep_prefill((4,), self.method != "ar")

    def reset(self):
        super().reset()
        self.live = {}
        if self.dual:
            self.net.reset()

    def prefill(self, jobs):
        if self.dual:
            new = self.net.admit(jobs, self.limit)
        else:
            new = {i: self.net.new(row, self.limit, i) for i, row in jobs}
        self.live.update(new)
        return {i: req.out[:] for i, req in new.items()}

    def decode(self, slots):
        active = {i: self.live[i] for i in slots}
        prev = {i: len(r.out) for i, r in active.items()}
        self.net.step(active)
        self.finished = any(req.done for req in active.values())
        return {i: r.out[prev[i] :] for i, r in active.items()}

    def info(self):
        return dict(self.net.stats)


class VarBase(Runner):
    def init(self):
        from .graphs import Graph, pad_chunk
        from .model import CompiledEngine, load_raw

        self.pad = pad_chunk
        n = self.n
        dev = "cuda:0"
        cfg, w = load_raw(str(TARGET), device=dev, passes=self.R, experts="marlin")
        self.buf = torch.empty((2, n), dtype=torch.long, pin_memory=True)
        self.args = self.buf.to(dev)
        self.args[0].fill_(1)
        self.args[1].fill_(64)
        ids, pos = self.args.unbind()
        if self.method == "ar":
            net = self.net = CompiledEngine(cfg, w, device=dev, max_len=self.cap)
            net.nreq = n
            net.alloc(self.cap)

            def forward():
                states = net.prelude_multi(
                    [(ids[r : r + 1], pos[r : r + 1], False, r) for r in range(n)]
                )
                for _ in range(self.R):
                    states = net.core_multi(states)
                return net.coda_multi(states, True)[1].argmax(-1)
        else:
            from .attention import CacheEngine
            from .draft import DFlash2
            from .plain import PlainMulti

            net = CacheEngine(cfg, w, device=dev, max_len=self.cap)
            sd = self.net = PlainMulti(net, DFlash2(str(DRAFT), device=dev), nreq=n, max_len=self.cap)
            sd.pos.copy_(sd.ar + 64)
            sd.gd.p.fill_(64)
            sd.gd.span_n.zero_()
            sd.gd.bonus.fill_(1)

            def forward():
                sd.gd.bonus.copy_(ids)
                sd.gd.p.copy_(pos)
                d = sd.gd.run()
                sd.ids[:, 0].copy_(ids)
                sd.ids[:, 1:].copy_(d)
                sd.pos.copy_(pos[:, None] + sd.ar)
                sd._verify()
                sd.ctx.write_multi(sd.feats, sd.pos)
                return torch.cat((d, sd.fin), -1)

        self.graph = Graph(forward)
        self.reset()
        for k in (64, 128, 192, 256):
            self.prefill([(0, dict(ids=[1] * k))])

    def reset(self):
        super().reset()
        self.base = [0] * self.n
        self.buf[0].fill_(1)
        self.buf[1].fill_(64)
        self.host = self.buf.numpy()

    def prefill(self, jobs):
        changes = {}
        for i, row in jobs:
            seq = row["ids"]
            prompt = torch.tensor(seq, device="cuda:0")
            if self.method == "ar":
                for j in range(0, len(seq), 256):
                    ids, p, n = self.pad(prompt[j : j + 256], j)
                    x = self.net.prelude(ids, p, req=i)
                    for _ in range(self.R):
                        x = self.net.core_multi([x])[0]
                    logits = self.net.coda_multi([x], True)[1]
                anchor = int(logits[n - 1].argmax())
            else:
                anchor = int(self.net.prefill(prompt, i))
            self.base[i] = len(seq)
            self.host[:, i] = anchor, len(seq)
            changes[i] = [anchor]
        return changes

    def decode(self, slots):
        self.args.copy_(self.buf, non_blocking=True)
        result = self.graph().tolist()
        updates = {}
        for i in slots:
            ans = result[i]
            if self.method == "ar":
                ts = [ans]
            else:
                j = next((j for j in range(7) if ans[j] != ans[j + 7]), 7)
                ts = clipped(
                    ans[7 : 8 + j], self.limit - 1 - int(self.host[1, i]) + self.base[i], self.eos
                )
            self.host[0, i] = ts[-1]
            self.host[1, i] += len(ts)
            updates[i] = ts
        return updates


def factory(n, m, limit, pads, audit, R):
    if R == 4:
        cls = Dory
    elif m in ("ar", "plain"):
        cls = VarBase
    else:
        from .pipeline import VarSplit

        cls = VarSplit
    return lambda: cls(n, m, limit, pads, audit)
