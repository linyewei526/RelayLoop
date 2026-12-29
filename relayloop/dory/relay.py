"""Dory split inference. Two independent default streams + one P2P stream per device."""

import os
from collections import Counter

import torch

from ..config import S as DEPTH
from .common import Card, Request, decision
from .model import BF, H, K, T


class Split(Card):
    def __init__(self, gpu, n, s, mode):
        super().__init__(gpu, n)
        self.s = s
        self.mode = mode
        self.move = mode == "relayloop"
        self.ssd = mode == "ssd"
        self.end = 8 + (0 if self.ssd else 20 * s)
        self.postslot = 88 + 8 * s
        self.io = torch.cuda.Stream()

        def buf(*shape):
            return torch.empty(*shape, device=self.dev, dtype=BF)

        self.blk = buf(n, K, 6, H)
        self.tok = torch.zeros((n, K), device=self.dev, dtype=torch.long)
        self.late = buf(n, K, H)
        self.fin = buf(n, K, 4, H)
        self.feat = buf(n, K, 5, H)
        self.suggest = torch.zeros((n, 2), device=self.dev, dtype=torch.long)
        self.signal = torch.empty_like(self.suggest, device="cpu", pin_memory=True)
        self.spec = self.ctrl.clone()
        self.plan = torch.zeros(n + 1 + n * K * 2, device=self.dev, dtype=torch.int32)
        self.aux = torch.empty_like(self.plan, device="cpu", pin_memory=True)
        self.wires = {}
        regions = {"front": self.end}
        if self.move:
            regions.update(future=self.end, post=8, next=20, rest=96 - 8 - 20 * (s + 1))
        for name, length in regions.items():
            self.wires[name] = buf(length, 2, n * K, 4, 256)
        self.second = buf(n, K, H)

    def idx(self, b):
        return self.ctrl[:b, 0]

    def regular(self, b):
        return self.meta(self.idx(b), self.ctrl[:b, 1])

    def pick(self, x, i):
        return x.index_select(0, i).flatten(0, 1)

    def draft(self, b, rebuild=False):
        ix, p, a = (self.ctrl if rebuild else self.spec)[:b].T.unbind()
        m = self.meta(ix, p)
        ids = self.draw(a, m)
        x, t = self.pre(ids.flatten(), m)
        h = x
        taps = [t, t, t]
        if not self.ssd:
            for d in range(1, self.s + 1):
                h, taps = self.loop(x, h, m, d)
        self.blk.index_copy_(0, ix, torch.stack([x, t, h, *taps], 1).view(b, K, 6, H))
        self.tok.index_copy_(0, ix, ids)

    def look(self, b):
        ix, p, _ = self.spec[:b].T.unbind()
        m = self.meta(ix, p)
        state = self.pick(self.blk, ix)
        h, _ = self.loop(state[:, 0].contiguous(), state[:, 2].contiguous(), m, self.s + 1)
        self.second.index_copy_(0, ix, h.view(b, K, H))

    def pack(self, name, base, m):
        wire = self.wires[name]
        slots = m[1]
        # Dense slice along token dimension, compact packet at the front of the wire buffer.
        z = wire.flatten()[: len(wire) * 2 * len(slots) * 1024].view(len(wire), 2, len(slots), 4, 256)
        torch.index_select(self.kv[base : base + len(wire)], 2, slots, out=z)

    def unpack(self, name, base, b):
        slots = self.regular(b)[1]
        wire = self.wires[name]
        z = wire.flatten()[: len(wire) * 2 * len(slots) * 1024].view(len(wire), 2, len(slots), 4, 256)
        self.kv[base : base + len(wire)].index_copy_(2, slots, z)

    def first(self, b):
        m = self.regular(b)
        ix = self.idx(b)
        data = self.pick(self.blk, ix)
        x = data[:, 0].contiguous()
        h = x
        for d in range(1, self.s + 1):
            h, taps = self.loop(x, h, m, d)
        self.blk[ix, :, 2:] = torch.stack([h, *taps], 1).view(b, K, 4, H)

    def review(self, b):
        self.spec.copy_(self.ctrl)
        if not b:
            return
        ix = self.idx(b)
        m = self.regular(b)
        state = self.pick(self.blk, ix)
        post, pt = self.post(state[:, 2].contiguous(), m, self.s)
        pred = self.argmax(post).view(b, K)
        ids = self.tok.index_select(0, ix)
        j, t = decision(ids, pred)
        self.suggest[:b, 0] = j
        self.suggest[:b, 1] = t
        self.spec[:b, 1] += j + 1
        self.spec[:b, 2] = t
        self.write(torch.cat([state[:, 1], state[:, 3:].flatten(1), pt], 1), m)
        # Save every early plane BEFORE the guessed successor can overwrite it.
        self.pack("front", 0, m)
        if self.move:
            self.pack("post", self.postslot, m)

    def early(self, b, skip):
        ix = self.idx(b)
        m = self.regular(b)
        data = self.pick(self.blk, ix)
        x = data[:, 0].contiguous()
        if skip:
            h = self.pick(self.second, ix)
        else:
            h, _ = self.loop(x, data[:, 2].contiguous(), m, self.s + 1)
        if self.move:
            self.pack("next", self.end, m)
        self.late[:b].copy_(h.view(b, K, H))

    def extra(self, b):
        x = self.pick(self.blk, self.idx(b))[:, 0].contiguous()
        h, _ = self.loop(x, self.late[:b].flatten(0, 1), self.regular(b), 3)
        self.late[:b].copy_(h.view(b, K, H))

    def layout(self, q, packed):
        if not packed:
            return self.regular(q // K), self.seq[:q]
        cu = self.plan[: self.n + 1]
        j = self.plan[self.n + 1 : self.n + 1 + q].long()
        row = j // K
        return self.meta(self.ctrl[:, 0], self.ctrl[:, 1], K, (row, j % K, cu)), j

    def finish(self, q, phase, packed=False):
        m, j = self.layout(q, packed)
        rows = self.ctrl[:, 0][j // K]
        blk = self.blk[rows, j % K]
        if phase != "tail":
            state = self.late.flatten(0, 1).index_select(0, j)
            if phase == "earlycut":
                state, _ = self.loop(blk[:, 0].contiguous(), state, m, 3)
            h, t = self.loop(blk[:, 0].contiguous(), state, m, 4)
            if phase == "core":
                self.fin.flatten(0, 1).index_copy_(0, j, torch.stack([h, *t], 1))
                return
        else:
            deep = self.fin.flatten(0, 1).index_select(0, j)
            h = deep[:, 0].contiguous()
            t = list(deep[:, 1:].unbind(1))
        post, pt = self.post(h, m, 4)
        logits = self.argmax(post)
        self.ans[j // K, j % K] = self.tok[rows, j % K]
        self.ans[j // K, K + j % K] = logits
        self.feat.flatten(0, 1).index_copy_(0, j, torch.stack([blk[:, 1], *t, pt], 1))

    def commit_ctx(self, b):
        self.write(self.feat[:b], self.regular(b))

    def export_rest(self, b):
        self.pack("rest", self.end + 20, self.regular(b))

    def outgoing(self, n):
        # Gather future prefixes by physical lane, independent of the ready subset's order.
        p = torch.zeros_like(self.spec[:, 0])
        p.scatter_(0, self.spec[:n, 0], self.spec[:n, 1])
        self.pack("future", 0, self.meta(self.seq[:n], p))

    def receive(self, ready, active):
        if not ready:
            return
        pairs = torch.tensor([(i, active[i].p) for i in sorted(ready)], dtype=torch.long).to(
            self.dev, non_blocking=True
        )
        addr = (pairs[:, 0, None] * T + pairs[:, 1, None] + self.seq[:K]).flatten()
        source = (pairs[:, 0, None] * K + self.seq[:K]).flatten()
        self.kv[: self.end].index_copy_(2, addr, self.wires["future"].index_select(2, source))

    def handoff(self, b):
        self.pack("front", 0, self.regular(b))

    def install_next(self, b):
        self.unpack("next", self.end, b)

    def install_rest(self, b):
        self.unpack("rest", self.end + 20, b)

    def install_post(self, b):
        self.unpack("post", self.postslot, b)

    def install_early(self, b):
        self.unpack("front", 0, b)
        self.unpack("post", self.postslot, b)

    def capture(self, key, b, opt=None):
        f = getattr(self, key)
        self.run((key, b, opt), lambda: f(b) if opt is None else f(b, opt))

    def endgraph(self, q, phase="both", packed=False):
        self.run(("finish", q, phase, packed), lambda: self.finish(q, phase, packed))

    def warm_all(self, verify, draft):
        torch.cuda.set_device(self.dev)
        self.prime()
        self.spec.copy_(self.ctrl)
        self.blk.zero_()
        self.second.zero_()
        self.feat.zero_()
        self.warming = True
        for b in range(self.n, 0, -1):
            if draft:
                self.capture("review", b)
                self.capture("draft", b)
                if self.mode == "ssd":
                    self.capture("draft", b, True)
                if self.move:
                    self.capture("look", b)
                    if b == self.n:
                        self.capture("outgoing", b)
                self.capture("commit_ctx", b)
            if verify:
                if self.ssd:
                    self.capture("first", b)
                if self.move:
                    self.capture("early", b, True)
                self.capture("early", b, False)
                if self.s == 1:
                    self.capture("extra", b)
                q = b * K
                self.endgraph(q)
                if self.mode == "relayloop":
                    self.endgraph(q, "core")
                    self.endgraph(q, "tail")
                    self.plan[: self.n + 1].copy_(self.seq[: self.n + 1].clamp(max=b) * K)
                    self.plan[self.n + 1 : self.n + 1 + q].copy_(self.seq[:q])
                    for phase in ("both", "tail"):
                        self.endgraph(q, phase, True)
                    if self.s == 1:
                        self.endgraph(q, "earlycut", True)
                if self.move:
                    self.capture("export_rest", b)
                    self.capture("install_next", b)
                    self.capture("install_rest", b)
                    self.capture("install_early", b)
                    self.capture("install_post", b)
                    self.capture("handoff", b)
        self.warming = False
        self.prep_prefill((self.s, 4))
        torch.cuda.synchronize()


def send(a, b, items):
    # Cross-device copies use independent streams. Only readers wait, never the unrelated graph.
    a.io.wait_stream(torch.cuda.current_stream(a.dev))
    b.io.wait_stream(torch.cuda.current_stream(b.dev))
    with torch.cuda.stream(a.io), torch.cuda.stream(b.io):
        for src, dst in items:
            dst.copy_(src, non_blocking=True)
    return a.io.record_event()


def wait(card, event):
    torch.cuda.current_stream(card.dev).wait_event(event)


def drain():
    for i in (0, 1):
        torch.cuda.synchronize(i)


def first(x, y):
    while True:
        if x.query():
            return True
        if y.query():
            return False


def wire(a, b, names, k):
    items = []
    for name in names:
        v = a.wires[name]
        length = len(v) * 2 * k * K * 1024
        items.append((v.flatten()[:length], b.wires[name].flatten()[:length]))
    return send(a, b, items)


def packed(a, b, r):
    widths = [min(K, j + 3) for j, t in b.signal[:r].tolist()]
    q = ((sum(widths) + K - 1) // K) * K
    if q >= r * K:
        return [K] * r, r * K
    host = a.aux.numpy()
    host[0] = 0
    shift = 0
    # Padding buys real extra causal positions at no further physical cost.
    slack = q - sum(widths)
    for i, w in enumerate(widths):
        extra = min(slack, K - w)
        slack -= extra
        w += extra
        widths[i] = w
        host[i + 1] = shift + w
        host[a.n + 1 + shift : a.n + 1 + shift + w] = range(i * K, i * K + w)
        shift += w
    host[r + 1 : a.n + 1] = q
    a.plan.copy_(a.aux, non_blocking=True)
    return widths, q


class Relay:
    def __init__(self, n, method, depth):
        self.n = n
        self.mode, self.s = method, depth
        assert self.s == DEPTH
        self.cards = [Split(i, n, self.s, self.mode) for i in range(2)]
        self.a, self.b = self.cards
        self.move = self.a.move
        self.stats = Counter()
        self.audit = bool(os.getenv("DORY_AUDIT"))
        self.fast = self.move
        self.sent = False
        self.optimize = True
        self.ready = set()
        self.skip = False
        self.boot = True

    def warm(self):
        for card in self.cards:
            card.warm_all(card is self.a or self.move, card is self.b or self.move)
        drain()

    def reset(self):
        self.ready.clear()
        self.skip = False
        self.boot = True
        self.sent = False
        self.a, self.b = self.cards
        self.stats.clear()

    def admit(self, jobs, limit):
        # One prefill per request, on alternating cards. Publish caches once to peer.
        drain()
        packets = []
        for j, (i, row) in enumerate(jobs):
            card = self.cards[j % 2]
            torch.cuda.set_device(card.dev)
            a, _ = card.prompt(i, row["ids"], (self.s, 4))
            packets.append((i, row, card, a))
        for i, row, card, a in packets:
            other = self.cards[1 - self.cards.index(card)]
            sl = slice(i * T, i * T + len(row["ids"]))
            for v, w in [(card.kv, other.kv), (card.dkv, other.dkv)]:
                w[:, :, sl].copy_(v[:, :, sl], non_blocking=True)
        drain()
        return {i: Request(row, limit, x.item()) for i, row, card, x in packets}

    def front(self, b, keys, active):
        b.load(keys, active)
        b.capture("draft", len(keys), True if self.mode == "ssd" else None)

    def restore(self, b, bad, r):
        if not bad:
            return
        torch.cuda.set_device(b.dev)
        j = torch.tensor(bad, dtype=torch.long).to(b.dev, non_blocking=True)
        addr = (b.ctrl[j, 0, None] * T + b.ctrl[j, 1, None] + b.seq[:K]).flatten()
        idx = (j[:, None] * K + b.seq[:K]).flatten()
        for name, base in [("front", 0), ("next", b.end)] if self.move else [("front", 0)]:
            raw = b.wires[name]
            saved = raw.flatten()[: len(raw) * 2 * r * K * 1024].view(len(raw), 2, r * K, 4, 256)
            b.kv[base : base + len(raw)].index_copy_(2, addr, saved.index_select(2, idx))

    def step(self, active):
        a, b = self.a, self.b
        valid = sorted(self.ready.intersection(active))
        missing = sorted(set(active) - set(valid))
        if missing and (self.mode == "ssd" or self.boot):
            b.load(missing, active)
            if self.mode == "ssd":
                b.capture("draft", len(missing), True)
            else:
                b.spec.copy_(b.ctrl)
                b.capture("draft", len(missing))
            torch.cuda.current_stream(b.dev).synchronize()
            valid += missing
            missing = []
        self.boot = False
        keys = valid + missing
        r, n = len(valid), len(keys)
        if self.audit:
            self.stats["ticks"] += 1
            self.stats["active"] += n
            self.stats["ready"] += r
        a.load(keys, active)
        b.load(keys, active)
        if not r:
            torch.cuda.set_device(b.dev)
            b.spec.copy_(b.ctrl)
            b.capture("draft", n)
            self.skip = False
            self.sent = False
            self.ready = set(keys)
            torch.cuda.current_stream().synchronize()
            if self.audit:
                self.stats["empty"] += 1
            return 0
        owner, peer = (a, b) if self.skip else (b, a)
        if not self.sent:
            wait(peer, send(owner, peer, [(owner.blk, peer.blk), (owner.tok, peer.tok)]))
        if self.mode == "ssd":
            a.capture("first", r)
            wait(b, send(a, b, [(a.blk, b.blk)]))
        if self.skip and not self.sent:
            # On a swap the new verifier produced this block, including the still-unpublished early KV.
            a.capture("handoff", r)
            wait(b, wire(a, b, ["front"], r))
            torch.cuda.set_device(b.dev)
            b.unpack("front", 0, r)
        a.capture("early", r, self.skip)
        if self.move:
            nxt = wire(a, b, ["next"], r)
        startcut = self.optimize and self.s == 1 and self.mode == "relayloop" and not self.skip
        if self.s == 1 and not startcut:
            a.capture("extra", r)
        entry = torch.cuda.current_stream(a.dev).record_event()
        b.capture("review", r)
        b.signal[:r].copy_(b.suggest[:r], non_blocking=True)
        signal = torch.cuda.current_stream(b.dev).record_event()
        if self.move:
            prev = wire(b, a, ["post"] if self.skip and self.optimize else ["front", "post"], r)
        b.capture("draft", n)
        front = torch.cuda.current_stream(b.dev).record_event()
        widths = [K] * r
        dense = r * K
        core = tail = dense
        torch.cuda.set_device(a.dev)
        if self.mode == "relayloop":
            if startcut and first(signal, entry):
                widths, tail = packed(a, b, r)
                core = tail
                if core < dense:
                    a.endgraph(core, "earlycut", True)
                    if self.audit:
                        self.stats["earlycut"] += 1
                else:
                    a.capture("extra", r)
                    a.endgraph(dense)
            elif startcut:
                a.capture("extra", r)
                if first(signal, torch.cuda.current_stream().record_event()):
                    widths, tail = packed(a, b, r)
                    core = tail
                a.endgraph(core, "both", core < dense)
            elif first(signal, entry):
                widths, tail = packed(a, b, r)
                core = tail
                a.endgraph(core, "both", core < dense)
            else:
                a.endgraph(dense, "core")
                if first(signal, torch.cuda.current_stream().record_event()):
                    widths, tail = packed(a, b, r)
                a.endgraph(tail, "tail", tail < dense)
        else:
            a.endgraph(dense)
        a.buf[:r].copy_(a.ans[:r], non_blocking=True)
        final = torch.cuda.current_stream().record_event()
        changed = self.move and not first(final, front)
        self.sent = changed and self.fast and n == self.n
        if self.sent:
            # As soon as pass s completes the next verifier needs neither this payload nor the late caches to run the next pass.
            b.capture("outgoing", n)
            future = send(b, a, [(b.blk, a.blk), (b.tok, a.tok), (b.wires["future"], a.wires["future"])])
        if changed:
            wait(b, nxt)
            torch.cuda.set_device(b.dev)
            b.capture("install_next", r)
            b.capture("look", n)
        if self.move:
            a.capture("export_rest", r)
            later = wire(a, b, ["rest"], r)
            wait(a, prev)
            a.capture("install_post" if self.skip and self.optimize else "install_early", r)
        ctx = send(a, b, [(a.feat[:r], b.feat[:r])])
        if self.move:
            a.capture("commit_ctx", r)
        wait(b, ctx)
        b.capture("commit_ctx", r)
        if self.move:
            wait(b, later)
            if not changed:
                wait(b, nxt)
                b.capture("install_next", r)
            b.capture("install_rest", r)
        final.synchronize()
        signal.synchronize()
        bad = []
        ready = set(missing)
        for j, (i, w, res, (pred, anchor)) in enumerate(
            zip(valid, widths, a.buf[:r].tolist(), b.signal[:r].tolist())
        ):
            req = active[i]
            d = req.commit(res[:w], res[K : K + w])
            if self.audit:
                self.stats["advance"] += d
                self.stats["predicted"] += pred + 1
            if req.done:
                continue
            if self.audit:
                self.stats["tested"] += 1
            if d == pred + 1 and req.out[-1] == anchor:
                ready.add(i)
                if self.audit:
                    self.stats["hits"] += 1
            else:
                bad.append(j)
        if self.sent:
            torch.cuda.set_device(a.dev)
            wait(a, future)
            a.receive(ready, active)
        self.restore(b, bad, r)
        if self.audit:
            self.stats["swaps"] += int(changed)
        if self.audit:
            self.stats["dense"] += dense
            self.stats["final_loop"] += core
            self.stats["post"] += tail
        self.ready = ready
        self.skip = changed
        if changed:
            self.a, self.b = b, a
        # The next shallow side may launch while the prior speculative pass is running.
        # Charge outstanding GPU work to the decode segment before any refill or tail boundary.
        if not self.fast or n != self.n or any(req.done for req in active.values()):
            drain()
        return r
