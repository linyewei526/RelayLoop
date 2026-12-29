"""Shared block acceptance, CUDA Graph capture, and per-slot accounting."""

import os
from collections import Counter

import torch

from ..graphs import Stage
from .model import BF, EOS, PREF, H, K, Net


def decision(ids, pred):
    n, k = ids.shape
    j = (ids[:, 1:] == pred[:, :-1]).int().cumprod(1).sum(1)
    return j, pred.gather(1, j[:, None]).flatten()


def take(ids, pred, budget):
    # i-th logit scores token i+1. At the first failure the correction is still committed.
    out = []
    for i, t in enumerate(pred):
        out.append(t)
        if len(out) == budget or t in EOS or i + 1 == len(pred) or t != ids[i + 1]:
            break
    return out


class Request:
    def __init__(self, row, limit, first):
        self.row = row
        self.limit = limit
        self.out = [first]
        self.p = len(row["ids"])

    @property
    def done(self):
        return len(self.out) >= self.limit or self.out[-1] in EOS

    def commit(self, ids, logits):
        assert self.out[-1] == ids[0], (self.out[-1], ids)
        got = take(ids, logits, self.limit - len(self.out))
        self.out.extend(got)
        self.p += len(got)
        return len(got)


class Card(Net):
    def __init__(self, gpu, n, draft=True):
        super().__init__(gpu, n, draft)
        self.graphs = {}
        self.cpu = torch.empty((n, 3), dtype=torch.long, pin_memory=True)
        self.ctrl = self.cpu.to(self.dev)
        self.ans = torch.empty((n, K * 2), dtype=torch.long, device=self.dev)
        self.buf = torch.empty_like(self.ans, device="cpu", pin_memory=True)
        self.warming = False
        self.stats = Counter()

    def run(self, key, fn):
        torch.cuda.set_device(self.dev)
        if key not in self.graphs:
            if not self.warming and os.getenv("DORY_EAGER") != "1":
                raise RuntimeError(f"unprepared graph {key}")
            if os.getenv("DORY_EAGER") == "1":
                fn()
                return
            self.graphs[key] = Stage(fn, warm=1)
        if not self.warming:
            self.graphs[key]()

    def load(self, keys, active):
        torch.cuda.set_device(self.dev)
        host = self.cpu.numpy()
        for j, i in enumerate(keys):
            r = active[i]
            host[j] = i, r.p, r.out[-1]
        self.ctrl[: len(keys)].copy_(self.cpu[: len(keys)], non_blocking=True)

    def single(self, n, k):
        ix, p, anchor = self.ctrl[:n].T.unbind()
        m = self.meta(ix, p, k)
        ids = anchor[:, None] if k == 1 else self.draw(anchor, m)
        x, pre = self.pre(ids.flatten(), m)
        h = x
        for d in range(1, 5):
            h, t = self.loop(x, h, m, d)
        y, pt = self.post(h, m, 4)
        pred = self.argmax(y).view(n, k)
        if k != 1:
            self.write(torch.cat((pre, *t, pt), 1), m)
        self.ans[:n, :k].copy_(ids)
        self.ans[:n, k : 2 * k].copy_(pred)

    def argmax(self, h):
        return self.logits(h).argmax(-1)

    def prime(self):
        self.ctrl.zero_()
        self.ctrl[:, 0].copy_(self.seq[: self.n])
        self.kv.zero_()
        if self.dr is not None:
            self.dkv.zero_()

    def warm(self, method):
        self.k = 1 if method == "ar" else K
        self.prime()
        self.warming = True
        for n in range(self.n, 0, -1):
            self.run(("base", n, self.k), lambda: self.single(n, self.k))
        self.warming = False

    def new(self, row, limit, i):
        first, _ = self.prompt(i, row["ids"])
        return Request(row, limit, first.item())

    def step(self, active):
        n = len(active)
        k = self.k
        self.load(active, active)
        self.run(("base", n, k), lambda: self.single(n, k))
        self.buf[:n].copy_(self.ans[:n], non_blocking=True)
        torch.cuda.current_stream().synchronize()
        for req, res in zip(active.values(), self.buf[:n].tolist()):
            req.commit(res[:k], res[k : 2 * k])
        return n

    def prep_prefill(self, depths, use_context=True):
        """Causal right padding only. No attention in the real prefix sees dummy rows."""
        if os.getenv("DORY_EAGER") == "1":
            return
        if not hasattr(self, "pref_ids"):
            self.pref_ids = torch.zeros(max(PREF), dtype=torch.long, device=self.dev)
            self.pref_lane = self.seq[:1].clone()
            self.pref_last = self.pref_lane.clone()
            self.pref_out = torch.empty(max(PREF), 5 * H, dtype=BF, device=self.dev)
            self.pref_h = torch.empty(1, H, dtype=BF, device=self.dev)
            self.pref_next = self.pref_lane.clone()
        self.pref_last.zero_()
        self.pref_lane.zero_()
        self.pref_depths = tuple(sorted(depths))
        self.pref_ctx = use_context
        self.warming = True
        for k in PREF:
            self.run(("prefill", self.pref_depths, use_context, k), lambda: self.pref_graph(k))
        self.warming = False

    def pref_graph(self, k):
        m = self.meta(self.pref_lane, self.seq[:1], k)
        x, pre = self.pre(self.pref_ids[:k], m)
        h = x
        for d in range(1, 5):
            h, taps = self.loop(x, h, m, d)
            if d in self.pref_depths:
                y, pt = self.post(h, m, d)
        self.pref_h.copy_(y.index_select(0, self.pref_last))
        self.pref_next.copy_(self.argmax(self.pref_h))
        if self.pref_ctx:
            self.pref_out[:k].copy_(torch.cat([pre, *taps, pt], 1))
            self.write(self.pref_out[:k], m)

    def prompt(self, ix, ids, depths=(4,), features=False):
        if not hasattr(self, "pref_ids"):
            return super().prompt(ix, ids, depths, features)
        assert tuple(sorted(depths)) == self.pref_depths
        p = len(ids)
        k = next(x for x in PREF if x >= p)
        self.pref_ids[:p].copy_(torch.tensor(ids, dtype=torch.long), non_blocking=True)
        self.pref_lane.fill_(ix)
        self.pref_last.fill_(p - 1)
        self.graphs["prefill", self.pref_depths, self.pref_ctx, k]()
        return self.pref_next.clone(), ({4: (self.pref_out[:p], self.pref_h)} if features else {})
