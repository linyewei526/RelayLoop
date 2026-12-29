"""Flat token buckets. Plans use contiguous causal prefixes and one row-offset table for all layers."""

from functools import lru_cache
from itertools import accumulate

import numpy as np
import torch

from .config import R, S


def layout(slots, cuts, quantum, n):
    widths = [0] * n
    for r in slots:
        widths[r] = min(8, cuts[r] + 3) if cuts is not None else 8
    physical = list(widths)
    total = sum(widths)
    bucket = min(8 * len(slots), ((total + quantum - 1) // quantum) * quantum)
    spare = bucket - total
    for r in slots:
        extend = min(spare, 8 - physical[r])
        physical[r] += extend
        spare -= extend
        if not spare:
            break
    offsets = [0, *accumulate(physical)]
    indices = [8 * r + j for r in slots for j in range(physical[r])]
    assert len(indices) == bucket and offsets[-1] == bucket
    return widths, offsets, indices


class Replay:
    def __init__(self, fn, pool):
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            fn()
        stream.synchronize()
        self.g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.g, pool=pool, stream=stream):
            fn()
        stream.synchronize()

    def __call__(self):
        self.g.replay()


class Compact:
    def __init__(self, node):
        self.node = node
        self.n = node.n
        self.plan = torch.zeros(10 * node.n + 1, device=node.dev, dtype=torch.long)
        self.host = torch.empty_like(self.plan, device="cpu", pin_memory=True)
        self.numpy = self.host.numpy()
        self.off = self.plan[self.n : 2 * self.n + 1]
        self.indices = self.plan[2 * self.n + 1 :]
        self.graph = {}
        self.pool = torch.cuda.graph_pool_handle()
        self.mid = {}
        c = node.e.c
        node.e.late_first = c.visit_id(c.cs, S + 2)
        self.visits = torch.arange(node.e.late_first, c.coda_visit(c.L - 1, R) + 1, device=node.dev)
        self.dense = node.static.dense

    def select(self, slots, cuts, quantum):
        if cuts is None:
            self.plan.copy_(self.dense(slots))
            return [8 if r in slots else 0 for r in range(self.n)], len(slots) * 8
        widths, offset, indices = layout(slots, cuts, quantum, self.n)
        j = 2 * self.n + 1
        self.numpy[: self.n] = widths
        self.numpy[self.n : j] = offset
        self.numpy[j : j + len(indices)] = indices
        self.plan.copy_(self.host, non_blocking=True)
        return widths, len(indices)

    def core(self, idx, pos, slot):
        n = self.node
        block = n.mine
        fp = block.fp.flatten(1, 2).index_select(1, idx)
        sec = block.second.flatten(1, 2).index_select(1, idx)
        feats = {l: fp[5 + j] for j, l in enumerate(n.fx.pre)}
        feats.update({(l, S): fp[5 + len(n.fx.pre) + j] for j, l in enumerate(n.fx.core)})
        st = dict(
            req=slot,
            pos=pos,
            n=len(idx),
            pas=S + 1,
            shadow=False,
            h=sec[0],
            pre_h=fp[0],
            pre_blocks=[fp[1]],
            blocks=[fp[1], sec[1], sec[2]],
            feat=feats,
        )
        for _ in range(S + 1, R):
            st = n.e.core_multi([st], feat_layers=n.fx.core)[0]
        return st

    def tail(self, st, idx):
        n = self.node
        hn, logits, features = n.e.coda_multi([st], True, feat_layers=n.fx.coda)
        n.fin.view(-1).index_copy_(0, idx, logits.argmax(-1))
        n.feat.flatten(0, 1).index_copy_(0, idx, n.fx.gather(st, features, hn, d=R))
        n.valid.copy_(self.plan[: self.n])

    def stage(self, mode, size):
        n = self.node
        idx = self.indices[:size]
        pos = n.mine.pos.view(-1).index_select(0, idx)
        slot = idx // 8
        n.e.packed_offsets = self.off
        n.e.dense_late = mode == "core"
        base = (self.visits[:, None] + slot[None, :] * n.e.nv_req) * n.e.K.shape[1]
        n.e.late_slots = torch.stack((base, base, torch.zeros_like(base)), dim=-1)
        try:
            if mode in ("both", "core"):
                st = self.core(idx, pos, slot)
                if mode == "both":
                    self.tail(st, idx)
                else:
                    values = {"h": st["h"]}
                    values.update({("block", j): v for j, v in enumerate(st["blocks"])})
                    values.update({("feat", k): v for k, v in st["feat"].items()})
                    self.nb = len(st["blocks"])
                    self.keys = tuple(st["feat"])
                    for k, v in values.items():
                        if k not in self.mid:
                            self.mid[k] = torch.zeros(
                                (8 * self.n, v.shape[-1]), device=v.device, dtype=v.dtype
                            )
                        self.mid[k].index_copy_(0, idx, v)
            else:
                get = lambda k: self.mid[k].index_select(0, idx)
                st = dict(
                    req=slot,
                    pos=pos,
                    n=size,
                    pas=R,
                    shadow=False,
                    h=get("h"),
                    blocks=[get(("block", j)) for j in range(self.nb)],
                    feat={k: get(("feat", k)) for k in self.keys},
                )
                self.tail(st, idx)
        finally:
            n.e.packed_offsets = None
            n.e.dense_late = False
            n.e.late_slots = None

    def prepare(self):
        for size in range(8, 8 * self.n + 1, 8):
            self.select(tuple(range(size // 8)), [7] * self.n, 8)
            for mode in ("core", "tail", "both"):
                self.graph[mode, size] = Replay(lambda: self.stage(mode, size), self.pool)


def bits(s):
    return sum(1 << r for r in s)


class Tables:
    def __init__(self, n, d, packed=False):
        assert n <= 16
        ranks = np.arange(n, dtype=np.int64)
        mask = ((np.arange(1 << n)[:, None] >> ranks) & 1).astype(bool)
        index = np.sort(np.where(mask, ranks, n), axis=1)
        self.mask = torch.from_numpy(mask).to(d)
        self.index = torch.from_numpy(index).to(d)
        if packed:
            lens = mask.astype(np.int64) * 8
            offs = np.pad(lens.cumsum(1), ((0, 0), (1, 0)))
            lanes = np.where(index[:, :, None] == n, 0, 8 * index[:, :, None] + np.arange(8))
            self.plan = torch.from_numpy(
                np.concatenate((lens, offs, lanes.reshape(len(mask), -1)), 1)
            ).to(d)

    @lru_cache(1024)
    def __getitem__(self, s):
        k = bits(s)
        return self.index[k, : len(s)], self.mask[k]

    def dense(self, s):
        return self.plan[bits(s)]
