import torch

from .attention import CacheEngine
from .config import DRAFT, TARGET, R, S
from .draft import DFlash2, FastContextMulti, FastDrafterMulti, Features
from .graphs import Stage as Graph
from .model import load_raw
from .pruning import Tables
from .transport import promote


class Block:
    def __init__(self, node):
        self.node = node
        n = node.n
        dev = node.dev
        h = node.e.c.H
        self.pos = torch.arange(64, 72, device=dev).repeat(n, 1)
        self.ids = torch.full_like(self.pos, 1003)
        self.fp = torch.zeros(
            5 + len(node.fx.pre) + len(node.fx.core), n, 8, h, device=dev, dtype=torch.bfloat16
        )
        self.second = torch.zeros_like(self.fp[:3])

    def states(self, ix, depth, shadow):
        n = self.node
        vals = self.fp.index_select(1, ix)
        pos = self.pos.index_select(0, ix)
        later = vals[2:5] if depth == S else self.second.index_select(1, ix)
        states = []
        for i in range(len(ix)):
            pre = {l: vals[5 + j, i] for j, l in enumerate(n.fx.pre)}
            pre.update({(l, S): vals[5 + len(n.fx.pre) + j, i] for j, l in enumerate(n.fx.core)})
            states.append(
                dict(
                    req=ix[i],
                    n=8,
                    pos=pos[i],
                    pas=depth,
                    shadow=shadow,
                    h=later[0, i],
                    pre_h=vals[0, i],
                    pre_blocks=[vals[1, i]],
                    blocks=[vals[1, i], later[1, i], later[2, i]],
                    feat=pre,
                )
            )
        return states

    def first(self, states, ids, pos):
        self.pos.copy_(pos)
        self.ids.copy_(ids)
        for r, s in enumerate(states):
            tensors = [s["pre_h"], s["pre_blocks"][0], s["h"], s["blocks"][1], s["blocks"][2]]
            tensors += [s["feat"][key] for key in self.node.fx.pre]
            tensors += [s["feat"][key, S] for key in self.node.fx.core]
            for j, x in enumerate(tensors):
                self.fp[j, r].copy_(x)


class Node:
    def __init__(self, dev, n, cap):
        self.dev, self.n = dev, n

        c, w = load_raw(str(TARGET), device=f"cuda:{dev}", experts="marlin", passes=R)
        self.e = CacheEngine(c, w, device=f"cuda:{dev}", max_len=cap)
        self.e.nreq = n
        self.e.shadow = True
        self.e.alloc(cap)
        dr = DFlash2(str(DRAFT), device=f"cuda:{dev}")
        self.fx = Features(dr, c)
        dr.head = w["head"]
        dr.embed = self.e.embed
        self.ctx = FastContextMulti(dr, cap, n)
        self.gd = FastDrafterMulti(dr, self.ctx, S=8)

        self.mine = Block(self)
        self.peer = Block(self)
        self.all = torch.arange(n, device=dev)
        self.offsets = torch.arange(8, device=dev)
        self.valid = torch.full((n,), 8, device=dev, dtype=torch.long)
        self.mask = torch.ones(n, device=dev, dtype=torch.bool)
        self.ones = torch.ones_like(self.mask)
        self.feat = torch.zeros((n, 8, dr.w["fc.weight"].shape[1]), device=dev, dtype=dr.dtype)
        self.fin = torch.zeros_like(self.mine.ids)
        self.pred = torch.zeros((n, 2), device=dev, dtype=torch.long)
        self.gd.p.fill_(64)
        self.gd.bonus.fill_(1003)
        self.gd.span_n.zero_()
        self.host_final = torch.empty((2, n, 8), dtype=torch.long, pin_memory=True)
        self.host_pred = torch.empty((n, 2), dtype=torch.long, pin_memory=True)
        self.f_done = torch.cuda.Event()
        self.p_done = torch.cuda.Event()
        self.static = Tables(n, dev, True)
        self.index = {w: torch.arange(w, device=dev) for w in range(1, n + 1)}
        self.graphs = {}

    def write_context(self, feat, pos, mask, valid=None):
        ctx = self.ctx
        n = self.n
        k, v = ctx.kv_of(feat.reshape(n * 8, -1), pos.reshape(-1))
        slots = (self.all[:, None] * ctx.T1 + pos).reshape(-1)
        valid = self.valid if valid is None else valid
        use = (mask[:, None] & (self.offsets[None, :] < valid[:, None])).reshape(1, -1, 1, 1)
        ctx.k[:, slots] = torch.where(use, k, ctx.k[:, slots])
        ctx.v[:, slots] = torch.where(use, v, ctx.v[:, slots])

    def shallow(self, ix):
        self.gd.span_n.zero_()
        states = self.peer.states(ix, S, False)
        hidden, logits, feat = self.e.coda_multi(states, True, feat_layers=self.fx.coda)
        out = logits.argmax(-1).view(len(ix), 8)
        ids = self.peer.ids.index_select(0, ix)
        cuts = (ids[:, 1:] == out[:, :7]).long().cumprod(1).sum(1)
        anchors = out.gather(1, cuts[:, None])[:, 0]
        self.pred.index_copy_(0, ix, torch.stack([cuts, anchors], 1))
        values = []
        for i, st in enumerate(states):
            sl = slice(8 * i, 8 * i + 8)
            values.append(self.fx.gather(st, {l: x[sl] for l, x in feat.items()}, hidden[sl], d=S))
        self.gd.span_feats.index_copy_(0, ix, torch.stack(values))
        self.gd.span_n.index_copy_(0, ix, cuts + 1)
        self.gd.bonus.index_copy_(0, ix, anchors)
        self.gd.p.index_copy_(0, ix, self.peer.pos.index_select(0, ix)[:, 0] + cuts + 1)

    def draft(self):
        self.candidate.copy_(self.gd.run())

    def first(self):
        ids = torch.cat([self.gd.bonus[:, None], self.candidate[:, :7]], 1)
        pos = self.gd.p[:, None] + self.offsets
        states = self.e.prelude_multi(
            [(ids[r], pos[r], True, r) for r in range(self.n)], feat_layers=self.fx.pre
        )
        for _ in range(S):
            states = self.e.core_multi(states, feat_layers=self.fx.core)
        self.mine.first(states, ids, pos)

    def second(self):
        out = self.e.core_multi(self.mine.states(self.all, S, True))
        for r, st in enumerate(out):
            for j, val in enumerate((st["h"], st["blocks"][1], st["blocks"][2])):
                self.mine.second[j, r].copy_(val)

    def final(self, ix):
        states = self.mine.states(ix, S + 1, False)
        for _ in range(S + 1, R):
            states = self.e.core_multi(states, feat_layers=self.fx.core)
        h, logits, cf = self.e.coda_multi(states, True, feat_layers=self.fx.coda)
        self.fin.index_copy_(0, ix, logits.argmax(-1).view(len(ix), 8))
        values = []
        for i, st in enumerate(states):
            sl = slice(i * 8, (i + 1) * 8)
            values.append(self.fx.gather(st, {l: x[sl] for l, x in cf.items()}, h[sl], d=R))
        self.feat.index_copy_(0, ix, torch.stack(values))

    def prepare(self):
        self.candidate = torch.empty((self.n, 7), device=self.dev, dtype=torch.long)
        for key, fn in [
            ("draft", self.draft),
            ("first", self.first),
            ("second", self.second),
            (
                "promote",
                lambda: promote(
                    self.e, self.mine.pos, self.mask, self.e.c.cs + (S + 1) * self.e.c.ncore
                ),
            ),
            ("context", lambda: self.write_context(self.feat, self.mine.pos, self.mask)),
        ]:
            self.graphs[key] = Graph(fn)
        for width, ix in self.index.items():
            if width % 4 == 0 or width == self.n:
                print(f"GPU {self.dev} capturing width {width}/{self.n}", flush=True)
            self.graphs["final", width] = Graph(lambda ix=ix: self.final(ix))
            self.graphs["shallow", width] = Graph(lambda ix=ix: self.shallow(ix))

    def select(self, ready):
        idx, mask = self.static[ready]
        self.mask.copy_(mask)
        if ready:
            self.index[len(ready)].copy_(idx)

    def read_final(self):
        self.host_final[0].copy_(self.mine.ids, non_blocking=True)
        self.host_final[1].copy_(self.fin, non_blocking=True)
        self.f_done.record()

    def read_pred(self):
        self.host_pred.copy_(self.pred, non_blocking=True)
        self.p_done.record()
