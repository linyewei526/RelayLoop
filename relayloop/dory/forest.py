"""Batch the active branches of independent Dory request trees."""

import os
from types import SimpleNamespace

import numpy as np
import torch

from ..config import S as DEPTH
from ..twod.dory_tree_attention import range_path_attention
from ..twod.leaves import draw
from ..twod.looped_2d_finalized import FinalizedTreeExecutor as Tree
from .common import Card
from .model import BF, DRAFT_ROWS, EOS, H, K, T, place, unit


class Adapter:
    input_format = "loop-context"

    def reset(self):
        pass


class Lane:
    R = 4
    keeps_node_state = fused_readout = True
    max_len = T

    def __init__(self, net, i, ids):
        self.net = net
        self.index = i
        self.device = torch.device(net.dev)
        self.readout_depths = {net.s, net.s + 1, 4}
        self.nodes = {}
        self.prefix_length = len(ids)
        self.free = list(range(T - 257, T - 1))
        self.draft_kv = list(net.dkv[:, :, i * T : (i + 1) * T].unbind())
        self.draft_length = len(ids)
        if hasattr(net, "pending"):
            out = {4: net.pending}
            del net.pending
        else:
            _, out = net.prompt(i, ids, tuple(sorted(self.readout_depths)), True)
        self.packet = SimpleNamespace(hidden=out[4][1][-1:], features=out[4][0])

    def reset(self):
        pass

    def prefill(self, ids):
        return self.packet

    def logits(self, x):
        return self.net.logits(x)

    def register_many(self, items):
        for idx, parent, tok in items:
            p = self.prefix_length if parent is None else self.nodes[parent].position + 1
            assert p < T - 257 and self.free
            self.nodes[idx] = SimpleNamespace(
                slot=self.free.pop(), parent=parent, position=p, token=tok, depth=0
            )

    def release(self, ids):
        for idx in set(ids):
            self.free.append(self.nodes.pop(idx).slot)

    def slots(self, ids):
        return torch.tensor([self.index * T + self.nodes[i].slot for i in ids], device=self.device)

    def span_features(self, spans):
        return [self.net.features[d - 1].index_select(0, self.slots(ids)).flatten(1) for d, ids in spans]

    def commit(self, ids, features=None):
        src = self.slots(ids)
        off = self.index * T + self.prefix_length
        if features is not None:
            features.copy_(self.net.features[3].index_select(0, src).flatten(1))
        self.net.kv[:, :, off : off + len(ids)].copy_(self.net.kv.index_select(2, src))
        self.prefix_length += len(ids)
        self.release(ids)

    def row(self, node, dest):
        dest[:6] = (self.index, self.prefix_length, node.position, node.slot, node.token, node.depth)
        j = 6
        while True:
            dest[j] = node.slot
            j += 1
            if node.parent not in self.nodes:
                break
            node = self.nodes[node.parent]
        assert j - 6 == int(dest[2] - dest[1]) + 1


class RequestTree:
    def __init__(self, net, i, row, limit):
        self.row = row
        self.lane = Lane(net, i, row["ids"])
        self.exec = Tree(
            self.lane, Adapter(), stage="stage2b", k=K, d1=net.s, d2=net.s + 1, keep_per_call=False
        )
        self.gen = self.exec._generate(row["ids"], limit, EOS, None)
        self.done = False
        self.advance(None)
        self.out = self.exec.output
        self.lane.packet = None

    def advance(self, val):
        try:
            self.event = self.gen.send(val)
        except StopIteration:
            self.event = ("done",)
            self.done = True
            self.exec._reset_candidates()


class Forest(Card):
    # Use 64-bit plane indices for large MBPP batches (offsets can exceed 2^31).
    def warm(self, method):
        self.s = int(method[-1])
        assert self.s == DEPTH and K == DRAFT_ROWS == 8
        if hasattr(self, "meta_buf"):
            return
        self.prime()
        self.sizes = sorted(
            set(
                [
                    16,
                    32,
                    48,
                    64,
                    96,
                    128,
                    160,
                    192,
                    256,
                    320,
                    384,
                    448,
                    512,
                    640,
                    768,
                    896,
                    1024,
                    1280,
                    1536,
                    2048,
                ]
            )
        )
        self.sizes = [k for k in self.sizes if k <= self.n * 256]
        n = self.n * T

        def buf(*shape):
            return torch.empty(*shape, dtype=BF, device=self.dev)

        self.inputs = buf(n, H)
        self.h = buf(n, H)
        self.features = buf(4, n, 5, H)
        self.taps = buf(n, 4, H)
        self.host = torch.zeros((max(self.sizes), 102), dtype=torch.int32, pin_memory=True)
        self.host[:, 3] = T - 1
        self.meta_buf = self.host.to(self.dev)
        self.predict = torch.empty(max(self.sizes), device=self.dev, dtype=torch.long)
        self.warming = True
        for phase, f in enumerate((48, 128, 128)):
            for k in self.sizes:
                if k > f * self.n:
                    break
                self.run(("forest", phase, k), lambda: self.forward_tree(phase, k))
        self.warming = False

    def forward_tree(self, phase, k):
        m = self.meta_buf[:k]
        lane, lim, pos, slot, tok, d = m[:, :6].T.contiguous().unbind()
        addr = (lane * T + slot).long()
        path = m[:, 6:].contiguous()
        mask = self.seq[:96][None, :] <= (pos - lim)[:, None]
        start = torch.zeros_like(pos)
        slide = (pos - 1023).clamp_min(0)
        li, depth = ((0, d * 0), (8, d), (88, (d + 1) % 4))[phase]
        plane = depth.long() * ([0, 20, 8][phase] * 2 * self.n) + lane
        offsets = plane.long() * T + slot

        def attn(j, w, qkv):
            raw = self.kv[li + j :].flatten(0, 2)
            keys, values = raw[: -self.n * T], raw[self.n * T :]
            q = place(qkv, w["sqk"], self.rot[w["full"]], pos, offsets, keys, values)
            keys = keys.view(-1, T, 4, 256)
            values = values.view(-1, T, 4, 256)
            return range_path_attention(
                q,
                keys,
                values,
                keys,
                values,
                plane,
                start if w["full"] else slide,
                lim,
                path,
                mask,
                tuning=(32, 2, 4),
            )[0]

        if phase == 0:
            x = self.embed(tok.long())
        elif phase == 1:
            x = unit(self.inputs.index_select(0, addr), self.h.index_select(0, addr), mode=1)
        else:
            x = self.h.index_select(0, addr)
        y, t = self.stack(x, None, [0, 8, 28][phase], [8, 20, 8][phase], 0, tree=attn)
        if phase == 0:
            self.inputs.index_copy_(0, addr, y)
            self.h.index_copy_(0, addr, y)
            self.taps[:, 0].index_copy_(0, addr, t[0])
        elif phase == 1:
            self.h.index_copy_(0, addr, unit(y))
            self.taps[:, 1:].index_copy_(0, addr, torch.stack(t, 1))
        else:
            self.features[d.long(), addr, :4] = self.taps.index_select(0, addr)
            self.features[d.long(), addr, 4] = t[0]
            self.predict[:k].copy_(self.argmax(y))

    def new(self, row, limit, i):
        return RequestTree(self, i, row, limit)

    def step(self, active):
        sessions = list(active.values())
        pending = [s for s in sessions if s.event[0] == "draft"]
        if pending:
            jobs = [(s.lane, req) for s in pending for req in s.event[1]]
            if os.environ.get("DORY_AUDIT"):
                widths = [req["k"] for _, req in jobs]
                assert all(2 <= k <= K for k in widths)
                self.stats.update(widths)
            draws = draw(self, jobs)
            start = 0
            for s in pending:
                n = len(s.event[1])
                s.advance(draws[start : start + n])
                start += n
        group = []
        slices = []
        for s in sessions:
            assert s.event[0] == "target"
            lane = s.lane
            ids, loops = s.event[1:]
            group.extend((lane, lane.nodes[i]) for i in ids)
            slices.append([i for i, d in enumerate(loops) if d + 1 in lane.readout_depths])
        readouts = [(l, z) for l, z in group if z.depth + 1 in l.readout_depths]
        for phase, rows in enumerate(([a for a in group if a[1].depth == 0], group, readouts)):
            if not rows:
                continue
            k = next(k for k in self.sizes if k >= len(rows))
            meta = np.zeros((k, 102), dtype=np.int32)
            meta[:, 3] = T - 1
            for row, (l, z) in zip(meta, rows):
                l.row(z, row)
            self.meta_buf[:k].copy_(torch.from_numpy(meta))
            # An unusually wide fork must never drop nodes to fit a graph bucket.
            key = ("forest", phase, k)
            if key in self.graphs:
                self.graphs[key]()
            else:
                self.forward_tree(phase, k)
        for l, z in group:
            z.depth += 1
        pred = self.predict[: len(readouts)].cpu()
        start = 0
        for s, j in zip(sessions, slices):
            s.advance((j, pred[start : start + len(j)], None))
            start += len(j)
        return len(sessions)
