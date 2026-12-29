"""Dory branch attention over committed tokens and candidate paths."""

import copy

import torch

from ..twod.dory_tree_attention import range_path_attention
from .common import Card
from .model import BF, EOS, H, Net, T, place, unit


class Dory(Card):
    R = 4
    eos = EOS

    def __init__(self, n):
        super().__init__(0, n, draft=False)
        self.prime()
        self.prep_prefill((1, 2, 4), False)
        self.sizes = [
            i for i in [1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 32, 40, 48, 56] if i <= 7 * n
        ]
        self.inputs = torch.zeros((16 * n, H), dtype=BF, device=self.dev)
        self.h = torch.zeros_like(self.inputs)
        self.host = torch.zeros((3, max(self.sizes), 22), dtype=torch.int32, pin_memory=True)
        self.numpy = self.host.numpy()
        self.host[:, :, 3] = T - 1
        self.host[:, :, 6] = T - 1
        self.meta_buf = self.host[0].to(self.dev)
        self.predict = torch.empty(max(self.sizes), device=self.dev, dtype=torch.long)
        self.warming = True
        for phase, mult in enumerate((3, 7, 6)):
            for k in self.sizes:
                self.run(("tree", phase, k), lambda: self.forward_tree(phase, k))
                if k >= mult * n:
                    break
        self.warming = False
        self.scratch = None

    def space(self, i):
        return None, list(range(T - 15, T - 1))

    def initial(self, i, ids, transfer=False, pkt=None):
        p = len(ids)
        if pkt is not None:
            self.kv[:, :, i * T : i * T + p].copy_(pkt["kv"])
            return pkt["first"]
        if transfer:
            if self.scratch is None:
                self.scratch = copy.copy(self)
                self.scratch.kv = self.kv.new_empty(120, 2, T, 4, 256)
            first, _ = Net.prompt(self.scratch, 0, ids, (1, 2, 4))
            return dict(first=first.item(), kv=self.scratch.kv[:, :, :p].contiguous().cpu())
        return self.prompt(i, ids, (1, 2, 4))[0].item()

    def commit(self, moves):
        src, dst = torch.tensor([(i * T + s, i * T + p) for i, s, p in moves], device=self.dev).T
        self.kv.index_copy_(2, dst, self.kv.index_select(2, src))

    def forward_rows(self, group, readouts):
        for phase, rows in enumerate(([r for r in group if not r[1].depth], group, readouts)):
            if not rows:
                continue
            k = next(i for i in self.sizes if i >= len(rows))
            meta = self.numpy[phase, :k]
            meta.fill(0)
            meta[:, 3] = T - 1
            meta[:, 6] = T - 1
            for row, (l, z) in zip(meta, rows):
                row[:6] = l.index, l.prefix_length, z.position, z.slot, z.token, z.depth
                j = 6
                while True:
                    row[j] = z.slot
                    if z.parent is None:
                        break
                    z = l.nodes[z.parent]
                    j += 1
            self.meta_buf[:k].copy_(self.host[phase, :k], non_blocking=True)
            self.graphs["tree", phase, k]()
        return self.predict[: len(readouts)].tolist()

    def forward_tree(self, phase, k):
        m = self.meta_buf[:k]
        lane, lim, pos, slot, tok, d = m[:, :6].T.contiguous().unbind()
        addr = (lane * 16 + slot - (T - 16)).long()
        path = m[:, 6:].contiguous()
        mask = self.seq[:16][None, :] <= (pos - lim)[:, None]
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
        elif phase == 1:
            self.h.index_copy_(0, addr, unit(y))
        else:
            self.predict[:k].copy_(self.argmax(y))
