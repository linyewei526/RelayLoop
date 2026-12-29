"""Four-loop Dory model. Each attention visit has its own physical KV plane."""

import os
from functools import lru_cache

import torch
import torch.nn.functional as F
from vllm.vllm_flash_attn import flash_attn_varlen_func as flash

from ..config import DRAFT
from ..config import TARGET as MODEL
from ..twod.looped_dflash_context import ContextDFlashAdapter
from ..twod.looped_dflash_ops import norm_rope_place
from .ops import place, unit
from .weights import load_dory

T, H, K, R = int(os.environ["DORY_CAP"]), 2560, 8, 4
DRAFT_ROWS = K
PREF = tuple(map(int, os.environ["DORY_PREFILL"].split(",")))
assert T % 256 == 0 and max(PREF) <= T
BF = torch.bfloat16
EOS = (2, 11)


# Immutable weights live for one process (one concurrency), independent of strategy scratch.
@lru_cache(maxsize=2)
def shared_weights(dev):
    return load_dory(str(MODEL), dev, 4)


class Net:
    def __init__(self, gpu, n, draft=True):
        self.dev = dev = f"cuda:{gpu}"
        self.n = n
        torch.cuda.set_device(dev)
        self.c, self.w = shared_weights(dev)
        c = self.c
        assert (c.ni, c.nr, c.no, c.H, c.nkv, c.hd, c.window, c.inter) == (
            8,
            20,
            8,
            H,
            4,
            256,
            1024,
            7168,
        )
        self.rot = {}
        self.seq = torch.arange(max(T, n * K + 1), device=dev)
        for tp, theta in c.theta.items():
            f = self.seq[:T].float()[:, None] * (1 / theta ** (self.seq[:256:2].float() / 256))
            self.rot[tp == "full_attention"] = torch.cat([f.cos(), f.sin()], 1).to(BF)
        self.kv = torch.empty((120, 2, n * T, 4, 256), device=dev, dtype=BF)
        self.dr = None
        if draft:
            dr = self.dr = ContextDFlashAdapter.from_export(
                DRAFT,
                embed=self.embed,
                lm_head=self.logits,
                device=dev,
                dtype=BF,
                max_len=T,
                use_native_ops=True,
                use_cuda_graph=False,
            )
            print(
                "DFlash2",
                dr.num_layers,
                dr.num_heads,
                dr.num_kv_heads,
                dr.head_dim,
                dr.dflash2.native,
                flush=True,
            )
            self.dkv = torch.empty(
                (2, dr.num_layers, n * T, dr.num_kv_heads, dr.head_dim), device=dev, dtype=BF
            )

    def embed(self, x):
        return F.embedding(x, self.w["embed"])

    def logits(self, h):
        return F.linear(h, self.w["head"]).float() * self.w["logit_scale"]

    def meta(self, ix, p, k=K, compact=None):
        n = len(ix)
        if compact is None:
            pos = (p[:, None] + self.seq[:k]).flatten()
            slot = (ix[:, None] * T + p[:, None] + self.seq[:k]).flatten()
            cu = (self.seq[: n + 1] * k).int()
            used = (p + k).int()
        else:
            row, off, cu = compact
            pos = p[row] + off
            slot = ix[row] * T + pos
            used = p.int() + cu[1:] - cu[:-1]
        bt = (ix[:, None] * (T // 256) + self.seq[: T // 256]).int()
        return pos, slot, cu, used, bt, k

    def attend(self, q, k, v, m, slide=False, causal=True):
        _, _, cu, used, bt, ql = m
        return flash(
            q,
            k.view(-1, 256, k.size(-2), k.size(-1)),
            v.view(-1, 256, v.size(-2), v.size(-1)),
            max_seqlen_q=ql,
            max_seqlen_k=T,
            cu_seqlens_q=cu,
            seqused_k=used,
            block_table=bt,
            causal=causal,
            window_size=(1023, 0) if slide else (-1, -1),
            softmax_scale=q.size(-1) ** (-0.5),
            fa_version=2,
        )

    def stack(self, h, m, li, count, base, tree=None):
        taps = []
        for j in range(count):
            w = self.w["layers"][li + j]
            qkv = F.linear(h, w["wqkvg"])
            if tree is None:
                k, v = self.kv[base + j].unbind()
                q = place(qkv, w["sqk"], self.rot[w["full"]], m[0], m[1], k, v)
                o = self.attend(q, k, v, m, not w["full"])
            else:
                o = tree(j, w, qkv)
            z = unit(o, qkv, w["sgate"], mode=2)
            h = unit(h, F.linear(z, w["wo"]), w["r1"], mode=4)
            z = unit(F.linear(h, w["wgu"]), None, w["suv_g"], w["suv_u"], 3)
            h = unit(h, F.linear(z, w["wd"]), w["r2"], mode=4)
            if li + j in (1, 9, 17, 25, 33):
                taps.append(h)
        return h, taps

    def pre(self, ids, m):
        x, t = self.stack(self.embed(ids), m, 0, 8, 0)
        return x, t[0]

    def loop(self, x, h, m, d):
        h, t = self.stack(unit(x, h, mode=1), m, 8, 20, 8 + (d - 1) * 20)
        return unit(h), t

    def post(self, h, m, d):
        h, t = self.stack(h, m, 28, 8, 88 + (d % 4) * 8)
        return h, t[0]

    def write(self, features, m):
        dr = self.dr
        ctx = dr._rms(F.linear(features.reshape(-1, 5 * H), dr.fc), dr.hidden_norm)
        kv = F.linear(ctx, dr.context_kv).view(-1, dr.num_layers, 2 * dr.kv_size)
        norm_rope_place(
            kv,
            None,
            dr.context_k_norm,
            m[0],
            m[1],
            dr.rope_cache,
            None,
            *self.dkv.unbind(),
            0,
            dr.num_kv_heads,
            dr.head_dim,
            dr.eps,
        )

    def draw(self, anchor, m):
        """Score K-1 candidates after using rows noncausal queries including the anchor."""
        rows = DRAFT_ROWS
        dr = self.dr
        two = dr.dflash2
        n = len(anchor)
        places = self.seq[:rows].repeat(n)
        hidden = dr.mask_embedding.expand(n * rows, -1).clone()
        hidden[::rows] = dr.embed(anchor)
        z = dr._rms(hidden, dr.layers[0].input_norm)
        for i, l in enumerate(dr.layers):
            z, ks = two.prepare(i, 0, z, places)
            qkv = F.linear(z, l.qkv)
            q = z.new_empty((n * rows, dr.num_heads, dr.head_dim))
            k, v = self.dkv[:, i].unbind()
            norm_rope_place(
                qkv[:, None],
                l.q_norm,
                l.k_norm,
                m[0],
                m[1],
                dr.rope_cache,
                q,
                k,
                v,
                dr.num_heads,
                dr.num_kv_heads,
                dr.head_dim,
                dr.eps,
            )
            o = self.attend(q, k, v, m, causal=False)
            hidden, z = dr._finish_residual(
                i, 0, F.linear(o.flatten(1), l.o_proj), ks, places, hidden, l.post_norm
            )
            z, ks = two.prepare(i, 1, z, places)
            gu = F.linear(z, l.gate_up)
            act = gu.new_empty(n * rows, gu.size(-1) // 2)
            torch.ops._C.silu_and_mul(act, gu)
            hidden, z = dr._finish_residual(
                i,
                1,
                F.linear(act, l.down),
                ks,
                places,
                hidden,
                dr.norm if i + 1 == dr.num_layers else dr.layers[i + 1].input_norm,
            )
        out, _, _ = dr._dflash2_slots(z.view(n, rows, -1)[:, 1:K].contiguous(), anchor)
        return torch.cat((anchor[:, None], out.long()), 1)

    def prompt(self, ix, ids, depths=(4,), features=False):
        m = self.meta(self.seq[ix : ix + 1], self.seq[:1], len(ids))
        x, pre = self.pre(torch.tensor(ids, device=self.dev), m)
        h = x
        out = {}
        for d in range(1, 5):
            h, taps = self.loop(x, h, m, d)
            if d in depths:
                post, pt = self.post(h, m, d)
                f = torch.cat([pre, *taps, pt], 1)
                if features:
                    out[d] = (f, post)
        if self.dr is not None:
            self.write(f, m)
        return self.logits(post[-1:]).argmax(1), out
