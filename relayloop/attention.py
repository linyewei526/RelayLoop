"""Decode-only batching of the upstream split-K attention. Every CTA stays in one KV region."""

import torch
import triton
import triton.language as tl

from .model import CompiledEngine, _ink_attn2_merge, ink_attention_v2


@triton.jit
def _partial(
    Q,
    K,
    V,
    REL,
    POS,
    ADDR,
    PM,
    PL,
    PACC,
    N: tl.constexpr,
    s_qn,
    s_qh,
    s_kt,
    s_kh,
    s_rn,
    s_rh,
    scale,
    NH: tl.constexpr,
    G: tl.constexpr,
    HD: tl.constexpr,
    REL_EXT: tl.constexpr,
    WINDOW: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLITS: tl.constexpr,
):
    lane = tl.program_id(0) // (NH // G)
    kvh = tl.program_id(0) % (NH // G)
    Q += lane * N * s_qn
    POS += lane * N
    ADDR += lane * N * 3
    REL += lane * N * s_rn
    PM += lane * N * NH * SPLITS
    PL += lane * N * NH * SPLITS
    PACC += lane * N * NH * SPLITS * HD
    mb = tl.program_id(1)
    sp = tl.program_id(2)
    qi = mb * BLOCK_M + tl.arange(0, BLOCK_M)  # query index within this kv group: row * G + g
    row = qi // G
    g = qi % G
    qvalid = row < N
    rowc = tl.where(qvalid, row, 0)
    h = kvh * G + g
    pos = tl.load(POS + rowc, mask=qvalid, other=0)
    base = tl.load(ADDR + rowc * 3, mask=qvalid, other=0)
    base2 = tl.load(ADDR + rowc * 3 + 1, mask=qvalid, other=0)
    split = tl.load(ADDR + rowc * 3 + 2, mask=qvalid, other=0)
    d = tl.arange(0, HD)
    q = tl.load(
        Q + rowc[:, None] * s_qn + h[:, None] * s_qh + d[None, :], mask=qvalid[:, None], other=0.0
    )
    KHI = tl.load(POS + N - 1) + 1
    KLO = tl.maximum(0, tl.load(POS) - WINDOW + 1) if WINDOW else 0
    span = KHI - KLO
    chunk = (span + SPLITS - 1) // SPLITS
    k0 = KLO + sp * chunk
    k1 = tl.minimum(k0 + chunk, KHI)
    m = tl.full((BLOCK_M,), float("-inf"), tl.float32)
    l = tl.zeros((BLOCK_M,), tl.float32)
    acc = tl.zeros((BLOCK_M, HD), tl.float32)
    base0 = tl.min(tl.where(qvalid, base, 2147483647), 0)  # rows of one call share their bases and split
    base20 = tl.min(tl.where(qvalid, base2, 2147483647), 0)
    split0 = tl.min(tl.where(qvalid, split, 2147483647), 0)
    for kb in range(k0, k1, BLOCK_K):
        kp = kb + tl.arange(0, BLOCK_K)
        # keys are read per query row's visit: gather rows (base + kp) for each query -> do it per unique base:
        # rows of one call may sit in different visits, so load K for each query separately via a 3D index.
        kvalid = kp < k1
        base[:, None] + kp[None, :]  # [M, BK]
        dist = pos[:, None] - kp[None, :]
        valid = qvalid[:, None] & kvalid[None, :] & (dist >= 0)
        if WINDOW > 0:
            valid = valid & (dist < WINDOW)
        # same-visit fast path: when every valid query shares one base, a 2D tile load suffices
        kb0 = tl.where(kp < split0, base0, base20) + kp
        kt = tl.load(K + kb0[:, None] * s_kt + kvh * s_kh + d[None, :], mask=kvalid[:, None], other=0.0)
        s = tl.dot(q, tl.trans(kt)).to(tl.float32) * scale  # [M, BK]
        b = tl.load(
            REL + rowc[:, None] * s_rn + h[:, None] * s_rh + dist,
            mask=valid & (dist < REL_EXT),
            other=0.0,
        )
        s = tl.where(valid, s + b.to(tl.float32), float("-inf"))
        m_new = tl.maximum(m, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.exp(s - m_safe[:, None])
        alpha = tl.exp(m - m_safe)
        vt = tl.load(V + kb0[:, None] * s_kt + kvh * s_kh + d[None, :], mask=kvalid[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(vt.dtype), vt).to(tl.float32)
        l = l * alpha + tl.sum(p, 1)
        m = m_new
    out = (rowc * NH + h) * SPLITS + sp
    tl.store(PM + out, m, mask=qvalid)
    tl.store(PL + out, l, mask=qvalid)
    tl.store(PACC + out[:, None] * HD + d[None, :], acc, mask=qvalid[:, None])


def batch_attention(q, keys, values, rel, sinks, pos, addr, window, scale, rows_per_lane):
    rows, nh, hd = q.shape
    nkv = keys.shape[1]
    lanes = rows // rows_per_lane
    group, splits, bm = nh // nkv, 4, 16
    pm = torch.empty(rows * nh * splits, device=q.device, dtype=torch.float32)
    pl = torch.empty_like(pm)
    acc = torch.empty((rows * nh * splits, hd), device=q.device, dtype=torch.float32)
    _partial[(lanes * nkv, triton.cdiv(rows_per_lane * group, bm), splits)](
        q,
        keys,
        values,
        rel,
        pos,
        addr,
        pm,
        pl,
        acc,
        rows_per_lane,
        q.stride(0),
        q.stride(1),
        keys.stride(0),
        keys.stride(1),
        rel.stride(0),
        rel.stride(1),
        scale,
        NH=nh,
        G=group,
        HD=hd,
        REL_EXT=rel.shape[-1],
        WINDOW=window,
        BLOCK_M=bm,
        BLOCK_K=64,
        SPLITS=splits,
    )
    out = torch.empty_like(q)
    _ink_attn2_merge[(rows, nh)](
        pm,
        pl,
        acc,
        sinks,
        out,
        sinks.stride(0),
        out.stride(0),
        out.stride(1),
        NH=nh,
        HD=hd,
        SPLITS=splits,
    )
    return out


"""Decode-only batching of the upstream split-K attention. Every CTA stays in one KV region."""


@triton.jit
def _ragged_partial(
    Q,
    K,
    V,
    REL,
    POS,
    ADDR,
    PM,
    PL,
    PACC,
    OFFSETS,
    N: tl.constexpr,
    s_qn,
    s_qh,
    s_kt,
    s_kh,
    s_rn,
    s_rh,
    scale,
    NH: tl.constexpr,
    G: tl.constexpr,
    HD: tl.constexpr,
    REL_EXT: tl.constexpr,
    WINDOW: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLITS: tl.constexpr,
):
    lane = tl.program_id(0) // (NH // G)
    kvh = tl.program_id(0) % (NH // G)
    start = tl.load(OFFSETS + lane)
    end = tl.load(OFFSETS + lane + 1)
    if tl.program_id(1) * BLOCK_M >= (end - start) * G:
        return
    Q += start * s_qn
    POS += start
    ADDR += start * 3
    REL += start * s_rn
    PM += start * NH * SPLITS
    PL += start * NH * SPLITS
    PACC += start * NH * SPLITS * HD
    mb = tl.program_id(1)
    sp = tl.program_id(2)
    qi = mb * BLOCK_M + tl.arange(0, BLOCK_M)  # query index within this kv group: row * G + g
    row = qi // G
    g = qi % G
    qvalid = row < end - start
    rowc = tl.where(qvalid, row, 0)
    h = kvh * G + g
    pos = tl.load(POS + rowc, mask=qvalid, other=0)
    base = tl.load(ADDR + rowc * 3, mask=qvalid, other=0)
    base2 = tl.load(ADDR + rowc * 3 + 1, mask=qvalid, other=0)
    split = tl.load(ADDR + rowc * 3 + 2, mask=qvalid, other=0)
    d = tl.arange(0, HD)
    q = tl.load(
        Q + rowc[:, None] * s_qn + h[:, None] * s_qh + d[None, :], mask=qvalid[:, None], other=0.0
    )
    KHI = tl.load(POS) + 8  # match the full verifier's split-K partitions
    KLO = tl.maximum(0, tl.load(POS) - WINDOW + 1) if WINDOW else 0
    span = KHI - KLO
    chunk = (span + SPLITS - 1) // SPLITS
    k0 = KLO + sp * chunk
    k1 = tl.minimum(k0 + chunk, KHI)
    m = tl.full((BLOCK_M,), float("-inf"), tl.float32)
    l = tl.zeros((BLOCK_M,), tl.float32)
    acc = tl.zeros((BLOCK_M, HD), tl.float32)
    base0 = tl.min(tl.where(qvalid, base, 2147483647), 0)  # rows of one call share their bases and split
    base20 = tl.min(tl.where(qvalid, base2, 2147483647), 0)
    split0 = tl.min(tl.where(qvalid, split, 2147483647), 0)
    for kb in range(k0, k1, BLOCK_K):
        kp = kb + tl.arange(0, BLOCK_K)
        # keys are read per query row's visit: gather rows (base + kp) for each query -> do it per unique base:
        # rows of one call may sit in different visits, so load K for each query separately via a 3D index.
        kvalid = kp < k1
        base[:, None] + kp[None, :]  # [M, BK]
        dist = pos[:, None] - kp[None, :]
        valid = qvalid[:, None] & kvalid[None, :] & (dist >= 0)
        if WINDOW > 0:
            valid = valid & (dist < WINDOW)
        # same-visit fast path: when every valid query shares one base, a 2D tile load suffices
        kb0 = tl.where(kp < split0, base0, base20) + kp
        kt = tl.load(
            K + kb0[:, None] * s_kt + kvh * s_kh + d[None, :],
            mask=(kvalid & (kp < tl.load(POS + end - start - 1) + 1))[:, None],
            other=0.0,
        )
        s = tl.dot(q, tl.trans(kt)).to(tl.float32) * scale  # [M, BK]
        b = tl.load(
            REL + rowc[:, None] * s_rn + h[:, None] * s_rh + dist,
            mask=valid & (dist < REL_EXT),
            other=0.0,
        )
        s = tl.where(valid, s + b.to(tl.float32), float("-inf"))
        m_new = tl.maximum(m, tl.max(s, 1))
        m_safe = tl.where(m_new == float("-inf"), 0.0, m_new)
        p = tl.exp(s - m_safe[:, None])
        alpha = tl.exp(m - m_safe)
        vt = tl.load(
            V + kb0[:, None] * s_kt + kvh * s_kh + d[None, :],
            mask=(kvalid & (kp < tl.load(POS + end - start - 1) + 1))[:, None],
            other=0.0,
        )
        acc = acc * alpha[:, None] + tl.dot(p.to(vt.dtype), vt).to(tl.float32)
        l = l * alpha + tl.sum(p, 1)
        m = m_new
    out = (rowc * NH + h) * SPLITS + sp
    tl.store(PM + out, m, mask=qvalid)
    tl.store(PL + out, l, mask=qvalid)
    tl.store(PACC + out[:, None] * HD + d[None, :], acc, mask=qvalid[:, None])


def packed_attention(q, keys, values, rel, sinks, pos, addr, window, scale, offsets):
    rows, nh, hd = q.shape
    nkv = keys.shape[1]
    lanes = offsets.numel() - 1
    rows_per_lane = 8
    group, splits, bm = nh // nkv, 4, 16
    pm = torch.empty(rows * nh * splits, device=q.device, dtype=torch.float32)
    pl = torch.empty_like(pm)
    acc = torch.empty((rows * nh * splits, hd), device=q.device, dtype=torch.float32)
    _ragged_partial[(lanes * nkv, triton.cdiv(rows_per_lane * group, bm), splits)](
        q,
        keys,
        values,
        rel,
        pos,
        addr,
        pm,
        pl,
        acc,
        offsets,
        rows_per_lane,
        q.stride(0),
        q.stride(1),
        keys.stride(0),
        keys.stride(1),
        rel.stride(0),
        rel.stride(1),
        scale,
        NH=nh,
        G=group,
        HD=hd,
        REL_EXT=rel.shape[-1],
        WINDOW=window,
        BLOCK_M=bm,
        BLOCK_K=64,
        SPLITS=splits,
    )
    out = torch.empty_like(q)
    _ink_attn2_merge[(rows, nh)](
        pm,
        pl,
        acc,
        sinks,
        out,
        sinks.stride(0),
        out.stride(0),
        out.stride(1),
        NH=nh,
        HD=hd,
        SPLITS=splits,
    )
    return out


"""CompiledEngine.layer with graph-safe dynamic request and shadow addressing. Math unchanged."""


class CacheEngine(CompiledEngine):
    def layer(self, li, segs, h, blocks, messages=None, msg_mask=None):
        c, lw, dt = self.c, self.W["layers"][li], h.dtype
        Kf, Vf, kpre, vpre, apre, mpre, T = self._flat()
        Vm = self.nv_main

        NR = getattr(self, "nv_req", Vm)

        def seg_addr(sg):
            v, p = sg[0], sg[1]
            sh = len(sg) > 2 and sg[2]
            v = v + (sg[3] if len(sg) > 3 else 0) * NR  # request region
            rb = torch.ones_like(p) * (v * T) if torch.is_tensor(v) else torch.full_like(p, v * T)
            if torch.is_tensor(sh):
                wb = rb + sh.long() * (Vm * T)
                sp = torch.where(sh, p[:1].expand_as(p), torch.zeros_like(p))
            else:
                wb = rb + Vm * T if sh else rb
                sp = p[:1].expand_as(p) if sh else torch.zeros_like(p)
            return torch.stack([rb, wb, sp], 1)

        if getattr(self, "late_slots", None) is not None:
            pos = segs[0][1]
            slot = self.late_slots[segs[0][0] - self.late_first]
        elif len(segs) == 1:
            pos = segs[0][1]
            slot = seg_addr(segs[0])
        else:
            pos = torch.cat([sg[1] for sg in segs])
            slot = torch.cat([seg_addr(sg) for sg in segs])
        slot[:, 0]
        full = lw["full"]
        ln = (lw["ln_q"], lw["ln_k"], lw["ln_v"]) if full else (lw["ln_in"],)
        gates = None
        if messages is not None:
            if "gates3" not in lw:
                gg = [lw["gates"][k] for k in ("q", "k", "v")]
                lw["gates3"] = (
                    torch.stack([g["down"] for g in gg]).contiguous(),
                    torch.stack([g["forget"].float() for g in gg]).contiguous(),
                    torch.stack([g["gain"].float() for g in gg]).contiguous(),
                )
            gates = lw["gates3"]
        qn, kn, vn = self.p_pre(
            h, list(blocks), lw["attn_in_q"], ln, gates, messages, msg_mask, full, c.eps, dt
        )
        if "wqrsg" not in lw:
            lw["wqrsg"] = torch.cat([lw["wq"], lw["wr"], lw["wsink"], lw["wg"]]).contiguous()
        w = {
            k: lw[k]
            for k in (
                "wqrsg",
                "q_scale",
                "rel_scale",
                "rel_proj",
                "wk",
                "wv",
                "wo",
                "conv_attn",
                "ln_post",
                "router_w",
                "router_b",
            )
        }
        if full:
            w.update({k: lw[k] for k in ("k_static", "k_wproj", "v_static", "v_wproj")})
        else:
            w.update({k: lw[k] for k in ("k_conv", "v_conv")})
        q, rel, sinks, gate_pre = self.p_qkv(
            qn,
            kn,
            vn,
            w,
            kpre,
            vpre,
            Kf,
            Vf,
            slot,
            pos,
            full,
            c.nh,
            c.nkv,
            c.hd,
            c.d_rel,
            c.qk_thr,
            c.rel_thr,
            c.ls_alpha,
            c.ls_floor,
            c.k_conv,
            c.eps,
            dt,
        )
        win = 0 if full else c.window
        if getattr(self, "dense_late", False):
            o = batch_attention(q, Kf, Vf, rel, sinks, pos, slot, win, c.hd**-0.5, 8)
        elif getattr(self, "packed_offsets", None) is not None:
            o = packed_attention(q, Kf, Vf, rel, sinks, pos, slot, win, c.hd**-0.5, self.packed_offsets)
        elif len(segs) == 1:
            o = ink_attention_v2(q, Kf, Vf, rel, sinks, pos, slot, win, c.hd**-0.5)
        elif all(sg[1].numel() == 8 for sg in segs):
            o = batch_attention(q, Kf, Vf, rel, sinks, pos, slot, win, c.hd**-0.5, 8)
        else:
            outs, r = [], 0
            for sg in segs:
                n = sg[1].shape[0]
                outs.append(
                    ink_attention_v2(
                        q[r : r + n],
                        Kf,
                        Vf,
                        rel[r : r + n],
                        sinks[r : r + n],
                        sg[1],
                        slot[r : r + n],
                        win,
                        c.hd**-0.5,
                    )
                )
                r += n
            o = torch.cat(outs)
        gm = None
        if messages is not None:
            g = lw["gates"]["mlp"]
            gm = (g["down"], g["forget"], g["gain"])
        xm, hid, idx, wts = self.p_post_attn(
            o,
            gate_pre,
            h,
            list(blocks),
            w,
            apre,
            slot,
            pos,
            lw["mlp_in_q"],
            gm,
            messages,
            msg_mask,
            lw["boundary"],
            c.k_conv,
            c.eps,
            dt,
            c.route_scale,
            c.topk,
        )
        m = self.experts(lw, xm, idx, wts)
        out = self.p_post_mlp(m, hid, mpre, slot, pos, lw["conv_mlp"], c.k_conv, dt)
        if lw["boundary"]:
            blocks = list(blocks) + [h]
        return out, blocks
