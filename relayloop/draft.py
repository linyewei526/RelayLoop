"""Batched DFlash2 with a paged prefix and a predecessor-conditioned selector."""

import json

import torch
import torch.nn.functional as F
from safetensors.torch import load_file


def rms(x, w, eps=1e-6):
    xf = x.float()
    xf = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    return (xf * w.float()).to(x.dtype)


class DFlash2:
    def __init__(self, path, device="cuda", dtype=torch.bfloat16):
        cfg = json.load(open(f"{path}/config.json"))
        dc = dict(cfg["dflash_config"])
        lt = cfg.get("loopedtf_drafter")  # 2DSD exports (depth-conditioned, loop-context inputs)
        self.v1 = (
            lt is not None and "dflash2" not in lt
        )  # plain DFlash (no grouped convs, argmax per row)
        if self.v1:
            dc.setdefault("block_size", cfg.get("block_size", 16))
            dc.setdefault("conv_kernel_size", 1)
            dc.setdefault("conv_group_size", cfg["hidden_size"])
            dc.setdefault("selector_top_k", 1)
            dc.setdefault("selector_rank", 1)
            dc.setdefault("final_logit_softcapping", None)
        elif lt is not None:
            d2 = lt["dflash2"]
            dc.setdefault("block_size", d2.get("block_rows", cfg.get("block_size", 8)))
            dc.setdefault("conv_kernel_size", d2["conv_kernel_size"])
            dc.setdefault("conv_group_size", d2["conv_group_size"])
            dc.setdefault("selector_top_k", d2["selector_top_k"])
            dc.setdefault("selector_rank", d2["selector_rank"])
            dc.setdefault("final_logit_softcapping", lt.get("target_head", {}).get("softcap"))
            dc.setdefault(
                "selector_softcap_mode",
                "after_correction"
                if d2.get("selector_softcap", "").startswith("after")
                else "before_correction",
            )
        self.cfg, self.dc, self.loopedtf = cfg, dc, lt
        self.H, self.nh, self.nkv, self.hd = (
            cfg["hidden_size"],
            cfg["num_attention_heads"],
            cfg["num_key_value_heads"],
            cfg["head_dim"],
        )
        self.L, self.bs = cfg["num_hidden_layers"], dc["block_size"]
        self.taps, self.gsize = dc["conv_kernel_size"], dc["conv_group_size"]
        self.ng = self.H // self.gsize
        self.mask_id, self.topk, self.cap = (
            dc["mask_token_id"],
            dc["selector_top_k"],
            dc["final_logit_softcapping"],
        )
        self.after_correction = dc.get("selector_softcap_mode", "before_correction") == "after_correction"
        self.window = (
            cfg.get("sliding_window") if cfg.get("use_sliding_window", True) else None
        ) or 10**9
        self.eps = cfg["rms_norm_eps"]
        self.target_layer_ids = dc["target_layer_ids"]
        sd = load_file(f"{path}/model.safetensors", device=str(device))
        self.w = {k: v.to(dtype) for k, v in sd.items()}
        self.mask_embedding = None
        try:
            me = torch.load(f"{path}/mask_embedding.pt", map_location=device, weights_only=True)
            assert int(me["mask_token_id"]) == self.mask_id, (me["mask_token_id"], self.mask_id)
            self.mask_embedding = me["embedding"].to(dtype)
        except FileNotFoundError:
            pass
        self.device, self.dtype = device, dtype
        theta = (cfg.get("rope_parameters") or {}).get("rope_theta", cfg.get("rope_theta", 10000.0))
        self.inv_freq = 1.0 / (
            theta ** (torch.arange(0, self.hd, 2, device=device, dtype=torch.float32) / self.hd)
        )
        self.head = None  # target lm_head weight [V, H]
        self.logit_scale = None  # per-token logit scale (Dory-style heads)
        if self.v1:
            if "lm_head.weight" in self.w:
                self.head = self.w["lm_head.weight"]
            try:
                hs = torch.load(f"{path}/target_head_scale.pt", map_location=device, weights_only=True)
                self.logit_scale = (
                    hs["logit_scale"].float() / float(hs.get("initializer_range", 1.0))
                ).to(device)
            except FileNotFoundError:
                pass
        self.embed = None  # callable ids -> embeddings (target's)


class Features:
    """Which engine states feed the drafter."""

    def __init__(self, dr, cfg):
        self.dr, self.c = dr, cfg
        if dr.loopedtf is not None:  # 2DSD: inputs of layers FL along the depth-d path
            FL = dr.loopedtf["feature_layers_per_loop"]
            self.pre = tuple(l for l in FL if l < cfg.cs)
            self.core = tuple(l for l in FL if cfg.cs <= l < cfg.ce)
            self.coda = tuple(l for l in FL if l >= cfg.ce)
            self.final = False
            self.spec = lambda d: (
                [("pre", l) for l in self.pre]
                + [("core", l, d) for l in self.core]
                + [("coda", l) for l in self.coda]
            )
        else:  # incoai DFlash2: visits [5, 23, 41] + final hidden
            vs = dr.target_layer_ids[:-1]
            spec = []
            for v in vs:
                if v < cfg.cs:
                    spec.append(("pre", v))
                else:
                    k = (v - cfg.cs) // cfg.ncore
                    spec.append(("core", cfg.cs + (v - cfg.cs) % cfg.ncore, k + 1))
            self.pre = tuple(x[1] for x in spec if x[0] == "pre")
            self.core = tuple(sorted({x[1] for x in spec if x[0] == "core"}))
            self.coda = ()
            self.final = True
            # at an earlier depth d (in-flight block), substitute each tap with its pass-min(k, d) counterpart and the
            # final hidden with the depth-d readout's (sd_trace.py's "p1"/"p2" variants)
            self.spec = lambda d: (
                [x if x[0] != "core" else ("core", x[1], min(x[2], d)) for x in spec] + [("final",)]
            )

    def gather(self, st, coda_feats, hn, d=None):
        """Feature rows [n, F] of a segment state after its coda at depth d (default: its passes)."""
        d = d or st["pas"]
        out = []
        for x in self.spec(d):
            if x[0] == "pre":
                out.append(st["feat"][x[1]])
            elif x[0] == "core":
                out.append(st["feat"][(x[1], x[2])])
            elif x[0] == "coda":
                out.append(coda_feats[x[1]])
            else:
                out.append(hn)
        return torch.cat(out, -1)


def _rope(x, pos, inv_freq, hd):
    f = pos.float()[:, None] * inv_freq[None]
    cos, sin = f.cos()[:, None, :], f.sin()[:, None, :]
    x1, x2 = x[..., : hd // 2].float(), x[..., hd // 2 :].float()
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1).to(x.dtype)


def _conv(x, delta, base, taps, ng, gsize, bs):
    n = x.shape[0]
    blocks = x.float().unflatten(-1, (ng, gsize))
    coef = base.float().view(1, taps, ng, gsize) + delta.float().unsqueeze(-1)
    out = coef[:, 0] * blocks
    pos = torch.arange(n, device=x.device) % bs
    for t in range(1, taps):
        sh = F.pad(blocks[:-t], (0, 0, 0, 0, t, 0))
        sh = torch.where((pos >= t).view(-1, 1, 1), sh, 0)
        out = out + coef[:, t] * sh
    return out.flatten(-2).to(x.dtype)


def _kv_all(feats, pos, fcw, hnw, kws, kns, vws, inv_freq, eps, nkv, hd):
    """Context K/V of feature rows for every drafter layer: [L, n, nkv, hd] each (bf16)."""
    ctx = rms(feats.to(fcw.dtype) @ fcw.T, hnw, eps)
    ks, vs = [], []
    for kw, kn, vw in zip(kws, kns, vws):
        k = (ctx @ kw.T).view(-1, nkv, hd)
        ks.append(_rope(rms(k, kn, eps), pos, inv_freq, hd))
        vs.append((ctx @ vw.T).view(-1, nkv, hd))
    return torch.stack(ks), torch.stack(vs)


def _pre(x, residual, lnw, akp, abase0, qw, qn, kw, kn, vw, pos, inv_freq, eps, dims):
    bs, nh, nkv, hd, taps, ng, gsize = dims
    residual = (x.float() + residual.float()).to(x.dtype)
    h = rms(residual, lnw, eps)
    coef = (h @ akp.T).view(-1, 2, taps, ng)
    h = _conv(h, coef[:, 0], abase0, taps, ng, gsize, bs)
    q = _rope(rms((h @ qw.T).view(-1, nh, hd), qn, eps), pos, inv_freq, hd)
    kb = _rope(rms((h @ kw.T).view(-1, nkv, hd), kn, eps), pos, inv_freq, hd)
    vb = (h @ vw.T).view(-1, nkv, hd)
    return residual, q, kb, vb, coef[:, 1]


def _post(o, residual, ocoef, abase1, ow, ln2, mkp, mbase0, mbase1, gw, uw, dw, eps, dims):
    bs, nh, nkv, hd, taps, ng, gsize = dims
    o = o @ ow.T
    o = _conv(o, ocoef, abase1, taps, ng, gsize, bs)
    residual = (o.float() + residual.float()).to(o.dtype)
    h = rms(residual, ln2, eps)
    coef = (h @ mkp.T).view(-1, 2, taps, ng)
    h = _conv(h, coef[:, 0], mbase0, taps, ng, gsize, bs)
    g = h @ gw.T
    u = h @ uw.T
    x = (F.silu(g.float()) * u.float()).to(h.dtype) @ dw.T
    x = _conv(x, coef[:, 1], mbase1, taps, ng, gsize, bs)
    return x, residual


def _select(x, residual, normw, head, hpw, A, B, bonus, eps, topk, cap, after):
    hid = rms((x.float() + residual.float()).to(x.dtype), normw, eps)
    hp = hid[1:]
    vals, cand = torch.topk(hp.to(head.dtype) @ head.T, topk, dim=-1)
    unary = vals.float()
    if not after and cap:
        unary = cap * torch.tanh(unary / cap)
    hproj = hp @ hpw.T
    prev = bonus.view(1)
    toks, confs = [], []
    for e in range(hp.shape[0]):
        ctxv = A[prev] * hproj[e][None]
        sc = unary[e] + (B[cand[e]] * ctxv).float().sum(-1)
        if after and cap:
            sc = cap * torch.tanh(sc / cap)
        j = sc.argmax().view(1)
        confs.append(torch.softmax(sc, -1).gather(0, j)[0])
        prev = cand[e].gather(0, j)
        toks.append(prev)
    return torch.cat(toks), torch.stack(confs)


def _pre_v1(x, residual, lnw, qw, qn, kw, kn, vw, pos, inv_freq, eps, dims):
    bs, nh, nkv, hd, taps, ng, gsize = dims
    residual = (x.float() + residual.float()).to(x.dtype)
    h = rms(residual, lnw, eps)
    q = _rope(rms((h @ qw.T).view(-1, nh, hd), qn, eps), pos, inv_freq, hd)
    kb = _rope(rms((h @ kw.T).view(-1, nkv, hd), kn, eps), pos, inv_freq, hd)
    vb = (h @ vw.T).view(-1, nkv, hd)
    return residual, q, kb, vb


def _post_v1(o, residual, ow, ln2, gw, uw, dw, eps):
    o = o @ ow.T
    residual = (o.float() + residual.float()).to(o.dtype)
    h = rms(residual, ln2, eps)
    x = (F.silu((h @ gw.T).float()) * (h @ uw.T).float()).to(h.dtype) @ dw.T
    return x, residual


def _select_argmax(x, residual, normw, head, scale, n, bs, eps):
    """Plain DFlash: each mask row's draft is the argmax of the (scaled) target head."""
    hid = rms((x.float() + residual.float()).to(x.dtype), normw, eps)
    hp = hid.view(n, bs, -1)[:, 1:]
    lg = (hp.to(head.dtype) @ head.T).float()
    if scale is not None:
        lg = lg * scale
    pr = torch.softmax(lg, -1)
    c, d = pr.max(-1)
    return d, c


def _cp(f):
    import torch._dynamo

    torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 1024)
    torch._dynamo.config.accumulated_cache_size_limit = max(
        torch._dynamo.config.accumulated_cache_size_limit, 8192
    )
    return torch.compile(f, dynamic=False, fullgraph=False)


class FastContext:
    """Drafter context K/V (bf16, [L, T, nkv, hd] as DraftContext); write(feats, pos) as DraftContext.write."""

    def __init__(self, dr, T):
        self.dr, self.T = dr, T
        z = lambda: torch.zeros(dr.L, T, dr.nkv, dr.hd, dtype=dr.dtype, device=dr.device)
        self.k, self.v = z(), z()
        w = dr.w
        self._w = (
            w["fc.weight"],
            w["hidden_norm.weight"],
            [w[f"layers.{l}.self_attn.k_proj.weight"] for l in range(dr.L)],
            [w[f"layers.{l}.self_attn.k_norm.weight"] for l in range(dr.L)],
            [w[f"layers.{l}.self_attn.v_proj.weight"] for l in range(dr.L)],
        )
        self._kv = _cp(_kv_all)

    def kv_of(self, feats, pos):
        # compiled for the decode-time row counts (k, S); prefill chunks (untimed, many sizes) stay eager
        f = self._kv if feats.shape[0] <= 64 else _kv_all
        return f(feats, pos, *self._w, self.dr.inv_freq, self.dr.eps, self.dr.nkv, self.dr.hd)

    def write(self, feats, pos):
        k, v = self.kv_of(feats, pos)
        self.k[:, pos] = k
        self.v[:, pos] = v


class FastDrafter:
    """Same interface as dflash2_ref.GraphDrafter (static buffers bonus / p / span_n / span_feats, run() -> drafts)."""

    def __init__(self, dr, ctx: FastContext, S=32):
        self.dr, self.ctx, self.S = dr, ctx, S
        dev = dr.device
        Fd = dr.w["fc.weight"].shape[1]
        self.bonus = torch.zeros((), dtype=torch.long, device=dev)
        self.p = torch.zeros((), dtype=torch.long, device=dev)
        self.span_n = torch.zeros((), dtype=torch.long, device=dev)
        self.span_feats = torch.zeros(S, Fd, dtype=dr.dtype, device=dev)
        self.drafts = torch.zeros(dr.bs - 1, dtype=torch.long, device=dev)
        self.conf = torch.zeros(dr.bs - 1, dtype=torch.float32, device=dev)
        self.T = ctx.T
        self.dims = (dr.bs, dr.nh, dr.nkv, dr.hd, dr.taps, dr.ng, dr.gsize)
        w = dr.w
        self.v1 = getattr(dr, "v1", False)
        self.LW = []
        for l in range(dr.L):
            pre, a, m = f"layers.{l}.", f"layers.{l}.self_attn.", f"layers.{l}.mlp."
            if self.v1:
                self.LW.append(
                    dict(
                        pre=(
                            w[pre + "input_layernorm.weight"],
                            w[a + "q_proj.weight"],
                            w[a + "q_norm.weight"],
                            w[a + "k_proj.weight"],
                            w[a + "k_norm.weight"],
                            w[a + "v_proj.weight"],
                        ),
                        post=(
                            w[a + "o_proj.weight"],
                            w[pre + "post_attention_layernorm.weight"],
                            w[m + "gate_proj.weight"],
                            w[m + "up_proj.weight"],
                            w[m + "down_proj.weight"],
                        ),
                    )
                )
                continue
            self.LW.append(
                dict(
                    pre=(
                        w[pre + "input_layernorm.weight"],
                        w[pre + "attention_conv.kernel_projection.weight"],
                        w[pre + "attention_conv.base_kernel"][0],
                        w[a + "q_proj.weight"],
                        w[a + "q_norm.weight"],
                        w[a + "k_proj.weight"],
                        w[a + "k_norm.weight"],
                        w[a + "v_proj.weight"],
                    ),
                    post=(
                        w[pre + "attention_conv.base_kernel"][1],
                        w[a + "o_proj.weight"],
                        w[pre + "post_attention_layernorm.weight"],
                        w[pre + "mlp_conv.kernel_projection.weight"],
                        w[pre + "mlp_conv.base_kernel"][0],
                        w[pre + "mlp_conv.base_kernel"][1],
                        w[m + "gate_proj.weight"],
                        w[m + "up_proj.weight"],
                        w[m + "down_proj.weight"],
                    ),
                )
            )
        if self.v1:
            self._pre, self._post, self._select = _cp(_pre_v1), _cp(_post_v1), None
            self._sel_v1 = _cp(_select_argmax)
        else:
            self._pre, self._post, self._select = _cp(_pre), _cp(_post), _cp(_select)
        from vllm.vllm_flash_attn import flash_attn_varlen_func

        self._fa = flash_attn_varlen_func
        self.cu_q = torch.tensor([0, dr.bs], dtype=torch.int32, device=dev)
        # the cache read as pages of 256 rows with an identity block table (the paged path is the one that takes
        # seqused_k without per-sequence key offsets)
        self.page = 256
        assert self.T % self.page == 0
        self.block_table = torch.arange(self.T // self.page, dtype=torch.int32, device=dev).view(1, -1)
        self.used = torch.zeros(1, dtype=torch.int32, device=dev)
        # queries are the last bs of the used keys (FA aligns them to the end); sliding window measured from each
        # query's position, block keys after it stay visible (the block attends bidirectionally)
        self.win = [-1, -1] if dr.window >= self.T else [dr.window - 1, dr.bs - 1]
        self.ar_bs = torch.arange(dr.bs, device=dev)
        self.ar_S = torch.arange(S, device=dev)
        self._resid0 = torch.zeros(dr.bs, dr.H, dtype=dr.dtype, device=dev)
        self._mask_rows = None
        if dr.mask_embedding is not None:
            post = (
                (lambda e: e)
                if dr.loopedtf is not None
                else (getattr(dr, "embed_post", None) or (lambda e: e))
            )
            self._mask_rows = post(dr.mask_embedding[None]).to(dr.dtype)


def select_blocks(x, residual, normw, head, hpw, A, B, bonus, eps, topk, cap, after, n, bs):
    """_select for n stacked blocks of bs rows; bonus [n]. Returns drafts [n, bs-1], conf [n, bs-1]."""
    hid = rms((x.float() + residual.float()).to(x.dtype), normw, eps)
    flat = hid.view(n, bs, -1)[:, 1:].contiguous().view(n * (bs - 1), -1)
    logits = torch.mm(flat.to(head.dtype), head.T).view(n, bs - 1, -1)
    vals, cand = torch.topk(logits, topk, dim=-1)
    unary = vals.float()
    if not after and cap:
        unary = cap * torch.tanh(unary / cap)
    hproj = torch.mm(flat, hpw.T).view(n, bs - 1, -1)
    prev = bonus
    toks, confs = [], []
    for e in range(bs - 1):
        ctxv = A[prev] * hproj[:, e]  # [n, r]
        sc = unary[:, e] + (B[cand[:, e]] * ctxv[:, None, :]).float().sum(-1)  # [n, K]
        if after and cap:
            sc = cap * torch.tanh(sc / cap)
        j = sc.argmax(-1, keepdim=True)  # [n, 1]
        confs.append(torch.softmax(sc, -1).gather(1, j)[:, 0])
        prev = cand[:, e].gather(1, j)[:, 0]
        toks.append(prev)
    return torch.stack(toks, 1), torch.stack(confs, 1)


class FastContextMulti(FastContext):
    """Drafter contexts of n requests in one cache [L, n*T, nkv, hd] (request r owns rows r*T .. r*T + T - 1)."""

    def __init__(self, dr, T, n):
        T = (T + 255) // 256 * 256  # Page alignment for FlashAttention-2.
        super().__init__(dr, T * n)
        self.T1, self.n = T, n

    def write_req(self, feats, pos, r):
        k, v = self.kv_of(feats, pos)
        self.k[:, r * self.T1 + pos] = k
        self.v[:, r * self.T1 + pos] = v

    def write_multi(self, feats, pos):
        """feats [n, m, F], pos [n, m]: every request's rows in one call."""
        n, m = pos.shape
        k, v = self.kv_of(feats.reshape(n * m, -1), pos.reshape(-1))
        slots = (torch.arange(n, device=pos.device)[:, None] * self.T1 + pos).reshape(-1)
        self.k[:, slots] = k
        self.v[:, slots] = v


class FastDrafterMulti(FastDrafter):
    """One batched drafting call for n requests (each with its own context region). Buffers bonus / p / span_n
    are [n], span_feats [n, S, F]; run() -> drafts [n, bs-1]. Same per-request semantics as FastDrafter."""

    def __init__(self, dr, ctx: FastContextMulti, S=8):
        n, T1 = ctx.n, ctx.T1
        super().__init__(dr, ctx, S=S)
        dev = dr.device
        Fd = dr.w["fc.weight"].shape[1]
        self.n, self.T1 = n, T1
        self.bonus = torch.zeros(n, dtype=torch.long, device=dev)
        self.p = torch.zeros(n, dtype=torch.long, device=dev)
        self.span_n = torch.zeros(n, dtype=torch.long, device=dev)
        self.span_feats = torch.zeros(n, S, Fd, dtype=dr.dtype, device=dev)
        self.drafts = torch.zeros(n, dr.bs - 1, dtype=torch.long, device=dev)
        self.conf = torch.zeros(n, dr.bs - 1, dtype=torch.float32, device=dev)
        self.cu_q = torch.arange(0, n * dr.bs + 1, dr.bs, dtype=torch.int32, device=dev)
        pages = T1 // self.page
        self.block_table = (
            torch.arange(n, dtype=torch.int32, device=dev)[:, None] * pages
            + torch.arange(pages, dtype=torch.int32, device=dev)[None]
        ).contiguous()
        self.used = torch.zeros(n, dtype=torch.int32, device=dev)
        self.win = [-1, -1] if dr.window >= T1 else [dr.window - 1, dr.bs - 1]
        self.base = torch.arange(n, device=dev) * T1
        self._select_m = None if self.v1 else _cp(select_blocks)

    @torch.no_grad()
    def run(self):
        dr, ctx, n, T1 = self.dr, self.ctx, self.n, self.T1
        bs, S = dr.bs, self.S
        p = self.p
        p0 = p - self.span_n
        pos = (p[:, None] + self.ar_bs[None]).reshape(-1)  # [n*bs] true positions
        span_pos = (p0[:, None] + self.ar_S[None]).clamp(0, T1 - 1)  # [n, S]
        sk, sv = ctx.kv_of(self.span_feats.reshape(n * S, -1), span_pos.reshape(-1))
        span_slots = (self.base[:, None] + span_pos).reshape(-1)
        ctx.k[:, span_slots] = sk
        ctx.v[:, span_slots] = sv
        blk_slots = self.base.repeat_interleave(bs) + pos
        self.used.copy_(p + bs)
        ids = torch.full((n, bs), dr.mask_id, dtype=torch.long, device=pos.device)
        ids[:, 0] = self.bonus
        x = dr.embed(ids.reshape(-1)).to(dr.dtype)
        if self._mask_rows is not None:
            x = torch.cat(
                [x.view(n, bs, -1)[:, :1], self._mask_rows[None].expand(n, bs - 1, -1)], 1
            ).reshape(n * bs, -1)
        residual = torch.zeros_like(x)
        scale = dr.hd**-0.5
        T = ctx.k.shape[1]
        for l in range(dr.L):
            W = self.LW[l]
            if self.v1:
                residual, q, kb, vb = self._pre(
                    x, residual, *W["pre"], pos, dr.inv_freq, dr.eps, self.dims
                )
                ocoef = None
            else:
                residual, q, kb, vb, ocoef = self._pre(
                    x, residual, *W["pre"], pos, dr.inv_freq, dr.eps, self.dims
                )
            ctx.k[l][blk_slots] = kb
            ctx.v[l][blk_slots] = vb
            pk = ctx.k[l].view(T // self.page, self.page, dr.nkv, dr.hd)
            pv = ctx.v[l].view(T // self.page, self.page, dr.nkv, dr.hd)
            o = self._fa(
                q,
                pk,
                pv,
                max_seqlen_q=bs,
                cu_seqlens_q=self.cu_q,
                max_seqlen_k=T1,
                seqused_k=self.used,
                softmax_scale=scale,
                causal=False,
                window_size=self.win,
                block_table=self.block_table,
            ).reshape(n * bs, -1)
            if self.v1:
                x, residual = self._post(o, residual, *W["post"], dr.eps)
            else:
                x, residual = self._post(o, residual, ocoef, *W["post"], dr.eps, self.dims)
        w = dr.w
        if self.v1:
            d, c = self._sel_v1(x, residual, w["norm.weight"], dr.head, dr.logit_scale, n, bs, dr.eps)
            self.drafts.copy_(d)
            self.conf.copy_(c)
            return self.drafts
        d, c = self._select_m(
            x,
            residual,
            w["norm.weight"],
            dr.head,
            w["candidate_selector.hidden_projection.weight"],
            w["candidate_selector.predecessor_codebook"],
            w["candidate_selector.successor_codebook"],
            self.bonus,
            dr.eps,
            dr.topk,
            dr.cap,
            dr.after_correction,
            n,
            bs,
        )
        self.drafts.copy_(d)
        self.conf.copy_(c)
        return self.drafts
