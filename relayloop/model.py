import json
import math
import os
from types import SimpleNamespace

import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from safetensors import safe_open

from .config import CAPACITY, RING_HISTORY

"""VarLoop checkpoints, multi-pass execution, Marlin experts and compiled layer operations."""


def rms_w(x, w, eps):
    """Inkling2LoopRMSNorm: (weight * normalized fp32).to(input dtype)."""
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (w * xf).to(x.dtype)


def urms(x, eps=1e-6):
    """Unweighted RMS norm, computed in fp32, returned in the input dtype."""
    xf = x.float()
    return (xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)).to(x.dtype)


def l2clip(x, thr):
    xf = x.float()
    n = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
    return xf * (thr / (n + 1e-6)).clamp(max=1.0)


def softcap(x, c):
    return torch.tanh(x / c) * c


class Cfg:
    def __init__(self, tc, passes=None):
        g = lambda k, d=None: tc.get(k, d) if isinstance(tc, dict) else getattr(tc, k, d)
        lc = g("loop_config") or {}
        self.H = g("hidden_size")
        self.L = g("num_hidden_layers")
        self.nh, self.nkv, self.hd = g("num_attention_heads"), g("num_key_value_heads"), g("head_dim")
        self.d_rel, self.rel_extent, self.window = g("d_rel"), g("rel_extent"), g("sliding_window_size")
        self.eps = g("rms_norm_eps")
        self.k_conv = g("conv_kernel_size", 4) or 4
        self.blk = g("n_layers_per_attn_res_block")
        self.cs = g("loop_layer_index_start", lc.get("core_start", 6))
        self.ce = g("loop_layer_index_end", lc.get("core_end", 18))
        self.passes = passes or g("loop_num_passes", lc.get("num_passes", 3))
        self.qk_thr, self.rel_thr = g("qk_l2_clip_threshold"), g("rel_l2_clip_threshold")
        self.ls_alpha, self.ls_floor = g("log_scaling_alpha"), g("log_scaling_n_floor")
        self.gate_cap, self.up_cap = g("mlp_gate_softcap"), g("mlp_up_softcap")
        self.route_scale, self.topk = g("route_scale", 8.0), g("num_experts_per_tok")
        self.E, self.inter = g("n_routed_experts"), g("moe_intermediate_size", g("intermediate_size"))
        self.final_cap = g("final_logit_softcapping")
        lt = g("layer_types")
        if lt is None:
            lt = ["hybrid" if (i + 1) % 6 == 0 else "hybrid_sliding" for i in range(self.L)]
        self.full = [t != "hybrid_sliding" for t in lt]
        self.ncore = self.ce - self.cs

    def visits(self, passes=None):
        """[(layer, pass)] in execution order; prelude / coda have pass 0."""
        p = passes or self.passes
        return (
            [(i, 0) for i in range(self.cs)]
            + [(i, k) for k in range(1, p + 1) for i in range(self.cs, self.ce)]
            + [(i, 0) for i in range(self.ce, self.L)]
        )

    def visit_id(self, layer, pas, passes=None):
        p = passes or self.passes
        if layer < self.cs:
            return layer
        if layer >= self.ce:
            return self.cs + p * self.ncore + (layer - self.ce)
        return self.cs + (pas - 1) * self.ncore + (layer - self.cs)

    def num_visits(self):
        """Cache slots: every visit of the R-pass model, plus one coda per earlier readout depth 1..R-1."""
        return len(self.visits()) + (self.passes - 1) * (self.L - self.ce)

    def coda_visit(self, layer, depth):
        """Cache slot of coda layer `layer` run on the state after `depth` passes (depth R = the model's coda)."""
        if depth >= self.passes:
            return self.visit_id(layer, 0)
        return len(self.visits()) + (depth - 1) * (self.L - self.ce) + (layer - self.ce)


class Engine:
    def __init__(self, cfg, W, device="cuda", max_len=4096):
        self.c, self.W, self.dev, self.max_len = cfg, W, device, max_len
        self.dt = torch.bfloat16
        self.alloc(max_len)

    def alloc(self, T):
        c = self.c
        self.nv_main = c.num_visits()
        # per request: main visits (+ an equal shadow region); requests (nreq > 1) get consecutive regions
        self.nv_req = self.nv_main * (2 if getattr(self, "shadow", False) else 1)
        if RING_HISTORY and getattr(self, "nreq", 1) >= 8:
            from .config import S

            self.nv_main = max(len(c.visits()), c.coda_visit(c.L - 1, S) + 1)
            shadow = c.cs + (S + 1) * c.ncore if getattr(self, "shadow", False) else 0
            self.nv_req = self.nv_main + shadow
        nv = self.nv_req * getattr(self, "nreq", 1)
        kvd = c.nkv * c.hd
        z = lambda *s: torch.zeros(*s, dtype=self.dt, device=self.dev)
        self.K = z(nv, T, c.nkv, c.hd)
        self.V = z(nv, T, c.nkv, c.hd)
        history = 512 if RING_HISTORY else T
        self.kpre = z(nv, history, kvd)  # inputs of the key / value short convolutions
        self.vpre = z(nv, history, kvd)
        self.apre = z(nv, history, c.H)  # inputs of post_attention_convolution
        self.mpre = z(nv, history, c.H)  # inputs of post_mlp_convolution

    def _rows_pos(self, segs):
        return segs[0][1] if len(segs) == 1 else torch.cat([sg[1] for sg in segs])

    def block_attn_res(self, query, block_states, partial):
        """Inkling2LoopBlockAttentionResidual: queries [q, H] over stacked (blocks + partial), per token."""
        st = torch.stack(list(block_states) + [partial], dim=1).float()  # [n, S, H]
        st = urms(st)
        H = st.shape[-1]
        qf = query.float().view(-1, H)  # [q, H]
        a = torch.softmax(torch.einsum("qh,nsh->nqs", qf, st) * H**-0.5, -1)
        return torch.einsum("nqs,nsh->nqh", a, st)  # [n, q, H] fp32

    def embed(self, ids):
        return rms_w(F.embedding(ids, self.W["embed"]), self.W["embed_norm"], self.c.eps)

    def _pos(self, pos, n):
        if isinstance(pos, int):
            return torch.arange(pos, pos + n, device=self.dev)
        return pos

    def prelude(self, ids, pos, taps=None, feat_layers=(), shadow=False, req=0):
        """ids [n]; pos: [n] long tensor of positions (or an int start). feat_layers: prelude layers whose
        inputs are kept in state['feat'] (drafter features). req: cache region of the request (nreq > 1)."""
        n = ids.shape[0]
        pos = self._pos(pos, n)
        h = self.embed(ids)
        blocks = []
        feat = {}
        for li in range(self.c.cs):
            if taps is not None and li in taps:
                taps[li] = h
            if li in feat_layers:
                feat[li] = h
            h, blocks = self.layer(li, [(li, pos, shadow, req)], h, blocks)
        return dict(
            pos=pos,
            n=n,
            h=h,
            blocks=blocks,
            pre_h=h,
            pre_blocks=list(blocks),
            pas=0,
            feat=feat,
            shadow=shadow,
            req=req,
        )

    def prelude_multi(self, items, feat_layers=()):
        """Batched prelude of several blocks: items = [(ids, pos, shadow, req)]. Returns one state per item."""
        ids = self._cat([it[0] for it in items])
        h = self.embed(ids)
        blocks, feats = [], {}
        for li in range(self.c.cs):
            if li in feat_layers:
                feats[li] = h
            h, blocks = self.layer(li, [(li, it[1], it[2], it[3]) for it in items], h, blocks)
        out, r = [], 0
        for it in items:
            n = it[0].shape[0]
            out.append(
                dict(
                    pos=it[1],
                    n=n,
                    h=h[r : r + n],
                    blocks=[b[r : r + n] for b in blocks],
                    pre_h=h[r : r + n],
                    pre_blocks=[b[r : r + n] for b in blocks],
                    pas=0,
                    feat={li: x[r : r + n] for li, x in feats.items()},
                    shadow=it[2],
                    req=it[3],
                )
            )
            r += n
        return out

    @staticmethod
    def _cat(xs):
        return xs[0] if len(xs) == 1 else torch.cat(xs)

    def core_multi(self, sts, taps=None, feat_layers=()):
        """Advance every segment state in sts by one core pass, all rows in one batched call per layer (the
        segments may be at different passes: depth-pipelined schedules). Returns the new states."""
        c = self.c
        pas = [st["pas"] + 1 for st in sts]
        h = self._cat([st["pre_h"] for st in sts])
        nb = len(sts[0]["pre_blocks"])
        blocks = [self._cat([st["pre_blocks"][k] for st in sts]) for k in range(nb)]
        later = [p > 1 for p in pas]
        msg_src = None
        msg_mask = None
        if any(later):
            # previous pass: its blocks after the pre-loop ones (skipping the first loop block) and its output
            def prev(st, p):
                if p > 1:
                    return st["blocks"][nb + 1 :], st["h"]
                return [st["pre_h"]] * (
                    len(sts[pas.index(next(q for q in pas if q > 1))]["blocks"]) - nb - 1
                ), st["pre_h"]

            srcs = [prev(st, p) for st, p in zip(sts, pas)]
            npb = len(srcs[0][0])
            msg_src = (
                [self._cat([s[0][k] for s in srcs]) for k in range(npb)],
                self._cat([s[1] for s in srcs]),
            )
            if not all(later):
                msg_mask = torch.cat(
                    [torch.full((st["n"],), p > 1, device=self.dev) for st, p in zip(sts, pas)]
                )
        feats = {}
        for j, li in enumerate(range(c.cs, c.ce)):
            segs = [
                (c.visit_id(li, p), st["pos"], st.get("shadow", False), st.get("req", 0))
                for st, p in zip(sts, pas)
            ]
            if taps is not None and len(sts) == 1 and segs[0][0] in taps:
                taps[segs[0][0]] = h
            if li in feat_layers:
                feats[li] = h
            msg = None if msg_src is None else self.messages_for(msg_src[0], msg_src[1], j)
            h, blocks = self.layer(li, segs, h, blocks, msg, msg_mask)
        out, r = [], 0
        for st, p in zip(sts, pas):
            n = st["n"]
            f = dict(st.get("feat", {}))
            f.update({(li, p): x[r : r + n] for li, x in feats.items()})
            out.append(
                dict(
                    pos=st["pos"],
                    n=n,
                    h=h[r : r + n],
                    blocks=[b[r : r + n] for b in blocks],
                    pre_h=st["pre_h"],
                    pre_blocks=st["pre_blocks"],
                    pas=p,
                    feat=f,
                    shadow=st.get("shadow", False),
                    req=st.get("req", 0),
                )
            )
            r += n
        return out

    def core_pass(self, st, pas, pos0=None, passes=None, taps=None):
        """Run core pass `pas` (must be st['pas'] + 1) on one segment."""
        assert pas == st["pas"] + 1, (pas, st["pas"])
        return self.core_multi([st], taps)[0]

    def coda_multi(self, sts, head=True, taps=None, feat_layers=None):
        """Coda (+ head) for segments at any depth: a segment after d < R passes is the depth-d readout and uses
        its own coda cache slots. feat_layers: coda layers whose inputs to return per segment (drafter
        features). Returns (hidden [N, H], logits [N, V] or None, {layer: [N, H]})."""
        c = self.c
        h = self._cat([st["h"] for st in sts])
        nb = len(sts[0]["blocks"])
        blocks = [self._cat([st["blocks"][k] for st in sts]) for k in range(nb)]
        feats = {}
        for li in range(c.ce, c.L):
            segs = [
                (c.coda_visit(li, st["pas"]), st["pos"], st.get("shadow", False), st.get("req", 0))
                for st in sts
            ]
            if feat_layers is not None and li in feat_layers:
                feats[li] = h
            if taps is not None and len(sts) == 1 and segs[0][0] in taps:
                taps[segs[0][0]] = h
            h, blocks = self.layer(li, segs, h, blocks)
        r = self.block_attn_res(self.W["final_q"], blocks, h)[:, 0]
        hn = rms_w(r, self.W["norm"], c.eps).to(self.dt)
        logits = hn @ self.W["head"].T if head else None
        return hn, logits, feats

    def coda(self, st, pos0=None, passes=None, taps=None, head=True):
        hn, logits, _ = self.coda_multi([st], head, taps)
        return hn, logits


E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def deinterleave(t):
    """Checkpoint w13 rows alternate gate / up; return [gate rows; up rows]."""
    return torch.cat([t[:, 0::2], t[:, 1::2]], 1).contiguous()


def dequant_experts(w, s, amax=None, den=None, dtype=torch.bfloat16, chunk=8):
    E, rows = w.shape[:2]
    cols = w.shape[2] * 2 if amax is not None else w.shape[2]
    out = torch.empty(E, rows, cols, dtype=dtype, device=w.device)
    if amax is not None:
        lut = torch.tensor(E2M1, device=w.device)
        byte = torch.arange(256, device=w.device)
        b2v = torch.stack((lut[byte & 0xF], lut[byte >> 4]), -1)
        fac = amax.float() / den.float()
    for a in range(0, E, chunk):
        sl = slice(a, a + chunk)
        bs = s[sl].float()
        if amax is None:
            v = w[sl].float().view(*bs.shape, 32) * torch.exp2(bs - 127)[..., None]
        else:
            v = (
                b2v[w[sl].to(torch.uint8).long()].view(*bs.shape, 16)
                * bs[..., None]
                * fac[sl, None, None, None]
            )
        out[sl] = v.reshape(-1, rows, cols).to(dtype)
    return out


class _MoeShell(torch.nn.Module):
    pass


class MarlinExperts:
    """One layer's experts in vLLM Marlin format."""

    def __init__(self, raw, H, I, fmt):
        from vllm.scalar_type import scalar_types

        self.fmt, self.H, self.I = fmt, H, I
        E = raw["w13"].shape[0]
        shell = _MoeShell()
        if fmt == "nvfp4":
            from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import (
                prepare_moe_fp4_layer_for_marlin,
            )

            shell.w13_weight = torch.nn.Parameter(
                deinterleave(raw["w13"]).view(torch.uint8), requires_grad=False
            )
            shell.w2_weight = torch.nn.Parameter(
                raw["w2"].view(torch.uint8).contiguous(), requires_grad=False
            )
            shell.w13_weight_scale = torch.nn.Parameter(deinterleave(raw["s13"]), requires_grad=False)
            shell.w2_weight_scale = torch.nn.Parameter(raw["s2"].contiguous(), requires_grad=False)
            shell.w13_weight_scale_2 = torch.nn.Parameter(
                (raw["amax13"].float() / raw["den13"].float()), requires_grad=False
            )
            shell.w2_weight_scale_2 = torch.nn.Parameter(
                (raw["amax2"].float() / raw["den2"].float()), requires_grad=False
            )
            shell.moe_config = SimpleNamespace(
                num_local_experts=E, hidden_dim=H, intermediate_size_per_partition=I
            )
            shell.params_dtype = torch.bfloat16
            prepare_moe_fp4_layer_for_marlin(shell)
            self.w1, self.w2 = shell.w13_weight, shell.w2_weight
            self.s1, self.s2 = shell.w13_weight_scale, shell.w2_weight_scale
            self.g1, self.g2 = shell.w13_weight_scale_2, shell.w2_weight_scale_2
            self.qt = scalar_types.float4_e2m1f.id
        else:
            from vllm.model_executor.layers.quantization.utils.marlin_utils_fp8 import (
                prepare_mxfp8_moe_layer_for_marlin,
            )

            prev = torch.get_default_dtype()
            torch.set_default_dtype(torch.bfloat16)
            try:
                w1, w2, s1, s2 = prepare_mxfp8_moe_layer_for_marlin(
                    shell,
                    deinterleave(raw["w13"]),
                    raw["w2"].contiguous(),
                    deinterleave(raw["s13"]).view(torch.uint8),
                    raw["s2"].view(torch.uint8).contiguous(),
                )
            finally:
                torch.set_default_dtype(prev)
            self.w1, self.w2, self.s1, self.s2 = w1, w2, s1, s2
            self.g1 = self.g2 = None
            self.qt = scalar_types.float8_e4m3fn.id
        self.workspace = shell.workspace

    def __call__(self, x, topk_ids, topk_w, gate_cap, up_cap, expert_map=None, global_num_experts=-1):
        from vllm.model_executor.layers.fused_moe.experts.marlin_moe import (
            fused_marlin_moe,
        )

        try:
            from vllm.model_executor.layers.fused_moe.activation import MoEActivation
        except ImportError:
            from vllm.model_executor.layers.fused_moe.config import MoEActivation

        def act(_activation, out, inp, **_kw):
            n = out.shape[-1]
            g = inp[:, :n].float()
            u = inp[:, n:].float()
            out.copy_((softcap(g, gate_cap) * torch.sigmoid(g) * softcap(u, up_cap)).to(out.dtype))

        return fused_marlin_moe(
            hidden_states=x.contiguous(),
            w1=self.w1,
            w2=self.w2,
            bias1=None,
            bias2=None,
            w1_scale=self.s1,
            w2_scale=self.s2,
            topk_weights=topk_w.float().contiguous(),
            topk_ids=topk_ids.to(torch.int32).contiguous(),
            quant_type_id=self.qt,
            global_scale1=self.g1,
            global_scale2=self.g2,
            workspace=self.workspace,
            activation=MoEActivation.SILU,
            activation_func=act,
            expert_map=expert_map,
            global_num_experts=global_num_experts,
        )


def load_raw(path, device="cuda", passes=None, experts="marlin", layers=None, ep=None):
    """Engine weights from the original checkpoint. experts: 'marlin' | 'dequant' | 'both'.
    ep=(rank, world): keep only this rank's contiguous share of the experts (expert parallel; lw['expert_map'] maps
    global expert ids to local ones, -1 elsewhere)."""
    cj = json.load(open(os.path.join(path, "config.json")))
    tc = cj["text_config"]
    cfg = Cfg(tc, passes)
    files = sorted(f for f in os.listdir(path) if f.startswith("model") and f.endswith(".safetensors"))
    handles = [safe_open(os.path.join(path, f), framework="pt", device=str(device)) for f in files]
    index = {}
    for h in handles:
        for k in h.keys():
            index[k] = h
    P = "model.llm."

    def get(name, dtype=None):
        t = index[P + name].get_tensor(P + name)
        return t.to(dtype) if dtype is not None else t

    bf, f32 = torch.bfloat16, torch.float32
    q = get("middle_cycle_cross_pass_queries", f32).unflatten(0, (-1, 2))
    kvq = get("middle_cycle_cross_pass_kv_queries", f32).unflatten(0, (-1, 2))
    W = dict(
        embed=get("embed.weight", bf),
        embed_norm=get("embed_norm.weight", bf),
        norm=get("norm.weight", bf),
        head=get("unembed.weight", bf)[: tc.get("unpadded_vocab_size", tc["vocab_size"])].contiguous(),
        final_q=get("attn_res.output_query", f32),
        msg_q=torch.cat([q[:, :1], kvq, q[:, 1:]], 1).contiguous(),
        layers=[],
    )
    I = tc.get("moe_intermediate_size", tc.get("intermediate_size"))
    for li in range(cfg.L):
        if layers is not None and li not in layers:
            W["layers"].append(None)
            continue
        L = f"layers.{li}."
        full = cfg.full[li]
        lw = dict(
            full=full,
            boundary=li % cfg.blk == 0,
            attn_in_q=None if li == 0 else get(f"attn_res.attn_queries.{li - 1}", f32),
            mlp_in_q=get(f"attn_res.mlp_queries.{li}", f32),
            ln_post=get(L + "mlp_norm.weight", bf),
            wq=get(L + "attn.wq_du.weight", bf),
            q_scale=get(L + "attn.q_l2_clip.scale", bf),
            wk=get(L + "attn.wk_dv.weight", bf),
            wv=get(L + "attn.wv_dv.weight", bf),
            wr=get(L + "attn.wr_du.weight", bf),
            rel_scale=get(L + "attn.rel_l2_clip.scale", bf),
            rel_proj=get(L + "attn.rel_logits_proj.proj", bf),
            wsink=get(L + "attn.attn_sink_proj.weight", bf),
            wg=get(L + "attn.gate_attn.weight", bf),
            wo=get(L + "attn.wo_ud.weight", bf),
            conv_attn=get(L + "attn_sconv.weight", f32)[:, 0],
            conv_mlp=get(L + "mlp_sconv.weight", f32)[:, 0],
            router_w=get(L + "mlp.gate.weight", f32),
            router_b=get(L + "mlp.gate.bias", f32),
        )
        if full:
            lw.update(
                ln_q=get(L + "q_input_norm.weight", bf),
                ln_k=get(L + "k_input_norm.weight", bf),
                ln_v=get(L + "v_input_norm.weight", bf),
                k_static=get(L + "attn.k_sconv.static_w", bf),
                k_wproj=get(L + "attn.k_sconv.weight_proj", bf),
                v_static=get(L + "attn.v_sconv.static_w", bf),
                v_wproj=get(L + "attn.v_sconv.weight_proj", bf),
            )
        else:
            lw.update(
                ln_in=get(L + "attn_norm.weight", bf),
                k_conv=get(L + "attn.k_sconv.weight", f32)[:, 0],
                v_conv=get(L + "attn.v_sconv.weight", f32)[:, 0],
            )
        if cfg.cs <= li < cfg.ce:
            lw["gates"] = {
                k: dict(
                    down=get(L + f"controllers.{c}.down_weight", bf),
                    forget=get(L + f"controllers.{c}.forget_weight", f32),
                    gain=get(L + f"controllers.{c}.gain_weight", f32),
                )
                for k, c in (("q", "attn"), ("k", "k"), ("v", "v"), ("mlp", "mlp"))
            }
        X = L + "mlp.experts."
        nv = (P + X + "w13_weight_amax") in index
        raw = dict(
            w13=get(X + "w13_weight"),
            s13=get(X + "w13_weight_scale"),
            w2=get(X + "w2_weight"),
            s2=get(X + "w2_weight_scale"),
        )
        if nv:
            raw.update(
                amax13=get(X + "w13_weight_amax"),
                den13=get(X + "w13_weight_outer_scale_denominator"),
                amax2=get(X + "w2_weight_amax"),
                den2=get(X + "w2_weight_outer_scale_denominator"),
            )
        if ep is not None:
            rank, world = ep
            E = raw["w13"].shape[0]
            El = E // world
            sl = slice(rank * El, (rank + 1) * El)
            raw = {
                k: (t[sl].contiguous() if t.dim() >= 1 and t.shape[0] == E else t)
                for k, t in raw.items()
            }
            emap = torch.full((E,), -1, dtype=torch.int32, device=device)
            emap[sl] = torch.arange(El, dtype=torch.int32, device=device)
            lw["expert_map"], lw["E_global"] = emap, E
        if experts in ("dequant", "both"):
            gu = dequant_experts(raw["w13"], raw["s13"], raw.get("amax13"), raw.get("den13"))
            lw["gate_up"] = deinterleave(gu)
            lw["down"] = dequant_experts(raw["w2"], raw["s2"], raw.get("amax2"), raw.get("den2"))
            del gu
        if experts in ("marlin", "both"):
            lw["marlin"] = MarlinExperts(raw, cfg.H, I, "nvfp4" if nv else "mxfp8")
        del raw
        W["layers"].append(lw)
    return cfg, W


class FastEngine(Engine):
    """Engine with Marlin experts and the Triton attention kernel."""

    use_marlin = True
    use_triton_attn = True

    def experts(self, lw, x, idx, wts):
        if self.use_marlin and "marlin" in lw:
            return lw["marlin"](x, idx, wts, self.c.gate_cap, self.c.up_cap)
        raise RuntimeError("RelayLoop needs Marlin experts")


def _urms(x, eps=1e-6):
    xf = x.float()
    return xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)


def _rmsw(x, w, eps):
    xf = x.float()
    return w * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps))


def _l2clip(xf, thr):
    n = torch.linalg.vector_norm(xf, dim=-1, keepdim=True)
    return xf * (thr / (n + 1e-6)).clamp(max=1.0)


def _bar(q, stacked):
    """block attention residual: q [nq, H] fp32 over stacked [N, S, H] (normalized inside) -> [N, nq, H] fp32."""
    st = _urms(stacked)
    H = st.shape[-1]
    a = torch.softmax(torch.einsum("qh,nsh->nqs", q.float().view(-1, H), st) * H**-0.5, -1)
    return torch.einsum("nqs,nsh->nqh", a, st)


def _mgate(down, forget, gain, h, m):
    hf, mf = h.float(), m.float()
    gh = torch.cat([_urms(hf), _urms(mf)], -1)
    gh = (gh.to(down.dtype) @ down.T).float()
    return (1 - torch.tanh(gh @ forget.T)) * hf + torch.tanh(gh @ gain.T) * mf


def _windows_flat(hist, addr, pos, x, k):
    """hist [V*T, C] flattened history; addr [N, 3] = (read base, write base, split) per row: the row is written at
    write base + pos; window positions >= split are read from the write base (a shadow region), earlier ones from
    the read base. Returns windows [N, C, k] fp32."""
    hist.index_copy_(0, addr[:, 1] + pos, x.to(hist.dtype))
    off = torch.arange(-(k - 1), 1, device=x.device)
    p = pos[:, None] + off[None, :]
    base = torch.where(p >= addr[:, 2:3], addr[:, 1:2], addr[:, 0:1])
    w = hist[(base + p.clamp(min=0))].float() * (p >= 0)[..., None]
    return w.transpose(1, 2)


def _ring_windows(hist, addr, pos, x, k):
    write = addr[:, 1] // CAPACITY * 512 + pos % 512
    hist.index_copy_(0, write, x.to(hist.dtype))
    p = pos[:, None] + torch.arange(1 - k, 1, device=x.device)
    base = torch.where(p >= addr[:, 2:3], addr[:, 1:2], addr[:, 0:1]) // CAPACITY * 512
    return (hist[base + p.clamp(min=0) % 512].float() * (p >= 0)[..., None]).transpose(1, 2)


if RING_HISTORY:
    _windows_flat = _ring_windows


def _mgate3(down3, forget3, gain3, x3, m3):
    """Three message gates at once: x3, m3 [3, N, H]; down3 [3, r, 2H]; forget3 / gain3 [3, H, r]."""
    hf, mf = x3.float(), m3.float()
    gh = torch.cat([_urms(hf), _urms(mf)], -1).to(down3.dtype)  # [3, N, 2H]
    gh = torch.bmm(gh, down3.transpose(1, 2)).float()  # [3, N, r]
    fg = torch.tanh(torch.bmm(gh, forget3.transpose(1, 2)))
    mg = torch.tanh(torch.bmm(gh, gain3.transpose(1, 2)))
    return (1 - fg) * hf + mg * mf


def piece_pre(h, blocks, attn_q, ln, gates, messages, msg_mask, full, eps, dt):
    """Pre-attention glue -> (qn, kn, vn) in dt. blocks: list of [N, H]; gates: (down3, forget3, gain3) stacked q/k/v."""

    def gate3(xq, xk, xv):
        x3 = torch.stack([xq.float(), xk.float(), xv.float()])
        g3 = _mgate3(*gates, x3, messages[:, :3].transpose(0, 1))
        if msg_mask is not None:
            g3 = torch.where(msg_mask[None, :, None], g3, x3)
        return g3[0], g3[1], g3[2]

    if full:
        if attn_q is None:
            qh = kh = vh = h
        else:
            r = _bar(attn_q, torch.stack(list(blocks) + [h], 1))
            qh, kh, vh = r[:, 0], r[:, 1], r[:, 2]
        if messages is not None:
            qh, kh, vh = gate3(qh, kh, vh)
        return (_rmsw(qh, ln[0], eps).to(dt), _rmsw(kh, ln[1], eps).to(dt), _rmsw(vh, ln[2], eps).to(dt))
    x = h if attn_q is None else _bar(attn_q, torch.stack(list(blocks) + [h], 1))[:, 0]
    if messages is None:
        y = _rmsw(x, ln[0], eps).to(dt)
        return y, y, y
    gq, gk, gv = gate3(x, x, x)
    return _rmsw(gq, ln[0], eps).to(dt), _rmsw(gk, ln[0], eps).to(dt), _rmsw(gv, ln[0], eps).to(dt)


def piece_qkv(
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
    c_nh,
    c_nkv,
    c_hd,
    c_drel,
    qk_thr,
    rel_thr,
    ls_alpha,
    ls_floor,
    k_conv,
    eps,
    dt,
):
    """Projections, q/rel L2 clips (+ log scaling on full layers), K/V short convs, cache writes.
    Returns q [N, nh, hd], rel [N, nh, R], sinks [N, nh]."""
    N = qn.shape[0]
    qa = qn @ w["wqrsg"].T  # fused [q | rel states | sinks | output gate]
    nq, nr = c_nh * c_hd, c_nh * c_drel
    q = qa[:, :nq].reshape(N, c_nh, c_hd)
    rs = qa[:, nq : nq + nr].reshape(N, c_nh, c_drel)
    sinks = qa[:, nq + nr : nq + nr + c_nh]
    gate_pre = qa[:, nq + nr + c_nh :]
    q = _l2clip(q.float() * w["q_scale"].float(), qk_thr)
    rs = _l2clip(rs.float() * w["rel_scale"].float(), rel_thr)
    if full:
        tau = (1.0 + ls_alpha * torch.log(((pos + 1).float() / ls_floor).clamp(min=1.0)))[:, None, None]
        q, rs = q * tau, rs * tau
    q = q.to(dt)
    rel = rs.to(dt) @ w["rel_proj"]
    kl = kn @ w["wk"].T
    vl = vn @ w["wv"].T
    if full:

        def dyn(hist, x, dyn_in, static_w, wproj):
            win = _windows_flat(hist, slot, pos, x, k_conv).flip(-1).reshape(N, c_nkv, -1, k_conv)
            dw = (dyn_in @ wproj.T).float().view(N, c_nkv, 1, k_conv)
            wts = static_w.float().T.view(c_nkv, -1, k_conv) + dw
            out = (win * wts).sum(-1).reshape(N, -1)
            return ((out + x.float()) / math.sqrt(2 * k_conv + 1)).to(dt)

        kc = dyn(kpre, kl, kn, w["k_static"], w["k_wproj"])
        vc = dyn(vpre, vl, vn, w["v_static"], w["v_wproj"])
    else:

        def stat(hist, x, cw):
            win = _windows_flat(hist, slot, pos, x, k_conv)
            out = (win * cw.float()[None]).sum(-1)
            return ((out + x.float()) / math.sqrt(k_conv + 1)).to(dt)

        kc = stat(kpre, kl, w["k_conv"])
        vc = stat(vpre, vl, w["v_conv"])
    k = _l2clip(kc.view(N, c_nkv, c_hd).float(), qk_thr).to(dt)
    v = _urms(vc.view(N, c_nkv, c_hd)).to(dt)
    Kf.index_copy_(0, slot[:, 1] + pos, k)
    Vf.index_copy_(0, slot[:, 1] + pos, v)
    return q, rel, sinks.contiguous(), gate_pre


def piece_post_attn(
    o,
    gate_pre,
    h,
    blocks,
    w,
    apre,
    slot,
    pos,
    mlp_q,
    gates_mlp,
    messages,
    msg_mask,
    boundary,
    k_conv,
    eps,
    dt,
    route_scale,
    topk,
):
    """Output gate + o_proj, post-attention conv, residual / block bookkeeping, MLP-input attention residual,
    MLP message gate, norm, router. Returns (x_mlp [N, H] dt, residual fp32, topk ids, topk weights)."""
    N = o.shape[0]
    g = torch.sigmoid(gate_pre.float())
    a = (o.reshape(N, -1).float() * g).to(dt) @ w["wo"].T
    win = _windows_flat(apre, slot, pos, a, k_conv)
    a = (((win * w["conv_attn"].float()[None]).sum(-1) + a.float()) / math.sqrt(k_conv + 1)).to(dt)
    hid = a.float()
    if boundary:
        local = list(blocks) + [h]
    else:
        local = blocks
        hid = h.float() + hid
    x = _bar(mlp_q, torch.stack(list(local) + [hid], 1))[:, 0]
    if messages is not None:
        gx = _mgate(*gates_mlp, x, messages[:, 3])
        x = gx if msg_mask is None else torch.where(msg_mask[:, None], gx, x)
    xm = _rmsw(x, w["ln_post"], eps).to(dt)
    logits = xm.float() @ w["router_w"].float().T
    sc = torch.sigmoid(logits)
    idx = torch.topk(sc + w["router_b"].float(), topk, dim=-1, sorted=False).indices
    wts = sc.gather(1, idx)
    wts = wts / (wts.sum(-1, keepdim=True) + 1e-20) * route_scale
    return xm, hid, idx, wts


def piece_post_mlp(m, hid, mpre, slot, pos, conv_mlp, k_conv, dt):
    win = _windows_flat(mpre, slot, pos, m, k_conv)
    m2 = ((win * conv_mlp.float()[None]).sum(-1) + m.float()) / math.sqrt(k_conv + 1)
    return (hid + m2).to(dt)


def piece_messages(msg_q, prev_blocks, prev_h):
    st = _urms(torch.stack(list(prev_blocks) + [prev_h], 1))
    H = st.shape[-1]
    a = torch.softmax(torch.einsum("qh,nsh->nqs", msg_q.float(), st) * H**-0.5, -1)
    return torch.einsum("nqs,nsh->nqh", a, st)


class CompiledEngine(FastEngine):
    """FastEngine whose layer glue runs as inductor-compiled pieces over rows addressed by slot = visit*T + pos."""

    compile_pieces = True

    def __init__(self, cfg, W, device="cuda", max_len=4096):
        super().__init__(cfg, W, device, max_len)
        self._wrap()

    def _wrap(self):
        import torch._dynamo

        torch._dynamo.config.cache_size_limit = 1024
        torch._dynamo.config.accumulated_cache_size_limit = 8192
        cp = (
            (lambda f: torch.compile(f, dynamic=False, fullgraph=False))
            if self.compile_pieces
            else (lambda f: f)
        )
        self.p_pre, self.p_qkv, self.p_post_attn, self.p_post_mlp, self.p_msg = (
            cp(piece_pre),
            cp(piece_qkv),
            cp(piece_post_attn),
            cp(piece_post_mlp),
            cp(piece_messages),
        )

    def _flat(self):
        T = self.K.shape[1]
        return (
            self.K.view(-1, self.c.nkv, self.c.hd),
            self.V.view(-1, self.c.nkv, self.c.hd),
            self.kpre.view(-1, self.kpre.shape[-1]),
            self.vpre.view(-1, self.vpre.shape[-1]),
            self.apre.view(-1, self.c.H),
            self.mpre.view(-1, self.c.H),
            T,
        )

    def layer(self, li, segs, h, blocks, messages=None, msg_mask=None):
        c, lw, dt = self.c, self.W["layers"][li], h.dtype
        Kf, Vf, kpre, vpre, apre, mpre, T = self._flat()
        Vm = self.nv_main

        NR = getattr(self, "nv_req", Vm)

        def seg_addr(sg):
            v, p = sg[0], sg[1]
            sh = len(sg) > 2 and sg[2]
            v = v + (sg[3] if len(sg) > 3 else 0) * NR  # request region
            rb = torch.full_like(p, v * T)
            wb = torch.full_like(p, (v + Vm) * T) if sh else rb
            sp = (
                p[:1].expand_as(p) if sh else torch.zeros_like(p)
            )  # shadow: block start splits main / shadow
            return torch.stack([rb, wb, sp], 1)

        if len(segs) == 1:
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
        if len(segs) == 1:
            o = ink_attention_v2(q, Kf, Vf, rel, sinks, pos, slot, win, c.hd**-0.5)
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

    def messages_for(self, prev_blocks, prev_h, loop_layer_idx):
        return self.p_msg(self.W["msg_q"][loop_layer_idx], list(prev_blocks), prev_h)


@triton.jit
def _ink_attn2_partial(
    Q,
    K,
    V,
    REL,
    POS,
    ADDR,
    PM,
    PL,
    PACC,
    N,
    KR,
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
    kvh = tl.program_id(0)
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
    KLO = tl.load(KR)
    KHI = tl.load(KR + 1)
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


@triton.jit
def _ink_attn2_merge(
    PM, PL, PACC, SINK, O, s_sn, s_on, s_oh, NH: tl.constexpr, HD: tl.constexpr, SPLITS: tl.constexpr
):
    r = tl.program_id(0)
    h = tl.program_id(1)
    i = (r * NH + h) * SPLITS + tl.arange(0, SPLITS)
    ms = tl.load(PM + i)
    ls = tl.load(PL + i)
    sink = tl.load(SINK + r * s_sn + h).to(tl.float32)
    mx = tl.maximum(tl.max(ms, 0), sink)
    wts = tl.where(ms == float("-inf"), 0.0, tl.exp(ms - mx))
    d = tl.arange(0, HD)
    acc = tl.sum(tl.load(PACC + i[:, None] * HD + d[None, :]) * wts[:, None], 0)
    l = tl.sum(ls * wts, 0) + tl.exp(sink - mx)
    tl.store(O + r * s_on + h * s_oh + d, (acc / l).to(O.dtype.element_ty))


def ink_attention_v2(
    q, Kf, Vf, rel, sinks, pos, addr, window, scale, klo=None, khi=None, splits=4, block_m=16, block_k=64
):
    """Rows of ONE visit (common base): one segment per call; mixed calls loop over segments. The key range is
    computed on the device from pos (graph-safe) unless klo/khi ints are given."""
    N, nh, hd = q.shape
    if klo is None:
        hi = pos.max() + 1
        lo = (pos.min() - window + 1).clamp(min=0) if window else hi * 0
        kr = torch.stack([lo, hi]).to(torch.int64)
    else:
        kr = torch.tensor([klo, khi], device=q.device, dtype=torch.int64)
    nkv = Kf.shape[1]
    G = nh // nkv
    pm = torch.empty(N * nh * splits, device=q.device, dtype=torch.float32)
    pl = torch.empty_like(pm)
    pacc = torch.empty(N * nh * splits, hd, device=q.device, dtype=torch.float32)
    grid = (nkv, triton.cdiv(N * G, block_m), splits)
    if addr.dim() == 1:  # plain bases: no shadow region
        addr = torch.stack([addr, addr, torch.zeros_like(addr)], 1)
    addr = addr.contiguous()
    _ink_attn2_partial[grid](
        q,
        Kf,
        Vf,
        rel,
        pos,
        addr,
        pm,
        pl,
        pacc,
        N,
        kr,
        q.stride(0),
        q.stride(1),
        Kf.stride(0),
        Kf.stride(1),
        rel.stride(0),
        rel.stride(1),
        scale,
        NH=nh,
        G=G,
        HD=hd,
        REL_EXT=rel.shape[-1],
        WINDOW=window or 0,
        BLOCK_M=block_m,
        BLOCK_K=block_k,
        SPLITS=splits,
    )
    o = torch.empty_like(q)
    _ink_attn2_merge[(N, nh)](
        pm, pl, pacc, sinks, o, sinks.stride(0), o.stride(0), o.stride(1), NH=nh, HD=hd, SPLITS=splits
    )
    return o
