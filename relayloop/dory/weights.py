import json
import os

import torch
import torch._dynamo
from safetensors import safe_open


def l2n(x, eps=1e-6):
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).sum(-1, keepdim=True) + eps)).to(x.dtype)


def rope(x, cos, sin):
    h = x.shape[-1] // 2
    x1, x2 = x[..., :h].float(), x[..., h:].float()
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1).to(x.dtype)


class DoryCfg:
    def __init__(self, path, passes=None):
        c = json.load(open(os.path.join(path, "config.json")))
        lt = c["layer_types"]
        if "mlp" in lt:  # checkpoint config counts attention / MLP sub-blocks
            lt = lt[::2]
            for k in ("num_hidden_layers", "n_input_layers", "n_recurrent_layers", "n_output_layers"):
                c[k] //= 2
        self.L, self.ni, self.nr, self.no = (
            c["num_hidden_layers"],
            c["n_input_layers"],
            c["n_recurrent_layers"],
            c["n_output_layers"],
        )
        self.cs, self.ce = self.ni, self.ni + self.nr  # same names as inkeng.Cfg (core start / end)
        self.ncore = self.nr
        self.passes = passes or c["n_recurrent_loops"]
        self.H, self.nh, self.nkv, self.hd = (
            c["hidden_size"],
            c["num_attention_heads"],
            c["num_key_value_heads"],
            c["head_dim"],
        )
        self.inter, self.V = c["intermediate_size"], c["vocab_size"]
        self.window = c["sliding_window"]
        self.full = [t == "full_attention" for t in lt]
        self.theta = {t: c["rope_parameters"][t]["rope_theta"] for t in set(lt)}
        self.lt = lt
        self.init_range = c.get("initializer_range", 0.0177)
        self.alpha = c.get("ngpt_alpha_init", 0.05)

    def visits(self):
        return self.ni + self.passes * self.nr + self.no

    def num_visits(self):
        return self.visits() + (self.passes - 1) * self.no

    def visit_id(self, layer, pas):
        if layer < self.ni:
            return layer
        if layer >= self.ce:
            return self.ni + self.passes * self.nr + (layer - self.ce)
        return self.ni + (pas - 1) * self.nr + (layer - self.ni)

    def coda_visit(self, layer, depth):
        if depth >= self.passes:
            return self.visit_id(layer, 0)
        return self.visits() + (depth - 1) * self.no + (layer - self.ce)


def load_dory(path, device="cuda", passes=None):
    cfg = DoryCfg(path, passes)
    files = sorted(f for f in os.listdir(path) if f.endswith(".safetensors"))
    idx = {}
    for f in files:
        h = safe_open(os.path.join(path, f), framework="pt", device=str(device))
        for k in h.keys():
            idx[k] = h
    g = lambda n: idx[n].get_tensor(n)
    bf = torch.bfloat16
    ir, H = cfg.init_range, cfg.H
    hf = "model.embed_tokens.weight" in idx  # transformers naming vs the checkpoint's backbone naming
    W = dict(
        embed=g("model.embed_tokens.weight" if hf else "backbone.embeddings.weight").to(bf),
        head=g("lm_head.weight").to(bf),
        logit_scale=(g("lm_head.logit_scale").float() / ir),
        layers=[],
    )
    lam = cfg.alpha / ir
    for i in range(cfg.L):
        if hf:
            P = f"model.layers.{i}."
            a, m = P + "self_attn.", P + "mlp."
            names = dict(
                q=a + "q_proj.weight",
                k=a + "k_proj.weight",
                v=a + "v_proj.weight",
                g=a + "gate_proj.weight",
                o=a + "o_proj.weight",
                sqk=a + "sqk",
                sg=a + "s_gate",
                gp=m + "gate_proj.weight",
                up=m + "up_proj.weight",
                dn=m + "down_proj.weight",
                sug=m + "suv_gate",
                suu=m + "suv_up",
                l1=P + "lambda_1",
                l2=P + "lambda_2",
            )
        else:  # sub-blocks: 2i = attention mixer, 2i+1 = MLP mixer
            A, M = f"backbone.layers.{2 * i}.", f"backbone.layers.{2 * i + 1}."
            names = dict(
                q=A + "mixer.q_proj.weight",
                k=A + "mixer.k_proj.weight",
                v=A + "mixer.v_proj.weight",
                g=A + "mixer.g_proj.weight",
                o=A + "mixer.o_proj.weight",
                sqk=A + "mixer.sqk",
                sg=A + "mixer.s_gate",
                gp=M + "mixer.gate_proj.weight",
                up=M + "mixer.up_proj.weight",
                dn=M + "mixer.down_proj.weight",
                sug=M + "mixer.suv_gate",
                suu=M + "mixer.suv_up",
                l1=A + "attn_alpha",
                l2=M + "mlp_alpha",
            )
        n = names
        sqk = (g(n["sqk"]).float() * (cfg.hd**0.5 / ir)) ** 2
        W["layers"].append(
            dict(
                wqkvg=torch.cat([g(n["q"]), g(n["k"]), g(n["v"]), g(n["g"])]).to(bf).contiguous(),
                wo=g(n["o"]).to(bf),
                sqk=sqk.view(cfg.nh, cfg.hd).contiguous(),
                sgate=((g(n["sg"]).float() * (H**0.25 / ir)) ** 2).contiguous(),
                wgu=torch.cat([g(n["gp"]), g(n["up"])]).to(bf).contiguous(),
                wd=g(n["dn"]).to(bf),
                suv_g=(g(n["sug"]).float() * H**0.5).contiguous(),
                suv_u=(g(n["suu"]).float() * H**0.5).contiguous(),
                r1=(g(n["l1"]).float() * lam).abs().contiguous(),
                r2=(g(n["l2"]).float() * lam).abs().contiguous(),
                full=cfg.full[i],
            )
        )
    return cfg, W
