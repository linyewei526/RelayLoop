from collections import defaultdict
from itertools import accumulate
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from vllm.vllm_flash_attn import flash_attn_varlen_func

from ..config import DRAFT
from ..draft import DFlash2, FastContextMulti, FastDrafterMulti
from ..graphs import Graph

"""Batched DFlash2. Each leaf has its own confirmed prefix, branch features and block."""


def draw(engine, rows):
    dr = engine.dr
    groups = [req["k"] for lane, req in rows]
    offsets = [0, *accumulate(groups)]
    spans = []
    prefixes = []
    for lane, req in rows:
        end = req["prefix_len"]
        assert end == lane.prefix_length
        if end > lane.draft_length:
            start = lane.draft_length
            kv = dr._project_context_forward(req["prefix_features"][start:end], dr.positions[start:end])
            for cache, x in zip(lane.draft_kv, kv):
                cache[:, start:end].copy_(x)
            lane.draft_length = end
        s = req["span_features"]
        spans.append(s)
        prefixes.append(end)
    lengths = [len(s) if s is not None else 0 for s in spans]
    ends = [p + n for p, n in zip(prefixes, lengths)]
    cuts = [0, *accumulate(lengths)]
    if cuts[-1]:
        sk, sv = dr._project_context_forward(
            torch.cat([s for s in spans if s is not None]),
            torch.cat([dr.positions[p : p + n] for p, n in zip(prefixes, lengths) if n]),
        )
    device = dr.device
    pos = torch.cat([dr.positions[e : e + k] for e, k in zip(ends, groups)])
    slots = torch.cat([dr.positions[:k] for k in groups])
    heads = torch.tensor([req["head"] for _, req in rows], device=device)
    x = dr.mask_embedding.expand(offsets[-1], -1).clone()
    x[torch.tensor(offsets[:-1], device=device)] = dr.embed(heads).to(dr.dtype)
    key_lengths = [e + k for e, k in zip(ends, groups)]
    cuq = torch.tensor(offsets, device=device, dtype=torch.int32)
    cuk = torch.tensor([0, *accumulate(key_lengths)], device=device, dtype=torch.int32)
    normalized = dr._rms(x, dr.layers[0].input_norm)
    for i, layer in enumerate(dr.layers):
        y, kernels = dr.dflash2.prepare(i, 0, normalized, slots)
        q, key, value = F.linear(y, layer.qkv).split((dr.q_size, dr.kv_size, dr.kv_size), dim=-1)
        q = dr._rotate(dr._rms(q.reshape(-1, dr.num_heads, dr.head_dim), layer.q_norm), pos)
        key = dr._rotate(dr._rms(key.reshape(-1, dr.num_kv_heads, dr.head_dim), layer.k_norm), pos)
        value = value.reshape(-1, dr.num_kv_heads, dr.head_dim)
        keys = []
        values = []
        for j, (lane, req) in enumerate(rows):
            p = prefixes[j]
            keys.append(lane.draft_kv[0][i, :p])
            values.append(lane.draft_kv[1][i, :p])
            if lengths[j]:
                keys.append(sk[i, cuts[j] : cuts[j + 1]])
                values.append(sv[i, cuts[j] : cuts[j + 1]])
            keys.append(key[offsets[j] : offsets[j + 1]])
            values.append(value[offsets[j] : offsets[j + 1]])
        o = flash_attn_varlen_func(
            q.contiguous(),
            torch.cat(keys),
            torch.cat(values),
            cu_seqlens_q=cuq,
            cu_seqlens_k=cuk,
            max_seqlen_q=max(groups),
            max_seqlen_k=max(key_lengths),
            causal=False,
            fa_version=2,
        )
        update = F.linear(o.reshape(-1, dr.q_size), layer.o_proj)
        x, normalized = dr._finish_residual(i, 0, update, kernels, slots, x, layer.post_norm)
        y, kernels = dr.dflash2.prepare(i, 1, normalized, slots)
        gate, up = F.linear(y, layer.gate_up).chunk(2, -1)
        update = F.linear(F.silu(gate) * up, layer.down)
        x, normalized = dr._finish_residual(
            i,
            1,
            update,
            kernels,
            slots,
            x,
            dr.norm if i + 1 == dr.num_layers else dr.layers[i + 1].input_norm,
        )
    hidden = normalized.new_zeros(len(rows), max(groups) - 1, dr.hidden_size)
    for j, k in enumerate(groups):
        hidden[j, : k - 1] = normalized[offsets[j] + 1 : offsets[j + 1]]
    tokens, _, _ = dr._dflash2_slots(hidden, heads)
    return [SimpleNamespace(token_ids=tokens[j, : k - 1]) for j, k in enumerate(groups)]


class TreeDraft:
    def __init__(self, engine, lanes, capacity):
        dr = DFlash2(str(DRAFT), device="cuda:0")
        dr.head = engine.net.checkpoint.unembedding
        dr.embed = engine.net.embed_tokens
        # The author checkpoint exposes the unpadded vocabulary. Placeholder lookups
        # are overwritten by the exported learned mask; only real anchors use embeddings.
        if dr.mask_embedding is None:
            raise ValueError("The exported DFlash2 mask embedding is required")
        dr.mask_id = 0
        self.cap = ((capacity + 64 + 255) // 256) * 256
        self.ctx = FastContextMulti(dr, self.cap, lanes)
        self.gd = FastDrafterMulti(dr, self.ctx, S=32)
        self.gd.p.fill_(32)
        self.graph = Graph(self.gd.run)
        self.lanes = lanes
        self.buf = self.gd.span_feats.new_zeros(8, self.gd.span_feats.shape[-1])
        self.ar = torch.arange(8, device=dr.device)
        self.ctx.kv_of(self.buf, self.ar)

    def append(self, lane, features, end):
        for a in range(lane.fast_length, end, 8):
            n = min(8, end - a)
            self.buf[:n].copy_(features[a : a + n])
            k, v = self.ctx.kv_of(self.buf, self.ar + a)
            dest = slice(lane.index * self.cap + a, lane.index * self.cap + a + n)
            self.ctx.k[:, dest].copy_(k[:, :n])
            self.ctx.v[:, dest].copy_(v[:, :n])
        lane.fast_length = end

    def init_lane(self, lane, features):
        n = lane.prefix_length
        v = features.to(lane.device)
        if n < 64:
            v = torch.cat((v, v[-1:].expand(64 - n, -1)), dim=0)
        self.ctx.write_req(v, torch.arange(len(v), device=lane.device), lane.index)
        lane.fast_length = n

    def draw(self, engine, rows):
        output = [None] * len(rows)
        pending = defaultdict(list)
        fallback = []
        for i, (lane, req) in enumerate(rows):
            s = req["span_features"]
            if req["k"] != 8 or (s is not None and len(s) > self.gd.S):
                fallback.append(i)
                continue
            n = req["prefix_len"]
            assert n == lane.prefix_length
            if n > lane.fast_length:
                self.append(lane, req["prefix_features"], n)
            pending[lane.index].append((i, lane, req))
        while any(pending.values()):
            # An alternative branch of the same request may write only after its sibling's graph.
            pos = [self.cap - 40] * self.lanes
            heads = [0] * self.lanes
            spans = [0] * self.lanes
            chosen = []
            for r, group in pending.items():
                if not group:
                    continue
                i, lane, req = group.pop(0)
                s = req["span_features"]
                spans[r] = 0 if s is None else len(s)
                if spans[r]:
                    self.gd.span_feats[r, : spans[r]].copy_(s)
                pos[r] = req["prefix_len"] + spans[r]
                heads[r] = req["head"]
                chosen.append((i, r))
            for src, dst in ((pos, self.gd.p), (heads, self.gd.bonus), (spans, self.gd.span_n)):
                dst.copy_(torch.tensor(src, dtype=torch.long), non_blocking=True)
            tokens = self.graph()
            for i, r in chosen:
                output[i] = SimpleNamespace(token_ids=tokens[r].clone())
        if fallback:
            items = draw(engine, [rows[i] for i in fallback])
            for i, value in zip(fallback, items):
                output[i] = value
        return output
