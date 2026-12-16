from types import SimpleNamespace

import numpy as np
import torch

from ..config import DRAFT, TARGET
from ..model import load_raw
from . import inkling2_graph as gr
from . import inkling2_ops as ops
from .inkling2_fast import FastInkling2, tensor_cores
from .inkling2_reference import ROUTER_GROUP, route_experts
from .looped_dflash_context import ContextDFlashAdapter

"""One target per DP worker. Each row addresses its own ordered list of causal KV slots."""


class Model(FastInkling2):
    def _moe(self, layer, x):
        c = self.config
        gate = self._lw(layer, "mlp.gate.weight")
        with tensor_cores():
            logits = sum(
                x[:, k : k + ROUTER_GROUP] @ gate[:, k : k + ROUTER_GROUP].T
                for k in range(0, c.hidden_size, ROUTER_GROUP)
            )
        ids, weights = route_experts(
            logits, self._lw(layer, "mlp.gate.bias"), c.num_experts_per_tok, c.route_scale
        )
        return self.expert(layer, x, ids, weights).to(x.dtype), ids

    def expert(self, layer, x, ids, weights):
        cfg = self.config
        return self.marlin[layer](
            x.to(torch.bfloat16), ids, weights, cfg.mlp_gate_softcap, cfg.mlp_up_softcap
        )


class Arena(gr.Inkling2GraphRunner):
    """Tree slots carry all states. Only KV spans the full confirmed prefix."""

    def __init__(self, *args, prefix_rows, **kwargs):
        self.prefix_rows = prefix_rows
        super().__init__(*args, **kwargs)

    def raw_logits(self, hidden):
        weight = self.model.checkpoint.unembedding
        return torch.mm(hidden.to(weight.dtype), weight.T).float()

    def _kernel_moe(self, layer, y, padding=None):
        c = self.config
        ids, weights = ops.router_rows(
            y,
            self._half(layer, "mlp.gate.weight"),
            self.model._lw(layer, "mlp.gate.bias"),
            c.num_experts_per_tok,
            c.route_scale,
            padding,
        )
        return self.model.expert(layer, y, ids, weights)

    def warm(self, lanes):
        # Shape-only preparation. Every padded query addresses the dedicated scratch slot.
        # A target tick normally holds up to three blocks per lane plus fork candidates.
        bound = 64 * lanes
        h = self.config.sconv_kernel_size - 1
        offset = 5 + 3 * h
        for rows in gr.ROW_BUCKETS:
            if rows > bound:
                continue
            meta = np.zeros((rows, offset + 2 * self.max_len + h), dtype=np.int64)
            meta[:, 0] = self.slots
            meta[:, 3] = gr.FLAG_PADDING
            meta[:, offset : offset + self.max_len] = self.slots
            meta[:, offset + self.max_len] = 1
            meta[:, offset + 2 * self.max_len :] = -1
            for phase, later in (("prelude", False), ("core", False), ("core", True), ("coda", False)):
                self._run(phase, self.max_len, later, meta, self.max_len)
        torch.cuda.synchronize()

    def metadata(self, entries, phase):
        [node.depth for lane, node in entries]
        nn = len(entries)
        nr = gr._bucket(nn, gr.ROW_BUCKETS)
        hist = self.config.sconv_kernel_size - 1
        width = self.max_len
        offset = 5 + 3 * hist
        scratch = self.slots
        mat = np.zeros((nr, offset + 2 * width + hist), dtype=np.int64)
        mat[:, 0] = scratch
        mat[:, 3] = gr.FLAG_PADDING
        mat[:, offset : offset + width] = scratch
        mat[:, offset + width] = 1
        mat[:, offset + 2 * width :] = -1
        row_of = {(n.slot, n.depth): i for i, (_, n) in enumerate(entries)}
        for row, (lane, node) in enumerate(entries):
            line = mat[row]
            plane = 0 if phase == "prelude" else node.depth
            flag = gr.FLAG_LATER if phase == "core" and plane else 0
            extra = node.token if phase == "prelude" else node.depth if phase == "coda" else 0
            line[:5] = node.slot, node.position, plane, flag, extra
            path = []
            parent = node
            while parent is not None:
                path.append(parent.slot)
                parent = lane.nodes.get(parent.parent)
            path.reverse()
            size = lane.prefix_length
            assert size + len(path) == node.position + 1 <= width
            line[offset : offset + size] = lane.fixed[:size]
            line[offset + size : offset + size + len(path)] = path
            line[offset + width : offset + width + node.position + 1] = 1
            for j in range(hist):
                pos = node.position - hist + j
                if pos >= 0:
                    addr = line[offset + pos]
                    conv_slot = lane.history_end + pos - size if pos < size else addr
                    line[5 + j], line[5 + hist + j] = 1, conv_slot
                    line[offset + 2 * width + j] = row_of.get((addr, node.depth), -1)
                else:
                    line[5 + 2 * hist + j] = hist + pos
        return mat, width

    def fused(self, items):
        rows = [(lane, lane.nodes[i]) for lane, ids, loops in items for i in ids]
        depths = [l for lane, ids, loops in items for l in loops]
        assert depths == [n.depth for _, n in rows]
        fresh = [e for e in rows if e[1].depth == 0]
        for phase, entries in (("prelude", fresh), ("core", rows), ("coda", rows)):
            if not entries:
                continue
            mat, width = self.metadata(entries, phase)
            out = self._run(phase, self.max_len, phase == "core" and any(depths), mat, width)
        for _, n in rows:
            n.depth += 1
        return out[1][: len(rows)].tolist()


class Lane:
    R = 3
    readout_depths = {1, 2, 3}
    keeps_node_state = fused_readout = True

    def __init__(self, backend, index, packet):
        self.backend, self.index, self.device = backend, index, backend.net.device
        self.max_len = backend.a.max_len
        self.history_end = index * backend.stride + backend.history
        first_kv = backend.a.slots + 1 + index * self.max_len
        self.fixed = np.arange(first_kv, first_kv + self.max_len, dtype=np.int64)
        self.free = list(range(self.history_end, (index + 1) * backend.stride))
        self.nodes = {}
        self.packet = packet
        self.prefix_length = packet["size"]
        self.draft_kv = None
        self.draft_length = 0

    def reset(self):
        pass

    def prefill(self, ids):
        return SimpleNamespace(
            hidden=self.packet["last"].to(self.device), features=self.packet["features"].to(self.device)
        )

    def logits(self, x):
        return self.backend.a.logits(x)

    def register_many(self, items):
        for idx, parent, token in items:
            if not self.free:
                raise RuntimeError("request tree exhausted its reserved scratch slots")
            pos = self.prefix_length if parent is None else self.nodes[parent].position + 1
            self.nodes[idx] = SimpleNamespace(
                slot=self.free.pop(), parent=parent, token=token, position=pos, depth=0
            )

    def release(self, ids):
        for idx in set(ids):
            self.free.append(self.nodes.pop(idx).slot)

    def span_features(self, spans):
        a = self.backend.a
        return [a.feat[d - 1, [self.nodes[i].slot for i in ids]] for d, ids in spans]

    def commit(self, ids, features=None):
        a = self.backend.a
        slots = [self.nodes[i].slot for i in ids]
        src = torch.tensor(slots, device=self.device)
        start = int(self.fixed[0]) + self.prefix_length
        dst = slice(start, start + len(ids))
        if features is not None:
            features.copy_(a.feat[2].index_select(0, src))
        for bank in (a.TK, a.TV):
            bank[:, dst].copy_(bank.index_select(1, src))
        # Shift the convolution suffix without aliasing the just-released tree slots.
        end = self.history_end
        h = self.backend.history
        recent = (list(range(end - h, end)) + slots)[-h:]
        conv_src = torch.tensor(recent, device=self.device)
        for bank in a.TC.values():
            bank[:, end - h : end].copy_(bank.index_select(1, conv_src))
        self.prefix_length += len(ids)
        self.release(ids)


class TreeEngine:
    def __init__(self, lanes, cap, graphs=True):
        target = TARGET
        cfg, w = load_raw(str(target), device="cuda:0", experts="marlin", passes=3)
        marlin = [l["marlin"] for l in w["layers"]]
        del w
        self.net = Model.from_pretrained(target, device="cuda:0", experts="packed")
        self.net.marlin = marlin
        self.history = self.net.config.sconv_kernel_size - 1
        self.stride = 384 + self.history
        self.a = Arena(
            self.net,
            {1, 2, 3},
            loops=3,
            use_cuda_graph=graphs,
            row_kernels=True,
            max_len=cap,
            max_nodes=lanes * self.stride,
            prefix_rows=lanes * cap,
            feature_layers=(2, 7, 12, 17, 22),
        )
        self.a.reset()
        self.dr = ContextDFlashAdapter.from_export(
            DRAFT,
            embed=self.net.embed_tokens,
            lm_head=lambda x: torch.nn.functional.linear(
                x.to(torch.bfloat16), self.net.checkpoint.unembedding
            ),
            max_len=cap,
            device="cuda:0",
            dtype=torch.bfloat16,
            use_native_ops=False,
            use_cuda_graph=False,
        )
        from .leaves import TreeDraft

        self.fast = TreeDraft(self, lanes, cap)

    def prefill(self, ids, transfer=False):
        a = self.a

        def store(x):
            y = x.detach()
            return y.cpu() if transfer else y

        planes = {}

        def sink(layer, index, p):
            plane = a.base[layer] + (0 if layer < a.core.start else index - 1)
            planes[plane] = (
                p.first,
                store(p.keys.to(torch.bfloat16)),
                store(p.values.to(torch.bfloat16)),
                {s: store(v.to(torch.bfloat16)) for s, v in p.conv.items()},
            )

        visits = [l if l < a.core.start else l + 2 * len(a.core) for l in a.feature_layers]
        ids_t = torch.tensor(ids, device=a.device)
        hidden, features = self.net.prefill(
            ids_t, num_passes=3, depths=(1, 2, 3), taps=visits, plane_sink=sink
        )
        assert len(planes) == a.planes
        return dict(
            size=len(ids),
            planes=planes,
            last=store(hidden[-1:]),
            features=store(torch.cat([features[i] for i in visits], -1)),
        )

    def install(self, lane_id, packet):
        lane = Lane(self, lane_id, packet)
        start = int(lane.fixed[0])
        start + packet["size"]
        a = self.a
        for g, (first, key, value, conv) in packet.pop("planes").items():
            sl = slice(start + first, start + first + len(key))
            a.TK[g, sl].copy_(key)
            a.TV[g, sl].copy_(value)
            for s, x in conv.items():
                n = min(len(x), packet["size"], self.history)
                if n:
                    a.TC[s][g, lane.history_end - n : lane.history_end].copy_(x[-n:])
        dr = self.dr
        shape = (dr.num_layers, lane.max_len, dr.num_kv_heads, dr.head_dim)
        lane.draft_kv = [torch.empty(shape, dtype=dr.dtype, device=dr.device) for _ in range(2)]
        n = lane.prefix_length
        kv = dr._project_context_forward(packet["features"].to(dr.device), dr.positions[:n])
        for cache, x in zip(lane.draft_kv, kv):
            cache[:, :n].copy_(x)
        lane.draft_length = n
        self.fast.init_lane(lane, packet["features"])
        return lane
