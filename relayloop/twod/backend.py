from types import SimpleNamespace

import numpy as np
import torch

from ..config import DRAFT, TARGET, R, S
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

    def __init__(self, *args, prefix_rows=0, **kwargs):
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
                    conv_slot = self.address[addr]
                    line[5 + j], line[5 + hist + j] = 1, conv_slot
                    line[offset + 2 * width + j] = row_of.get((addr, node.depth), -1)
                else:
                    line[5 + 2 * hist + j] = hist + pos
        if phase == "coda":
            mat[:nn, 2] = self.planes_by_depth[mat[:nn, 4]]
        return mat, width

    def prefix_storage(self, lanes, cap):
        # Leave the padding slot at self.slots. Only KV needs an address per
        # committed token. A committed token will never run a core pass again.
        # GraphRunner.reset() zeroes its own sliding-window origin. Our
        # prefix banks must stay beyond all candidate slots and padding.
        self.prefix_base = self.slots + 1
        self.hist = self.config.sconv_kernel_size - 1
        self.ring = 64
        assert 0 < self.hist < self.ring - 8
        self.cap = cap

        def extend(bank, width):
            return bank.new_zeros(bank.shape[0], self.prefix_base + lanes * width, *bank.shape[2:])

        self.TK = extend(self.TK, cap)
        self.TV = extend(self.TV, cap)
        for k in self.TC:
            self.TC[k] = extend(self.TC[k], self.ring)
        self.address = np.arange(self.prefix_base + lanes * cap, dtype=np.int64)
        for i in range(lanes):
            p = self.start(i)
            self.address[p : p + cap] = self.prefix_base + i * self.ring + np.arange(cap) % self.ring

    def start(self, i):
        return self.prefix_base + i * self.cap

    def store(self, packet, i):
        start = self.start(i)
        end = start + packet["size"]
        for g, (first, key, value, conv) in packet.pop("planes").items():
            sl = slice(start + first, start + first + len(key))
            self.TK[g, sl].copy_(key)
            self.TV[g, sl].copy_(value)
            for s, x in conv.items():
                n = min(len(x), packet["size"], self.hist)
                if not n:
                    continue
                # History may wrap at a ring boundary.
                lo = self.address[end - n]
                k = min(n, self.ring - (end - n - start) % self.ring)
                self.TC[s][g, lo : lo + k].copy_(x[-n:][:k])
                if k < n:
                    lo = self.address[end - n + k]
                    self.TC[s][g, lo : lo + (n - k)].copy_(x[-(n - k) :])


class Lane:
    R = R
    readout_depths = {S, S + 1, R}
    keeps_node_state = fused_readout = True

    def __init__(self, backend, index, packet):
        self.backend, self.index, self.device = backend, index, backend.net.device
        self.max_len = backend.a.max_len
        self.fixed = backend.a.start(index) + np.arange(self.max_len, dtype=np.int64)
        self.free = list(range(index * backend.stride, (index + 1) * backend.stride))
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
        return [a.feat[a.depth_list.index(d), [self.nodes[i].slot for i in ids]] for d, ids in spans]

    def commit(self, ids, features=None):
        # R is the last of exactly three depth planes.
        assert self.backend.a.depth_list == [S, S + 1, R]
        a = self.backend.a
        src = torch.tensor([self.nodes[i].slot for i in ids], device=self.device)
        start = a.start(self.index) + self.prefix_length
        stop = start + len(ids)
        assert stop <= a.start(self.index) + self.max_len and len(ids) <= a.ring
        if features is not None:
            features.copy_(a.feat[-1].index_select(0, src))
        for bank in (a.TK, a.TV):
            bank[:, start:stop].copy_(bank.index_select(1, src))
        lo = a.address[start]
        k = min(len(ids), a.ring - self.prefix_length % a.ring)
        for bank in a.TC.values():
            x = bank.index_select(1, src)
            bank[:, lo : lo + k].copy_(x[:, :k])
            if k < len(ids):
                dest = a.address[start + k]
                bank[:, dest : dest + len(ids) - k].copy_(x[:, k:])
        self.prefix_length += len(ids)
        self.release(ids)


class Engine:
    def __init__(self, lanes, cap, graphs=True, spec=False):
        target = TARGET
        cfg, w = load_raw(str(target), device="cuda:0", experts="marlin", passes=R)
        marlin = [l["marlin"] for l in w["layers"]]
        del w
        self.net = Model.from_pretrained(target, device="cuda:0", experts="packed")
        self.net.marlin = marlin
        self.stride = 32 if spec else 384
        depths = {1, 2, R} if spec else Lane.readout_depths
        self.a = Arena(
            self.net,
            depths,
            loops=R,
            use_cuda_graph=graphs,
            row_kernels=True,
            max_len=cap,
            max_nodes=lanes * self.stride,
            feature_layers=(2, 7, 12, 17, 22),
        )
        self.a.prefix_storage(lanes, cap)
        self.a.reset()
        a = self.a
        assert a.start(0) == a.slots + 1 and a.start(lanes) == a.TK.size(1)
        assert a.R == R and a.depth_list == sorted(depths)
        a.planes_by_depth = np.array(
            [a.depth_list.index(d) if d in depths else -1 for d in range(1, R + 1)]
        )
        if spec:
            return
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
            plane = a.base[layer] + (
                0
                if layer < a.core.start
                else index - 1
                if layer < a.core.stop
                else a.depth_list.index(index)
            )
            planes[plane] = (
                p.first,
                store(p.keys.to(torch.bfloat16)),
                store(p.values.to(torch.bfloat16)),
                {s: store(v.to(torch.bfloat16)) for s, v in p.conv.items()},
            )

        visits = [l if l < a.core.start else l + (R - 1) * len(a.core) for l in a.feature_layers]
        ids_t = torch.tensor(ids, device=a.device)
        hidden, features = self.net.prefill(
            ids_t, num_passes=R, depths=tuple(a.depth_list), taps=visits, plane_sink=sink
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
        self.a.store(packet, lane_id)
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


class SpecNet(Engine):
    R = R
    eos = (200006,)

    def __init__(self, lanes, cap):
        super().__init__(lanes, cap, spec=True)
        self.cap = cap
        self.staging = {}
        h = self.a.config.sconv_kernel_size - 1
        offset = 5 + 3 * h
        for rows in gr.ROW_BUCKETS:
            if rows > gr._bucket(12 * lanes, gr.ROW_BUCKETS):
                continue
            meta = np.zeros((rows, offset + 2 * self.a.max_len + h), dtype=np.int64)
            meta[:, 0] = self.a.slots
            meta[:, 3] = gr.FLAG_PADDING
            meta[:, offset : offset + self.a.max_len] = self.a.slots
            meta[:, offset + self.a.max_len] = 1
            meta[:, offset + 2 * self.a.max_len :] = -1
            for phase, later in (("prelude", False), ("core", False), ("core", True), ("coda", False)):
                mult = (
                    5
                    if phase == "prelude"
                    else 1
                    if phase == "core" and not later
                    else 9
                    if phase == "coda"
                    else 12
                )
                if rows > gr._bucket(mult * lanes, gr.ROW_BUCKETS):
                    continue
                self.a._run(phase, self.a.max_len, later, meta, self.a.max_len)
        torch.cuda.synchronize()

    def initial(self, i, ids, transfer=False, pkt=None):
        packet = self.prefill(ids, transfer) if pkt is None else pkt
        packet.pop("features", None)
        if transfer:
            return packet
        a = self.a
        a.store(packet, i)
        return a.logits(packet["last"].to(a.device)).argmax().item()

    def space(self, i):
        start = i * self.stride
        return self.a.start(i) + np.arange(self.cap), list(range(start, start + 30))

    def commit(self, moves):
        a = self.a
        src, dst, tc = torch.tensor(
            [(s, a.start(i) + p, a.address[a.start(i) + p]) for i, s, p in moves], device=a.device
        ).T
        for bank in (a.TK, a.TV):
            bank.index_copy_(1, dst, bank.index_select(1, src))
        for bank in a.TC.values():
            bank.index_copy_(1, tc, bank.index_select(1, src))

    def forward_rows(self, group, readouts):
        fresh = [r for r in group if not r[1].depth]
        for phase, rows in (("prelude", fresh), ("core", group), ("coda", readouts)):
            if not rows:
                continue
            mat, width = self.a.metadata(rows, phase)
            later = phase == "core" and any(z.depth for _, z in rows)
            key = (phase, len(mat), width, self.cap, later)
            entry = self.a._graphs[key]
            # Each phase has its own pinned staging buffer. Argmax readback fences its reuse.
            if key not in self.staging:
                self.staging[key] = torch.empty(mat.shape, dtype=torch.long, pin_memory=True)
            buf = self.staging[key]
            np.copyto(buf.numpy(), mat)
            entry["meta"].copy_(buf, non_blocking=True)
            entry["graph"].replay()
            out = entry["out"]
        return out[1][: len(readouts)].tolist()


def step(engine, sessions):
    # Stage 2b keeps its upstream freeze, fork and commit transitions.
    pending = [s for s in sessions if s.event[0] == "draft"]
    if pending:
        requests = [(s.lane, req) for s in pending for req in s.event[1]]
        result = engine.fast.draw(engine, requests)
        off = 0
        for s in pending:
            n = len(s.event[1])
            s.advance(result[off : off + n])
            off += n
    assert all(s.event[0] == "target" for s in sessions)
    group = []
    indices = []
    read = []
    for s in sessions:
        _, ids, loops = s.event
        current = [(s.lane, s.lane.nodes[i]) for i in ids]
        assert list(loops) == [n.depth for _, n in current]
        which = [i for i, d in enumerate(loops) if d + 1 in Lane.readout_depths]
        indices.append(which)
        read.extend(current[i] for i in which)
        group.extend(current)
    a = engine.a
    for phase, rows in [
        ("prelude", [p for p in group if not p[1].depth]),
        ("core", group),
        ("coda", read),
    ]:
        if rows:
            mat, width = a.metadata(rows, phase)
            out = a._run(phase, a.max_len, phase == "core" and any(n.depth for _, n in rows), mat, width)
    pred = out[1][: len(read)].cpu() if read else torch.empty(0, dtype=torch.long)
    for _, n in group:
        n.depth += 1
    off = 0
    for s, which in zip(sessions, indices):
        s.advance((which, pred[off : off + len(which)], None))
        off += len(which)
