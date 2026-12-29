"""State handoff and shadow KV promotion for the split pipeline."""

import torch
import triton
import triton.language as tl

from .graphs import Graph


def pack_bank(bank, sides, taps, pre):
    # Use identical field order on both devices. Core-only taps stay local to B.
    integers = [(bank.side, k) for k in ("ids", "pos")]
    floats = [(bank.side, k) for k in ("preh", "preb", "h1", "b1", "b2")] + [(bank.tap, k) for k in pre]
    local = [(bank.tap, k) for k in bank.tap if k not in pre]
    groups = []
    for entries in (integers, floats, local):
        if not entries:
            groups.append(None)
            continue
        first = entries[0][0][entries[0][1]]
        flat = first.new_empty(sum(mapping[key].numel() for mapping, key in entries))
        offset = 0
        for mapping, key in entries:
            old = mapping[key]
            view = flat.narrow(0, offset, old.numel()).view_as(old)
            view.copy_(old)
            mapping[key] = view
            offset += old.numel()
        groups.append(flat)
    for i, (side, features) in enumerate(zip(sides, taps)):
        for key, value in bank.side.items():
            setattr(side, key, value[i])
        for key, value in bank.tap.items():
            features[key] = value[i]
    return groups


@triton.jit
def _promote(
    buf,
    positions,
    mask,
    ROW: tl.constexpr,
    K: tl.constexpr,
    T: tl.constexpr,
    NV: tl.constexpr,
    MAIN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    lane = tl.program_id(2)
    if tl.load(mask + lane):
        visit_row = tl.program_id(1)
        visit = visit_row // K
        pos = tl.load(positions + lane * K + visit_row % K)
        col = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        dst = ((lane * NV + visit) * T + pos % T).to(tl.int64) * ROW + col
        values = tl.load(buf + dst + MAIN * T * ROW, mask=col < ROW, other=0)
        tl.store(buf + dst, values, mask=col < ROW)


def promote(engine, positions, mask, visits):
    lanes, k = positions.shape
    for buf in (engine.K, engine.V, engine.kpre, engine.vpre, engine.apre, engine.mpre):
        assert buf.is_contiguous()
        row = buf.stride(1)
        _promote[(triton.cdiv(row, 512), visits * k, lanes)](
            buf, positions, mask, row, k, buf.shape[1], engine.nv_req, engine.nv_main, 512
        )


"""Publish independent stage deltas on communication streams. All main writes are mask-guarded."""


@triton.jit
def _delta(
    buf,
    packet,
    pos,
    mask,
    VIS: tl.constexpr,
    FIRST: tl.constexpr,
    K: tl.constexpr,
    T: tl.constexpr,
    NV: tl.constexpr,
    EXTRA: tl.constexpr,
    DIM: tl.constexpr,
    TOTAL: tl.constexpr,
    START: tl.constexpr,
    STORE: tl.constexpr,
    TILE: tl.constexpr,
):
    lane = tl.program_id(2)
    if tl.load(mask + lane):
        vr = tl.program_id(1)
        visit = vr // K
        p = tl.load(pos + lane * K + vr % K)
        col = tl.program_id(0) * TILE + tl.arange(0, TILE)
        index = ((lane * NV + FIRST + visit + EXTRA) * T + p % T).to(tl.int64) * DIM + col
        wire = ((lane * VIS * K + vr) * TOTAL + START).to(tl.int64) + col
        if STORE:
            tl.store(buf + index, tl.load(packet + wire, mask=col < DIM, other=0), mask=col < DIM)
        else:
            tl.store(packet + wire, tl.load(buf + index, mask=col < DIM, other=0), mask=col < DIM)


def move(eng, packet, pos, mask, first, count, shadow, receive):
    offset = 0
    for name in ("K", "V", "kpre", "vpre", "apre", "mpre"):
        buf = getattr(eng, name)
        dim = buf.stride(1)
        _delta[(triton.cdiv(dim, 512), count * pos.shape[1], pos.shape[0])](
            buf,
            packet,
            pos,
            mask,
            count,
            first,
            pos.shape[1],
            buf.shape[1],
            eng.nv_req,
            eng.nv_main if shadow else 0,
            dim,
            packet.shape[-1],
            offset,
            receive,
            512,
        )
        offset += dim


class Wire:
    def __init__(self, src, dst, key, first, count):
        self.src, self.dst, self.key = src, dst, key
        self.first, self.count = first, count
        self.nbytes = 0
        self.buffers = []
        for node in (src, dst):
            with torch.cuda.device(node.dev):
                dims = sum(
                    getattr(node.e, n).stride(1) for n in ("K", "V", "kpre", "vpre", "apre", "mpre")
                )
                buf = {
                    "cache": torch.empty(
                        (node.n, count, 8, dims), device=node.dev, dtype=torch.bfloat16
                    ),
                    "pos": node.mine.pos.clone(),
                    "mask": node.mask.clone(),
                }
                if key == "one":
                    buf.update(ids=node.mine.ids.clone(), hidden=node.mine.fp.clone())
                if key == "deep":
                    buf["feat"] = node.feat.clone()
                self.buffers.append(buf)
        self.sent, self.recv = self.buffers
        self.nbytes = sum(x.numel() * x.element_size() for x in self.sent.values())
        self.tx = torch.cuda.Stream(device=src.dev)
        self.rx = torch.cuda.Stream(device=dst.dev)
        self.published = None
        self.consumed = None
        self.packed = None
        with torch.cuda.device(src.dev):
            self.pack_graph = Graph(self.pack)
        with torch.cuda.device(dst.dev):
            self.apply_graph = Graph(self.apply)

    def pack(self):
        n, key, b = self.src, self.key, self.sent
        block = n.peer if key == "shallow" else n.mine
        b["pos"].copy_(block.pos)
        if key == "one":
            b["ids"].copy_(block.ids)
            b["hidden"].copy_(block.fp)
        if key == "deep":
            b["feat"].copy_(n.feat)
        move(n.e, b["cache"], b["pos"], b["mask"], self.first, self.count, key in ("one", "two"), False)

    def apply(self):
        n, b, key = self.dst, self.recv, self.key
        mask = n.mask if key in ("one", "two") else b["mask"]
        move(n.e, b["cache"], b["pos"], mask, self.first, self.count, False, True)
        if key == "one":
            n.peer.pos.copy_(b["pos"])
            n.peer.ids.copy_(b["ids"])
            n.peer.fp.copy_(b["hidden"])
        if key == "deep":
            n.write_context(b["feat"], b["pos"], b["mask"])

    def publish(self, mask):
        # Both peer-copy streams are explicit. Neither compute stream waits on the DMA.
        current = torch.cuda.current_stream(self.src.dev)
        self.tx.wait_stream(current)
        if self.published is not None:
            self.tx.wait_event(self.published)
        if self.consumed is not None:
            self.rx.wait_event(self.consumed)
        with torch.cuda.stream(self.tx):
            self.sent["mask"].copy_(mask)
            self.pack_graph()
            self.packed = self.tx.record_event()
            with torch.cuda.stream(self.rx):
                for k, t in self.sent.items():
                    self.recv[k].copy_(t, non_blocking=True)
                self.published = self.rx.record_event()

    def install(self):
        stream = torch.cuda.current_stream(self.dst.dev)
        stream.wait_event(self.published)
        self.apply_graph()
        self.consumed = stream.record_event()

    def protect_source(self):
        if self.packed is not None:
            torch.cuda.current_stream(self.src.dev).wait_event(self.packed)
