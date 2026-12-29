"""Conditional handoff with mask-safe refills and opportunistic final-pass pruning."""

from concurrent.futures import ThreadPoolExecutor

import torch

from .config import R, S
from .graphs import Stage
from .prefill import forward, migrate
from .replica import Node
from .transport import Wire, move, promote


def drain():
    for d in (0, 1):
        torch.cuda.synchronize(d)


class RelayLoop:
    def __init__(self, capacity, width):
        self.n = width
        self.nodes = []
        for d in (0, 1):
            with torch.cuda.device(d):
                self.nodes.append(Node(d, self.n, capacity))
        for node in self.nodes:
            with torch.cuda.device(node.dev):
                node.prepare()
        self.wires = []
        for d in (0, 1):
            node, peer = self.nodes[d], self.nodes[1 - d]
            c = node.e.c
            cut = c.cs + S * c.ncore
            ranges = {
                "one": (0, cut),
                "two": (cut, c.ncore),
                "shallow": (c.coda_visit(c.ce, S), c.L - c.ce),
                "deep": (cut + c.ncore, (R - S - 1) * c.ncore + c.L - c.ce),
            }
            self.wires.append({key: Wire(node, peer, key, *span) for key, span in ranges.items()})
        drain()
        prepare_roles(self)

    def admit(self, jobs):
        def forward_group(d, group):
            home = self.nodes[d]
            with torch.inference_mode(), torch.cuda.device(d):
                out = []
                for r, row in group:
                    ids = torch.tensor(row["ids"], device=d)
                    anchor, chunks = forward(home.e, home.fx, ids, r, S)
                    out.append((r, len(ids), int(anchor), chunks))
                torch.cuda.synchronize(d)
                return out

        groups = [jobs[::2], jobs[1::2]]
        with ThreadPoolExecutor(2) as pool:
            futures = [
                (d, pool.submit(forward_group, d, group)) for d, group in enumerate(groups) if group
            ]
            prepared = [(d, work.result()) for d, work in futures]
        anchors = {}
        for d, items in prepared:
            home, peer = self.nodes[d], self.nodes[1 - d]
            c = home.e.c
            visits = list(range(len(c.visits()))) + [c.coda_visit(l, S) for l in range(c.ce, c.L)]
            for r, length, anchor, chunks in items:
                migrate(home.e, peer.e, visits, r, r, length, True)
                for node in self.nodes:
                    with torch.cuda.device(node.dev):
                        start = 0
                        for feat, n in chunks:
                            pos = torch.arange(start, start + len(feat), device=node.dev)
                            node.ctx.write_req(feat.to(node.dev), pos, r)
                            start += n
                        assert start == length
                anchors[r] = anchor
        drain()
        return anchors, [len(g) for g in groups]

    def invalidate_old_owners(self, slots):
        # The prior tick has drained before refill. Deep/shallow packets retain the
        # sender mask. New owners must never receive their predecessors' updates.
        for channels in self.wires:
            for name in ("deep", "shallow"):
                wire = channels[name]
                with torch.cuda.device(wire.dst.dev):
                    wire.recv["mask"][slots] = False


def stay_second(n, ix):
    # Same visit id and shadow semantics as the wide graph, but skip rejected proposals.
    states = n.e.core_multi(n.mine.states(ix, S, True))
    for j, key in enumerate(("h", 1, 2)):
        values = torch.stack([s[key] if j == 0 else s["blocks"][key] for s in states])
        n.mine.second[j].index_copy_(0, ix, values)


def receive_first(n, w):
    # Put the new block into the validator's speculative arena, just as a local first pass would.
    pkt = w.recv
    move(n.e, pkt["cache"], pkt["pos"], n.mask, w.first, w.count, True, True)
    n.mine.pos.copy_(pkt["pos"])
    n.mine.ids.copy_(pkt["ids"])
    n.mine.fp.copy_(pkt["hidden"])


def keep_local(n):
    # The producer already owns this first pass. Promote only rows still on the accepted path.
    promote(n.e, n.mine.pos, n.mask, n.e.c.cs + S * n.e.c.ncore)
    for field in ("ids", "pos", "fp"):
        getattr(n.peer, field).copy_(getattr(n.mine, field))


def prepare_roles(e):
    from .pruning import Compact

    for n in e.nodes:
        with torch.cuda.device(n.dev):
            n.first_done = torch.cuda.Event()
            n.entry = torch.cuda.Event()
            n.core_end = torch.cuda.Event()
            n.host_args = torch.empty((2, n.n), dtype=torch.long, pin_memory=True)
            n.cpu = n.host_args.numpy()
            incoming = e.wires[1 - n.dev]["one"]
            n.take = Stage(lambda: receive_first(n, incoming))
            n.keep = Stage(lambda: keep_local(n))
            for w, ix in n.index.items():
                if w == n.n:
                    n.graphs["narrow", w] = n.graphs["second"]
                else:
                    n.graphs["narrow", w] = Stage(lambda ix=ix: stay_second(n, ix))
            n.compact = Compact(n)
            n.compact.prepare()
            n.valid.fill_(8)
    drain()


def first_wins(a, b):
    # If both are already host-visible, prefer the first argument. No stream-wide wait.
    while True:
        if a.query():
            return True
        if b.query():
            return False


def install_new(n, w):
    st = torch.cuda.current_stream(n.dev)
    st.wait_event(w.published)
    n.take()
    w.consumed = st.record_event()


def commit_f(n, wire, s):
    n.read_final()
    wire["deep"].publish(n.static[s][1])
    n.graphs["context"]()
    n.graphs["promote"]()


def prune(f, d, s):
    # The race is between the host-visible shallow cut and the GPU stage boundary.
    if not s:
        return [0] * f.n, 0, 0, "empty"
    pk = f.compact
    dense = len(s) * 8
    q = 8
    if first_wins(d.p_done, f.entry):
        widths, k = pk.select(s, d.host_pred[:, 0].tolist(), q)
        if k < dense:
            pk.graph["both", k]()
            return widths, k, k, "both"
        f.graphs["final", len(s)]()
        return [8] * f.n, dense, dense, "full"
    widths, k = pk.select(s, None, 8)
    pk.graph["core", k]()
    f.core_end.record()
    route = "full"
    if first_wins(d.p_done, f.core_end):
        pred = d.host_pred[:, 0].tolist()
        # If the cut fits the same physical bucket, keep all logits and acceptance length.
        if sum(min(8, pred[r] + 3) for r in s) <= dense - q:
            widths, k = pk.select(s, pred, q)
            route = "tail"
    pk.graph["tail", k]()
    return widths, dense, k, route
