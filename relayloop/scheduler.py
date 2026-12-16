"""Conditional handoff with mask-safe refills and opportunistic final-pass pruning."""

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import torch

from .config import clipped, eos_ids
from .graphs import Stage
from .prefill import forward, migrate
from .replica import Node
from .transport import Wire, move, promote

EOS = eos_ids()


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
            ranges = {
                "one": (0, c.ce),
                "two": (c.ce, c.ncore),
                "shallow": (c.coda_visit(c.ce, 1), c.L - c.ce),
                "deep": (c.ce + c.ncore, c.ncore + c.L - c.ce),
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
                    anchor, chunks = forward(home.e, home.fx, ids, r, 1)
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
            visits = list(range(len(c.visits()))) + [c.coda_visit(l, 1) for l in range(c.ce, c.L)]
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

    def bench(self, rows, limit):
        """Race Loop 1 against final verification, only switching on an early producer."""
        e = self
        n = e.n
        full_tokens = 0
        full_seconds = 0.0
        allrows = tuple(range(n))
        pos = [0] * n
        last = [0] * n
        records = []
        reqs = {}
        live = set()
        s = ()
        step = 0
        new_job = 0
        boot = True
        i = 0
        stayed = False

        while live or new_job < len(rows):
            jobs = list(zip(sorted(set(allrows) - live), rows[new_job:]))
            if jobs:
                slots = [r for r, _ in jobs]
                if step:
                    e.invalidate_old_owners(slots)
                anchors, homes = e.admit(jobs)
                for r, row in jobs:
                    last[r] = anchors[r]
                    pos[r] = len(row["ids"])
                    rec = dict(id=row["id"], tokens=[last[r]])
                    records.append(rec)
                    reqs[r] = rec
                live.update(r for r in slots if last[r] not in EOS and limit > 1)
                new_job += len(jobs)
                if not live or (len(live) < n and new_job < len(rows)):
                    continue
            # All live requests count, including slots rebuilding a missed lookahead.
            start = perf_counter()
            count = 0
            if boot:
                stayed = False
                s = tuple(sorted(live))
                first = e.nodes[i]
                with torch.cuda.device(i):
                    first.gd.p.copy_(torch.tensor(pos))
                    first.gd.bonus.copy_(torch.tensor(last))
                    first.gd.span_n.zero_()
                    first.graphs["draft"]()
                    first.graphs["first"]()
                    e.wires[i]["one"].publish(first.ones)
                    first.graphs["second"]()
                    e.wires[i]["two"].publish(first.ones)
            j = 1 - i
            f, d = e.nodes[i], e.nodes[j]
            wf, wd = e.wires[i], e.wires[j]

            # A retained validator will publish into THE SAME directional deep packet.
            # Register the previous packet's consumption first; never wait for this tick's verdict.
            if stayed:
                with torch.cuda.device(j):
                    d.valid.fill_(8)
                    wf["deep"].install()
            with torch.cuda.device(i):
                f.select(s)
                f.valid.fill_(8)
                if not boot:
                    wf["deep"].protect_source()
                    if stayed:
                        # First pass is coming from d. Also mirror its prior shallow state for a later swap.
                        wf["two"].protect_source()
                        wf["one"].protect_source()
                        install_new(f, wd["one"])
                        if s:
                            f.graphs["narrow", len(s)]()
                            wf["two"].publish(f.static[s][1])
                        wd["shallow"].install()
                    else:
                        wd["deep"].install()
                f.entry.record()
            with torch.cuda.device(j):
                d.select(s)
                wd["shallow"].protect_source()

                if stayed:
                    wd["one"].protect_source()
                    d.keep()
                else:
                    if not boot:
                        wf["shallow"].install()
                    wf["one"].install()

                d.cpu[0] = pos
                d.cpu[1] = last
                d.gd.p.copy_(d.host_args[0], non_blocking=True)
                d.gd.bonus.copy_(d.host_args[1], non_blocking=True)
                if s:
                    d.graphs["shallow", len(s)]()
                else:
                    d.gd.span_n.zero_()
                d.read_pred()
                wd["shallow"].publish(d.static[s][1])
                d.graphs["draft"]()
                for channel in ("one", "two", "deep"):
                    wd[channel].protect_source()
                d.graphs["first"]()
                d.first_done.record()
                wd["one"].publish(d.ones)
                if s:
                    wf["two"].install()
            with torch.cuda.device(i):
                widths, _, _, _ = prune(f, d, s)
                commit_f(f, wf, s)
            # Never launch the speculative second pass before resolving the actual race.
            swap = bool(s) and not first_wins(f.f_done, d.first_done)
            if swap:
                with torch.cuda.device(j):
                    d.graphs["second"]()
                    wd["two"].publish(d.ones)
            f.f_done.synchronize()
            d.p_done.synchronize()
            got = f.host_final.tolist()
            pred = d.host_pred.tolist()
            done = set()
            hits = set()
            for r in s:
                ids = got[0][r]
                answer = got[1][r]
                assert ids[0] == last[r], (step, r, ids[0], last[r])
                w = widths[r]
                idx = next((p for p in range(w - 1) if ids[p + 1] != answer[p]), w - 1)
                anchor = answer[idx]
                rec = reqs[r]
                commit = clipped(ids[1 : idx + 1] + [anchor], limit - len(rec["tokens"]), EOS)
                rec["tokens"].extend(commit)
                count += len(commit)
                pos[r] += idx + 1
                last[r] = anchor
                if pred[r] == [idx, anchor]:
                    hits.add(r)
                if len(rec["tokens"]) == limit or commit[-1] in EOS:
                    done.add(r)
            following = tuple(sorted((hits | (live - set(s))) - done))
            if done:
                drain()
            if len(live) == n:
                full_seconds += perf_counter() - start
                full_tokens += count
            s = following
            live -= done
            step += 1
            boot = not live
            stayed = not swap
            if swap:
                i = j
        drain()
        return dict(requests=records, full_tokens=full_tokens, full_seconds=full_seconds)


def stay_second(n, ix):
    # Same visit id and shadow semantics as the wide graph, but skip rejected proposals.
    states = n.e.core_multi(n.mine.states(ix, 1, True))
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
    promote(n.e, n.mine.pos, n.mask, n.e.c.ce)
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
