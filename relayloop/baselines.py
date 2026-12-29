"""One greedy worker per DP rank. Finished requests are replaced between decode ticks."""

import os
import traceback
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from .config import eos_ids, stats


class Engine:
    def __init__(self, c, uuids, cap, method):
        self.c = c
        self.method = method
        n = len(uuids)
        self.lanes = c // n
        self.storage = TemporaryDirectory(prefix="relayloop-")
        mp = get_context("spawn")
        self.stop = mp.Event()
        self.procs = []
        self.ch = []
        try:
            for rank in range(n):
                parent, child = mp.Pipe()
                p = mp.Process(
                    target=serve,
                    args=(rank, uuids, self.lanes, cap, method, child, self.stop, self.storage.name),
                )
                p.start()
                child.close()
                self.procs.append(p)
                self.ch.append(parent)
            for conn in self.ch:
                self.recv(conn)
        except BaseException:
            self.close()
            raise

    def recv(self, ch):
        if not ch.poll(3600):
            raise TimeoutError("rank response")
        result = ch.recv()
        if isinstance(result, dict) and "error" in result:
            raise RuntimeError(result["error"])
        return result

    def both(self, op, args):
        for ch, arg in zip(self.ch, args):
            ch.send((op, arg))
        return [self.recv(ch) for ch in self.ch]

    def close(self):
        for ch in self.ch:
            try:
                ch.send(None)
            except (OSError, EOFError):
                pass
        for p in self.procs:
            p.join(5)
            if p.is_alive():
                p.terminate()
                p.join()
        self.storage.cleanup()

    def bench(self, rows, limit):
        outputs = {}
        at = 0
        live = set()
        lengths = {}
        if not getattr(self, "warmed", False):
            seed = rows[0]["ids"]
            for n in (64, 128, 192, 256):
                pad = (seed * ((n + len(seed) - 1) // len(seed)))[:n]
                self.both("prefill", [([(0, dict(id="warm", ids=pad))], 1)] * len(self.ch))
            self.warmed = True
        full_tokens = 0
        full_seconds = 0.0
        start = perf_counter()
        while live or at < len(rows):
            jobs = list(zip(sorted(set(range(self.c)) - live), rows[at:]))
            if jobs:
                at += len(jobs)
                live.update(s for s, j in jobs)
                groups = [
                    [(s % self.lanes, j) for s, j in jobs if s // self.lanes == r]
                    for r in range(len(self.ch))
                ]
                installs = [[] for _ in self.ch]
                if len(self.ch) == 2 and len(jobs) > 1:
                    donor = int(len(groups[1]) > len(groups[0]))
                    peer = 1 - donor
                    while len(groups[donor]) - len(groups[peer]) > 1:
                        r, j = groups[donor].pop()
                        installs[donor].append((r, j))
                        groups[peer].append((r + self.lanes, j))
                immediate = self.both("prefill", [(g, limit) for g in groups])
                if any(installs):
                    for old, new in zip(immediate, self.both("install", [(g, limit) for g in installs])):
                        old.update(new)
                for rank, done in enumerate(immediate):
                    for r, (key, size, tok) in done.items():
                        live.remove(rank * self.lanes + r)
                        lengths[key] = size
                        if os.environ.get("RELAYLOOP_SAVE_TOKENS") == "1":
                            outputs[key] = [tok]
                if len(live) < self.c and at < len(rows):
                    continue
            if not live:
                continue
            self.stop.clear()
            replies = self.both("decode", [None] * len(self.ch))
            # Ranks decode concurrently until a slot finishes. Count one wall interval
            # and all committed tokens, including the final step before a refill.
            if len(live) == self.c:
                full_tokens += sum(r["tokens"] for r in replies)
                full_seconds += max(r["end"] for r in replies) - min(r["start"] for r in replies)
            for rank, reply in enumerate(replies):
                outputs.update(reply["outputs"])
                for r, (key, size) in reply["done"].items():
                    live.remove(rank * self.lanes + r)
                    lengths[key] = size
            assert any(a["done"] for a in replies)
        wall = perf_counter() - start
        assert len(lengths) == len(rows)
        result = stats(sum(lengths.values()), wall, full_tokens, full_seconds)
        if outputs:
            result["outputs"] = outputs
        return result


def serve(rank, uuids, lanes, cap, method, pipe, stop, storage):
    import os

    capture = os.environ.get("RELAYLOOP_SAVE_TOKENS") == "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = uuids[rank]
    try:
        import copy

        import torch

        from .config import R, S, configure
        from .loopspec import Tree
        from .loopspec import step as advance

        configure()
        with torch.inference_mode():
            torch.cuda.set_device(0)
            spec = method == "loopspec"
            if R == 4:
                if spec:
                    from .dory.loopspec import Dory

                    engine = Dory(lanes)
                else:
                    from .dory.forest import Forest

                    engine = Forest(0, lanes)
                    engine.warm("2dsd" + str(S))
                    engine.prep_prefill((S, S + 1, 4), True)
            else:
                from .twod import Session
                from .twod.backend import Engine as TreeEngine
                from .twod.backend import SpecNet, step

                engine = (SpecNet if spec else TreeEngine)(lanes, cap)
                if not spec:
                    engine.a.warm(lanes)
            eos = eos_ids()
            active = {}
            scratch = None
            torch.cuda.synchronize()
            pipe.send(True)
            while True:
                msg = pipe.recv()
                if msg is None:
                    return
                op, args = msg
                if op in ("prefill", "install"):
                    jobs, limit = args
                    immediate = {}
                    for i, row in jobs:
                        ids = row["ids"]
                        p = len(ids)
                        if i >= lanes:
                            if spec:
                                pkt = engine.initial(0, ids, transfer=True)
                            elif R != 4:
                                pkt = engine.prefill(ids, transfer=True)
                            else:
                                if scratch is None:
                                    scratch = copy.copy(engine)
                                    if hasattr(scratch, "pref_ids"):
                                        del scratch.pref_ids
                                    scratch.kv = engine.kv.new_empty(120, 2, cap, 4, 256)
                                    scratch.dkv = engine.dkv.new_empty(
                                        2, engine.dr.num_layers, cap, 4, 256
                                    )
                                _, out = scratch.prompt(0, ids, (S, S + 1, 4), True)
                                pkt = dict(
                                    kv=scratch.kv[:, :, :p].contiguous().cpu(),
                                    dkv=scratch.dkv[:, :, :p].contiguous().cpu(),
                                    feat=out[4][0].cpu(),
                                    last=out[4][1][-1:].cpu(),
                                )
                            torch.save(pkt, Path(storage) / f"{1 - rank}-{i - lanes}.pt")
                            continue
                        pkt = None
                        if op == "install":
                            path = Path(storage) / f"{rank}-{i}.pt"
                            pkt = torch.load(path, weights_only=True, map_location="cpu")
                            path.unlink()
                        if spec:
                            first = engine.initial(i, ids, pkt=pkt)
                            req = Tree(i, row, first, limit, engine)
                        elif R == 4:
                            if pkt is not None:
                                sl = slice(i * cap, i * cap + p)
                                engine.kv[:, :, sl].copy_(pkt["kv"])
                                engine.dkv[:, :, sl].copy_(pkt["dkv"])
                                engine.pending = pkt["feat"].to(engine.dev), pkt["last"].to(engine.dev)
                            req = engine.new(row, limit, i)
                        else:
                            lane = engine.install(i, pkt if pkt is not None else engine.prefill(ids))
                            req = Session(lane, ids, limit, eos)
                            req.row = row
                        if req.done:
                            immediate[i] = (row["id"], 1, int(req.out[0]))
                        else:
                            active[i] = req
                    torch.cuda.synchronize()
                    pipe.send(immediate)
                elif op == "decode":
                    done = {}
                    outputs = {}
                    tokens = 0
                    start = perf_counter()
                    while active and not stop.is_set():
                        previous = sum(len(r.out) for r in active.values())
                        if spec:
                            advance(engine, active)
                        elif R == 4:
                            engine.step(active)
                        else:
                            step(engine, list(active.values()))
                        tokens += sum(len(r.out) for r in active.values()) - previous
                        for i, req in list(active.items()):
                            if req.done:
                                key = req.row["id"]
                                if capture:
                                    outputs[key] = req.out
                                done[i] = (key, len(req.out))
                                del active[i]
                        if done:
                            stop.set()
                            break
                    torch.cuda.synchronize()
                    pipe.send(
                        dict(done=done, outputs=outputs, start=start, end=perf_counter(), tokens=tokens)
                    )
                else:
                    raise ValueError(op)
    except BaseException:
        pipe.send(dict(error=traceback.format_exc()))
        raise
