"""One greedy worker per DP rank. Finished requests are replaced between decode ticks."""

import os
import traceback
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from .config import DRAFT, TARGET, clipped, eos_ids, stats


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
        import torch

        from .config import configure

        configure()
        dev = 0
        torch.cuda.set_device(dev)
        device = f"cuda:{dev}"
        if uuids[rank].lower().startswith("gpu-"):
            assert str(torch.cuda.get_device_properties(dev).uuid).lower().removeprefix("gpu-") == uuids[
                rank
            ].lower().removeprefix("gpu-")
        from . import prefill
        from .graphs import Graph
        from .model import CompiledEngine, load_raw

        stoppers = eos_ids()
        scratch = None
        with torch.inference_mode():
            if method == "2dsd":
                from .twod import Session, TreeEngine, step

                engine = TreeEngine(lanes, cap)
                engine.a.warm(lanes)
            else:
                cfg, weights = load_raw(str(TARGET), device=device, experts="marlin", passes=3, ep=None)
                from .attention import CacheEngine

                cls = CacheEngine if method == "plain" else CompiledEngine
                eng = cls(cfg, weights, device=device, max_len=cap)
                if method == "ar":
                    eng.nreq = lanes
                    eng.alloc(cap)
                    ids = torch.zeros(lanes, dtype=torch.long, device=device)
                    pos = torch.full_like(ids, 64)

                    def target():
                        states = eng.prelude_multi(
                            [(ids[r : r + 1], pos[r : r + 1], False, r) for r in range(lanes)]
                        )
                        for _ in range(3):
                            states = eng.core_multi(states)
                        return eng.coda_multi(states, True)[1].argmax(-1)

                    ar = Graph(target)
                else:
                    from .draft import DFlash2
                    from .plain import PlainMulti

                    dr = DFlash2(str(DRAFT), device=device)
                    sd = PlainMulti(eng, dr, nreq=lanes, max_len=cap)
                    sd.pos.copy_(sd.ar + 64)
                    sd.gd.p.fill_(64)
                    sd.gd.span_n.zero_()
                    sd.gd.bonus.fill_(1)
                    draft = Graph(sd.gd.run)
                    verify = Graph(sd._verify)
                    context = Graph(lambda: sd.ctx.write_multi(sd.feats, sd.pos))
            active = {}
            at = [64] * lanes
            anchor = [1] * lanes
            pipe.send("ready")
            while True:
                msg = pipe.recv()
                if msg is None:
                    break
                op, args = msg
                if op in ("prefill", "install"):
                    jobs, limit = args
                    immediate = {}
                    for r, job in jobs:
                        seq = job["ids"]
                        prompt = torch.tensor(seq, device=device)
                        if r >= lanes:
                            file = Path(storage) / f"{1 - rank}-{r % lanes}.pt"
                            if method == "2dsd":
                                packet = engine.prefill(seq, transfer=True)
                            else:
                                scratch, packet = prefill.build(
                                    eng, sd if method == "plain" else None, prompt, cap, scratch
                                )
                            torch.save(packet, file)
                            continue
                        packet = None
                        if op == "install":
                            file = Path(storage) / f"{rank}-{r}.pt"
                            packet = torch.load(file, weights_only=True)
                            file.unlink()
                        if method == "2dsd":
                            lane = engine.install(
                                r, packet if packet is not None else engine.prefill(seq)
                            )
                            s = Session(lane, seq, limit, stoppers)
                            token = int(s.exec.output[0])
                        elif packet is not None:
                            token = prefill.install(eng, sd if method == "plain" else None, r, packet)
                        elif method == "ar":
                            token = prefill.ar_prefill(eng, prompt, r)
                        else:
                            token = sd.prefill(prompt, r)
                        at[r] = len(seq)
                        anchor[r] = token
                        if token in stoppers or limit == 1:
                            immediate[r] = (job["id"], 1, token)
                        else:
                            active[r] = (job["id"], s if method == "2dsd" else [token])
                    torch.cuda.synchronize()
                    pipe.send(immediate)
                elif op == "decode":
                    outputs = {}
                    done = {}
                    tokens = 0
                    start = perf_counter()
                    while active and (not stop.is_set()):
                        if method == "2dsd":
                            sessions = [v for _, v in active.values()]
                            # Count only committed output, including steps with no commits.
                            before = sum(len(s.exec.output) for s in sessions)
                            step(engine, sessions)
                            tokens += sum(len(s.exec.output) for s in sessions) - before
                            for r, (key, s) in list(active.items()):
                                if s.result is not None:
                                    if capture:
                                        outputs[key] = s.result["output_ids"]
                                    done[r] = (key, len(s.result["output_ids"]))
                                    del active[r]
                        else:
                            if method == "ar":
                                ids.copy_(torch.tensor(anchor))
                                pos.copy_(torch.tensor(at))
                                res = ar().tolist()
                            else:
                                sd.gd.bonus.copy_(torch.tensor(anchor))
                                sd.gd.p.copy_(torch.tensor(at))
                                d = draft()
                                sd.ids[:, 0].copy_(sd.gd.bonus)
                                sd.ids[:, 1:].copy_(d)
                                sd.pos.copy_(sd.gd.p[:, None] + sd.ar)
                                verify()
                                context()
                                f = sd.fin.tolist()
                                proposal = d.tolist()
                            for r, (key, out) in list(active.items()):
                                if method == "ar":
                                    values = [res[r]]
                                else:
                                    j = next((j for j in range(7) if proposal[r][j] != f[r][j]), 7)
                                    values = proposal[r][:j] + [f[r][j]]
                                new = clipped(values, limit - len(out), stoppers)
                                out.extend(new)
                                tokens += len(new)
                                at[r] += len(new)
                                anchor[r] = new[-1]
                                if len(out) == limit or out[-1] in stoppers:
                                    if capture:
                                        outputs[key] = out
                                    done[r] = (key, len(out))
                                    del active[r]
                        if done:
                            stop.set()
                            break
                    torch.cuda.synchronize()
                    end = perf_counter()
                    pipe.send(dict(done=done, outputs=outputs, start=start, end=end, tokens=tokens))
                else:
                    raise ValueError(op)
    except BaseException:
        pipe.send(dict(error=traceback.format_exc()))
        raise
