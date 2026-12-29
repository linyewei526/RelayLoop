"""A rank uses V1 for every admission and decode tick. No scheduler RPC inside one relay tick."""

import json
import os
import sys
import threading
import traceback
from multiprocessing import get_context
from pathlib import Path
from time import perf_counter as clock
from types import SimpleNamespace

from .config import CAPACITY, R, S, stats
from .report import dump, rates


class Worker:
    def __init__(self, opt, n):
        import torch

        self.guard = torch.inference_mode()
        self.guard.__enter__()
        torch.cuda.set_device(0)
        from .engine import add, create
        from .runners import factory

        self.o = opt
        self.n = n
        self.add = add
        self.core = create(
            n, opt.cap, opt.R, opt.s, factory(n, opt.m, opt.limit, opt.pads, opt.audit, opt.R)
        )
        self.exe = self.core.model_executor
        self.net = self.exe.runner
        self.reset()

    def reset(self):
        assert not self.core.scheduler.requests
        self.net.reset()
        self.live = {}
        self.ids = set()
        self.exe.slots.clear()
        self.exe.admitted = self.exe.decode_steps = self.exe.calls = 0
        self.out = {}

    def advance(self, prefill):
        groups, executed = self.core.step()
        assert executed and self.exe.prefill == prefill
        count = 0
        done = {}
        for g in groups.values():
            for item in g.outputs:
                rid = item.request_id
                ts = item.new_token_ids
                self.live[rid].extend(ts)
                if item.finish_reason is not None:
                    seq = self.live.pop(rid)
                    assert 0 < len(seq) <= self.o.limit
                    assert len(seq) == self.o.limit or seq[-1] in self.net.eos
                    assert not set(seq[:-1]) & self.net.eos
                    done[rid] = len(seq)
                    if self.o.audit:
                        self.out[rid] = seq
                count += len(ts)
        return count, done

    def prefill(self, rows):
        if not rows:
            return {}
        for r in rows:
            rid = str(r["id"])
            assert rid not in self.ids
            self.live[rid] = []
            self.ids.add(rid)
        self.add(self.core, rows, self.o.limit, self.net.eos)
        count, done = self.advance(True)
        assert count == len(rows) and self.live.keys() == self.core.scheduler.requests.keys()
        self.net.drain()
        return done

    def decode(self, stop):
        count = ticks = 0
        done = {}
        start = clock()
        while self.live and not stop.is_set():
            n, done = self.advance(False)
            count += n
            ticks += self.exe.last_ticks
            if done:
                stop.set()
                break
            if ticks > 8 * self.o.limit:
                raise RuntimeError("decode stalled")
        self.net.drain()
        return dict(done=done, tokens=count, ticks=ticks, start=start, end=clock())

    def result(self):
        assert not self.live and len(self.ids) == self.exe.admitted
        return dict(
            admissions=self.exe.admitted,
            steps=self.exe.decode_steps,
            calls=self.exe.calls,
            sequences=self.out,
            checks=self.net.info(),
        )


def serve(opt, n, dev, ch, stop):
    os.environ["CUDA_VISIBLE_DEVICES"] = dev
    try:
        w = Worker(opt, n)
        ch.send("ready")
        while True:
            msg = ch.recv()
            if msg is None:
                return
            op, x = msg
            if op == "prefill":
                out = w.prefill(x)
            elif op == "decode":
                out = w.decode(stop)
            elif op == "result":
                out = w.result()
            elif op == "reset":
                out = w.reset()
            else:
                raise ValueError(op)
            ch.send(out)
    except BaseException:
        ch.send({"exception": traceback.format_exc()})
        raise


"""Persistent EngineCore across datasets, independent DP replicas between refills."""


class Backend:
    def __init__(self, o, devices):
        self.o = o
        self.d = 2 if o.dp else 1
        self.n = o.c // self.d
        self.procs = []
        self.ch = []
        if self.d == 1:
            self.stop = threading.Event()
            self.local = Worker(o, self.n)
        else:
            ctx = get_context("spawn")
            self.stop = ctx.Event()
            try:
                for dev in devices:
                    a, b = ctx.Pipe()
                    p = ctx.Process(target=serve, args=(o, self.n, dev, b, self.stop))
                    p.start()
                    b.close()
                    self.procs.append(p)
                    self.ch.append(a)
                assert [self.read(x) for x in self.ch] == ["ready"] * self.d
            except BaseException:
                self.close()
                raise

    def read(self, x):
        if not x.poll(3600):
            raise TimeoutError("rank response timeout")
        v = x.recv()
        if isinstance(v, dict) and "exception" in v:
            raise RuntimeError(v["exception"])
        return v

    def call(self, op, data=None):
        if self.d == 1:
            args = [self.stop] if op == "decode" else ([data[0]] if data is not None else [])
            return [getattr(self.local, op)(*args)]
        for i, p in enumerate(self.ch):
            p.send((op, None if data is None else data[i]))
        return [self.read(p) for p in self.ch]

    def close(self):
        for ch in self.ch:
            try:
                ch.send(None)
            except (OSError, EOFError):
                pass
        for p in self.procs:
            p.join(15)
            if p.is_alive():
                p.terminate()
                p.join()

    def bench(self, rows):
        self.call("reset")
        counts = [0] * self.d
        lengths = {}
        at = 0
        sec = 0.0
        full = 0

        def finish(rank, done):
            counts[rank] -= len(done)
            assert counts[rank] >= 0 and not lengths.keys() & done.keys()
            lengths.update(done)

        t = clock()
        while sum(counts) or at < len(rows):
            if at < len(rows):
                groups = []
                for i in range(self.d):
                    batch = rows[at : at + self.n - counts[i]]
                    at += len(batch)
                    counts[i] += len(batch)
                    groups.append(batch)
                if any(groups):
                    for i, done in enumerate(self.call("prefill", groups)):
                        finish(i, done)
                if sum(counts) < self.o.c and at < len(rows):
                    continue
            if not any(counts):
                break
            self.stop.clear()
            ans = self.call("decode")
            if sum(counts) == self.o.c:
                full += sum(a["tokens"] for a in ans)
                sec += max(a["end"] for a in ans) - min(a["start"] for a in ans)

            assert any(a["done"] for a in ans)
            for i, a in enumerate(ans):
                finish(i, a["done"])
        wall = clock() - t
        assert set(lengths) == {str(r["id"]) for r in rows}
        result = stats(sum(lengths.values()), wall, full, sec)
        ranks = self.call("result")
        if self.o.audit:
            result["outputs"] = {rid: seq for rank in ranks for rid, seq in rank["sequences"].items()}
        return result


def execute(method, c, paths, limit, samples):
    devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    dp = os.environ.get("RELAYLOOP_DP") == "1"
    batches = [
        (b, json.loads(Path(source).read_bytes())[:samples], Path(dst)) for b, source, dst in paths
    ]
    longest = max(len(r["ids"]) for _, rows, _ in batches for r in rows)
    if R == 4 and limit == 1024 and method not in ("loopspec", "2dsd"):
        longest = max(1024, longest)
    pads = [64, 128, 256, 512, 768] + list(range(1024, min(1792, longest) + 1, 256))
    if longest > 768:
        pads.append((longest + 255) // 256 * 256)
    pads = sorted(set(pads))
    if R == 4:
        os.environ.update(DORY_CAP=str(CAPACITY), DORY_PREFILL=",".join(map(str, pads)))
    if method in ("2dsd", "loopspec"):
        from .baselines import Engine

        engine = Engine(c, devices, CAPACITY, method)
    else:
        opt = SimpleNamespace(
            m=method,
            c=c,
            dp=dp,
            limit=limit,
            cap=CAPACITY,
            R=R,
            s=S,
            pads=pads,
            audit=os.environ.get("RELAYLOOP_SAVE_TOKENS") == "1",
        )
        engine = Backend(opt, devices)
    try:
        for bench, rows, dest in batches:
            print(f"Evaluating {bench} with {len(rows)} prompts", flush=True)
            result = engine.bench(rows, limit) if method in ("2dsd", "loopspec") else engine.bench(rows)
            result.update(requests=len(rows), capacity=CAPACITY)
            outputs = result.pop("outputs", None)
            if outputs is not None:
                dump(dest.with_suffix(".tokens.json"), outputs)
            dump(dest, result)
            print(f"{bench}   {rates(result)}", flush=True)
    finally:
        engine.close()


if __name__ == "__main__":
    execute(**json.loads(sys.argv[1]))
