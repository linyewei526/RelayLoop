"""Run one engine shape per process, reusing its weights and graphs across datasets."""

import json
import os
import sys
import time
from pathlib import Path

from .config import CAPACITY, configure, eos_ids, stats
from .report import rates


def cooperative(engine, rows, limit, method, c):
    import torch

    before = time.perf_counter()
    trace = engine.bench(rows, limit)
    for d in (0, 1):
        torch.cuda.synchronize(d)
    seconds = time.perf_counter() - before
    eos = eos_ids()
    seqs = {r["id"]: r["tokens"] for r in trace["requests"]}
    assert len(seqs) == len(rows) and set(seqs) == {r["id"] for r in rows}
    for ts in seqs.values():
        assert (
            0 < len(ts) <= limit and (len(ts) == limit or ts[-1] in eos) and not eos.intersection(ts[:-1])
        )
    total = sum(map(len, seqs.values()))
    result = stats(total, seconds, trace["full_tokens"], trace["full_seconds"])
    if os.environ.get("RELAYLOOP_SAVE_TOKENS") == "1":
        result["outputs"] = seqs
    return result


def warm(engine, rows, c):
    import torch

    seed = rows[0]["ids"]
    for n in (64, 128, 192, 256):
        job = dict(id="warm", ids=(seed * ((n + len(seed) - 1) // len(seed)))[:n])
        engine.admit([(i, job) for i in range(min(c, 2))])
    for d in (0, 1):
        torch.cuda.synchronize(d)


def execute(method, c, paths, limit, samples):
    import torch

    configure()
    devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    joint = method in ("ssd", "relayloop")
    with torch.inference_mode():
        if method == "ssd":
            from .ssd import build

            engine = build(c, CAPACITY)
            engine.prepare()
        elif method == "relayloop":
            from .scheduler import RelayLoop

            engine = RelayLoop(CAPACITY, c)
        else:
            from .baselines import Engine

            engine = Engine(c, devices, CAPACITY, method)
        try:
            for i, (bench, source, output) in enumerate(paths):
                rows = json.loads(Path(source).read_bytes())[:samples]
                if joint and i == 0:
                    warm(engine, rows, c)
                print(f"Evaluating {bench} with {len(rows)} prompts", flush=True)
                result = (
                    cooperative(engine, rows, limit, method, c) if joint else engine.bench(rows, limit)
                )
                result.update(requests=len(rows), capacity=CAPACITY)
                outputs = result.pop("outputs", None)
                dest = Path(output)
                if outputs is not None:
                    dest.with_suffix(".tokens.json").write_text(json.dumps(outputs))
                tmp = dest.with_suffix(".tmp")
                tmp.write_text(json.dumps(result, allow_nan=False, indent=2) + "\n")
                tmp.replace(dest)
                print(f"{bench}   {rates(result)}", flush=True)
        finally:
            if not joint:
                engine.close()
            elif hasattr(engine, "pool"):
                engine.pool.shutdown()


if __name__ == "__main__":
    execute(**json.loads(sys.argv[1]))
