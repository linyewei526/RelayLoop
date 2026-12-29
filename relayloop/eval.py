"""Run a configurable throughput matrix with atomic results and cross-benchmark graph reuse."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from datetime import datetime
from hashlib import sha256
from pathlib import Path

from .data import FILES, build
from .report import NAMES, dump, filename, rates, read, render, validate

CONCURRENCY = (1, 2, 4, 8, 16)
METHODS = (
    "ar",
    "loopspec",
    "dflash2",
    "2dsd",
    "ar-dp2",
    "loopspec-dp2",
    "dflash2-dp2",
    "2dsd-dp2",
    "ssd",
    "relayloop",
)
PAIR = {"ssd", "relayloop"}


def select(raw, choices, convert=str):
    if raw is None or raw.lower() == "all":
        return list(choices)
    values = [convert(x.strip().lower()) for x in raw.split(",")]
    if len(set(values)) != len(values) or any(v not in choices for v in values):
        raise ValueError(f"Choose distinct values from {', '.join(map(str, choices))}, got {raw!r}")
    return values


def arguments():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    p.add_argument(
        "--config",
        choices=("varloop-3-1", "varloop-5-2", "dory-4-1", "dory-4-2"),
        help="Model family, total loops, early verification depth (default varloop-3-1)",
    )
    p.add_argument("--model-path", type=Path, required=True, help="Local target directory")
    p.add_argument(
        "--draft-path", type=Path, help="Local DFlash2 directory (optional for AR and LoopSpec)"
    )
    p.add_argument(
        "--dataset-path", type=Path, required=True, help="Directory containing the benchmark splits"
    )
    p.add_argument("--methods", "--strategies", help="Comma-separated methods: " + ", ".join(METHODS))
    p.add_argument("--concurrency", help="Comma-separated total active requests: 1,2,4,8,16")
    p.add_argument("--benchmarks", help="Comma-separated tasks: " + ", ".join(FILES))
    p.add_argument(
        "--gpus",
        default="0,1",
        help="Physical nvidia-smi indices. A single-GPU method uses the first GPU",
    )
    p.add_argument("--max-new-tokens", type=int, help="Maximum generation length (default 1024)")
    p.add_argument("--sample-limit", type=int, help="First N prompts of each split (default all)")
    p.add_argument(
        "--save-tokens", action="store_true", default=None, help="Save generated token IDs for each cell"
    )
    p.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(os.getenv("XDG_CACHE_HOME", "~/.cache")) / "relayloop",
        help="Shared compilation cache",
    )
    p.add_argument(
        "--plan-only",
        action="store_true",
        help="Show the matrix without loading weights or touching GPUs",
    )
    run = p.add_mutually_exclusive_group()
    run.add_argument("--output-dir", type=Path, help="New output directory (default runs/<timestamp>)")
    run.add_argument("--resume", type=Path, help="Reuse completed cells in an existing run")
    a = p.parse_args()
    old = read(a.resume / "manifest.json") if a.resume else {}
    for k in (
        "config",
        "benchmarks",
        "methods",
        "concurrency",
        "max_new_tokens",
        "sample_limit",
        "save_tokens",
    ):
        if getattr(a, k) is None and k in old:
            val = old[k]
            setattr(a, k, ",".join(map(str, val)) if isinstance(val, list) else val)
    a.config = a.config or "varloop-3-1"
    try:
        a.methods = select(a.methods, METHODS)
        a.concurrency = select(a.concurrency, CONCURRENCY, int)
        a.benchmarks = select(a.benchmarks, FILES)
        a.gpus = select(a.gpus, range(256), int) if a.gpus != "all" else []
    except ValueError as err:
        p.error(str(err))
    if len(a.gpus) not in (1, 2):
        p.error("Specify one or two physical GPU indices")
    a.max_new_tokens = 1024 if a.max_new_tokens is None else a.max_new_tokens
    if a.max_new_tokens < 1 or (a.sample_limit is not None and a.sample_limit < 1):
        p.error("Token and sample limits must be positive")
    cells = [
        (m, c, b)
        for c in a.concurrency
        for m in a.methods
        if not (m.endswith("-dp2") and c == 1)
        for b in a.benchmarks
    ]
    if not cells:
        p.error("DP2 needs total concurrency of at least two")
    if any(m in PAIR or m.endswith("-dp2") for m, c, b in cells) and len(a.gpus) != 2:
        p.error(
            "SSD, RelayLoop and DP2 require two GPUs. For one GPU select --methods ar,loopspec,dflash2,2dsd"
        )
    if not a.draft_path and any(
        m not in ("ar", "ar-dp2", "loopspec", "loopspec-dp2") for m, c, b in cells
    ):
        p.error("--draft-path is required for methods using a draft model")
    return a, cells, old


def devices(indices):
    fields = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True
    )
    lookup = {int(i): u.strip() for i, u in (s.split(",") for s in fields.splitlines())}
    if not set(indices) <= lookup.keys():
        raise ValueError(f"GPU selection {indices} unavailable")
    chosen = [lookup[i] for i in indices]
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        allowed = [s.strip() for s in visible.split(",")]
        if any(str(i) not in allowed and uuid not in allowed for i, uuid in zip(indices, chosen)):
            raise ValueError("Select physical GPUs allowed by CUDA_VISIBLE_DEVICES")
    return chosen


def capacity(m, rows, limit, config):
    if config.startswith("dory"):
        n = max(len(r["ids"]) for r in rows) + max(limit, 1024) + 257
        # V1 uses one shared short-prompt shape across benchmarks and a larger one for MBPP.
        minimum = 2304 if limit == 1024 and not m.startswith(("loopspec", "2dsd")) else 1536
        return max(minimum, (n + 255) // 256 * 256)
    needed = max(len(r["ids"]) for r in rows) + limit + 96
    if m.startswith("loopspec"):
        return ((needed + 63) // 64) * 64
    cap = next((n for n in (1536, 2560, 3648) if n >= needed), ((needed + 63) // 64) * 64)
    return cap if m.startswith("2dsd") else max(3648, cap)


def fingerprint(model):
    if not model:
        return None
    if not (model / "config.json").is_file() or not list(model.glob("*.safetensors")):
        raise ValueError(f"Missing config or local weights in {model}")
    return {
        f.name: sha256(f.read_bytes()).hexdigest()
        if f.suffix == ".json" and f.stat().st_size < 5_000_000
        else f.stat().st_size
        for f in sorted(model.iterdir())
        if f.suffix in {".json", ".pt", ".safetensors"}
    }


def parameters(a, cells, out, uuids):
    target = a.model_path.expanduser().resolve()
    draft = a.draft_path.expanduser().resolve() if a.draft_path else None
    data = a.dataset_path.expanduser().resolve()
    opts = dict(
        config=a.config,
        benchmarks=a.benchmarks,
        concurrency=a.concurrency,
        methods=a.methods,
        max_new_tokens=a.max_new_tokens,
        sample_limit=a.sample_limit,
        save_tokens=bool(a.save_tokens),
        model=str(target),
        draft=str(draft or ""),
        data=str(data),
        weights=[fingerprint(target), fingerprint(draft)],
        devices=uuids,
        cells=list(map(list, cells)),
    )
    cfg = read(target / "config.json")
    dory = a.config.startswith("dory")
    expected = "DoryForCausalLM" if dory else "Inkling2LoopForConditionalGeneration"
    if expected not in cfg.get("architectures", []):
        raise ValueError(f"Expected {expected} for {a.config}")
    if draft:
        config = read(draft / "config.json")
        info = config.get("loopedtf_drafter", {})
        if not info.get("dflash2") or (info.get("target_loops"), config.get("block_size")) != (
            (4, 16) if dory else (3, 8)
        ):
            raise ValueError(f"Incompatible DFlash2 checkpoint for {a.config}")
    return opts


def launch(a, manifest, m, c, cap, paths, out, refresh):
    joint = m in PAIR
    dp = m.endswith("-dp2")
    name = m.removesuffix("-dp2")
    ids = manifest["devices"][: 2 if joint or dp else 1]
    cache = a.cache_dir.expanduser().resolve()
    cache.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(
        CUDA_VISIBLE_DEVICES=",".join(ids),
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        HF_HUB_OFFLINE="1",
        RELAYLOOP_CONFIG=a.config,
        RELAYLOOP_DP=str(int(dp)),
        RELAYLOOP_TARGET=manifest["model"],
        RELAYLOOP_DRAFT=manifest["draft"],
        RELAYLOOP_CAPACITY=str(cap),
        RELAYLOOP_RING=str(int(cap * (c // 2 if dp else c) * (2 if joint else 1) >= 21000)),
        RELAYLOOP_SAVE_TOKENS=str(int(manifest["save_tokens"])),
        TRITON_CACHE_DIR=str(cache / "triton"),
        TORCHINDUCTOR_CACHE_DIR=str(cache / "inductor"),
        VLLM_CACHE_ROOT=str(cache / "vllm"),
        TORCHINDUCTOR_FX_GRAPH_CACHE="1",
    )
    env.setdefault("OMP_NUM_THREADS", "2")
    env.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "2")
    spec = dict(
        method="plain" if name == "dflash2" else name,
        c=c,
        paths=paths,
        limit=a.max_new_tokens,
        samples=a.sample_limit,
    )
    argv = [sys.executable, "-u", "-m", f"{__package__}.worker", json.dumps(spec)]
    log = out / "logs" / f"{m}_{c}_{datetime.now():%Y%m%d-%H%M%S-%f}.log"
    print(f"Preparing {NAMES[m]} at C={c}, capacity {cap}. Log {log}", flush=True)
    with log.open("x") as stream:
        child = subprocess.Popen(
            argv, env=env, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True
        )
        try:
            while child.poll() is None:
                refresh()
                time.sleep(0.5)
            refresh()
            if child.returncode:
                raise RuntimeError(
                    f"Worker exited with code {child.returncode}. See {log}\n"
                    + log.read_text(errors="replace")[-2000:]
                )
        finally:
            if child.poll() is None:
                import signal

                os.killpg(child.pid, signal.SIGTERM)
                child.wait()


def main():
    a, cells, old = arguments()
    print(f"{len(cells)} evaluations across {len(a.benchmarks)} benchmarks")
    if a.plan_only:
        for m, c, b in cells:
            print(f"{m:15} C={c}  {b}")
        return
    one = all(m not in PAIR and not m.endswith("-dp2") for m, c, b in cells)
    ids = devices(a.gpus[:1] if one else a.gpus)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    out = (a.resume or a.output_dir or Path("runs") / stamp).expanduser().resolve()
    manifest = parameters(a, cells, out, ids)
    if old and {k: v for k, v in old.items() if k != "prompts"} != manifest:
        raise ValueError("Resume requires the original selection, devices, weights and paths")
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not old and any(f.name != ".lock" for f in out.iterdir()):
            raise FileExistsError(f"{out} is not empty. Use --resume or a fresh directory")
        print(f"Results {out}", flush=True)
        for sub in ("cells", "logs", "inputs"):
            (out / sub).mkdir(exist_ok=True)
        if not old:
            build(a.benchmarks, out / "inputs", a.model_path.expanduser(), a.dataset_path.expanduser())
        data = {}
        hashes = {}
        for b in a.benchmarks:
            file = out / "inputs" / (b + ".json")
            hashes[b] = sha256(file.read_bytes()).hexdigest()
            data[b] = read(file)[: a.sample_limit]
        manifest["prompts"] = hashes
        if old and old != manifest:
            raise ValueError("Saved prompt files differ from the manifest")
        dump(out / "manifest.json", manifest)
        done = {}

        def record(key):
            path = filename(out, *key)
            if key in done or not path.exists():
                return False
            res = read(path)
            validate(res, len(data[key[2]]), a.max_new_tokens)
            if manifest["save_tokens"] and not path.with_suffix(".tokens.json").exists():
                raise FileNotFoundError("Missing saved tokens")
            done[key] = res
            return True

        pending = defaultdict(list)
        for key in cells:
            if record(key):
                continue
            m, c, b = key
            pending[m, c, capacity(m, data[b], a.max_new_tokens, a.config)].append(key)
        render(out, manifest, done)
        for (m, c, cap), keys in pending.items():
            paths = [
                [b, str(out / "inputs" / (b + ".json")), str(filename(out, method, width, b))]
                for method, width, b in keys
            ]

            def refresh():
                changed = False
                for key in keys:
                    if record(key):
                        changed = True
                        print(
                            f"[{len(done)}/{len(cells)}] {key[0]} C={key[1]} {key[2]}  {rates(done[key])}",
                            flush=True,
                        )
                if changed:
                    render(out, manifest, done)

            launch(a, manifest, m, c, cap, paths, out, refresh)
            if not all(k in done for k in keys):
                raise RuntimeError("Worker returned without writing every result")
        print(f"Complete. Report {out / 'report.md'}")


if __name__ == "__main__":
    main()
