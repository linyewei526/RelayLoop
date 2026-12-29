"""A compact, equal-weight throughput table rendered from completed runs."""

import json
import math
from statistics import mean

NAMES = {
    "ar": "AR",
    "loopspec": "LoopSpec",
    "dflash2": "DFlash2",
    "2dsd": "2DSD",
    "ssd": "SSD",
    "relayloop": "RelayLoop",
}
NAMES.update({k + "-dp2": NAMES[k] + " + DP2" for k in ("ar", "loopspec", "dflash2", "2dsd")})
LABELS = {
    "gsm8k": "GSM8K",
    "math500": "MATH-500",
    "aime25": "AIME25",
    "humaneval": "HumanEval",
    "mbpp": "MBPP",
    "mt-bench": "MT-Bench",
}


def atomic(file, data):
    tmp = file.with_suffix(file.suffix + ".tmp")
    tmp.write_text(data, encoding="utf-8")
    tmp.replace(file)


def dump(file, obj):
    atomic(file, json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n")


def read(file):
    return json.loads(file.read_bytes())


def filename(out, method, c, b):
    return out / "cells" / f"{method}_{c}_{b}.json"


def validate(result, n, limit):
    if result["requests"] != n or not n <= result["output"] <= n * limit:
        raise ValueError("Inconsistent request or output count")
    wall = result["total_seconds"]
    if not 0 < wall < math.inf or not math.isclose(result["total_tps"], result["output"] / wall):
        raise ValueError("Invalid total throughput")

    # Older runs only recorded end-to-end throughput. Keep their completed results.
    if not {"full_tokens", "full_seconds", "decode_tps"}.intersection(result):
        return
    tokens = result["full_tokens"]
    seconds = result["full_seconds"]
    if not (0 <= tokens <= result["output"] - n and 0 <= seconds <= wall):
        raise ValueError("Invalid full-concurrency decode counters")
    if seconds == 0:
        if tokens or result["decode_tps"] is not None:
            raise ValueError("Decode throughput requires a full-concurrency interval")
    elif not math.isclose(result["decode_tps"], tokens / seconds):
        raise ValueError("Invalid decode throughput")


def rates(result):
    decode = result.get("decode_tps")
    value = f"{decode:.2f}" if decode is not None else "N/A"
    return f"Total {result['total_tps']:.2f} tok/s | Full-concurrency decode {value} tok/s"


def render(out, manifest, done):
    benches = manifest["benchmarks"]
    expected = manifest["cells"]
    lines = [
        f"# RelayLoop · {manifest['config']} · Throughput",
        "",
        f"{len(done)}/{len(expected)} evaluations complete. Averages weight available benchmarks equally.",
        "",
    ]

    def row(values):
        return "| " + " | ".join(values) + " |"

    groups = list(dict.fromkeys((m, c) for m, c, _ in expected))
    for metric, label in (("total_tps", "Total tok/s"), ("decode_tps", "Full-concurrency decode tok/s")):
        lines.extend([f"## {label}", ""])
        lines.append(row(["C", "Method", *(LABELS[b] for b in benches), "Average"]))
        lines.append(row(["---:", "---", *(["---:"] * (len(benches) + 1))]))
        for m, c in groups:
            values = []
            measured = []
            for b in benches:
                result = done.get((m, c, b))
                if result is None:
                    values.append("—")
                elif result.get(metric) is None:
                    values.append("N/A")
                else:
                    measured.append(result[metric])
                    values.append(f"{result[metric]:.2f}")
            avg = f"{mean(measured):.2f}" if measured else ("N/A" if "N/A" in values else "—")
            lines.append(row([str(c), NAMES[m], *values, avg]))
        lines.append("")
    if any(v.get("decode_tps") is None for v in done.values()):
        lines.append("N/A means no full-concurrency decode interval was recorded.")
    atomic(out / "report.md", "\n".join(lines).rstrip() + "\n")
