"""A compact, equal-weight throughput table rendered from completed runs."""

import json
import math
from statistics import mean

NAMES = {"ar": "AR", "dflash2": "DFlash2", "2dsd": "2DSD", "ssd": "SSD", "relayloop": "RelayLoop"}
NAMES.update({k + "-dp2": NAMES[k] + " + DP2" for k in ("ar", "dflash2", "2dsd")})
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


def render(out, manifest, done):
    benches = manifest["benchmarks"]
    expected = manifest["cells"]
    lines = [
        "# RelayLoop · Total tok/s",
        "",
        f"{len(done)}/{len(expected)} evaluations complete. Averages give each completed benchmark equal weight.",
        "",
    ]

    def row(values):
        return "| " + " | ".join(values) + " |"

    lines.append(row(["C", "Method", *(LABELS[b] for b in benches), "Average"]))
    lines.append(row(["---:", "---", *(["---:"] * (len(benches) + 1))]))
    for m, c in dict.fromkeys((m, c) for m, c, b in expected):
        values = [done.get((m, c, b), {}).get("total_tps") for b in benches]
        complete = [x for x in values if x is not None]
        values.append(mean(complete) if complete else None)
        lines.append(row([str(c), NAMES[m], *(f"{x:.2f}" if x is not None else "—" for x in values)]))
    atomic(out / "report.md", "\n".join(lines) + "\n")
