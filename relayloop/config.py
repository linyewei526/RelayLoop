"""Per-process model paths and the physical history layout chosen before importing CUDA."""

import json
import os
from pathlib import Path

TARGET = Path(os.getenv("RELAYLOOP_TARGET", "."))
DRAFT = Path(os.getenv("RELAYLOOP_DRAFT", "."))
CAPACITY = int(os.getenv("RELAYLOOP_CAPACITY", "3648"))
RING_HISTORY = os.getenv("RELAYLOOP_RING") == "1"


def configure():
    import torch._dynamo.config as cfg

    cfg.recompile_limit = 1024
    cfg.accumulated_recompile_limit = 8192


def eos_ids():
    if R == 4:
        return {2, 11}
    value = json.loads((TARGET / "generation_config.json").read_text())["eos_token_id"]
    return {value} if isinstance(value, int) else set(value)


def clipped(values, remaining, eos):
    result = []
    for t in values[:remaining]:
        result.append(t)
        if t in eos:
            break
    return result


def stats(total, wall, full_tokens, full_seconds):
    """Decode is undefined when the requested concurrency never reaches a decode step."""
    return dict(
        output=total,
        total_seconds=wall,
        total_tps=total / wall,
        full_tokens=full_tokens,
        full_seconds=full_seconds,
        decode_tps=full_tokens / full_seconds if full_seconds > 0 else None,
    )


CONFIG = os.getenv("RELAYLOOP_CONFIG", "varloop-3-1")
R, S = map(int, CONFIG.split("-")[1:])
