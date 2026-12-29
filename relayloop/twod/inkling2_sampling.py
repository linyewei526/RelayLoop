# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The 2DSD Authors
# Modified by RelayLoop for standalone batched inference with configurable loop depth.
"""Row-local top-p shared by variable-loop Inkling AR and speculative verification."""

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton


@triton.jit
def _tile_mass(
    logits,
    maxima,
    partial,
    temperature,
    V: tl.constexpr,
    K: tl.constexpr,
    TILES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    tile = tl.program_id(0)
    row = tl.program_id(1).to(tl.int64)
    col = tile * BLOCK + tl.arange(0, BLOCK)
    score = tl.load(logits + row * V + col, col < V, other=-float("inf")).to(tl.float32)
    maximum = tl.load(maxima + row * K).to(tl.float32)
    weight = tl.exp((score - maximum) / temperature)
    tl.store(partial + row * TILES + tile, tl.sum(weight, 0))


@triton.jit
def _cut_shortlist(
    scores,
    ids,
    partial,
    probs,
    missing,
    temperature,
    p,
    V: tl.constexpr,
    WIDTH: tl.constexpr,
    K: tl.constexpr,
    TILES: tl.constexpr,
    MASS_BLOCK: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, BLOCK)
    tile = tl.arange(0, MASS_BLOCK)
    total = tl.sum(tl.load(partial + row * TILES + tile, tile < TILES, other=0), 0)
    maximum = tl.load(scores + row * K).to(tl.float32)
    score = tl.load(scores + row * K + col, col < WIDTH, other=-float("inf")).to(tl.float32)
    weight = tl.exp((score - maximum) / temperature)
    cumulative = tl.cumsum(weight, 0)
    # Retain the first token whose inclusive mass reaches p, even at exact equality.
    last = tl.minimum(tl.sum(((col < WIDTH) & (cumulative < p * total)).to(tl.int32), 0), WIDTH - 1)
    boundary = tl.load(scores + row * K + last)
    following = tl.load(scores + row * K + last + 1, last + 1 < K, other=-float("inf"))
    tied = (last + 1 < K) & (boundary == following)
    insufficient = tl.max(cumulative, 0) < p * total
    failed = tied | insufficient | ~(total > 0)
    keep = col <= last
    normalizer = tl.sum(tl.where(keep, weight, 0), 0)
    token = tl.load(ids + row * K + col, col < WIDTH, other=0)
    tl.store(probs + row * V + token, weight / normalizer, keep)
    tl.store(missing + row, failed)


def shortlist(logits, temperature, p, width):
    """Return dense probabilities and a flag for each row requiring a stable full cut.

    The extra score detects ties extending past the shortlist. Fixed-size vocabulary
    tiles sum each row in the same order regardless of its position or neighbors.
    """
    rows, vocab = logits.shape
    width = min(width, vocab)
    count = min(width + 1, vocab)
    if not (HAS_TRITON and logits.is_cuda and rows and width <= 1024 and vocab <= 1048576):
        return _torch_shortlist(logits, temperature, p, width)
    logits = logits.contiguous()
    scores, ids = logits.topk(count, dim=-1)
    tiles = triton.cdiv(vocab, 1024)
    partial = torch.empty((rows, tiles), dtype=torch.float32, device=logits.device)
    probs = torch.zeros((rows, vocab), dtype=torch.float32, device=logits.device)
    missing = torch.empty(rows, dtype=torch.bool, device=logits.device)
    _tile_mass[(tiles, rows)](logits, scores, partial, temperature, vocab, count, tiles, 1024)
    _cut_shortlist[(rows,)](
        scores,
        ids,
        partial,
        probs,
        missing,
        temperature,
        p,
        vocab,
        width,
        count,
        tiles,
        triton.next_power_of_2(tiles),
        triton.next_power_of_2(width),
    )
    return probs, missing


def _torch_shortlist(logits, temperature, p, width):
    rows, vocab = logits.shape
    probs = torch.zeros((rows, vocab), dtype=torch.float32, device=logits.device)
    missing = torch.zeros(rows, dtype=torch.bool, device=logits.device)
    for i, row in enumerate(logits):
        scores, ids = row.topk(min(width + 1, vocab))
        weight = ((row.float() - scores[0].float()) / temperature).exp()
        ranked = weight[ids[:width]]
        cumulative = ranked.cumsum(0)
        threshold = p * weight.sum()
        last = int((cumulative < threshold).sum().clamp_max(width - 1))
        tied = last + 1 < len(scores) and bool(scores[last] == scores[last + 1])
        missing[i] = tied or not bool(cumulative[-1] >= threshold)
        kept = ranked[: last + 1]
        probs[i].scatter_(0, ids[: last + 1], kept / kept.sum())
    return probs, missing


def finish_shortlist(logits, temperature, p, probs, missing):
    """Resolve only flagged rows. Stable descending order breaks ties by token ID.

    A singleton reduction here is deliberate: PyTorch can round a full-vocabulary
    cumulative sum differently in a batch. The AR and verifier laws must agree.
    """
    rows = missing.nonzero().flatten()
    if not rows.numel():
        return probs
    ranked, ids = logits.index_select(0, rows).float().sort(dim=-1, descending=True, stable=True)
    weights = ((ranked - ranked[:, :1]) / temperature).exp()
    cumulative = torch.stack([row.cumsum(0, dtype=torch.float64) for row in weights.unbind()])
    last = (cumulative < p * cumulative[:, -1:]).sum(-1, keepdim=True).clamp_max_(weights.shape[1] - 1)
    weights[:, 1:].masked_fill_(cumulative[:, :-1] >= p * cumulative[:, -1:], 0)
    weights /= cumulative.gather(1, last).float()
    dense = torch.empty_like(weights).scatter_(1, ids, weights)
    return probs.index_copy_(0, rows, dense)
