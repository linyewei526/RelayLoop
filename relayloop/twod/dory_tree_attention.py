# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The 2DSD Authors
# Modified by RelayLoop to include only the kernels used for decoding.
"""Triton kernels of the Dory tree runner's paged attention.

``range_path_attention(q, prefix_k, prefix_v, tree_k, tree_v, plane, lo, hi, path,
path_mask) -> (out, lse)`` with q ``[n, heads, d]``, prefix K/V ``[planes, C, kv, d]``,
tree K/V ``[planes, N, kv, d]`` (contiguous views of one layer), plane/lo/hi ``[n]``
and path/path_mask ``[n, w]``.

A compact prefix (``ring`` R > 0) is one layer's rows ``[rows, kv, d]``: plane p
keeps position j at row ``p * R + j % R``, except the plane ``bank``, which keeps
every position at ``bank * R + j`` (``capacity`` positions after the rings).

Row i attends to ``prefix_k[plane[i], j]`` for ``lo[i] <= j < hi[i]`` (clamped to
``[0, C)``; none when ``lo >= hi``) and to ``tree_k[plane[i], path[i, e]]`` wherever
``path_mask[i, e]``. Query head h reads KV head ``h // (heads // kv)``. Scores are
``q . k / sqrt(d)``; K/V/q are loaded in their own dtype (BF16) and the softmax runs
in FP32. ``out`` ``[n, heads, d]`` is normalised over these keys and ``lse``
``[n, heads]`` (FP32) is their log-sum-exp, for merging with another partial result.

plane/lo/hi may also be ``[r, n]``: row i then reads the r ranges in order, each from
its own plane, and the path from the last range's plane (``r = 0``: no prefix keys).

``partials=(out, lse, base, live, stride)`` continues the softmax of results already
normalised over disjoint keys (FlashAttention, or this kernel with ``segments``):
``out`` ``[T, heads, d]`` and ``lse`` ``[heads, T]``. Row i owns the entries
``base[i] + p * stride`` for ``p < live[i]`` (``p`` below the static bound
``parts``); they enter the running maximum, denominator and numerator exactly as a
chunk of keys does, so the result is their LSE merge with the keys read here.

``segments=(count, keys)`` reads in parallel over keys: program ``(i, s)`` takes the
keys ``lo[i] + s * keys <= j < lo[i] + (s + 1) * keys`` of every range (the last one
also the path) and the call returns the ``n * count`` partial results in the layout
of ``partials`` (FP32 ``out`` ``[n * count, heads, d]``, ``lse``
``[heads, n * count]``; row i owns ``i * count + s``).

``store_rows`` writes the rows' new K/V into the tree, ``commit_rows`` copies
committed tokens into the prefix (rings included) and ``plan_reads`` derives the
per-row ranges and the FlashAttention sequences of a call (see the functions).

Launch grids depend on shapes only and all row quantities are data, so every call
can be captured in a CUDA graph. This module imports no vLLM code.
"""

import math

import torch
import triton
import triton.language as tl
from triton.runtime.errors import OutOfResources

# (keys per chunk, pipeline stages, warps). The first needs ~137 KB of shared
# memory, i.e. one resident program per SM; the second packs several per SM.
_ONE_PER_SM = (64, 3, 4)
_PACKED = (32, 2, 4)
_packed_only: set[torch.device] = set()

SLIDING, SHARED, NATIVE = 0, 1, 2  # read rules of ``plan_reads``


@triton.jit
def _merge_chunk(q, k, v, visible, maximum, denominator, numerator, SCALE: tl.constexpr):
    """Online-softmax update with one chunk of keys ``[BLOCK, d]``.

    An FP32 weight is the exact sum of three BF16 pieces. Every (piece, query head)
    takes one row of the tensor-core tile, so the BF16 values are accumulated in
    FP32 by a single product without an FP32 copy.
    """
    GROUP: tl.constexpr = q.shape[0]
    BLOCK: tl.constexpr = k.shape[0]
    PIECES: tl.constexpr = numerator.shape[0] // GROUP
    scores = tl.dot(q, tl.trans(k)) * SCALE
    scores = tl.where(visible[None, :], scores, float("-inf"))
    peak = tl.maximum(maximum, tl.max(scores, 1))
    weights = tl.where(visible[None, :], tl.exp(scores - peak[:, None]), 0.0)
    decay = tl.where(maximum == float("-inf"), 0.0, tl.exp(maximum - peak))
    piece_of = tl.arange(0, PIECES)[:, None, None]
    residual = weights
    pieces = tl.zeros((PIECES, GROUP, BLOCK), tl.bfloat16)
    for piece in tl.static_range(3):
        part = residual.to(tl.bfloat16)
        pieces = tl.where(piece_of == piece, part[None, :, :], pieces)
        residual -= part.to(tl.float32)
    carried = tl.reshape(tl.broadcast_to(decay[None, :], (PIECES, GROUP)), (PIECES * GROUP,))
    numerator = tl.dot(
        tl.reshape(pieces, (PIECES * GROUP, BLOCK)),
        v,
        acc=numerator * carried[:, None],
    )
    denominator = denominator * decay + tl.sum(weights, 1)
    return peak, denominator, numerator


@triton.jit(
    do_not_specialize=["rows", "prefix_len", "tree_len", "part_stride", "part_total"]
)  # prefix_len: positions of a full plane (the capacity)
def _range_path_attention(
    query,
    prefix_k,
    prefix_v,
    tree_k,
    tree_v,
    planes,
    lows,
    highs,
    paths,
    path_mask,
    part_out,
    part_lse,
    part_base,
    part_live,
    output,
    logsumexp,
    rows,
    prefix_len,
    tree_len,
    part_stride,
    part_total,
    HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    RANGES: tl.constexpr,
    PARTS: tl.constexpr,
    SEGMENTS: tl.constexpr,
    SEGMENT_KEYS: tl.constexpr,
    PATH_WIDTH: tl.constexpr,
    SCALE: tl.constexpr,
    BLOCK_K: tl.constexpr,
    PATH_BLOCK: tl.constexpr,
    RING: tl.constexpr,
    BANK: tl.constexpr,
):
    cell = tl.program_id(0)
    kv_head = tl.program_id(1)
    row = cell // SEGMENTS
    segment = cell % SEGMENTS
    GROUP: tl.constexpr = HEADS // KV_HEADS
    PIECES: tl.constexpr = 4
    STRIDE: tl.constexpr = KV_HEADS * HEAD_DIM
    heads = kv_head * GROUP + tl.arange(0, GROUP)
    dims = tl.arange(0, HEAD_DIM)
    q = tl.load(query + (row * HEADS + heads[:, None]) * HEAD_DIM + dims[None, :])
    maximum = tl.full((GROUP,), float("-inf"), tl.float32)
    denominator = tl.zeros((GROUP,), tl.float32)
    numerator = tl.zeros((PIECES * GROUP, HEAD_DIM), tl.float32)

    if PARTS > 0:
        # Results normalised elsewhere: each enters as one key of weight exp(lse).
        first = tl.load(part_base + row)
        live = tl.load(part_live + row)
        merged = tl.zeros((GROUP, HEAD_DIM), tl.float32)
        for part in tl.static_range(PARTS):
            item = first + part * part_stride
            alive = (heads >= 0) & (part < live)
            lse = tl.load(part_lse + heads * part_total + item, mask=alive, other=float("-inf"))
            cells = (item * HEADS + heads[:, None]) * HEAD_DIM + dims[None, :]
            value = tl.load(part_out + cells, mask=alive[:, None], other=0)
            peak = tl.maximum(maximum, lse)
            decay = tl.where(maximum == float("-inf"), 0.0, tl.exp(maximum - peak))
            gain = tl.where(lse == float("-inf"), 0.0, tl.exp(lse - peak))
            merged = merged * decay[:, None] + value.to(tl.float32) * gain[:, None]
            denominator = denominator * decay + gain
            maximum = peak
        piece_of = tl.arange(0, PIECES)[:, None, None]
        numerator = tl.reshape(
            tl.where(
                piece_of == 0,
                tl.broadcast_to(merged[None, :, :], (PIECES, GROUP, HEAD_DIM)),
                0.0,
            ),
            (PIECES * GROUP, HEAD_DIM),
        )

    keys = tl.arange(0, BLOCK_K)
    plane = 0
    for span in tl.static_range(RANGES):
        plane = tl.load(planes + span * rows + row)
        low = tl.maximum(tl.load(lows + span * rows + row), 0)
        high = tl.minimum(tl.load(highs + span * rows + row), prefix_len)
        if SEGMENTS > 1:
            low += segment * SEGMENT_KEYS
            high = tl.minimum(high, low + SEGMENT_KEYS)
        if RING > 0:
            first_row = plane * RING
        else:
            first_row = plane * prefix_len
        base = (first_row * KV_HEADS + kv_head) * HEAD_DIM
        for start in range(low, high, BLOCK_K):
            position = start + keys
            visible = position < high
            row_of = position
            if RING > 0:
                if BANK >= 0:
                    row_of = tl.where(plane == BANK, position, position % RING)
                else:
                    row_of = position % RING
            offsets = base + row_of[:, None] * STRIDE + dims[None, :]
            k = tl.load(prefix_k + offsets, mask=visible[:, None], other=0)
            v = tl.load(prefix_v + offsets, mask=visible[:, None], other=0)
            maximum, denominator, numerator = _merge_chunk(
                q, k, v, visible, maximum, denominator, numerator, SCALE
            )

    if PATH_WIDTH > 0:
        entries = tl.arange(0, PATH_BLOCK)
        base = (plane * tree_len * KV_HEADS + kv_head) * HEAD_DIM
        for start in tl.static_range(0, PATH_WIDTH, PATH_BLOCK):
            entry = start + entries
            inside = (entry < PATH_WIDTH) & (segment == SEGMENTS - 1)
            slots = tl.load(paths + row * PATH_WIDTH + entry, mask=inside, other=0)
            visible = tl.load(path_mask + row * PATH_WIDTH + entry, mask=inside, other=0)
            if tl.sum(visible.to(tl.int32)) > 0:
                offsets = base + slots[:, None] * STRIDE + dims[None, :]
                k = tl.load(tree_k + offsets, mask=visible[:, None], other=0)
                v = tl.load(tree_v + offsets, mask=visible[:, None], other=0)
                maximum, denominator, numerator = _merge_chunk(
                    q, k, v, visible, maximum, denominator, numerator, SCALE
                )

    total = tl.sum(tl.reshape(numerator, (PIECES, GROUP, HEAD_DIM)), 0)
    result = total / tl.where(denominator > 0, denominator, 1.0)[:, None]
    tl.store(output + (cell * HEADS + heads[:, None]) * HEAD_DIM + dims[None, :], result)
    total_lse = maximum + tl.log(denominator)
    if SEGMENTS > 1:
        tl.store(logsumexp + heads * rows * SEGMENTS + cell, total_lse)
    else:
        tl.store(logsumexp + row * HEADS + heads, total_lse)


def range_path_attention(
    q: torch.Tensor,
    prefix_k: torch.Tensor,
    prefix_v: torch.Tensor,
    tree_k: torch.Tensor,
    tree_v: torch.Tensor,
    plane: torch.Tensor,
    lo: torch.Tensor,
    hi: torch.Tensor,
    path: torch.Tensor,
    path_mask: torch.Tensor,
    *,
    out_dtype: torch.dtype | None = None,
    tuning: tuple[int, int, int] | None = None,
    partials: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int] | None = None,
    parts: int | None = None,
    segments: tuple[int, int] | None = None,
    ring: int = 0,
    bank: int = -1,
    capacity: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Attend each row to prefix ranges and its in-flight path (module docstring).

    Args:
        out_dtype: dtype of ``out``; defaults to q's (FP32 with ``segments``). FP32
            skips the final rounding.
        tuning: ``(keys per chunk, pipeline stages, warps)``; chosen from the
            program count and the device when omitted.
        partials: ``(out, lse, base, live, stride)`` of results to continue from.
        parts: static bound on ``live``; defaults to ``T // stride``.
        segments: ``(count, keys)``: return ``count`` partial results per row, each
            over ``keys`` positions of every range (``count * keys`` covers them).
        ring, bank: compact prefix rows ``[rows, kv, d]`` (module docstring).
        capacity: positions of a full plane; defaults to ``prefix_k.shape[1]`` of a
            ``[planes, C, kv, d]`` prefix. Ranges are clamped to it.

    Returns:
        ``out`` ``[n, heads, d]`` and ``lse`` ``[n, heads]`` (FP32). A row without
        any key gets zeros and ``-inf``. With ``segments``: the module docstring.
    """
    n, heads, dim = q.shape
    kv_heads, width = prefix_k.shape[-2], path.shape[1]
    if capacity is None:
        assert prefix_k.dim() == 4 and ring == 0
        capacity = prefix_k.shape[1]
    group = heads // kv_heads
    tensors = (q, prefix_k, prefix_v, tree_k, tree_v, plane, lo, hi, path, path_mask)
    assert all(tensor.is_contiguous() for tensor in tensors)
    assert dim >= 16 and dim & (dim - 1) == 0 and group & (group - 1) == 0
    assert plane.shape == lo.shape == hi.shape and plane.shape[-1] == n
    ranges = 1 if plane.dim() == 1 else plane.shape[0]
    count, span = segments or (1, 0)
    cells = n * count
    if segments is not None:
        assert count > 1 and partials is None
        out_dtype = out_dtype or torch.float32
    out = torch.empty((cells, heads, dim), device=q.device, dtype=out_dtype or q.dtype)
    shape = (cells, heads) if segments is None else (heads, cells)
    lse = torch.empty(shape, device=q.device, dtype=torch.float32)
    if partials is None:
        part_out, part_lse, base, live, stride, total, parts = q, lse, q, q, 0, 0, 0
    else:
        part_out, part_lse, base, live, stride = partials
        total = part_out.shape[0]
        parts = max(total // stride, 1) if parts is None else parts
        assert part_lse.shape == (heads, total) and part_out.shape[1:] == q.shape[1:]
        assert base.shape == live.shape == (n,)
        continued = (part_out, part_lse, base, live)
        assert all(tensor.is_contiguous() for tensor in continued)

    def launch(block: int, stages: int, warps: int) -> None:
        _range_path_attention[(cells, kv_heads)](
            q,
            prefix_k,
            prefix_v,
            tree_k,
            tree_v,
            plane,
            lo,
            hi,
            path,
            path_mask,
            part_out,
            part_lse,
            base,
            live,
            out,
            lse,
            n,
            capacity,
            tree_k.shape[1],
            stride,
            total,
            HEADS=heads,
            KV_HEADS=kv_heads,
            HEAD_DIM=dim,
            RANGES=ranges,
            PARTS=parts,
            SEGMENTS=count,
            SEGMENT_KEYS=span,
            PATH_WIDTH=width,
            SCALE=1.0 / math.sqrt(dim),
            BLOCK_K=block,
            PATH_BLOCK=max(16, min(block, triton.next_power_of_2(width))),
            RING=ring,
            BANK=bank,
            num_stages=stages,
            num_warps=warps,
        )

    if tuning is not None:
        launch(*tuning)
        return out, lse
    sms = torch.cuda.get_device_properties(q.device).multi_processor_count
    if cells * kv_heads <= sms and q.device not in _packed_only:
        try:
            launch(*_ONE_PER_SM)
            return out, lse
        except OutOfResources:
            _packed_only.add(q.device)
    launch(*_PACKED)
    return out, lse
