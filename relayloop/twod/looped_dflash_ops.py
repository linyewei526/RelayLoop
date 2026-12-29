# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The 2DSD Authors
# Modified by RelayLoop to include only the kernels used for decoding.
"""Tensor movement for padded loop-context drafting, and the kernels of a DFlash-2 drafter."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit
def _norm_rope_place(
    source,
    q_weight,
    k_weight,
    positions,
    rows,
    rope,
    q_out,
    k_out,
    v_out,
    source_group,
    source_row,
    k_weight_group,
    out_group,
    count,
    eps,
    Q_HEADS: tl.constexpr,
    KV_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    HALF: tl.constexpr,
):
    program = tl.program_id(0).to(tl.int64)
    group, row = program // count, program % count
    slot = tl.program_id(1)
    is_q = slot < Q_HEADS
    is_k = (slot >= Q_HEADS) & (slot < Q_HEADS + KV_HEADS)
    is_v = slot >= Q_HEADS + KV_HEADS
    columns = tl.arange(0, HALF)
    base = source + group * source_group + row * source_row + slot * HEAD_DIM
    a = tl.load(base + columns)
    b = tl.load(base + HALF + columns)
    # RMS norm as vllm's rms_norm: FP32 statistics, one rounding of x * scale * weight.
    af, bf = a.to(tl.float32), b.to(tl.float32)
    scale = tl.rsqrt((tl.sum(af * af, axis=0) + tl.sum(bf * bf, axis=0)) / HEAD_DIM + eps)
    k_norm = k_weight + group * k_weight_group
    wa = tl.where(is_q, tl.load(q_weight + columns), tl.load(k_norm + columns)).to(tl.float32)
    wb = tl.where(is_q, tl.load(q_weight + HALF + columns), tl.load(k_norm + HALF + columns)).to(
        tl.float32
    )
    na = (af * scale * wa).to(a.dtype).to(tl.float32)
    nb = (bf * scale * wb).to(a.dtype).to(tl.float32)
    # Neox rotation of the rounded norm output, as vllm's rotary_embedding.
    angle = rope + tl.load(positions + row) * HEAD_DIM
    cos = tl.load(angle + columns).to(tl.float32)
    sin = tl.load(angle + HALF + columns).to(tl.float32)
    oa = tl.where(is_v, a, (na * cos - nb * sin).to(a.dtype))
    ob = tl.where(is_v, b, (nb * cos + na * sin).to(a.dtype))
    every = columns >= 0
    q_at = q_out + row * (Q_HEADS * HEAD_DIM) + slot * HEAD_DIM
    tl.store(q_at + columns, oa, mask=every & is_q)
    tl.store(q_at + HALF + columns, ob, mask=every & is_q)
    target = group * out_group + tl.load(rows + row) * (KV_HEADS * HEAD_DIM)
    k_at = k_out + target + (slot - Q_HEADS) * HEAD_DIM
    tl.store(k_at + columns, oa, mask=every & is_k)
    tl.store(k_at + HALF + columns, ob, mask=every & is_k)
    v_at = v_out + target + (slot - Q_HEADS - KV_HEADS) * HEAD_DIM
    tl.store(v_at + columns, oa, mask=every & is_v)
    tl.store(v_at + HALF + columns, ob, mask=every & is_v)


def norm_rope_place(
    source,
    q_weight,
    k_weight,
    positions,
    rows,
    rope,
    q_out,
    k_out,
    v_out,
    q_heads,
    kv_heads,
    head_dim,
    eps,
):
    """Query/key RMS norm, RoPE and placement of one projection output in a single launch.

    ``source`` is [R, G, (q_heads + 2 * kv_heads) * head_dim]: per row and group the query heads,
    the key heads, then the value heads. Queries are normed with ``q_weight`` [head_dim], rotated by
    ``positions[r]`` and stored at q_out[r]; keys are normed with ``k_weight`` [G, head_dim], rotated
    and stored at k_out[g, rows[r]]; values are copied to v_out[g, rows[r]]. Outputs are contiguous;
    ``q_weight`` and ``q_out`` are unused when q_heads is 0.
    """
    count, groups = source.shape[0], source.shape[1]
    if not count:
        return
    if q_weight is None:
        q_weight, q_out = k_weight, k_out
    _norm_rope_place[(groups * count, q_heads + 2 * kv_heads)](
        source,
        q_weight,
        k_weight,
        positions,
        rows,
        rope,
        q_out,
        k_out,
        v_out,
        source.stride(1),
        source.stride(0),
        k_weight.stride(0) if k_weight.ndim == 2 else 0,
        k_out.stride(0) if k_out.ndim == 4 else 0,
        count,
        eps,
        Q_HEADS=q_heads,
        KV_HEADS=kv_heads,
        HEAD_DIM=head_dim,
        HALF=head_dim // 2,
    )


@triton.jit
def _conv_row(
    x,
    kernels,
    base,
    row,
    slot,
    columns,
    mask,
    SIDE: tl.constexpr,
    TAPS: tl.constexpr,
    GROUP: tl.constexpr,
    WIDTH: tl.constexpr,
):
    """Row ``row`` of the grouped dynamic causal convolution, as FP32."""
    groups = WIDTH // GROUP
    delta = kernels + (row * 2 + SIDE) * TAPS * groups
    total = tl.zeros_like(columns).to(tl.float32)
    for tap in tl.static_range(TAPS):
        value = tl.load(x + (row - tap) * WIDTH + columns, mask=mask & (slot >= tap), other=0).to(
            tl.float32
        )
        coefficient = tl.load(base + tap * WIDTH + columns, mask=mask, other=0).to(tl.float32) + tl.load(
            delta + tap * groups + columns // GROUP, mask=mask, other=0
        ).to(tl.float32)
        total += value * coefficient
    return total


@triton.jit
def _grouped_conv(
    x,
    kernels,
    base,
    slots,
    out,
    SIDE: tl.constexpr,
    TAPS: tl.constexpr,
    GROUP: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    columns = tl.arange(0, BLOCK)
    mask = columns < WIDTH
    total = _conv_row(
        x, kernels, base, row, tl.load(slots + row), columns, mask, SIDE, TAPS, GROUP, WIDTH
    )
    tl.store(out + row * WIDTH + columns, total.to(out.dtype.element_ty), mask=mask)


def grouped_conv(x, kernels, base, slots, side, group):
    """DFlash-2's grouped dynamic causal convolution over the rows of draft blocks, in one launch.

    out[r, c] = sum over taps t <= slots[r] of x[r - t, c] * (base[t, c] + kernels[r, side, t, c // group]):
    ``x`` [R, width] holds the blocks row after row, ``slots`` [R] each row's place in its block, ``base``
    [taps, width] the static kernel and ``kernels`` [R, 2 * taps * (width // group)] the dynamic ones of the
    input (side 0) and output (side 1) convolutions. The sum is FP32 and rounded once.
    """
    rows, width = x.shape
    out = torch.empty_like(x)
    if rows:
        _grouped_conv[(rows,)](
            x,
            kernels,
            base,
            slots,
            out,
            SIDE=side,
            TAPS=base.shape[0],
            GROUP=group,
            WIDTH=width,
            BLOCK=triton.next_power_of_2(width),
        )
    return out


@triton.jit
def _grouped_conv_add_rms_norm(
    x,
    kernels,
    base,
    slots,
    residual,
    weight,
    out_sum,
    out_norm,
    eps,
    TAPS: tl.constexpr,
    GROUP: tl.constexpr,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    columns = tl.arange(0, BLOCK)
    mask = columns < WIDTH
    dtype = x.dtype.element_ty
    update = _conv_row(x, kernels, base, row, tl.load(slots + row), columns, mask, 1, TAPS, GROUP, WIDTH)
    # Rounded where the separate kernels round: the convolution's output, then the sum.
    y = (
        tl.load(residual + row * WIDTH + columns, mask=mask, other=0).to(tl.float32)
        + update.to(dtype).to(tl.float32)
    ).to(dtype)
    tl.store(out_sum + row * WIDTH + columns, y, mask=mask)
    y = y.to(tl.float32)
    scale = tl.rsqrt(tl.sum(y * y, axis=0) / WIDTH + eps)
    w = tl.load(weight + columns, mask=mask, other=0).to(tl.float32)
    tl.store(out_norm + row * WIDTH + columns, (y * scale * w).to(dtype), mask=mask)


def grouped_conv_add_rms_norm(x, kernels, base, slots, group, residual, weight, eps):
    """``add_rms_norm(residual, grouped_conv(x, ..., side=1), weight, eps)`` in one launch, bitwise: the sum of
    a residual stream and a sublayer's convolved output, and that sum's RMS norm."""
    rows, width = x.shape
    out_sum, out_norm = torch.empty_like(x), torch.empty_like(x)
    if rows:
        _grouped_conv_add_rms_norm[(rows,)](
            x,
            kernels,
            base,
            slots,
            residual,
            weight,
            out_sum,
            out_norm,
            eps,
            TAPS=base.shape[0],
            GROUP=group,
            WIDTH=width,
            BLOCK=triton.next_power_of_2(width),
        )
    return out_sum, out_norm


@triton.jit
def _candidate_walk(
    values,
    ids,
    projected,
    predecessor,
    successor,
    heads,
    out,
    slots,
    top,
    rank,
    TOP: tl.constexpr,
    RANK: tl.constexpr,
):
    block = tl.program_id(0).to(tl.int64)
    columns = tl.arange(0, RANK)
    places = tl.arange(0, TOP)
    in_rank, in_top = columns < rank, places < top
    previous = tl.load(heads + block)
    for slot in range(slots):
        row = block * slots + slot
        context = tl.load(predecessor + previous * rank + columns, mask=in_rank, other=0).to(
            tl.float32
        ) * tl.load(projected + row * rank + columns, mask=in_rank, other=0).to(tl.float32)
        candidates = tl.load(ids + row * top + places, mask=in_top, other=0)
        rows = tl.load(
            successor + candidates[:, None] * rank + columns[None, :],
            mask=in_top[:, None] & in_rank[None, :],
            other=0,
        ).to(tl.float32)
        scores = tl.load(values + row * top + places, mask=in_top, other=float("-inf")).to(
            tl.float32
        ) + tl.sum(rows * context[None, :], axis=1)
        previous = tl.load(ids + row * top + tl.argmax(scores, axis=0))
        tl.store(out + row, previous)


def candidate_walk(values, ids, projected, predecessor, successor, heads):
    """DFlash-2's candidate selector over ``heads.shape[0]`` blocks of the same length, in one launch.

    Per block, slot after slot: the token is the candidate ``ids[b, s, j]`` with the largest
    values[b, s, j] + sum_r predecessor[previous, r] * projected[b, s, r] * successor[ids[b, s, j], r], the
    first on ties, where ``previous`` is the block's ``heads`` token and then the token of the slot before.
    ``values`` and ``ids`` are [B, S, K], ``projected`` [B, S, rank]; scores are FP32. Returns the tokens [B, S].
    """
    blocks, slots, top = ids.shape
    rank = projected.shape[-1]
    out = torch.empty(blocks, slots, device=ids.device, dtype=torch.long)
    if blocks and slots:
        _candidate_walk[(blocks,)](
            values,
            ids,
            projected,
            predecessor,
            successor,
            heads,
            out,
            slots,
            top,
            rank,
            TOP=triton.next_power_of_2(top),
            RANK=triton.next_power_of_2(rank),
        )
    return out
