"""Fused nGPT glue. Round explicitly at the native Dory BF16 boundaries."""

import triton
import triton.language as tl


@triton.jit
def _round(x):
    return x.to(tl.bfloat16).to(tl.float32)


@triton.jit
def _unit(x):
    return x * tl.rsqrt(tl.sum(x * x, 0) + 1e-6)


@triton.jit
def _ngpt(X, Y, W, U, O, N: tl.constexpr, B: tl.constexpr, MODE: tl.constexpr):
    i = tl.program_id(0)
    c = tl.arange(0, B)
    mask = c < N
    j = i * N + c
    if MODE == 3:
        g = tl.load(X + i * N * 2 + c, mask, 0.0).to(tl.float32)
        u = tl.load(X + i * N * 2 + c + N, mask, 0.0).to(tl.float32)
        g = _round(g * tl.load(W + c, mask, 0.0))
        u = _round(u * tl.load(U + c, mask, 0.0))
        z = _round(g * tl.sigmoid(g) * u)
    else:
        z = tl.load(X + j, mask, 0.0).to(tl.float32)
        if MODE == 1:
            z = _round(z + tl.load(Y + j, mask, 0.0).to(tl.float32))
        if MODE == 2:
            gate = tl.load(Y + i * 10240 + 6144 + c)
            z = _round(z * tl.sigmoid(gate.to(tl.float32) * tl.load(W + c)))
        if MODE == 4:
            a = _round(_unit(z))
            b = _round(_unit(tl.load(Y + j, mask, 0.0).to(tl.float32)))
            z = a + tl.load(W + c, mask, 0.0) * (b - a)
    tl.store(O + j, _unit(z), mask)


def unit(x, y=None, w=None, u=None, mode=0):
    n = 7168 if mode == 3 else 4096 if mode == 2 else 2560
    o = x.new_empty((len(x), n))
    _ngpt[(len(x),)](x, y, w, u, o, n, triton.next_power_of_2(n), mode, num_warps=4 if n < 7168 else 8)
    return o


@triton.jit
def _place(QKV, Scale, Rot, Pos, Slot, Q, K, V):
    i = tl.program_id(0)
    h = tl.program_id(1)
    c = tl.arange(0, 128)
    pos = tl.load(Pos + i).to(tl.int64)
    cs = tl.load(Rot + pos * 256 + c).to(tl.float32)
    sn = tl.load(Rot + pos * 256 + c + 128).to(tl.float32)
    j = i * 10240 + h * 256 + c
    a = tl.load(QKV + j).to(tl.float32)
    b = tl.load(QKV + j + 128).to(tl.float32)
    l = _round(a * cs - b * sn)
    r = _round(b * cs + a * sn)
    fac = tl.rsqrt(tl.sum(l * l + r * r, 0) + 1e-6)
    l = _round(l * fac)
    r = _round(r * fac)
    if h < 16:
        idx = i.to(tl.int64) * 4096 + h * 256 + c
        tl.store(Q + idx, l * tl.load(Scale + h * 256 + c))
        tl.store(Q + idx + 128, r * tl.load(Scale + h * 256 + c + 128))
    else:
        idx = tl.load(Slot + i).to(tl.int64) * 1024 + (h - 16) * 256 + c
        tl.store(K + idx, l)
        tl.store(K + idx + 128, r)
        tl.store(V + idx, tl.load(QKV + j + 1024))
        tl.store(V + idx + 128, tl.load(QKV + j + 1152))


def place(qkv, scale, rot, pos, slot, k, v):
    q = qkv.new_empty(len(pos), 16, 256)
    _place[(len(pos), 20)](qkv, scale, rot, pos, slot, q, k, v, num_warps=1)
    return q
