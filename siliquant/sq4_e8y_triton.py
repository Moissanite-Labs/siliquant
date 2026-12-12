# SPDX-License-Identifier: Apache-2.0
"""CUDA inference for SQ4_E8Y-PCWSC-v2, with FP32 accumulation."""

import triton
import triton.language as tl


@triton.jit
def _butterfly(t):
    a, b = tl.split(t)
    return a + b, a - b


@triton.jit
def _transform(X, Inv, XT, K: tl.constexpr, BLOCK: tl.constexpr):
    # BLOCK divides K. Each of the three splits removes one low index bit.
    offset = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + offset) * tl.load(Inv + offset % K)
    p, n = _butterfly(tl.reshape(x, (BLOCK // 8, 2, 2, 2)))
    pp, pn = _butterfly(p)
    np, nn = _butterfly(n)
    a, e = _butterfly(pp)
    c, g = _butterfly(pn)
    b, f = _butterfly(np)
    d, h = _butterfly(nn)
    even = tl.join(tl.join(a, e), tl.join(c, g))
    odd = tl.join(tl.join(b, f), tl.join(d, h))
    y = tl.reshape(tl.join(even, odd), (BLOCK,))
    tl.store(XT + offset, y * 0.3535533905932738)


@triton.jit
def _unpack(Packed, rows, sb, M: tl.constexpr, K: tl.constexpr, ROWS: tl.constexpr):
    # One 4-byte aligned header per row. Expand each subscale only after
    # rounding both divisions, in the same order as the checkpoint decoder.
    base = Packed + (rows.to(tl.int64) * (K // 256) + sb) * 144
    live = rows < M
    d = tl.load(base.to(tl.pointer_type(tl.float32)), live, 0.0)
    sc = tl.load(base[:, None] + 4 + tl.arange(0, 8)[None, :], live[:, None], 0)
    step = tl.div_rn(tl.div_rn(d[:, None] * sc.to(tl.float32), 255.0), 15.5)
    step = tl.where(sc == 0, 0.0, tl.maximum(step, 1.0e-12))

    # Low nibble first. One little-endian coset bit shifts all eight coordinates.
    bits = tl.load((base + 12).to(tl.pointer_type(tl.uint32)), live, 0)
    shift = (bits[:, None] >> tl.arange(0, 32)[None, :]) & 1
    data = tl.load(base[:, None] + 16 + tl.arange(0, 128)[None, :], live[:, None], 0)
    pairs = tl.join(data & 15, data >> 4)
    n = tl.reshape(pairs, (ROWS, 32, 8)).to(tl.int32)
    z = 2 * n + (shift.to(tl.int32) - 16)[:, :, None]
    q = tl.reshape(z, (ROWS, 8, 32)).to(tl.float32) * step[:, :, None]
    return tl.reshape(q, (ROWS, 256))


@triton.autotune(
    configs=[triton.Config({"ROWS": r}, num_warps=r, num_stages=1) for r in (1, 4)],
    key=["B", "M", "K", "SPLITS"],
)
@triton.jit
def _decode(
    XT,
    Packed,
    Partial,
    B: tl.constexpr,
    M: tl.constexpr,
    K: tl.constexpr,
    SPLITS: tl.constexpr,
    BATCH: tl.constexpr,
    ROWS: tl.constexpr,
):
    # Assign one warp per output row. The same 256 values serve the whole
    # decode batch, including any masked lanes in its last power of two.
    split = tl.program_id(1)
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    tokens = tl.arange(0, BATCH)
    acc = tl.zeros((BATCH, ROWS), tl.float32)
    for sb in range(split, K // 256, SPLITS):
        q = _unpack(Packed, rows, sb, M, K, ROWS)
        col = sb * 256 + tl.arange(0, 256)
        if B == 1:
            x = tl.load(XT + col)
            acc += tl.sum(x[None, :] * q, axis=1)[None, :]
        else:
            xb = tl.load(XT + tokens[:, None] * K + col[None, :], tokens[:, None] < B, 0.0)
            acc += tl.sum(xb[:, None, :] * q[None, :, :], axis=2)
    dest = (split * B + tokens[:, None]) * M + rows[None, :]
    tl.store(Partial + dest, acc, (tokens[:, None] < B) & (rows[None, :] < M))


@triton.autotune(
    configs=[
        triton.Config({"ROWS": 16, "BATCH": 16}, num_warps=4, num_stages=1),
        triton.Config({"ROWS": 16, "BATCH": 32}, num_warps=8, num_stages=1),
        triton.Config({"ROWS": 32, "BATCH": 16}, num_warps=8, num_stages=1),
    ],
    key=["B", "M", "K"],
)
@triton.jit
def _prefill(
    XT, Packed, Out, B, M: tl.constexpr, K: tl.constexpr, BATCH: tl.constexpr, ROWS: tl.constexpr
):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    tokens = tl.program_id(1) * BATCH + tl.arange(0, BATCH)
    acc = tl.zeros((BATCH, ROWS), tl.float32)
    for sb in range(K // 256):
        q = _unpack(Packed, rows, sb, M, K, ROWS)
        col = sb * 256 + tl.arange(0, 256)
        src = tokens.to(tl.int64)[:, None] * K + col[None, :]
        x = tl.load(XT + src, tokens[:, None] < B, 0.0)
        # Sum each superblock separately. Carrying the same
        # accumulator through every FMA magnifies error at long K.
        part = tl.dot(x, tl.trans(q), input_precision="ieee")
        acc = tl.where(sb == 0, part, acc + part)
    dest = tokens.to(tl.int64)[:, None] * M + rows[None, :]
    tl.store(Out + dest, acc, (tokens[:, None] < B) & (rows[None, :] < M))


def linear(x, packed, inv):
    """Multiply contiguous CUDA tensors [B,K], [M,K/256,144], [K] into FP32 [B,M]."""
    import torch

    b, k = x.shape
    m = packed.shape[0]
    if (
        k == 0
        or k % 256
        or packed.shape != (m, k // 256, 144)
        or inv.shape != (k,)
        or x.dtype != torch.float32
        or inv.dtype != torch.float32
        or packed.dtype != torch.uint8
        or not x.is_cuda
        or packed.device != x.device
        or inv.device != x.device
        or not all(t.is_contiguous() for t in (x, packed, inv))
    ):
        raise ValueError(
            "Expected contiguous FP32 activations and scales, and packed SQ4_E8Y CUDA weights"
        )
    if not b or not m:
        return x.new_empty((b, m))
    with torch.cuda.device(x.device):
        if packed.data_ptr() % 4:
            packed = packed.clone()
        xt = torch.empty_like(x)
        _transform[(b * k // 256,)](x, inv, xt, k, 256, num_warps=1)
        if b <= 8:
            # Disjoint partial sums keep autotuning and repeated runs free of
            # atomic accumulation. At most 8 * B * M floats for the partials.
            splits = min(8, max(1, k // 2048))
            partial = x.new_empty((splits, b, m))

            def decode_grid(c):
                return triton.cdiv(m, c["ROWS"]), splits

            _decode[decode_grid](xt, packed, partial, b, m, k, splits, triton.next_power_of_2(b))
            return partial[0] if splits == 1 else partial.sum(dim=0)
        out = x.new_empty((b, m))

        def prefill_grid(c):
            return triton.cdiv(m, c["ROWS"]), triton.cdiv(b, c["BATCH"])

        _prefill[prefill_grid](xt, packed, out, b, m, k)
        return out
