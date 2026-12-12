"""Zero-BPW Linear-RoPE k_bias separator, exact KV streaming bitwidth accounting, and 2-bit/3-bit packers."""

from __future__ import annotations

from fractions import Fraction
import math
import random
from typing import Any, Sequence

from .had16_256d import KvCodecError, require

QWEN2_HEAD_DIM = 128
QWEN2_ROPE_THETA = 1_000_000.0


def _require_int(val: Any, label: str) -> int:
    require(isinstance(val, int) and not isinstance(val, bool), "INT_TYPE", f"{label} must be strict int, got {val!r}")
    return int(val)


def apply_rope_exact_q(
    vec: Sequence[Fraction | int],
    cos_h: Sequence[Fraction | int],
    sin_h: Sequence[Fraction | int],
) -> list[Fraction]:
    """Apply exact pure-Q half-split RoPE rotation to an even-length vector."""
    n = len(vec)
    require(n > 0 and (n % 2 == 0), "ROPE_DIM", f"RoPE vector length must be positive even, got {n}")
    half = n // 2
    require(len(cos_h) == half and len(sin_h) == half, "ROPE_FREQ_LEN", "cos/sin length must equal head_dim // 2")
    xs = [Fraction(v) for v in vec]
    cs = [Fraction(c) for c in cos_h]
    ss = [Fraction(s) for s in sin_h]
    out: list[Fraction] = [Fraction(0, 1)] * n
    for i in range(half):
        x0 = xs[i]
        x1 = xs[i + half]
        c = cs[i]
        s = ss[i]
        out[i] = x0 * c - x1 * s
        out[i + half] = x1 * c + x0 * s
    return out


def build_rope_inv_freq(head_dim: int = QWEN2_HEAD_DIM, theta: float = QWEN2_ROPE_THETA) -> list[float]:
    """Compute standard rotary inverse frequencies `theta^(-2i / head_dim)`."""
    d = _require_int(head_dim, "head_dim")
    require(d > 0 and (d % 2 == 0), "ROPE_DIM", f"invalid head_dim: {d}")
    require(math.isfinite(theta) and theta > 1.0, "ROPE_THETA", f"invalid theta: {theta}")
    return [1.0 / (float(theta) ** (float(2 * k) / float(d))) for k in range(d // 2)]


def apply_rope_f64(vec: Sequence[float], pos_t: int, inv_freq: Sequence[float]) -> list[float]:
    """Apply float64 half-split RoPE rotation at position `pos_t`."""
    t = _require_int(pos_t, "pos_t")
    require(t >= 0, "ROPE_POS", f"position must be non-negative, got {t}")
    n = len(vec)
    half = n // 2
    require(n > 0 and (n % 2 == 0) and len(inv_freq) == half, "ROPE_SHAPE", "shape mismatch in apply_rope_f64")
    out = [0.0] * n
    for i in range(half):
        x0 = float(vec[i])
        x1 = float(vec[i + half])
        require(math.isfinite(x0) and math.isfinite(x1), "ROPE_NONFINITE", "non-finite RoPE input")
        ang = float(t) * float(inv_freq[i])
        c = math.cos(ang)
        s = math.sin(ang)
        out[i] = x0 * c - x1 * s
        out[i + half] = x1 * c + x0 * s
    return out


def separate_and_reconstruct_kv_kbias_q(
    k_linear: Sequence[Fraction | int],
    k_bias: Sequence[Fraction | int],
    cos_h: Sequence[Fraction | int],
    sin_h: Sequence[Fraction | int],
) -> dict[str, Any]:
    """Verify exact 0-bpw separation `RoPE(W_k h + b_k) == RoPE(W_k h) + RoPE(b_k)` over Q.

    Scope: this checks that the rotation is applied linearly, which over Q holds for any linear map; it does
    not check `apply_rope_exact_q` against a reference RoPE. "0-bpw" means no extra KV-cache bits per token:
    `b_k` stays in the weights and `RoPE_t(b_k)` is recomputed at each position. `k_bias_extra_bpw` is that
    accounting, not a measured quantity.
    """
    require(len(k_linear) == len(k_bias), "KBIAS_LEN", "k_linear and k_bias lengths must match")
    k_lin_q = [Fraction(v) for v in k_linear]
    k_bias_q = [Fraction(v) for v in k_bias]
    k_sum_q = [a + b for a, b in zip(k_lin_q, k_bias_q)]
    lhs = apply_rope_exact_q(k_sum_q, cos_h, sin_h)
    rot_sig = apply_rope_exact_q(k_lin_q, cos_h, sin_h)
    rot_bias = apply_rope_exact_q(k_bias_q, cos_h, sin_h)
    rhs = [a + b for a, b in zip(rot_sig, rot_bias)]
    max_err = max((abs(a - b) for a, b in zip(lhs, rhs)), default=Fraction(0, 1))
    require(max_err == Fraction(0, 1), "ROPE_LINEARITY_ERR", f"non-zero RoPE separation error: {max_err}")
    return {
        "rotated_signal": rot_sig,
        "rotated_bias": rot_bias,
        "reconstructed_key": rhs,
        "max_abs_err_q": "0",
        "k_bias_extra_bpw": 0.0,
    }


def exact_streaming_kv_bytes_per_head(
    seq_len: int,
    *,
    mode: str,
    codec: str,
    k_bits: int,
    v_bits: int,
    sink_tokens: int,
) -> tuple[int, int]:
    """Exact pure-int KV byte accounting per head at `seq_len` for BF16, scalar RHT, V120, and V720."""
    n = _require_int(seq_len, "seq_len")
    s_tok = _require_int(sink_tokens, "sink_tokens")
    require(n >= 0 and s_tok >= 0, "NEG_LEN", f"seq_len and sink_tokens must be >= 0, got {n}, {s_tok}")
    if mode == "bf16":
        return n * 256, n * 256
    n_sink = min(n, s_tok)
    n_body = n - n_sink
    if codec == "scalar_rht":
        require(k_bits in (2, 3) and v_bits in (2, 3), "SCALAR_BITS", f"unsupported scalar bits: {k_bits}/{v_bits}")
        k_vec_b = 49 if k_bits == 3 else 33
        v_vec_b = 49 if v_bits == 3 else 33
        return n_sink * 256 + n_body * k_vec_b, n_sink * 256 + n_body * v_vec_b
    if codec == "vq_v120":
        return n_sink * 256 + n_body * 92, n_sink * 256 + n_body * 92
    if codec == "vq_v720":
        return n_sink * 256 + n_body * 64, n_sink * 256 + n_body * 64
    raise KvCodecError("UNSUPPORTED_CODEC", f"unsupported codec: {codec!r}")


def pack_2bit_block128(codes: Sequence[int]) -> bytes:
    """Pack 128 unsigned 2-bit codes (`0..3`) into exactly 32 bytes (4 codes per byte, LSB-first)."""
    require(len(codes) == 128, "PACK2_LEN", f"expected 128 codes, got {len(codes)}")
    out = bytearray(32)
    for byte_i in range(32):
        off = byte_i * 4
        acc = 0
        for lane in range(4):
            val = _require_int(codes[off + lane], f"codes[{off + lane}]")
            require(0 <= val <= 3, "PACK2_RANGE", f"2-bit code out of range: {val}")
            acc |= val << (2 * lane)
        out[byte_i] = acc
    return bytes(out)


def unpack_2bit_block128(payload: bytes) -> list[int]:
    """Unpack 32 bytes into 128 unsigned 2-bit codes (`0..3`)."""
    require(isinstance(payload, (bytes, bytearray)) and len(payload) == 32, "UNPACK2_LEN", "expected 32 bytes")
    out: list[int] = []
    for b in payload:
        out.append(b & 3)
        out.append((b >> 2) & 3)
        out.append((b >> 4) & 3)
        out.append((b >> 6) & 3)
    return out


def pack_3bit_block128(codes: Sequence[int]) -> bytes:
    """Pack 128 unsigned 3-bit codes (`0..7`) into exactly 48 bytes (8 codes per 3-byte group, LSB-first)."""
    require(len(codes) == 128, "PACK3_LEN", f"expected 128 codes, got {len(codes)}")
    out = bytearray(48)
    for grp in range(16):
        off = grp * 8
        bits24 = 0
        for lane in range(8):
            val = _require_int(codes[off + lane], f"codes[{off + lane}]")
            require(0 <= val <= 7, "PACK3_RANGE", f"3-bit code out of range: {val}")
            bits24 |= val << (3 * lane)
        b_off = grp * 3
        out[b_off] = bits24 & 0xFF
        out[b_off + 1] = (bits24 >> 8) & 0xFF
        out[b_off + 2] = (bits24 >> 16) & 0xFF
    return bytes(out)


def unpack_3bit_block128(payload: bytes) -> list[int]:
    """Unpack 48 bytes into 128 unsigned 3-bit codes (`0..7`)."""
    require(isinstance(payload, (bytes, bytearray)) and len(payload) == 48, "UNPACK3_LEN", "expected 48 bytes")
    out: list[int] = []
    for grp in range(16):
        b_off = grp * 3
        bits24 = payload[b_off] | (payload[b_off + 1] << 8) | (payload[b_off + 2] << 16)
        for lane in range(8):
            out.append((bits24 >> (3 * lane)) & 7)
    return out


def verify_linear_rope_kbias_zero_bpw(ref_ctx_len: int = 2048, sink_tokens: int = 4) -> dict[str, Any]:
    """Verify pure-Q and float64 Linear-RoPE k_bias separation, bit-packers, and exact BPW ratios."""
    pythag = (
        (Fraction(3, 5), Fraction(4, 5)),
        (Fraction(5, 13), Fraction(12, 13)),
        (Fraction(8, 17), Fraction(15, 17)),
        (Fraction(7, 25), Fraction(24, 25)),
        (Fraction(-20, 29), Fraction(21, 29)),
        (Fraction(-12, 37), Fraction(-35, 37)),
    )
    rng = random.Random(220001)
    for trial in range(8):
        cos_h = [pythag[(trial + k) % len(pythag)][0] for k in range(64)]
        sin_h = [pythag[(trial + k) % len(pythag)][1] for k in range(64)]
        for c, s in zip(cos_h, sin_h):
            require(c * c + s * s == Fraction(1, 1), "PYTHAG_UNIT", "non-unit rational rotation")
        k_lin = [Fraction(rng.randint(-50, 50), 7) for _ in range(128)]
        k_bias = [Fraction(rng.randint(-320, 320), 1) for _ in range(128)]
        separate_and_reconstruct_kv_kbias_q(k_lin, k_bias, cos_h, sin_h)

    inv_freq = build_rope_inv_freq(QWEN2_HEAD_DIM, QWEN2_ROPE_THETA)
    max_f64_err = 0.0
    for pos_t in (0, 1, 4, 17, 512, 2047):
        xf = [rng.uniform(-10.0, 10.0) for _ in range(128)]
        bf = [rng.uniform(-316.0, 316.0) for _ in range(128)]
        lhs = apply_rope_f64([a + b for a, b in zip(xf, bf)], pos_t, inv_freq)
        rhs_x = apply_rope_f64(xf, pos_t, inv_freq)
        rhs_b = apply_rope_f64(bf, pos_t, inv_freq)
        for a, bx, bb in zip(lhs, rhs_x, rhs_b):
            max_f64_err = max(max_f64_err, abs(a - (bx + bb)))
    require(max_f64_err < 1e-11, "ROPE_F64_DRIFT", f"float64 RoPE linearity drift too high: {max_f64_err}")

    # Exhaustive 4x2-bit byte bijection and 3-bit block round-trip.
    for b_val in range(256):
        block = [((b_val >> (2 * (i & 3))) & 3) for i in range(128)]
        packed = pack_2bit_block128(block)
        require(packed[0] == b_val and unpack_2bit_block128(packed) == block, "PACK2_BIJECTION", f"failed at {b_val}")
    codes3 = [(i * 5 + 3) & 7 for i in range(128)]
    require(unpack_3bit_block128(pack_3bit_block128(codes3)) == codes3, "PACK3_ROUNDTRIP", "3-bit pack round-trip failed")

    # Exact Fraction BPW accounting at ref_ctx_len.
    ek_2b_s4, ev_2b_s4 = exact_streaming_kv_bytes_per_head(
        ref_ctx_len, mode="quant", codec="scalar_rht", k_bits=2, v_bits=2, sink_tokens=sink_tokens
    )
    bpw_2b_s4 = Fraction(16 * (ek_2b_s4 + ev_2b_s4), ref_ctx_len * 512)
    ek_32_s0, ev_32_s0 = exact_streaming_kv_bytes_per_head(
        ref_ctx_len, mode="quant", codec="scalar_rht", k_bits=3, v_bits=2, sink_tokens=0
    )
    bpw_32_s0 = Fraction(16 * (ek_32_s0 + ev_32_s0), ref_ctx_len * 512)
    ek_33_s0, ev_33_s0 = exact_streaming_kv_bytes_per_head(
        ref_ctx_len, mode="quant", codec="scalar_rht", k_bits=3, v_bits=3, sink_tokens=0
    )
    bpw_33_s0 = Fraction(16 * (ek_33_s0 + ev_33_s0), ref_ctx_len * 512)
    ek_v720_s0, ev_v720_s0 = exact_streaming_kv_bytes_per_head(
        ref_ctx_len, mode="quant", codec="vq_v720", k_bits=0, v_bits=0, sink_tokens=0
    )
    bpw_v720_s0 = Fraction(16 * (ek_v720_s0 + ev_v720_s0), ref_ctx_len * 512)

    require(bpw_2b_s4 == Fraction(17119, 8192), "BPW_2B_S4", f"unexpected 2b sink4 bpw: {bpw_2b_s4}")
    require(bpw_32_s0 == Fraction(41, 16), "BPW_32_S0", f"unexpected 3b/2b bpw: {bpw_32_s0}")
    require(bpw_33_s0 == Fraction(49, 16), "BPW_33_S0", f"unexpected 3b/3b bpw: {bpw_33_s0}")
    require(bpw_v720_s0 == Fraction(4, 1), "BPW_V720_S0", f"unexpected V720 bpw: {bpw_v720_s0}")

    return {
        "rope_exact_q_max_err": "0",
        "rope_f64_max_err_lt_1e11": True,
        "k_bias_extra_bpw": 0.0,
        "pack_2bit_exhaustive_ok": True,
        "pack_3bit_roundtrip_ok": True,
        "bpw_2b_sink4_l2048": f"{bpw_2b_s4.numerator}/{bpw_2b_s4.denominator}",
        "bpw_3b2b_s0": f"{bpw_32_s0.numerator}/{bpw_32_s0.denominator}",
        "bpw_3b3b_s0": f"{bpw_33_s0.numerator}/{bpw_33_s0.denominator}",
        "bpw_v720_s0": f"{bpw_v720_s0.numerator}/{bpw_v720_s0.denominator}",
    }
