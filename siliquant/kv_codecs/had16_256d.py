"""Exact pure-stdlib 16-D and 256-D Sloane Had.16.3 anti-collapse factorized RHT runtime codec."""

from __future__ import annotations

from fractions import Fraction
import hashlib
import json
from typing import Any, Sequence


class KvCodecError(ValueError):
    """Explicit fail-closed validation error (remains active under python3 -O)."""

    def __init__(self, code: str, message: str) -> None:
        self.code = str(code)
        self.message = str(message)
        super().__init__(f"{self.code}: {self.message}")


def require(cond: bool, code: str, message: str) -> None:
    """Fail closed with KvCodecError whenever `cond` is false."""
    if not cond:
        raise KvCodecError(code, message)


def canonical_json_bytes(obj: Any) -> bytes:
    """Serialize `obj` deterministically with sorted keys and finite numbers only."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    """Compute lowercase hexadecimal SHA-256 digest."""
    return hashlib.sha256(data).hexdigest()


_SLOANE_HAD_16_3_STRINGS: tuple[str, ...] = (
    "++++++++++++++++",
    "+-+-+-+-+-+-+-+-",
    "++--++--++--++--",
    "+--++--++--++--+",
    "++++----++++----",
    "+-+--+-++-+--+-+",
    "++----++++----++",
    "+--+-++-+--+-++-",
    "++++++++--------",
    "+++-+------+-+++",
    "++-+---+--+-+++-",
    "++---++---+++--+",
    "+-++-+---+--+-++",
    "+-+---++-+-+++--",
    "+--++-+--++--+-+",
    "+---++-+-+++--+-",
)

SLOANE_HAD_16_3_INT: tuple[tuple[int, ...], ...] = tuple(
    tuple(1 if ch == "+" else -1 for ch in row) for row in _SLOANE_HAD_16_3_STRINGS
)

HAD163_ROW_NEG_MASKS: tuple[int, ...] = (
    0x0000, 0xAAAA, 0xCCCC, 0x6666, 0xF0F0, 0x5A5A, 0x3C3C, 0x9696,
    0xFF00, 0x17E8, 0x8B74, 0x639C, 0x2DD2, 0xC53A, 0x59A6, 0xB14E,
)

SYLVESTER_H16_INT: tuple[tuple[int, ...], ...] = tuple(
    tuple(1 if (((r & c).bit_count() & 1) == 0) else -1 for c in range(16)) for r in range(16)
)

SYLVESTER_H8_INT: tuple[tuple[int, ...], ...] = tuple(
    tuple(1 if (((r & c).bit_count() & 1) == 0) else -1 for c in range(8)) for r in range(8)
)


def splitmix64_next(state: int) -> tuple[int, int]:
    """Deterministic 64-bit SplitMix64 step returning `(next_state, output)`."""
    require(isinstance(state, int) and not isinstance(state, bool), "SEED_TYPE", "state must be int")
    s = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = s
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    z = (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF
    return s, z


def make_rademacher_diag(seed: int, n: int) -> list[int]:
    """Generate a deterministic `+-1` Rademacher diagonal of length `n` via SplitMix64."""
    require(isinstance(n, int) and not isinstance(n, bool) and n > 0, "DIAG_LEN", f"invalid diagonal length: {n}")
    rng = int(seed) & 0xFFFFFFFFFFFFFFFF
    out: list[int] = []
    for _ in range(n):
        rng, r = splitmix64_next(rng)
        out.append(1 if (r & 1) == 0 else -1)
    return out


def verify_hadamard_int(mat: Sequence[Sequence[int]], order: int, label: str = "H") -> dict[str, Any]:
    """Verify exact integer Hadamard orthogonality `H^T H = order * I` and `H H^T = order * I`."""
    require(len(mat) == order and all(len(row) == order for row in mat), "HAD_SHAPE", f"{label}: expected {order}x{order}")
    for r in range(order):
        for c in range(order):
            val = mat[r][c]
            require(
                isinstance(val, int) and not isinstance(val, bool) and val in (-1, 1),
                "HAD_ENTRY",
                f"{label}: entry ({r},{c}) must be +-1, got {val!r}",
            )
    for i in range(order):
        for j in range(order):
            tgt = order if i == j else 0
            dot_row = sum(mat[i][k] * mat[j][k] for k in range(order))
            dot_col = sum(mat[k][i] * mat[k][j] for k in range(order))
            require(dot_row == tgt and dot_col == tgt, "HAD_ORTH", f"{label}: orthogonality failed at ({i},{j})")
    return {"label": label, "order": order, "exact_orthogonal": True}


def _transpose_sq(mat: Sequence[Sequence[int]]) -> list[list[int]]:
    n = len(mat)
    return [[mat[r][c] for r in range(n)] for c in range(n)]


def apply_16_int(mat: Sequence[Sequence[int]], vec: Sequence[int]) -> list[int]:
    """Compute exact integer matrix-vector product `mat * vec` for order 16."""
    require(len(mat) == 16 and len(vec) == 16, "VEC16_LEN", "expected 16x16 matrix and 16-vector")
    return [sum(mat[r][c] * vec[c] for c in range(16)) for r in range(16)]


def apply_16_2stage_int(
    m2: Sequence[Sequence[int]],
    d16: Sequence[int],
    m1: Sequence[Sequence[int]],
    vec: Sequence[int],
) -> list[int]:
    """Compute exact 2-stage 16-D product `m2 * diag(d16) * m1 * vec` (Parseval factor 256)."""
    require(len(d16) == 16 and len(vec) == 16, "STAGE2_16_LEN", "expected length-16 d16 and vec")
    for dv in d16:
        require(isinstance(dv, int) and not isinstance(dv, bool) and dv in (-1, 1), "DIAG_D16_ENTRY", f"bad d16: {dv!r}")
    mid = apply_16_int(m1, vec)
    signed = [d16[i] * mid[i] for i in range(16)]
    return apply_16_int(m2, signed)


def _dot16_off(row: Sequence[int], vec: Sequence[int], off: int) -> int:
    return (
        row[0] * vec[off] + row[1] * vec[off + 1] + row[2] * vec[off + 2] + row[3] * vec[off + 3]
        + row[4] * vec[off + 4] + row[5] * vec[off + 5] + row[6] * vec[off + 6] + row[7] * vec[off + 7]
        + row[8] * vec[off + 8] + row[9] * vec[off + 9] + row[10] * vec[off + 10] + row[11] * vec[off + 11]
        + row[12] * vec[off + 12] + row[13] * vec[off + 13] + row[14] * vec[off + 14] + row[15] * vec[off + 15]
    )


def apply_256_1stage_int(mat: Sequence[Sequence[int]], vec: Sequence[int]) -> list[int]:
    """Compute exact `(mat (x) mat) * vec` in 256-D (Parseval factor 256)."""
    require(len(mat) == 16 and all(len(r) == 16 for r in mat), "MAT16_SHAPE", "expected 16x16 factor matrix")
    require(len(vec) == 256, "VEC256_LEN", f"expected 256-vector, got {len(vec)}")
    tmp = [0] * 256
    for r in range(16):
        off = r * 16
        for c in range(16):
            tmp[off + c] = _dot16_off(mat[c], vec, off)
    out = [0] * 256
    for r in range(16):
        r0, r1, r2, r3, r4, r5, r6, r7, r8, r9, r10, r11, r12, r13, r14, r15 = mat[r]
        off = r * 16
        for c in range(16):
            out[off + c] = (
                r0 * tmp[c] + r1 * tmp[16 + c] + r2 * tmp[32 + c] + r3 * tmp[48 + c]
                + r4 * tmp[64 + c] + r5 * tmp[80 + c] + r6 * tmp[96 + c] + r7 * tmp[112 + c]
                + r8 * tmp[128 + c] + r9 * tmp[144 + c] + r10 * tmp[160 + c] + r11 * tmp[176 + c]
                + r12 * tmp[192 + c] + r13 * tmp[208 + c] + r14 * tmp[224 + c] + r15 * tmp[240 + c]
            )
    return out


def apply_256_factorized_int(
    m_outer: Sequence[Sequence[int]],
    d256: Sequence[int],
    m_inner: Sequence[Sequence[int]],
    vec: Sequence[int],
) -> list[int]:
    """Compute exact `(m_outer (x) m_outer) * diag(d256) * (I_16 (x) m_inner) * vec` (Parseval factor 4096)."""
    require(len(d256) == 256 and len(vec) == 256, "VEC256_LEN", "expected length-256 d256 and vec")
    for dv in d256:
        require(isinstance(dv, int) and not isinstance(dv, bool) and dv in (-1, 1), "DIAG_D256_ENTRY", f"bad d256: {dv!r}")
    u = [0] * 256
    for blk in range(16):
        off = blk * 16
        for i in range(16):
            u[off + i] = d256[off + i] * _dot16_off(m_inner[i], vec, off)
    return apply_256_1stage_int(m_outer, u)


def inverse_256_factorized_int(
    m_outer: Sequence[Sequence[int]],
    d256: Sequence[int],
    m_inner: Sequence[Sequence[int]],
    vec_rot: Sequence[int],
) -> list[int]:
    """Apply exact integer adjoint `(I_16 (x) m_inner^T) * diag(d256) * (m_outer^T (x) m_outer^T) * vec_rot` (yields `4096 * vec`)."""
    require(len(d256) == 256 and len(vec_rot) == 256, "VEC256_LEN", "expected length-256 d256 and vec_rot")
    for dv in d256:
        require(isinstance(dv, int) and not isinstance(dv, bool) and dv in (-1, 1), "DIAG_D256_ENTRY", f"bad d256: {dv!r}")
    m_outer_t = _transpose_sq(m_outer)
    m_inner_t = _transpose_sq(m_inner)
    u_scaled = apply_256_1stage_int(m_outer_t, vec_rot)
    signed = [d256[i] * u_scaled[i] for i in range(256)]
    out = [0] * 256
    for blk in range(16):
        off = blk * 16
        for i in range(16):
            out[off + i] = _dot16_off(m_inner_t[i], signed, off)
    return out


def check_parseval_int(vec: Sequence[int], out: Sequence[int], factor: int, code: str = "PARSEVAL") -> None:
    """Verify exact integer Parseval identity `||out||_2^2 == factor * ||vec||_2^2`."""
    l2_in = sum(v * v for v in vec)
    l2_out = sum(v * v for v in out)
    require(l2_out == factor * l2_in, code, f"Parseval mismatch: expected {factor * l2_in}, got {l2_out}")


def check_unsigned_256_collapse_identity(sylv_16: Sequence[Sequence[int]] = SYLVESTER_H16_INT) -> dict[str, Any]:
    """Prove exact unsigned 2-stage collapse `H_256 o (I_16 (x) H_16) == 16 * (H_16 (x) I_16)` on all 256 basis vectors."""
    ones256 = [1] * 256
    for col in range(256):
        ek = [1 if i == col else 0 for i in range(256)]
        got = apply_256_factorized_int(sylv_16, ones256, sylv_16, ek)
        col_blk, col_in = divmod(col, 16)
        for row in range(256):
            row_blk, row_in = divmod(row, 16)
            expected = 16 * sylv_16[row_blk][col_blk] if row_in == col_in else 0
            require(got[row] == expected, "UNSIG_256_IDENTITY", f"collapse identity mismatch at ({row},{col})")
    return {"checked_basis_vectors": 256, "identity_exact": True}


def _vec_crest_sq_and_nz(vec: Sequence[int]) -> tuple[Fraction, int]:
    l2 = sum(v * v for v in vec)
    require(l2 > 0, "ZERO_NORM", "zero vector has undefined crest factor")
    max_sq = max(v * v for v in vec)
    nz = sum(1 for v in vec if v != 0)
    return Fraction(len(vec) * max_sq, l2), nz


def verify_had16_256d_anticollapse(
    d_seed_16: int = 216016,
    d_seed_256: int = 216256,
) -> dict[str, Any]:
    """Verify 16-D and 256-D Had.16.3 * D * H_16 exact orthogonality, Parseval, and anti-collapse bounds.

    Scope: the anti-collapse bounds are checked for the three probe families at the given diagonal seeds.
    They are not a property of the construction: with other `d_seed_256` values (for example 1, 2, 3, 6, 7,
    216255 and 216257; 29 of the 43 seeds 0..39 and 216255..216257) this check raises
    `ANTI_256_DISPERSION`, and seeds 1 and 7 map a unit vector to only 16 non-zeros. Any orthogonal map
    has some input that it collapses (x = T^T e_0), so the bounds can hold only for chosen probes.
    """
    verify_hadamard_int(SLOANE_HAD_16_3_INT, 16, "SLOANE_HAD_16_3")
    verify_hadamard_int(SYLVESTER_H16_INT, 16, "SYLVESTER_H16")
    for r in range(16):
        mask = HAD163_ROW_NEG_MASKS[r]
        for c in range(16):
            expected = -1 if ((mask >> c) & 1) else 1
            require(SLOANE_HAD_16_3_INT[r][c] == expected, "HAD163_MASK", f"mask mismatch at ({r},{c})")

    # 16-D Walsh probe: Sylvester H_16 collapses 16/16 rows (mean crest^2 = 16); Had.16.3 disperses rows 9..15 (mean 43/4).
    sylv_csqs: list[Fraction] = []
    h3_csqs: list[Fraction] = []
    h3_non_collapse_rows: list[int] = []
    for r in range(16):
        w_row = SYLVESTER_H16_INT[r]
        y_s = apply_16_int(SYLVESTER_H16_INT, w_row)
        y_h = apply_16_int(SLOANE_HAD_16_3_INT, w_row)
        check_parseval_int(w_row, y_s, 16, "PARSEVAL_16_SYLV")
        check_parseval_int(w_row, y_h, 16, "PARSEVAL_16_HAD3")
        cs_s, _ = _vec_crest_sq_and_nz(y_s)
        cs_h, _ = _vec_crest_sq_and_nz(y_h)
        sylv_csqs.append(cs_s)
        h3_csqs.append(cs_h)
        if cs_h < Fraction(16, 1):
            h3_non_collapse_rows.append(r)

    mean_sylv_16 = sum(sylv_csqs, Fraction(0, 1)) / 16
    mean_h3_16 = sum(h3_csqs, Fraction(0, 1)) / 16
    require(mean_sylv_16 == Fraction(16, 1), "SYLV_16_CREST", f"expected 16, got {mean_sylv_16}")
    require(mean_h3_16 == Fraction(43, 4), "HAD3_16_CREST", f"expected 43/4, got {mean_h3_16}")
    require(h3_non_collapse_rows == [9, 10, 11, 12, 13, 14, 15], "HAD3_ROWS", f"got {h3_non_collapse_rows}")

    # 16-D 2-stage Had.16.3 * D_16 * H_16 on e_k: max crest^2 = 9 < 16.
    d16 = make_rademacher_diag(d_seed_16, 16)
    max_ek16_csq = Fraction(0, 1)
    for k in range(16):
        ek = [1 if i == k else 0 for i in range(16)]
        y2 = apply_16_2stage_int(SLOANE_HAD_16_3_INT, d16, SYLVESTER_H16_INT, ek)
        check_parseval_int(ek, y2, 256, "PARSEVAL_16_2STAGE")
        csq, _ = _vec_crest_sq_and_nz(y2)
        if csq > max_ek16_csq:
            max_ek16_csq = csq
    require(max_ek16_csq < Fraction(16, 1), "HAD3_2STAGE_CREST", f"crest^2 too high: {max_ek16_csq}")

    # 256-D factorized Had.16.3_256 * D_256 * (I_16 x H_16) anti-collapse over e_k, strided Walsh, and global Walsh.
    d256 = make_rademacher_diag(d_seed_256, 256)
    ones256 = [1] * 256
    anti_ek_max = Fraction(0, 1)
    anti_ek_min_nz = 256
    anti_strided_max = Fraction(0, 1)
    anti_strided_min_nz = 256
    anti_global_max = Fraction(0, 1)
    anti_global_min_nz = 256

    for idx in range(256):
        ek = [1 if i == idx else 0 for i in range(256)]
        y_ek = apply_256_factorized_int(SLOANE_HAD_16_3_INT, d256, SYLVESTER_H16_INT, ek)
        check_parseval_int(ek, y_ek, 4096, "PARSEVAL_256_EK")
        csq, nz = _vec_crest_sq_and_nz(y_ek)
        anti_ek_max = max(anti_ek_max, csq)
        anti_ek_min_nz = min(anti_ek_min_nz, nz)

        blk_r, in_r = divmod(idx, 16)
        strided = [SYLVESTER_H16_INT[blk_r][b] * (1 if i == in_r else 0) for b in range(16) for i in range(16)]
        y_st = apply_256_factorized_int(SLOANE_HAD_16_3_INT, d256, SYLVESTER_H16_INT, strided)
        check_parseval_int(strided, y_st, 4096, "PARSEVAL_256_STRIDED")
        csq_s, nz_s = _vec_crest_sq_and_nz(y_st)
        anti_strided_max = max(anti_strided_max, csq_s)
        anti_strided_min_nz = min(anti_strided_min_nz, nz_s)

        glob = [SYLVESTER_H16_INT[blk_r][b] * SYLVESTER_H16_INT[in_r][i] for b in range(16) for i in range(16)]
        y_gl = apply_256_factorized_int(SLOANE_HAD_16_3_INT, d256, SYLVESTER_H16_INT, glob)
        check_parseval_int(glob, y_gl, 4096, "PARSEVAL_256_GLOBAL")
        csq_g, nz_g = _vec_crest_sq_and_nz(y_gl)
        anti_global_max = max(anti_global_max, csq_g)
        anti_global_min_nz = min(anti_global_min_nz, nz_g)

    # Confirm unsigned strided collapse witness hits crest^2 = 256 (nz = 1) vs anti-collapse < 16.
    strided_probe = [SYLVESTER_H16_INT[3][b] * (1 if i == 5 else 0) for b in range(16) for i in range(16)]
    y_uns_st = apply_256_factorized_int(SYLVESTER_H16_INT, ones256, SYLVESTER_H16_INT, strided_probe)
    uns_st_csq, uns_st_nz = _vec_crest_sq_and_nz(y_uns_st)
    require(uns_st_csq == Fraction(256, 1) and uns_st_nz == 1, "UNSIG_STRIDED_TRAP", "expected crest^2=256, nz=1")

    for label, csq_v, nz_v in (
        ("e_k", anti_ek_max, anti_ek_min_nz),
        ("strided_walsh", anti_strided_max, anti_strided_min_nz),
        ("global_walsh", anti_global_max, anti_global_min_nz),
    ):
        require(csq_v < Fraction(16, 1) and nz_v > 64, "ANTI_256_DISPERSION", f"{label}: csq={csq_v}, nz={nz_v}")

    # Verify exact integer round-trip on a non-trivial 256-vector.
    sample = [((i * 19 - 7) % 23) - 11 for i in range(256)]
    fwd = apply_256_factorized_int(SLOANE_HAD_16_3_INT, d256, SYLVESTER_H16_INT, sample)
    rec = inverse_256_factorized_int(SLOANE_HAD_16_3_INT, d256, SYLVESTER_H16_INT, fwd)
    require(rec == [4096 * v for v in sample], "ROUNDTRIP_256", "256-D factorized inverse failed")

    return {
        "mean_sylv_16_crest_sq": f"{mean_sylv_16.numerator}/{mean_sylv_16.denominator}",
        "mean_had163_16_crest_sq": f"{mean_h3_16.numerator}/{mean_h3_16.denominator}",
        "had163_non_collapse_walsh_rows": h3_non_collapse_rows,
        "max_ek16_2stage_crest_sq": f"{max_ek16_csq.numerator}/{max_ek16_csq.denominator}",
        "unsigned_256_strided_crest_sq": f"{uns_st_csq.numerator}/{uns_st_csq.denominator}",
        "anti_256_ek_max_crest_sq": f"{anti_ek_max.numerator}/{anti_ek_max.denominator}",
        "anti_256_ek_min_nz": anti_ek_min_nz,
        "anti_256_strided_max_crest_sq": f"{anti_strided_max.numerator}/{anti_strided_max.denominator}",
        "anti_256_strided_min_nz": anti_strided_min_nz,
        "anti_256_global_max_crest_sq": f"{anti_global_max.numerator}/{anti_global_max.denominator}",
        "anti_256_global_min_nz": anti_global_min_nz,
        "roundtrip_256_exact": True,
    }
