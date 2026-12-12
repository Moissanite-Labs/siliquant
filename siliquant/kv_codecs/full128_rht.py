"""Full-128D flat orthogonal transforms: H_8 (x) Had.16.3 RHT and non-symmetric Paley P_128 (p=127)."""

from __future__ import annotations

from fractions import Fraction
import random
from typing import Any, Sequence

from .had16_256d import (
    SLOANE_HAD_16_3_INT,
    SYLVESTER_H8_INT,
    make_rademacher_diag,
    require,
)

PALEY_PRIME_128 = 127


def build_h8_had163_int(s_seed: int = 223100) -> list[list[int]]:
    """Construct exact flat `+-1` full-128D `(H_8 (x) I_16) * diag(s) * (I_8 (x) Had.16.3)`."""
    s_diag = make_rademacher_diag(s_seed, 128)
    mat = [[0] * 128 for _ in range(128)]
    for br in range(8):
        for bc in range(8):
            h8_v = SYLVESTER_H8_INT[br][bc]
            for r in range(16):
                sv = s_diag[bc * 16 + r]
                row_idx = br * 16 + r
                for c in range(16):
                    mat[row_idx][bc * 16 + c] = h8_v * sv * SLOANE_HAD_16_3_INT[r][c]
    return mat


def build_h8_had163_rht_int(d_seed: int = 219100, s_seed: int = 223100) -> list[list[int]]:
    """Construct exact randomized full-128D `H_8_Had16_3 * diag(d_128)` with flat `+-1` entries."""
    bare = build_h8_had163_int(s_seed=s_seed)
    d_diag = make_rademacher_diag(d_seed, 128)
    return [[bare[r][c] * d_diag[c] for c in range(128)] for r in range(128)]


def build_paley_p128_int(prime: int = PALEY_PRIME_128) -> list[list[int]]:
    """Construct exact Paley Type-I Hadamard matrix `P_128` (`p=127`, skew-conference + `I`, non-symmetric)."""
    require(prime == 127, "PALEY_PRIME", f"expected Paley prime 127, got {prime}")
    qr = {(x * x) % prime for x in range(1, prime)}
    mat = [[0] * 128 for _ in range(128)]
    mat[0][0] = 1
    for j in range(1, 128):
        mat[0][j] = 1
        mat[j][0] = -1
    for i in range(prime):
        for j in range(prime):
            if i == j:
                mat[i + 1][j + 1] = 1
            else:
                mat[i + 1][j + 1] = 1 if ((i - j) % prime) in qr else -1
    return mat


def build_paley_p128_rht_int(d_seed: int = 219100, prime: int = PALEY_PRIME_128) -> list[list[int]]:
    """Construct exact randomized Paley Type-I transform `P_128 * diag(d_128)`."""
    bare = build_paley_p128_int(prime=prime)
    d_diag = make_rademacher_diag(d_seed, 128)
    return [[bare[r][c] * d_diag[c] for c in range(128)] for r in range(128)]


def verify_int_hadamard128(mat: Sequence[Sequence[int]], label: str = "M128") -> dict[str, Any]:
    """Verify flat `+-1` entries and exact orthogonality `M M^T = 128 I_128`."""
    require(len(mat) == 128 and all(len(row) == 128 for row in mat), "H128_SHAPE", f"{label}: bad shape")
    for r in range(128):
        for c in range(128):
            v = mat[r][c]
            require(isinstance(v, int) and not isinstance(v, bool) and v in (-1, 1), "H128_FLAT", f"{label}: non +-1 at ({r},{c})")
    for i in range(128):
        ri = mat[i]
        for j in range(i, 128):
            rj = mat[j]
            dot = sum(a * b for a, b in zip(ri, rj))
            exp = 128 if i == j else 0
            require(dot == exp, "H128_ORTH", f"{label}: orthogonality failed at ({i},{j}): {dot} != {exp}")
    is_sym = all(mat[i][j] == mat[j][i] for i in range(128) for j in range(i + 1, 128))
    return {"label": label, "order": 128, "flat_pm1": True, "exact_orthogonal": True, "is_symmetric": is_sym}


def rotate_128_int(mat: Sequence[Sequence[int]], vec: Sequence[int]) -> list[int]:
    """Apply row-vector forward rotation `y = vec @ mat^T` (`y[r] = sum_k vec[k] * mat[r][k]`)."""
    require(len(mat) == 128 and len(vec) == 128, "ROT128_LEN", "expected 128x128 matrix and 128-vector")
    return [sum(vec[k] * mat[r][k] for k in range(128)) for r in range(128)]


def unrotate_128_int(mat: Sequence[Sequence[int]], vec_rot: Sequence[int]) -> list[int]:
    """Apply exact adjoint inverse `x_scaled = vec_rot @ mat` (equals `128 * x`, valid for non-symmetric `mat`)."""
    require(len(mat) == 128 and len(vec_rot) == 128, "UNROT128_LEN", "expected 128x128 matrix and 128-vector")
    return [sum(vec_rot[r] * mat[r][c] for r in range(128)) for c in range(128)]


def verify_nonsymmetric_paley_roundtrip(seed: int = 225001) -> dict[str, Any]:
    """Verify Paley `P_128` is strictly non-symmetric and that transpose-aware inverse is exact (while wrong `P^T` fails)."""
    paley = build_paley_p128_int(127)
    info = verify_int_hadamard128(paley, "Paley_P128")
    require(not info["is_symmetric"], "PALEY_SYMMETRIC", "Paley P_128 must be strictly non-symmetric")
    rng = random.Random(seed)
    x = [rng.randint(-17, 17) for _ in range(128)]
    y = rotate_128_int(paley, x)
    x_exact = unrotate_128_int(paley, y)
    expected = [128 * v for v in x]
    require(x_exact == expected, "PALEY_ROUNDTRIP", "exact adjoint roundtrip failed")
    # Applying forward rotation again instead of adjoint (assuming symmetry) must NOT recover 128*x.
    x_wrong = rotate_128_int(paley, y)
    require(x_wrong != expected, "PALEY_WRONG_INV_UNDETECTED", "non-symmetric decoy unexpectedly matched")
    return {
        "is_symmetric": False,
        "adjoint_roundtrip_exact": True,
        "symmetric_assumption_rejected": True,
    }


def check_single_channel_spike_crest_128(mat: Sequence[Sequence[int]]) -> dict[str, Any]:
    """Verify exact worst-case single-channel spike crest^2 over all 128 canonical basis vectors `e_k`."""
    require(len(mat) == 128 and all(len(r) == 128 for r in mat), "SPIKE128_SHAPE", "expected 128x128 matrix")
    max_csq = Fraction(0, 1)
    for k in range(128):
        col = [mat[r][k] for r in range(128)]
        l2 = sum(v * v for v in col)
        require(l2 > 0, "SPIKE128_ZERO", f"zero column {k}")
        csq = Fraction(128 * max(v * v for v in col), l2)
        if csq > max_csq:
            max_csq = csq
    return {
        "max_spike_crest_sq": f"{max_csq.numerator}/{max_csq.denominator}",
        "is_flat_crest_1": max_csq == Fraction(1, 1),
    }
