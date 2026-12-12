#!/usr/bin/env python3
"""Offline pure-stdlib CPU verifier for the KV-Cache k_bias / Full-128D / Paley / V720-64B & Zero-Label QA study.

Verifies all exact algebraic identities, Q(sqrt(5)) 600-cell/V720 geometry, exact bitwidth
accounting, 26-arm Pareto dominance, 4-token sink redundancy, certified softmax pruning bounds,
and honest negative zero-label QA self-distillation verdicts strictly on CPU with zero GPU imports.
"""

from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
from itertools import combinations, permutations, product
import json
import math
from pathlib import Path
import random
import sys
from typing import Any, Sequence


class StudyVerificationError(ValueError):
    """Fail-closed verification error (active under python3 -O)."""

    def __init__(self, code: str, message: str) -> None:
        self.code = str(code)
        self.message = str(message)
        super().__init__(f"{self.code}: {self.message}")


def require(cond: bool, code: str, message: str) -> None:
    if not cond:
        raise StudyVerificationError(code, message)


def _reject_bad_const(tok: str) -> Any:
    raise StudyVerificationError("JSON_NONFINITE", f"forbidden JSON constant: {tok!r}")


def _reject_dup_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise StudyVerificationError("JSON_DUP_KEY", f"duplicate key: {k!r}")
        out[k] = v
    return out


def load_json_strict(path: Path) -> Any:
    require(path.is_file() and not path.is_symlink(), "MISSING_FILE", f"missing regular file: {path}")
    raw = path.read_text(encoding="utf-8")
    return json.loads(raw, parse_constant=_reject_bad_const, object_pairs_hook=_reject_dup_keys)


def canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


_HAD_16_3_STRINGS: tuple[str, ...] = (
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
    tuple(1 if ch == "+" else -1 for ch in row) for row in _HAD_16_3_STRINGS
)
SYLVESTER_H8_INT: tuple[tuple[int, ...], ...] = tuple(
    tuple(1 if (((r & c).bit_count() & 1) == 0) else -1 for c in range(8)) for r in range(8)
)
SYLVESTER_H16_INT: tuple[tuple[int, ...], ...] = tuple(
    tuple(1 if (((r & c).bit_count() & 1) == 0) else -1 for c in range(16)) for r in range(16)
)


class QSqrt5:
    """Exact element (a + b*sqrt(5)) / d in Q(sqrt(5))."""

    __slots__ = ("a", "b", "d")

    def __init__(self, a: int, b: int = 0, d: int = 1) -> None:
        require(d != 0, "Q5_DEN", "zero denominator")
        if d < 0:
            a, b, d = -a, -b, -d
        g = math.gcd(math.gcd(abs(a), abs(b)), d)
        self.a = a // g
        self.b = b // g
        self.d = d // g

    def __add__(self, other: QSqrt5) -> QSqrt5:
        return QSqrt5(self.a * other.d + other.a * self.d, self.b * other.d + other.b * self.d, self.d * other.d)

    def __sub__(self, other: QSqrt5) -> QSqrt5:
        return QSqrt5(self.a * other.d - other.a * self.d, self.b * other.d - other.b * self.d, self.d * other.d)

    def __mul__(self, other: QSqrt5) -> QSqrt5:
        return QSqrt5(
            self.a * other.a + 5 * self.b * other.b,
            self.a * other.b + self.b * other.a,
            self.d * other.d,
        )

    def __eq__(self, other: object) -> bool:
        return isinstance(other, QSqrt5) and self.a == other.a and self.b == other.b and self.d == other.d

    def __hash__(self) -> int:
        return hash((self.a, self.b, self.d))

    def to_tuple(self) -> tuple[int, int, int]:
        return (self.a, self.b, self.d)

    def to_float(self) -> float:
        return (float(self.a) + float(self.b) * math.sqrt(5.0)) / float(self.d)


def splitmix64_next(state: int) -> tuple[int, int]:
    s = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = s
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    z = (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF
    return s, z


def make_rademacher_diag(seed: int, n: int) -> list[int]:
    st = int(seed) & 0xFFFFFFFFFFFFFFFF
    out: list[int] = []
    for _ in range(n):
        st, z = splitmix64_next(st)
        out.append(1 if (z & 1) == 0 else -1)
    return out


def _apply_rope_exact_q(
    vec: Sequence[Fraction], cos_h: Sequence[Fraction], sin_h: Sequence[Fraction]
) -> list[Fraction]:
    half = len(vec) // 2
    out = [Fraction(0, 1)] * len(vec)
    for i in range(half):
        x0, x1 = vec[i], vec[i + half]
        c, s = cos_h[i], sin_h[i]
        out[i] = x0 * c - x1 * s
        out[i + half] = x1 * c + x0 * s
    return out


def build_paley_p128_int(prime: int = 127) -> list[list[int]]:
    require(prime == 127, "PALEY_PRIME", f"expected prime 127, got {prime}")
    qr = {(x * x) % prime for x in range(1, prime)}
    mat = [[0] * 128 for _ in range(128)]
    mat[0][0] = 1
    for j in range(1, 128):
        mat[0][j] = 1
        mat[j][0] = -1
    for i in range(prime):
        for j in range(prime):
            mat[i + 1][j + 1] = 1 if (i == j or ((i - j) % prime) in qr) else -1
    return mat


def _quat_mul_q5(
    p: tuple[QSqrt5, QSqrt5, QSqrt5, QSqrt5], q: tuple[QSqrt5, QSqrt5, QSqrt5, QSqrt5]
) -> tuple[QSqrt5, QSqrt5, QSqrt5, QSqrt5]:
    return (
        p[0] * q[0] - p[1] * q[1] - p[2] * q[2] - p[3] * q[3],
        p[0] * q[1] + p[1] * q[0] + p[2] * q[3] - p[3] * q[2],
        p[0] * q[2] - p[1] * q[3] + p[2] * q[0] + p[3] * q[1],
        p[0] * q[3] + p[1] * q[2] - p[2] * q[1] + p[3] * q[0],
    )


def _dot4_q5(
    p: tuple[QSqrt5, QSqrt5, QSqrt5, QSqrt5], q: tuple[QSqrt5, QSqrt5, QSqrt5, QSqrt5]
) -> QSqrt5:
    return p[0] * q[0] + p[1] * q[1] + p[2] * q[2] + p[3] * q[3]


def _solve_4x4_unit_f64(rows: Sequence[Sequence[float]]) -> tuple[float, float, float, float] | None:
    a_mat = [list(r) + [1.0] for r in rows]
    for col in range(4):
        piv = max(range(col, 4), key=lambda r: abs(a_mat[r][col]))
        if abs(a_mat[piv][col]) < 1e-12:
            return None
        a_mat[col], a_mat[piv] = a_mat[piv], a_mat[col]
        div = a_mat[col][col]
        a_mat[col] = [x / div for x in a_mat[col]]
        for r in range(4):
            if r != col:
                fac = a_mat[r][col]
                a_mat[r] = [a_mat[r][m] - fac * a_mat[col][m] for m in range(5)]
    vec = [a_mat[r][4] for r in range(4)]
    nrm = math.sqrt(sum(x * x for x in vec))
    if nrm < 1e-12:
        return None
    return (vec[0] / nrm, vec[1] / nrm, vec[2] / nrm, vec[3] / nrm)


def verify_exact_algebra_and_geometry() -> dict[str, Any]:
    """Re-prove Linear-RoPE, Had.16.3/H_8/Paley-128 orthogonality, Q(sqrt(5)) V120/V720, and exact BPW."""
    rng = random.Random(225001)
    k_lin = [Fraction(rng.randint(-9, 9), 7) for _ in range(16)]
    k_bias = [Fraction(rng.randint(-320, 320), 1) for _ in range(16)]
    cos_h = [Fraction(3, 5) if i % 2 == 0 else Fraction(5, 13) for i in range(8)]
    sin_h = [Fraction(4, 5) if i % 2 == 0 else Fraction(12, 13) for i in range(8)]
    lhs = _apply_rope_exact_q([a + b for a, b in zip(k_lin, k_bias)], cos_h, sin_h)
    rhs = [a + b for a, b in zip(_apply_rope_exact_q(k_lin, cos_h, sin_h), _apply_rope_exact_q(k_bias, cos_h, sin_h))]
    require(lhs == rhs, "ROPE_LINEARITY", "pure-Q Linear-RoPE identity failed")

    # H_8 kron Had.16.3 RHT & Paley P_128 exact orthogonality and flatness.
    s_diag = make_rademacher_diag(223100, 128)
    d_diag = make_rademacher_diag(219100, 128)
    h8_had = [[0] * 128 for _ in range(128)]
    for br in range(8):
        for bc in range(8):
            hv = SYLVESTER_H8_INT[br][bc]
            for r in range(16):
                sv = s_diag[bc * 16 + r]
                for c in range(16):
                    h8_had[br * 16 + r][bc * 16 + c] = hv * sv * SLOANE_HAD_16_3_INT[r][c]
    h8_rht = [[h8_had[r][c] * d_diag[c] for c in range(128)] for r in range(128)]
    paley = build_paley_p128_int(127)
    paley_rht = [[paley[r][c] * d_diag[c] for c in range(128)] for r in range(128)]

    for label, mat in (
        ("H_8_Had16_3_bare", h8_had),
        ("H_8_Had16_3_RHT", h8_rht),
        ("Paley_P128_bare", paley),
        ("Paley_P128_RHT", paley_rht),
    ):
        require(all(v in (-1, 1) for row in mat for v in row), "H128_FLAT", f"{label}: non +-1 entry")
        for i in range(128):
            ri = mat[i]
            for j in range(i, 128):
                dot = sum(a * b for a, b in zip(ri, mat[j]))
                require(dot == (128 if i == j else 0), "H128_ORTH", f"{label}: ({i},{j}) dot={dot}")

    paley_sym = all(paley[i][j] == paley[j][i] for i in range(128) for j in range(i + 1, 128))
    require(not paley_sym, "PALEY_SYM", "Paley P_128 must be non-symmetric")
    tx = [rng.randint(-17, 17) for _ in range(128)]
    ty = [sum(tx[k] * paley[r][k] for k in range(128)) for r in range(128)]
    tx_rec = [sum(ty[r] * paley[r][c] for r in range(128)) for c in range(128)]
    require(tx_rec == [128 * v for v in tx], "PALEY_ROUNDTRIP", "Paley adjoint round-trip failed")

    # Exact Q(sqrt(5)) V120 (2I) closure & V720 Voronoi covering radius.
    zs0, one0, half_phi = QSqrt5(0, 0, 1), QSqrt5(1, 0, 1), QSqrt5(1, 1, 4)
    verts: set[tuple[QSqrt5, QSqrt5, QSqrt5, QSqrt5]] = set()
    for idx in range(4):
        for s in (-1, 1):
            vec = [zs0, zs0, zs0, zs0]
            vec[idx] = QSqrt5(s, 0, 1)
            verts.add((vec[0], vec[1], vec[2], vec[3]))
    for signs in product((-1, 1), repeat=4):
        verts.add((QSqrt5(signs[0], 0, 2), QSqrt5(signs[1], 0, 2), QSqrt5(signs[2], 0, 2), QSqrt5(signs[3], 0, 2)))
    even_perms = [
        pm for pm in permutations(range(4))
        if sum(1 for i in range(4) for j in range(i + 1, 4) if pm[i] > pm[j]) % 2 == 0
    ]
    for pm in even_perms:
        for s1, s2, s3 in product((-1, 1), repeat=3):
            base = (zs0, QSqrt5(s1, 0, 2), QSqrt5(s2, s2, 4), QSqrt5(-s3, s3, 4))
            verts.add((base[pm[0]], base[pm[1]], base[pm[2]], base[pm[3]]))
    v120_q5 = sorted(verts, key=lambda q: tuple(c.to_tuple() for c in q))
    require(len(v120_q5) == 120, "V120_COUNT", f"expected 120, got {len(v120_q5)}")
    v120_set = set(v120_q5)
    for q in v120_q5:
        require(_dot4_q5(q, q) == one0, "V120_UNIT", "non-unit vertex")
    for p_q in v120_q5:
        for q_q in v120_q5:
            require(_quat_mul_q5(p_q, q_q) in v120_set, "V120_CLOSURE", "2I group closure broken")

    adj: list[set[int]] = [set() for _ in range(120)]
    for i in range(120):
        for j in range(i + 1, 120):
            if _dot4_q5(v120_q5[i], v120_q5[j]) == half_phi:
                adj[i].add(j)
                adj[j].add(i)
    v120_f = [tuple(c.to_float() for c in q) for q in v120_q5]
    v600_sums: dict[tuple[tuple[int, int, int], ...], tuple[QSqrt5, QSqrt5, QSqrt5, QSqrt5]] = {}
    for i in range(120):
        for j in adj[i]:
            if j <= i:
                continue
            cij = adj[i] & adj[j]
            for k in cij:
                if k <= j:
                    continue
                for l_idx in (cij & adj[k]):
                    if l_idx <= k:
                        continue
                    s4 = tuple(v120_q5[i][m] + v120_q5[j][m] + v120_q5[k][m] + v120_q5[l_idx][m] for m in range(4))
                    require(_dot4_q5(s4, s4) == QSqrt5(7, 3, 1), "V600_NORM2", "bad V600 norm^2")
                    v600_sums[tuple(c.to_tuple() for c in s4)] = s4
    require(len(v600_sums) == 600, "V600_COUNT", f"expected 600, got {len(v600_sums)}")
    inv_norm = 1.0 / math.sqrt(7.0 + 3.0 * math.sqrt(5.0))
    v600_f = [tuple(c.to_float() * inv_norm for c in v600_sums[k]) for k in sorted(v600_sums.keys())]
    v720_f = [*v120_f, *v600_f]

    phi = (1.0 + math.sqrt(5.0)) / 2.0
    v120_cov_cos = math.sqrt(4.0 + 6.0 * phi) / 4.0
    v120_cov_deg = math.degrees(math.acos(v120_cov_cos))
    v120_cov_obs = min(max(sum(a * b for a, b in zip(c, v)) for v in v120_f) for c in v600_f)
    require(abs(v120_cov_obs - v120_cov_cos) < 1e-12, "V120_COV", "V120 covering radius mismatch")

    def _voronoi_min_cos(center: tuple[float, float, float, float]) -> float:
        nbrs = [v for v in v720_f if 0.85 < sum(a * b for a, b in zip(center, v)) < 0.999999]
        best = 1.0
        for va, vb, vc in combinations(nbrs, 3):
            pt = _solve_4x4_unit_f64((center, va, vb, vc))
            if pt is None:
                continue
            d0 = sum(a * b for a, b in zip(pt, center))
            if d0 < 0.0:
                pt = (-pt[0], -pt[1], -pt[2], -pt[3])
                d0 = -d0
            if d0 >= best:
                continue
            if max(sum(a * b for a, b in zip(pt, u)) for u in v720_f) <= d0 + 1e-9:
                best = d0
        return best

    v720_cov_cos = min(_voronoi_min_cos((1.0, 0.0, 0.0, 0.0)), _voronoi_min_cos(v600_f[0]))
    v720_cov_deg = math.degrees(math.acos(v720_cov_cos))
    require(abs(v720_cov_deg - 13.892278435665437) < 1e-6, "V720_COV", f"unexpected V720 covering deg: {v720_cov_deg}")

    # Exact 66 B vs 64 B cache-line check and Fraction BPW ratios.
    require((16 + 32 * 4 + 32 * 12) == 528 and 528 // 8 == 66, "PKT_66B", "misaligned packet check failed")
    require((32 * (10 + 6)) == 512 and 512 // 8 == 64, "PKT_64B", "V720 64B packet check failed")
    bpw_2b_s4 = Fraction(4 * 16 + 2044 * Fraction(33, 16), 2048)
    require(bpw_2b_s4 == Fraction(17119, 8192), "BPW_2B_S4", f"unexpected 2b sink4 bpw: {bpw_2b_s4}")

    return {
        "linear_rope_exact_q": True,
        "h8_had163_flat_ortho": True,
        "paley_p128_nonsym_ortho": True,
        "v120_2i_closure_pairs": 14400,
        "v120_exact_covering_deg": round(v120_cov_deg, 6),
        "v720_exact_covering_deg": round(v720_cov_deg, 6),
        "misaligned_bytes": 66,
        "v720_packet_bytes": 64,
        "bpw_2b_sink4_l2048": "17119/8192",
    }


def recompute_pareto(
    arm_summaries: dict[str, dict[str, Any]],
    candidate_arms: Sequence[str],
) -> tuple[list[str], dict[str, list[str]]]:
    """Recompute exact Pareto frontier & strict dominance over (bpw, wt2_ppl, passkey_acc)."""
    dominated: dict[str, list[str]] = {}
    frontier: list[str] = []
    for a in candidate_arms:
        sa = arm_summaries[a]
        ba, wa, pa = float(sa["live_bpw_l2048"]), float(sa["wt2_ppl"]), float(sa["passkey_acc"])
        dom_by: list[str] = []
        for b in candidate_arms:
            if b == a:
                continue
            sb = arm_summaries[b]
            bb, wb, pb = float(sb["live_bpw_l2048"]), float(sb["wt2_ppl"]), float(sb["passkey_acc"])
            if bb <= ba + 1e-12 and wb <= wa + 1e-12 and pb >= pa - 1e-12:
                if (bb < ba - 1e-12) or (wb < wa - 1e-12) or (pb > pa + 1e-12):
                    dom_by.append(b)
        if dom_by:
            dominated[a] = sorted(dom_by)
        else:
            frontier.append(a)
    frontier.sort(key=lambda a: (float(arm_summaries[a]["live_bpw_l2048"]), float(arm_summaries[a]["wt2_ppl"]), a))
    return frontier, dominated


def verify_study_bundle(study_dir: Path) -> dict[str, Any]:
    """Verify all four JSON evidence files and exact algebraic/Pareto/negative-result invariants."""
    alg = verify_exact_algebra_and_geometry()

    kbias = load_json_strict(study_dir / "kbias_had16_verdict.json")
    full128 = load_json_strict(study_dir / "full128_had16_verdict.json")
    showdown = load_json_strict(study_dir / "kv_26arm_showdown_verdict.json")
    qa_neg = load_json_strict(study_dir / "qa_selfdistill_negative_verdict.json")

    # 1. Verify 0-bpw k_bias collapse elimination & honest PARTIAL_UNLOCK verdict.
    require(kbias["decision"] == "PARTIAL_UNLOCK" and kbias["overall_pass"] is False, "KBIAS_VERDICT", "expected PARTIAL_UNLOCK")
    raw_ppl = float(kbias["arm_summaries"]["raw_had163_no_kbias"]["wt2_ppl"])
    resc_ppl = float(kbias["arm_summaries"]["had163_kbias_sink4"]["wt2_ppl"])
    bf16_ppl = float(kbias["arm_summaries"]["bf16_kv"]["wt2_ppl"])
    elim = (raw_ppl - resc_ppl) / (raw_ppl - bf16_ppl)
    require(abs(elim - float(kbias["collapse_eliminated_fraction"])) < 1e-9, "KBIAS_ELIM", "collapse_elim mismatch")
    require(elim > 0.9998, "KBIAS_ELIM_MIN", f"expected >99.98% collapse elimination, got {elim}")
    require(float(kbias["arm_summaries"]["slqw_had163_kbias_sink4"]["passkey_acc"]) == 1.0, "KBIAS_SLQW_PK", "expected 100% SiliQwen passkey")
    require(kbias["uncontrolled_laptop_telemetry"]["status"] == "UNCONTROLLED_LAPTOP_NOT_CLAIMED", "KBIAS_TELEM", "missing laptop disclaimer")

    # 2. Verify Full-128D H_8 kron Had.16.3 verdict & 100% Passkey / Walsh gains.
    require(full128["decision"] == "PARTIAL_UNLOCK" and full128["overall_pass"] is False, "FULL128_VERDICT", "expected PARTIAL_UNLOCK")
    for arm_name in (
        "primary_full128_h8had163_k3v2",
        "ceiling_full128_h8had163_k3v3",
        "slqw_primary_full128_h8had163_k3v2",
        "slqw_ceiling_full128_h8had163_k3v3",
    ):
        require(float(full128["arm_summaries"][arm_name]["passkey_acc"]) == 1.0, "FULL128_PK", f"{arm_name} passkey != 1.0")
    require(float(full128["walsh_gain_vs_plain_h128_db"]["k_3bit"]) >= 9.0, "FULL128_WALSH", "expected >=9 dB K Walsh gain")
    require(float(full128["exact_bpw"]["h8_had163_spike_crest"]) == 1.0, "FULL128_CREST", "expected flat spike crest 1.0")

    # 3. Verify 26-arm KV showdown Pareto frontier, V120 strict dominance, 4-tok sink redundancy, k_bias universality, & pruning soundness.
    require(showdown["decision"] == "FALSIFIED" and showdown["overall_pass"] is False, "SHOWDOWN_VERDICT", "expected honest FALSIFIED")
    arms = showdown["arm_summaries"]
    require(len(arms) == 26, "SHOWDOWN_26", f"expected 26 arms, got {len(arms)}")

    for phase in ("bf16", "slqw"):
        pa = showdown["pareto_analysis"][phase]
        front, dom = recompute_pareto(arms, pa["candidate_arms"])
        require(front == pa["pareto_frontier_arms"], "PARETO_FRONTIER", f"{phase} frontier mismatch: {front} != {pa['pareto_frontier_arms']}")
        require(dom == pa["dominated_arms"], "PARETO_DOM", f"{phase} dominated mismatch")

    # Verify V120 is strictly dominated on both BF16 and SiliQwen 2.0.
    require("c1_v120_s0_kv" in showdown["pareto_analysis"]["bf16"]["dominated_arms"], "V120_DOM_BF16", "V120 s0 must be dominated")
    require("c1_v120_s4_kv" in showdown["pareto_analysis"]["bf16"]["dominated_arms"], "V120_DOM_BF16_S4", "V120 s4 must be dominated")
    require("slqw_c1_v120_s4_kv" in showdown["pareto_analysis"]["slqw"]["dominated_arms"], "V120_DOM_SLQW", "SiliQwen V120 must be dominated")

    # Verify 4-token sink redundancy (non-significant permutation p-values after k_bias separation).
    p_k3v2 = float(showdown["sink4_redundancy_tests"]["bf16_a2_k3v2_vs_a1_perm_p"])
    p_k3v3 = float(showdown["sink4_redundancy_tests"]["bf16_a2_k3v3_vs_a1_perm_p"])
    require(p_k3v2 > 0.05 and p_k3v3 > 0.05, "SINK4_REDUNDANCY", f"expected non-significant sink4 p-values, got {p_k3v2}, {p_k3v3}")
    require(showdown["gates"]["gate_1_sink4_improvement"] is False, "SINK4_GATE", "gate_1 must be False")

    # Verify 0-bpw k_bias universality (>= 99.9% WT2 reduction across Paley & V120 on both models).
    for no_kb, with_kb in (
        ("neg_no_kbias_paley_s4_k3v2", "b1_paley_s4_k3v2"),
        ("neg_no_kbias_v120_s4_kv", "c1_v120_s4_kv"),
        ("slqw_neg_no_kbias_paley_s4_k3v2", "slqw_b1_paley_s4_k3v2"),
        ("slqw_neg_no_kbias_v120_s4_kv", "slqw_c1_v120_s4_kv"),
    ):
        red = 1.0 - float(arms[with_kb]["wt2_ppl"]) / float(arms[no_kb]["wt2_ppl"])
        require(red >= 0.999, "KBIAS_UNIV", f"{with_kb} vs {no_kb} WT2 reduction too low: {red}")

    # Verify certified softmax pruning soundness bounds on BF16 & SiliQwen 2.0.
    for key in ("pruning_audit_bf16", "pruning_audit_slqw"):
        pa = showdown[key]
        require(float(pa["v120"]["unsound_18deg"]["block_exceed_frac"]) > 0.20, "PRUNE_V120_18", f"{key}: expected >20% exceedance at 18 deg")
        require(float(pa["v120"]["exact_22p2388deg"]["block_exceed_frac"]) == 0.0, "PRUNE_V120_EXACT", f"{key}: non-zero exceedance at 22.2388 deg")
        require(float(pa["v720"]["empirical_13p5231deg"]["block_exceed_frac"]) > 0.0, "PRUNE_V720_EMP", f"{key}: expected >0% exceedance at 13.5231 deg")
        require(float(pa["v720"]["exact_13p8923deg"]["block_exceed_frac"]) == 0.0, "PRUNE_V720_EXACT", f"{key}: non-zero exceedance at 13.8923 deg")

    # 4. Verify honest negative zero-label QA self-distillation finding.
    require(qa_neg["decision"] == "FALSIFIED" and qa_neg["overall_pass"] is False, "QA_VERDICT", "expected honest FALSIFIED")
    k2_acc = float(qa_neg["frozen_baselines"]["K2_FROZEN"]["arc_easy_acc_norm"])
    best_arm = str(qa_neg["best_zero_label_arm"])
    best_acc = float(qa_neg["family_summaries"][best_arm]["arc_easy_acc_norm"]["mean"])
    sup_acc = float(qa_neg["family_summaries"]["SUP_L_ANS"]["arc_easy_acc_norm"]["mean"])
    recomputed_lf_gain = best_acc - k2_acc
    recomputed_sup_gain = sup_acc - k2_acc
    recomputed_capture = recomputed_lf_gain / recomputed_sup_gain
    require(abs(recomputed_lf_gain - float(qa_neg["best_zero_label_gain_vs_k2_frozen"])) < 1e-9, "QA_LF_GAIN", "LF gain mismatch")
    require(abs(recomputed_sup_gain - float(qa_neg["supervised_gain_vs_k2_frozen"])) < 1e-9, "QA_SUP_GAIN", "SUP gain mismatch")
    require(abs(recomputed_capture - float(qa_neg["zero_label_capture_fraction"])) < 1e-9, "QA_CAPTURE", "capture mismatch")
    require(recomputed_lf_gain < 0.0 and recomputed_capture <= -0.99, "QA_HONEST_NEG", "expected negative zero-label QA capture")
    s0 = qa_neg["step0_diagnostics"]
    var_cut = float(s0["zobolt_qa_kl_mismatched_fd_var"]) / float(s0["zobolt_qa_kl_matched_fd_var"])
    require(abs(var_cut - float(s0["zobolt_var_cut_ratio"])) < 1e-6 and var_cut > 140.0, "QA_ZOBOLT", "ZO-BOLT variance cut mismatch")
    require(float(s0["qrge2_abs_diag_bias"]) < float(s0["qrge1_abs_diag_bias"]) / 4.0, "QA_QRGE2", "Q-RGE2 bias must beat Q-RGE1")
    for z_arm in ("LF_QA_CHOICE_KL", "LF_QA_CHOICE_ENT", "LF_QA_CHOICE_KL_WT2"):
        require(qa_neg["family_summaries"][z_arm]["zero_task_labels"] is True, "QA_ZERO_LABEL", f"{z_arm} must be zero-label")
    require(qa_neg["uncontrolled_laptop_telemetry"]["status"] == "UNCONTROLLED_LAPTOP_NOT_CLAIMED", "QA_TELEM", "missing laptop disclaimer")

    summary: dict[str, Any] = {
        "schema": "siliquant.study.kv_showdown_offline_verify.v1",
        "overall_verified": True,
        "exact_algebra_and_geometry": alg,
        "kbias_collapse_eliminated_pct": round(elim * 100.0, 4),
        "bf16_pareto_frontier": showdown["pareto_analysis"]["bf16"]["pareto_frontier_arms"],
        "slqw_pareto_frontier": showdown["pareto_analysis"]["slqw"]["pareto_frontier_arms"],
        "sink4_redundancy_p_values": {"bf16_3b2b": round(p_k3v2, 5), "bf16_3b3b": round(p_k3v3, 5)},
        "qa_selfdistill_negative": {
            "decision": qa_neg["decision"],
            "best_zero_label_arm": best_arm,
            "delta_pp_vs_k2": round(recomputed_lf_gain * 100.0, 4),
            "capture_fraction": round(recomputed_capture, 4),
            "zobolt_var_cut_ratio": round(var_cut, 2),
        },
    }
    summary["receipt_sha256"] = sha256_bytes(canonical_json_bytes(summary))
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Offline CPU verifier for KV showdown & zero-label QA negative study")
    parser.add_argument("--check", action="store_true", help="Verify all algebraic, Pareto, and empirical consistency gates")
    parser.add_argument("--json", action="store_true", help="Emit canonical deterministic verification JSON")
    parser.add_argument("--study-dir", type=Path, default=Path(__file__).resolve().parent, help="Study directory path")
    args = parser.parse_args(argv)
    if not (args.check or args.json):
        args.check = True
    summary = verify_study_bundle(args.study_dir)
    if args.json:
        sys.stdout.write(json.dumps(summary, sort_keys=True, indent=2) + "\n")
    else:
        sys.stdout.write(
            f"PASS | receipt_sha256={summary['receipt_sha256']} | "
            f"bf16_frontier={len(summary['bf16_pareto_frontier'])} | "
            f"slqw_frontier={len(summary['slqw_pareto_frontier'])} | "
            f"qa_decision={summary['qa_selfdistill_negative']['decision']}\n"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
