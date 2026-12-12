"""Exact Q(sqrt(5)) 600-cell (V120) / dual 120-cell (V600) / V720 spherical codebook & 64 B uint16 packet codec."""

from __future__ import annotations

from itertools import combinations, permutations, product
import math
import struct
from typing import Any, Sequence

from .had16_256d import require

V720_CODEBOOK_SIZE = 720
V720_E3M3_LUT_SIZE = 64
V720_BLOCKS_PER_HEAD = 32
V720_PACKET_BYTES = 64
C4_MISALIGNED_PACKET_BYTES = 66


class QSqrt5:
    """Exact zero-float element `(a + b*sqrt(5)) / d` in `Q(sqrt(5))`."""

    __slots__ = ("a", "b", "d")

    def __init__(self, a: int, b: int = 0, d: int = 1) -> None:
        require(
            isinstance(a, int) and not isinstance(a, bool)
            and isinstance(b, int) and not isinstance(b, bool)
            and isinstance(d, int) and not isinstance(d, bool),
            "Q5_TYPE",
            "QSqrt5 components must be strict ints",
        )
        require(d != 0, "Q5_ZERO_DEN", "zero denominator in QSqrt5")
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

    def __neg__(self) -> QSqrt5:
        return QSqrt5(-self.a, -self.b, self.d)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, QSqrt5) and self.a == other.a and self.b == other.b and self.d == other.d

    def __hash__(self) -> int:
        return hash((self.a, self.b, self.d))

    def to_tuple(self) -> tuple[int, int, int]:
        return (self.a, self.b, self.d)

    def to_float(self) -> float:
        return (float(self.a) + float(self.b) * math.sqrt(5.0)) / float(self.d)


_ZS0 = QSqrt5(0, 0, 1)
_ONE0 = QSqrt5(1, 0, 1)
_HALF_PHI = QSqrt5(1, 1, 4)


def _quat_mul_q5(
    p: tuple[QSqrt5, QSqrt5, QSqrt5, QSqrt5],
    q: tuple[QSqrt5, QSqrt5, QSqrt5, QSqrt5],
) -> tuple[QSqrt5, QSqrt5, QSqrt5, QSqrt5]:
    return (
        p[0] * q[0] - p[1] * q[1] - p[2] * q[2] - p[3] * q[3],
        p[0] * q[1] + p[1] * q[0] + p[2] * q[3] - p[3] * q[2],
        p[0] * q[2] - p[1] * q[3] + p[2] * q[0] + p[3] * q[1],
        p[0] * q[3] + p[1] * q[2] - p[2] * q[1] + p[3] * q[0],
    )


def _dot4_q5(
    p: tuple[QSqrt5, QSqrt5, QSqrt5, QSqrt5],
    q: tuple[QSqrt5, QSqrt5, QSqrt5, QSqrt5],
) -> QSqrt5:
    return p[0] * q[0] + p[1] * q[1] + p[2] * q[2] + p[3] * q[3]


def build_v120_exact_q5() -> list[tuple[QSqrt5, QSqrt5, QSqrt5, QSqrt5]]:
    """Construct all 120 exact unit vertices of the 4D 600-cell (binary icosahedral group 2I) in `Q(sqrt(5))`."""
    verts: set[tuple[QSqrt5, QSqrt5, QSqrt5, QSqrt5]] = set()
    for idx in range(4):
        for s in (-1, 1):
            vec = [_ZS0, _ZS0, _ZS0, _ZS0]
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
            base = (_ZS0, QSqrt5(s1, 0, 2), QSqrt5(s2, s2, 4), QSqrt5(-s3, s3, 4))
            verts.add((base[pm[0]], base[pm[1]], base[pm[2]], base[pm[3]]))
    return sorted(verts, key=lambda q: tuple(c.to_tuple() for c in q))


def build_v120_v600_v720_f64() -> tuple[
    list[tuple[float, float, float, float]],
    list[tuple[float, float, float, float]],
    list[tuple[float, float, float, float]],
    list[set[int]],
]:
    """Construct canonical `V120`, dual `V600` (120-cell), `V720 = V120 U V600`, and 600-cell adjacency."""
    v120_q5 = build_v120_exact_q5()
    require(len(v120_q5) == 120, "V120_COUNT", f"expected 120 vertices, got {len(v120_q5)}")
    adj: list[set[int]] = [set() for _ in range(120)]
    for i in range(120):
        for j in range(i + 1, 120):
            if _dot4_q5(v120_q5[i], v120_q5[j]) == _HALF_PHI:
                adj[i].add(j)
                adj[j].add(i)
    v120_f = [tuple(c.to_float() for c in q) for q in v120_q5]
    v600_q5_sums: dict[tuple[tuple[int, int, int], ...], tuple[QSqrt5, QSqrt5, QSqrt5, QSqrt5]] = {}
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
                    s4 = (
                        v120_q5[i][0] + v120_q5[j][0] + v120_q5[k][0] + v120_q5[l_idx][0],
                        v120_q5[i][1] + v120_q5[j][1] + v120_q5[k][1] + v120_q5[l_idx][1],
                        v120_q5[i][2] + v120_q5[j][2] + v120_q5[k][2] + v120_q5[l_idx][2],
                        v120_q5[i][3] + v120_q5[j][3] + v120_q5[k][3] + v120_q5[l_idx][3],
                    )
                    sq = _dot4_q5(s4, s4)
                    require(sq == QSqrt5(7, 3, 1), "V600_NORM2", f"bad V600 circumcenter norm^2: {sq.to_tuple()}")
                    v600_q5_sums[tuple(c.to_tuple() for c in s4)] = s4
    require(len(v600_q5_sums) == 600, "V600_COUNT", f"expected 600 cells, got {len(v600_q5_sums)}")
    inv_norm = 1.0 / math.sqrt(7.0 + 3.0 * math.sqrt(5.0))
    v600_f = [
        tuple(c.to_float() * inv_norm for c in v600_q5_sums[k])
        for k in sorted(v600_q5_sums.keys())
    ]
    v720_f = [*v120_f, *v600_f]
    return v120_f, v600_f, v720_f, adj


def build_e3m3_unsigned_lut(bias: int) -> list[float]:
    """Construct exact 64-entry unsigned 6-bit E3M3 radius LUT (`e in 0..7`, `m in 0..7`)."""
    require(isinstance(bias, int) and not isinstance(bias, bool), "E3M3_BIAS", "bias must be strict int")
    lut: list[float] = []
    for code in range(V720_E3M3_LUT_SIZE):
        e = (code >> 3) & 7
        m = code & 7
        if e == 0:
            lut.append((float(m) / 8.0) * (2.0 ** (1 - bias)))
        else:
            lut.append((1.0 + float(m) / 8.0) * (2.0 ** (e - bias)))
    return lut


def pack_v720_u16(idx: int, rad_code: int) -> int:
    """Pack `(rad_code << 10) | idx` into a single unsigned 16-bit word (`idx in 0..719`, `rad_code in 0..63`)."""
    require(isinstance(idx, int) and not isinstance(idx, bool), "V720_IDX_TYPE", "idx must be strict int")
    require(isinstance(rad_code, int) and not isinstance(rad_code, bool), "V720_RAD_TYPE", "rad_code must be strict int")
    require(0 <= idx < V720_CODEBOOK_SIZE, "V720_IDX_RANGE", f"idx must be in 0..719, got {idx}")
    require(0 <= rad_code < V720_E3M3_LUT_SIZE, "V720_RAD_RANGE", f"rad_code must be in 0..63, got {rad_code}")
    return (rad_code << 10) | idx


def unpack_v720_u16(word: int) -> tuple[int, int]:
    """Unpack an unsigned 16-bit V720 word into `(idx, rad_code)` with fail-closed domain checks."""
    require(isinstance(word, int) and not isinstance(word, bool), "V720_WORD_TYPE", "word must be strict int")
    require(0 <= word <= 0xFFFF, "V720_WORD_RANGE", f"word must fit uint16, got {word}")
    idx = word & 0x3FF
    rad_code = (word >> 10) & 0x3F
    require(idx < V720_CODEBOOK_SIZE, "V720_IDX_OOB", f"decoded idx out of V720 range (0..719): {idx}")
    return idx, rad_code


def pack_v720_64b_packet(indices: Sequence[int], rad_codes: Sequence[int]) -> bytes:
    """Pack 32 4D blocks (128-D head) into an exact 64-byte cache-line-aligned little-endian `32 x uint16_t` packet."""
    require(
        len(indices) == V720_BLOCKS_PER_HEAD and len(rad_codes) == V720_BLOCKS_PER_HEAD,
        "V720_PACKET_LEN",
        f"expected 32 blocks per 128-D head, got {len(indices)} / {len(rad_codes)}",
    )
    words = [pack_v720_u16(idx, rc) for idx, rc in zip(indices, rad_codes)]
    raw = struct.pack("<32H", *words)
    require(len(raw) == V720_PACKET_BYTES, "V720_PACKET_BYTES", f"expected 64 B, got {len(raw)}")
    return raw


def unpack_v720_64b_packet(packet: bytes) -> tuple[list[int], list[int]]:
    """Unpack an exact 64-byte `32 x uint16_t` V720 packet into `(indices, rad_codes)`."""
    require(
        isinstance(packet, (bytes, bytearray)) and len(packet) == V720_PACKET_BYTES,
        "V720_PACKET_BYTES",
        f"expected 64-byte packet, got {len(packet) if isinstance(packet, (bytes, bytearray)) else type(packet).__name__}",
    )
    words = struct.unpack("<32H", packet)
    indices: list[int] = []
    rad_codes: list[int] = []
    for w in words:
        idx, rc = unpack_v720_u16(w)
        indices.append(idx)
        rad_codes.append(rc)
    return indices, rad_codes


def quantize_v720_head128(
    vec128: Sequence[float],
    v720_codebook: Sequence[tuple[float, float, float, float]],
    *,
    e3m3_bias: int = 1,
) -> bytes:
    """CPU reference quantizer packing one 128-D head vector into an exact 64-byte V720 packet."""
    require(len(vec128) == 128, "V720_HEAD_DIM", f"expected 128-D vector, got {len(vec128)}")
    require(len(v720_codebook) == V720_CODEBOOK_SIZE, "V720_CB_LEN", f"expected 720 codewords, got {len(v720_codebook)}")
    lut = build_e3m3_unsigned_lut(e3m3_bias)
    indices: list[int] = []
    rad_codes: list[int] = []
    for blk in range(V720_BLOCKS_PER_HEAD):
        off = blk * 4
        x0, x1, x2, x3 = float(vec128[off]), float(vec128[off + 1]), float(vec128[off + 2]), float(vec128[off + 3])
        require(
            math.isfinite(x0) and math.isfinite(x1) and math.isfinite(x2) and math.isfinite(x3),
            "V720_NONFINITE",
            f"non-finite input in block {blk}",
        )
        norm = math.sqrt(x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3)
        if norm == 0.0:
            indices.append(0)
            rad_codes.append(0)
            continue
        inv_n = 1.0 / norm
        u0, u1, u2, u3 = x0 * inv_n, x1 * inv_n, x2 * inv_n, x3 * inv_n
        best_idx = 0
        best_dot = -2.0
        for cid, (c0, c1, c2, c3) in enumerate(v720_codebook):
            dot = u0 * c0 + u1 * c1 + u2 * c2 + u3 * c3
            if dot > best_dot:
                best_dot = dot
                best_idx = cid
        best_rc = min(range(V720_E3M3_LUT_SIZE), key=lambda rc: abs(lut[rc] - norm))
        indices.append(best_idx)
        rad_codes.append(best_rc)
    return pack_v720_64b_packet(indices, rad_codes)


def dequantize_v720_head128(
    packet: bytes,
    v720_codebook: Sequence[tuple[float, float, float, float]],
    *,
    e3m3_bias: int = 1,
) -> list[float]:
    """Dequantize a 64-byte V720 packet back to a 128-D float vector."""
    require(len(v720_codebook) == V720_CODEBOOK_SIZE, "V720_CB_LEN", f"expected 720 codewords, got {len(v720_codebook)}")
    lut = build_e3m3_unsigned_lut(e3m3_bias)
    indices, rad_codes = unpack_v720_64b_packet(packet)
    out: list[float] = []
    for idx, rc in zip(indices, rad_codes):
        rad = lut[rc]
        c0, c1, c2, c3 = v720_codebook[idx]
        out.extend((c0 * rad, c1 * rad, c2 * rad, c3 * rad))
    return out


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


def verify_v120_and_v720_geometry() -> dict[str, Any]:
    """Verify exact Q(sqrt(5)) V120 2I closure, V120/V720 covering radii, and 64 B vs 66 B cache-line math."""
    v120_q5 = build_v120_exact_q5()
    v120_set = set(v120_q5)
    require(len(v120_q5) == 120, "V120_COUNT", "expected 120 vertices")
    for q in v120_q5:
        require(_dot4_q5(q, q) == _ONE0, "V120_UNIT", "non-unit V120 vertex")
    closure_pairs = 0
    for p_q in v120_q5:
        for q_q in v120_q5:
            require(_quat_mul_q5(p_q, q_q) in v120_set, "V120_CLOSURE", "2I group closure violated")
            closure_pairs += 1
    require(closure_pairs == 14400, "V120_CLOSURE_CNT", f"expected 14400 pairs, got {closure_pairs}")

    v120_f, v600_f, v720_f, adj = build_v120_v600_v720_f64()
    require(all(len(a) == 12 for a in adj), "V120_DEGREE", "expected 12-regular 600-cell graph")

    phi = (1.0 + math.sqrt(5.0)) / 2.0
    v120_cov_cos = math.sqrt(4.0 + 6.0 * phi) / 4.0
    v120_cov_deg = math.degrees(math.acos(v120_cov_cos))
    v120_cov_cos_obs = min(max(sum(a * b for a, b in zip(c, v)) for v in v120_f) for c in v600_f)
    require(abs(v120_cov_cos_obs - v120_cov_cos) < 1e-12, "V120_COV_COS", "V120 covering cos mismatch")
    chord_cov = 2.0 * math.sin(math.radians(v120_cov_deg) / 2.0)
    chord_18 = 2.0 * math.sin(math.radians(18.0) / 2.0)
    chord_underest_pct = (chord_cov / chord_18 - 1.0) * 100.0
    require(chord_underest_pct > 23.0, "V120_CHORD_GAP", f"expected >23% underestimate, got {chord_underest_pct}")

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
            mx = max(sum(a * b for a, b in zip(pt, u)) for u in v720_f)
            if mx <= d0 + 1e-9:
                best = d0
        return best

    v720_cov_cos = min(_voronoi_min_cos((1.0, 0.0, 0.0, 0.0)), _voronoi_min_cos(v600_f[0]))
    v720_cov_deg = math.degrees(math.acos(v720_cov_cos))
    require(abs(v720_cov_deg - 13.892278435665437) < 1e-6, "V720_COV_DEG", f"unexpected V720 covering deg: {v720_cov_deg}")

    c4_misaligned_bits = 16 + 32 * 4 + 32 * 12
    v720_packet_bits = 32 * (10 + 6)
    require(c4_misaligned_bits == 528 and c4_misaligned_bits // 8 == C4_MISALIGNED_PACKET_BYTES, "C4_66B", "expected 66 B")
    require(v720_packet_bits == 512 and v720_packet_bits // 8 == V720_PACKET_BYTES, "V720_64B", "expected 64 B")

    return {
        "v120_vertex_count": 120,
        "v120_2i_closure_pairs": closure_pairs,
        "v120_packing_radius_deg": 18.0,
        "v120_exact_covering_deg": round(v120_cov_deg, 6),
        "v120_chord_underestimate_pct_at_18deg": round(chord_underest_pct, 4),
        "v600_dual_cell_count": 600,
        "v720_vertex_count": 720,
        "v720_exact_covering_deg": round(v720_cov_deg, 6),
        "misaligned_528bit_bytes": C4_MISALIGNED_PACKET_BYTES,
        "v720_packet_bytes": V720_PACKET_BYTES,
    }
