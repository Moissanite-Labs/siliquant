#!/usr/bin/env python3
"""CPU-only verification and adversarial test suite for siliquant.kv_codecs.

Runs strictly on CPU with Python stdlib only under `-I -B`, `-I -O -B`, and `-I -B -W error`.
"""

from __future__ import annotations

import argparse
import ast
from fractions import Fraction
import json
import math
from pathlib import Path
import random
import sys
import unittest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from siliquant.kv_codecs import (  # noqa: E402
    HAD163_ROW_NEG_MASKS,
    SLOANE_HAD_16_3_INT,
    SYLVESTER_H16_INT,
    KvCodecError,
    apply_256_factorized_int,
    build_e3m3_unsigned_lut,
    build_h8_had163_int,
    build_h8_had163_rht_int,
    build_paley_p128_int,
    build_paley_p128_rht_int,
    build_v120_v600_v720_f64,
    canonical_json_bytes,
    check_single_channel_spike_crest_128,
    check_unsigned_256_collapse_identity,
    dequantize_v720_head128,
    exact_streaming_kv_bytes_per_head,
    inverse_256_factorized_int,
    make_rademacher_diag,
    pack_2bit_block128,
    pack_3bit_block128,
    pack_v720_64b_packet,
    pack_v720_u16,
    quantize_v720_head128,
    rotate_128_int,
    separate_and_reconstruct_kv_kbias_q,
    sha256_bytes,
    unpack_2bit_block128,
    unpack_3bit_block128,
    unpack_v720_64b_packet,
    unpack_v720_u16,
    unrotate_128_int,
    verify_had16_256d_anticollapse,
    verify_hadamard_int,
    verify_int_hadamard128,
    verify_linear_rope_kbias_zero_bpw,
    verify_nonsymmetric_paley_roundtrip,
    verify_v120_and_v720_geometry,
)


def run_deterministic_summary() -> dict[str, object]:
    """Compute a deterministic JSON-serializable verification receipt over all four KV codec modules."""
    had256 = verify_had16_256d_anticollapse()
    unsig = check_unsigned_256_collapse_identity()
    kbias = verify_linear_rope_kbias_zero_bpw()
    h8_bare = build_h8_had163_int()
    h8_rht = build_h8_had163_rht_int()
    paley_bare = build_paley_p128_int()
    paley_rht = build_paley_p128_rht_int()
    full128 = {
        "h8_had163_bare": verify_int_hadamard128(h8_bare, "H_8_Had16_3_bare"),
        "h8_had163_rht": verify_int_hadamard128(h8_rht, "H_8_Had16_3_RHT"),
        "paley_p128_bare": verify_int_hadamard128(paley_bare, "Paley_P128_bare"),
        "paley_p128_rht": verify_int_hadamard128(paley_rht, "Paley_P128_RHT"),
        "paley_roundtrip": verify_nonsymmetric_paley_roundtrip(),
        "h8_had163_spike_crest": check_single_channel_spike_crest_128(h8_rht),
        "paley_spike_crest": check_single_channel_spike_crest_128(paley_rht),
    }
    geom = verify_v120_and_v720_geometry()
    payload = {
        "schema": "siliquant.kv_codecs.cpu_verify.v1",
        "had16_256d": had256,
        "unsigned_256_collapse": unsig,
        "kv_kbias": kbias,
        "full128_rht": full128,
        "v720_64b": geom,
    }
    payload["receipt_sha256"] = sha256_bytes(canonical_json_bytes(payload))
    return payload


class TestKvCodecsCpu(unittest.TestCase):
    """Positive and adversarial tests for all siliquant.kv_codecs modules."""

    def test_01_had16_256d_anticollapse_and_unsigned_collapse(self) -> None:
        res = verify_had16_256d_anticollapse()
        self.assertEqual(res["mean_sylv_16_crest_sq"], "16/1")
        self.assertEqual(res["mean_had163_16_crest_sq"], "43/4")
        self.assertEqual(res["had163_non_collapse_walsh_rows"], [9, 10, 11, 12, 13, 14, 15])
        self.assertEqual(res["unsigned_256_strided_crest_sq"], "256/1")
        self.assertTrue(res["roundtrip_256_exact"])
        uns = check_unsigned_256_collapse_identity()
        self.assertEqual(uns["checked_basis_vectors"], 256)
        self.assertTrue(uns["identity_exact"])

    def test_02_had16_256d_rejects_bad_matrix_and_diag(self) -> None:
        tampered = [list(row) for row in SLOANE_HAD_16_3_INT]
        tampered[3][5] = -tampered[3][5]
        with self.assertRaises(KvCodecError) as ctx:
            verify_hadamard_int(tampered, 16, "tampered")
        self.assertEqual(ctx.exception.code, "HAD_ORTH")

        tampered[0][0] = 2
        with self.assertRaises(KvCodecError) as ctx2:
            verify_hadamard_int(tampered, 16, "bad_entry")
        self.assertEqual(ctx2.exception.code, "HAD_ENTRY")

        bad_d = [1] * 256
        bad_d[17] = 0
        with self.assertRaises(KvCodecError) as ctx3:
            apply_256_factorized_int(SLOANE_HAD_16_3_INT, bad_d, SYLVESTER_H16_INT, [1] * 256)
        self.assertEqual(ctx3.exception.code, "DIAG_D256_ENTRY")

    def test_03_had16_256d_exact_inverse_and_masks(self) -> None:
        self.assertEqual(len(HAD163_ROW_NEG_MASKS), 16)
        d256 = make_rademacher_diag(99123, 256)
        rng = random.Random(42)
        vec = [rng.randint(-30, 30) for _ in range(256)]
        fwd = apply_256_factorized_int(SLOANE_HAD_16_3_INT, d256, SYLVESTER_H16_INT, vec)
        inv = inverse_256_factorized_int(SLOANE_HAD_16_3_INT, d256, SYLVESTER_H16_INT, fwd)
        self.assertEqual(inv, [4096 * v for v in vec])

    def test_04_linear_rope_kbias_zero_bpw_and_packers(self) -> None:
        res = verify_linear_rope_kbias_zero_bpw()
        self.assertEqual(res["rope_exact_q_max_err"], "0")
        self.assertEqual(res["k_bias_extra_bpw"], 0.0)
        self.assertEqual(res["bpw_2b_sink4_l2048"], "17119/8192")
        self.assertEqual(res["bpw_3b2b_s0"], "41/16")
        self.assertEqual(res["bpw_3b3b_s0"], "49/16")
        self.assertEqual(res["bpw_v720_s0"], "4/1")

        # Streaming byte accounting for V120 and V720 with and without 4-token sink.
        ek_v120, ev_v120 = exact_streaming_kv_bytes_per_head(
            2048, mode="quant", codec="vq_v120", k_bits=0, v_bits=0, sink_tokens=0
        )
        self.assertEqual((ek_v120, ev_v120), (2048 * 92, 2048 * 92))
        ek_v720, ev_v720 = exact_streaming_kv_bytes_per_head(
            2048, mode="quant", codec="vq_v720", k_bits=0, v_bits=0, sink_tokens=4
        )
        self.assertEqual((ek_v720, ev_v720), (4 * 256 + 2044 * 64, 4 * 256 + 2044 * 64))

    def test_05_kbias_packer_and_codec_fail_closed(self) -> None:
        with self.assertRaises(KvCodecError) as ctx:
            pack_2bit_block128([4] + [0] * 127)
        self.assertEqual(ctx.exception.code, "PACK2_RANGE")

        with self.assertRaises(KvCodecError) as ctx2:
            pack_3bit_block128([8] + [0] * 127)
        self.assertEqual(ctx2.exception.code, "PACK3_RANGE")

        with self.assertRaises(KvCodecError) as ctx3:
            unpack_2bit_block128(b"\x00" * 31)
        self.assertEqual(ctx3.exception.code, "UNPACK2_LEN")

        with self.assertRaises(KvCodecError) as ctx4:
            unpack_3bit_block128(b"\x00" * 47)
        self.assertEqual(ctx4.exception.code, "UNPACK3_LEN")

        with self.assertRaises(KvCodecError) as ctx5:
            exact_streaming_kv_bytes_per_head(128, mode="quant", codec="unknown", k_bits=2, v_bits=2, sink_tokens=0)
        self.assertEqual(ctx5.exception.code, "UNSUPPORTED_CODEC")

        # Separate & reconstruct identity with large bias (316x scale) matches zero error over Q.
        k_lin = [Fraction(i - 8, 3) for i in range(16)]
        k_bias = [Fraction(316 if i % 2 == 0 else -316, 1) for i in range(16)]
        cos_h = [Fraction(3, 5)] * 8
        sin_h = [Fraction(4, 5)] * 8
        out = separate_and_reconstruct_kv_kbias_q(k_lin, k_bias, cos_h, sin_h)
        self.assertEqual(out["max_abs_err_q"], "0")

    def test_06_full128_h8_had163_and_paley_nonsymmetric(self) -> None:
        h8_rht = build_h8_had163_rht_int()
        paley_rht = build_paley_p128_rht_int()
        self.assertTrue(verify_int_hadamard128(h8_rht, "H8_Had16_3_RHT")["exact_orthogonal"])
        self.assertTrue(verify_int_hadamard128(paley_rht, "Paley_RHT")["exact_orthogonal"])
        self.assertTrue(check_single_channel_spike_crest_128(h8_rht)["is_flat_crest_1"])
        self.assertTrue(check_single_channel_spike_crest_128(paley_rht)["is_flat_crest_1"])

        paley_info = verify_nonsymmetric_paley_roundtrip()
        self.assertFalse(paley_info["is_symmetric"])
        self.assertTrue(paley_info["adjoint_roundtrip_exact"])
        self.assertTrue(paley_info["symmetric_assumption_rejected"])

        # Round-trip H_8_Had16_3 RHT using adjoint unrotate_128_int.
        vec = [(i * 7 - 5) % 19 - 9 for i in range(128)]
        y = rotate_128_int(h8_rht, vec)
        x_rec = unrotate_128_int(h8_rht, y)
        self.assertEqual(x_rec, [128 * v for v in vec])

    def test_07_v720_geometry_and_64b_packet_bijection(self) -> None:
        geom = verify_v120_and_v720_geometry()
        self.assertEqual(geom["v120_vertex_count"], 120)
        self.assertEqual(geom["v120_2i_closure_pairs"], 14400)
        self.assertAlmostEqual(float(geom["v120_exact_covering_deg"]), 22.238756, places=5)
        self.assertAlmostEqual(float(geom["v720_exact_covering_deg"]), 13.892278, places=5)
        self.assertEqual(geom["misaligned_528bit_bytes"], 66)
        self.assertEqual(geom["v720_packet_bytes"], 64)

        # Exhaustive bijection over all 720 * 64 = 46,080 valid V720 uint16 words.
        seen: set[int] = set()
        for rc in range(64):
            for idx in range(720):
                w = pack_v720_u16(idx, rc)
                self.assertNotIn(w, seen)
                seen.add(w)
                self.assertEqual(unpack_v720_u16(w), (idx, rc))
        self.assertEqual(len(seen), 720 * 64)

        # Packet-level 64 B round-trip and CPU quantize/dequantize sanity check.
        idxs = [(i * 23) % 720 for i in range(32)]
        rcs = [(i * 7 + 3) % 64 for i in range(32)]
        pkt = pack_v720_64b_packet(idxs, rcs)
        self.assertEqual(len(pkt), 64)
        self.assertEqual(unpack_v720_64b_packet(pkt), (idxs, rcs))

        _, _, v720_f, _ = build_v120_v600_v720_f64()
        lut = build_e3m3_unsigned_lut(bias=1)
        self.assertEqual(len(lut), 64)
        self.assertTrue(all(lut[i] < lut[i + 1] for i in range(63)))
        rng = random.Random(2026)
        x128 = [rng.gauss(0.0, 1.0) for _ in range(128)]
        q_pkt = quantize_v720_head128(x128, v720_f, e3m3_bias=1)
        self.assertEqual(len(q_pkt), 64)
        x_hat = dequantize_v720_head128(q_pkt, v720_f, e3m3_bias=1)
        sig_p = sum(a * a for a in x128)
        err_p = sum((a - b) ** 2 for a, b in zip(x128, x_hat))
        sqnr_db = 10.0 * math.log10(sig_p / err_p)
        self.assertGreater(sqnr_db, 14.0)

    def test_08_v720_packet_fail_closed_controls(self) -> None:
        with self.assertRaises(KvCodecError) as ctx1:
            pack_v720_u16(720, 0)
        self.assertEqual(ctx1.exception.code, "V720_IDX_RANGE")

        with self.assertRaises(KvCodecError) as ctx2:
            pack_v720_u16(0, 64)
        self.assertEqual(ctx2.exception.code, "V720_RAD_RANGE")

        with self.assertRaises(KvCodecError) as ctx3:
            unpack_v720_u16(720)
        self.assertEqual(ctx3.exception.code, "V720_IDX_OOB")

        with self.assertRaises(KvCodecError) as ctx4:
            unpack_v720_64b_packet(b"\x00" * 66)
        self.assertEqual(ctx4.exception.code, "V720_PACKET_BYTES")

        with self.assertRaises(KvCodecError) as ctx5:
            pack_v720_64b_packet([0] * 31, [0] * 31)
        self.assertEqual(ctx5.exception.code, "V720_PACKET_LEN")

    def test_09_no_bare_asserts_in_kv_codecs(self) -> None:
        pkg_dir = REPO_ROOT / "siliquant" / "kv_codecs"
        for py_file in sorted(pkg_dir.glob("*.py")):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            asserts = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
            self.assertEqual(asserts, [], f"bare assert forbidden in {py_file.name}: lines {asserts}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="CPU verification for siliquant.kv_codecs")
    parser.add_argument("--json", action="store_true", help="Emit canonical deterministic verification JSON")
    args, remaining = parser.parse_known_args(argv)
    if args.json:
        summary = run_deterministic_summary()
        sys.stdout.write(json.dumps(summary, sort_keys=True, indent=2) + "\n")
        return 0
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(TestKvCodecsCpu)
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
