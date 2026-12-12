#!/usr/bin/env python3
"""Adversarial offline test suite for the KV-Cache k_bias / Full-128D / Paley / V720-64B & Zero-Label QA study."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

STUDY_DIR = Path(__file__).resolve().parent
if str(STUDY_DIR) not in sys.path:
    sys.path.insert(0, str(STUDY_DIR))

from verify_kv_showdown_offline import (  # noqa: E402
    StudyVerificationError,
    load_json_strict,
    recompute_pareto,
    verify_study_bundle,
)


class TestKvShowdownOffline(unittest.TestCase):
    """Positive and adversarial tamper-kill tests for verify_kv_showdown_offline.py."""

    def _copy_study(self) -> Path:
        tmp = Path(tempfile.mkdtemp(prefix="kv-study-test-"))
        self.addCleanup(shutil.rmtree, tmp, ignore_errors=True)
        for p in STUDY_DIR.glob("*.json"):
            shutil.copy2(p, tmp / p.name)
        return tmp

    def _mutate_json(self, tmp: Path, fname: str, mutator) -> None:
        path = tmp / fname
        obj = json.loads(path.read_text(encoding="utf-8"))
        mutator(obj)
        path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    def test_01_live_bundle_passes(self) -> None:
        summary = verify_study_bundle(STUDY_DIR)
        self.assertTrue(summary["overall_verified"])
        self.assertEqual(len(summary["bf16_pareto_frontier"]), 5)
        self.assertEqual(len(summary["slqw_pareto_frontier"]), 5)
        self.assertEqual(summary["qa_selfdistill_negative"]["decision"], "FALSIFIED")

    def test_02_rejects_tampered_pareto_frontier(self) -> None:
        tmp = self._copy_study()
        self._mutate_json(
            tmp,
            "kv_26arm_showdown_verdict.json",
            lambda d: d["pareto_analysis"]["bf16"]["pareto_frontier_arms"].append("c1_v120_s0_kv"),
        )
        with self.assertRaises(StudyVerificationError) as ctx:
            verify_study_bundle(tmp)
        self.assertEqual(ctx.exception.code, "PARETO_FRONTIER")

    def test_03_rejects_tampered_v120_dominance(self) -> None:
        tmp = self._copy_study()

        def make_v120_fake_winner(d: dict) -> None:
            d["arm_summaries"]["c1_v120_s0_kv"]["live_bpw_l2048"] = 1.0
            d["arm_summaries"]["c1_v120_s0_kv"]["wt2_ppl"] = 9.0
            d["arm_summaries"]["c1_v120_s0_kv"]["passkey_acc"] = 1.0

        self._mutate_json(tmp, "kv_26arm_showdown_verdict.json", make_v120_fake_winner)
        with self.assertRaises(StudyVerificationError) as ctx:
            verify_study_bundle(tmp)
        self.assertEqual(ctx.exception.code, "PARETO_FRONTIER")

    def test_04_rejects_fake_significant_sink4_p_value(self) -> None:
        tmp = self._copy_study()
        self._mutate_json(
            tmp,
            "kv_26arm_showdown_verdict.json",
            lambda d: d["sink4_redundancy_tests"].__setitem__("bf16_a2_k3v2_vs_a1_perm_p", 0.001),
        )
        with self.assertRaises(StudyVerificationError) as ctx:
            verify_study_bundle(tmp)
        self.assertEqual(ctx.exception.code, "SINK4_REDUNDANCY")

    def test_05_rejects_unsound_18deg_zero_exceedance(self) -> None:
        tmp = self._copy_study()
        self._mutate_json(
            tmp,
            "kv_26arm_showdown_verdict.json",
            lambda d: d["pruning_audit_bf16"]["v120"]["unsound_18deg"].__setitem__("block_exceed_frac", 0.0),
        )
        with self.assertRaises(StudyVerificationError) as ctx:
            verify_study_bundle(tmp)
        self.assertEqual(ctx.exception.code, "PRUNE_V120_18")

    def test_06_rejects_nonzero_exact_22deg_exceedance(self) -> None:
        tmp = self._copy_study()
        self._mutate_json(
            tmp,
            "kv_26arm_showdown_verdict.json",
            lambda d: d["pruning_audit_slqw"]["v120"]["exact_22p2388deg"].__setitem__("block_exceed_frac", 0.001),
        )
        with self.assertRaises(StudyVerificationError) as ctx:
            verify_study_bundle(tmp)
        self.assertEqual(ctx.exception.code, "PRUNE_V120_EXACT")

    def test_07_rejects_nonzero_exact_v720_exceedance(self) -> None:
        tmp = self._copy_study()
        self._mutate_json(
            tmp,
            "kv_26arm_showdown_verdict.json",
            lambda d: d["pruning_audit_bf16"]["v720"]["exact_13p8923deg"].__setitem__("block_exceed_frac", 0.0001),
        )
        with self.assertRaises(StudyVerificationError) as ctx:
            verify_study_bundle(tmp)
        self.assertEqual(ctx.exception.code, "PRUNE_V720_EXACT")

    def test_08_rejects_kbias_collapse_fraction_mismatch(self) -> None:
        tmp = self._copy_study()
        self._mutate_json(
            tmp,
            "kbias_had16_verdict.json",
            lambda d: d.__setitem__("collapse_eliminated_fraction", 0.5),
        )
        with self.assertRaises(StudyVerificationError) as ctx:
            verify_study_bundle(tmp)
        self.assertEqual(ctx.exception.code, "KBIAS_ELIM")

    def test_09_rejects_kbias_universality_regression(self) -> None:
        tmp = self._copy_study()
        self._mutate_json(
            tmp,
            "kv_26arm_showdown_verdict.json",
            lambda d: d["arm_summaries"]["b1_paley_s4_k3v2"].__setitem__("wt2_ppl", 5000.0),
        )
        with self.assertRaises(StudyVerificationError) as ctx:
            verify_study_bundle(tmp)
        self.assertIn(ctx.exception.code, ("PARETO_FRONTIER", "KBIAS_UNIV"))

    def test_10_rejects_whitewashed_qa_verdict(self) -> None:
        tmp = self._copy_study()
        self._mutate_json(
            tmp,
            "qa_selfdistill_negative_verdict.json",
            lambda d: d.__setitem__("decision", "UNLOCK"),
        )
        with self.assertRaises(StudyVerificationError) as ctx:
            verify_study_bundle(tmp)
        self.assertEqual(ctx.exception.code, "QA_VERDICT")

    def test_11_rejects_tampered_qa_capture_fraction(self) -> None:
        tmp = self._copy_study()
        self._mutate_json(
            tmp,
            "qa_selfdistill_negative_verdict.json",
            lambda d: d.__setitem__("zero_label_capture_fraction", 0.5),
        )
        with self.assertRaises(StudyVerificationError) as ctx:
            verify_study_bundle(tmp)
        self.assertEqual(ctx.exception.code, "QA_CAPTURE")

    def test_12_rejects_tampered_zobolt_variance_ratio(self) -> None:
        tmp = self._copy_study()
        self._mutate_json(
            tmp,
            "qa_selfdistill_negative_verdict.json",
            lambda d: d["step0_diagnostics"].__setitem__("zobolt_var_cut_ratio", 2.0),
        )
        with self.assertRaises(StudyVerificationError) as ctx:
            verify_study_bundle(tmp)
        self.assertEqual(ctx.exception.code, "QA_ZOBOLT")

    def test_13_rejects_missing_laptop_disclaimer(self) -> None:
        tmp = self._copy_study()
        self._mutate_json(
            tmp,
            "qa_selfdistill_negative_verdict.json",
            lambda d: d["uncontrolled_laptop_telemetry"].__setitem__("status", "CLAIMED_CONTROLLED"),
        )
        with self.assertRaises(StudyVerificationError) as ctx:
            verify_study_bundle(tmp)
        self.assertEqual(ctx.exception.code, "QA_TELEM")

    def test_14_rejects_nan_and_duplicate_json_keys(self) -> None:
        tmp = self._copy_study()
        bad_nan = tmp / "bad_nan.json"
        bad_nan.write_text('{"x": NaN}\n', encoding="utf-8")
        with self.assertRaises(StudyVerificationError) as ctx1:
            load_json_strict(bad_nan)
        self.assertEqual(ctx1.exception.code, "JSON_NONFINITE")

        bad_dup = tmp / "bad_dup.json"
        bad_dup.write_text('{"x": 1, "x": 2}\n', encoding="utf-8")
        with self.assertRaises(StudyVerificationError) as ctx2:
            load_json_strict(bad_dup)
        self.assertEqual(ctx2.exception.code, "JSON_DUP_KEY")

    def test_15_recompute_pareto_synthetic_dominance(self) -> None:
        synth = {
            "a": {"live_bpw_l2048": 2.5, "wt2_ppl": 11.0, "passkey_acc": 1.0},
            "b": {"live_bpw_l2048": 3.0, "wt2_ppl": 11.5, "passkey_acc": 1.0},
            "c": {"live_bpw_l2048": 3.0, "wt2_ppl": 10.2, "passkey_acc": 1.0},
        }
        front, dom = recompute_pareto(synth, ["a", "b", "c"])
        self.assertEqual(front, ["a", "c"])
        self.assertEqual(dom, {"b": ["a", "c"]})

    def test_16_three_mode_isolated_json_bit_identical(self) -> None:
        script = str(STUDY_DIR / "verify_kv_showdown_offline.py")
        outs = []
        for flags in (["-I", "-B"], ["-I", "-O", "-B"], ["-I", "-B", "-W", "error"]):
            proc = subprocess.run(
                [sys.executable, *flags, script, "--check", "--json"],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            outs.append(proc.stdout)
        self.assertEqual(outs[0], outs[1])
        self.assertEqual(outs[0], outs[2])

    def test_17_no_bare_asserts_in_verifier(self) -> None:
        src = (STUDY_DIR / "verify_kv_showdown_offline.py").read_text(encoding="utf-8")
        tree = ast.parse(src, filename="verify_kv_showdown_offline.py")
        asserts = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
        self.assertEqual(asserts, [], f"bare asserts forbidden: {asserts}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
