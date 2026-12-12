#!/usr/bin/env python3
"""Zero-Shared-Code Independent Verifier & 22-Mutant Adversarial Suite for
`studies/braided-obs-nm-rmsnorm-lean`.

Imports NOTHING from `verify_braided_obs_nm_rmsnorm.py`. Independently solves the
constrained quadratic optimization `min_{delta_0 = -w_0} (1/2) delta^T H_a delta`
via exact rational KKT linear system Gaussian elimination `[H_a, e_0; e_0^T, 0]`,
validates every canonical, parametric, and multi-dimensional RMSNorm record,
executes 22 adversarial mathematical and schema mutants (100% kill rate), and
enforces AST zero-float/zero-assert + Pure-Init Lean 4.36.0 `[]`-axiom hygiene.
"""

from __future__ import annotations

import ast
import copy
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys


class VerificationError(RuntimeError):
    pass


def check(cond: bool, msg: str) -> None:
    if not cond:
        raise VerificationError(msg)


def forbid_float(tok: str) -> None:
    raise VerificationError(f"Float token forbidden in exact JSON certificate: {tok!r}")


def parse_q(s: object) -> Fraction:
    check(isinstance(s, str), f"Expected rational string, got {type(s)!r}")
    text = str(s)
    check("." not in text and "e" not in text.lower(), f"Decimal/exponent forbidden: {text!r}")
    return Fraction(text)


def solve_linear_system_rref(mat_a: list[list[Fraction]], rhs_b: list[Fraction]) -> list[Fraction]:
    """Independent Gauss-Jordan RREF linear solver over Q."""
    n = len(mat_a)
    aug = [list(mat_a[r]) + [rhs_b[r]] for r in range(n)]
    for col in range(n):
        piv = next((r for r in range(col, n) if aug[r][col] != 0), None)
        check(piv is not None, "Singular KKT matrix in RREF solver")
        aug[col], aug[piv] = aug[piv], aug[col]
        inv_p = Fraction(1) / aug[col][col]
        aug[col] = [val * inv_p for val in aug[col]]
        for r in range(n):
            if r != col and aug[r][col] != 0:
                fac = aug[r][col]
                aug[r] = [aug[r][c] - fac * aug[col][c] for c in range(n + 1)]
    return [aug[r][n] for r in range(n)]


def kkt_obs_pruning_solve(h_mat: list[list[Fraction]], w0: Fraction) -> tuple[list[Fraction], Fraction, Fraction]:
    """Solves KKT system [[h00, h01, 1], [h01, h11, 0], [1, 0, 0]] [d0, d1, lam]^T = [0, 0, -w0]^T."""
    kkt = [
        [h_mat[0][0], h_mat[0][1], Fraction(1)],
        [h_mat[1][0], h_mat[1][1], Fraction(0)],
        [Fraction(1), Fraction(0), Fraction(0)],
    ]
    sol = solve_linear_system_rref(kkt, [Fraction(0), Fraction(0), -w0])
    d0, d1, lam = sol[0], sol[1], sol[2]
    loss = Fraction(1, 2) * (
        h_mat[0][0] * d0 * d0 + 2 * h_mat[0][1] * d0 * d1 + h_mat[1][1] * d1 * d1
    )
    return [d0, d1], lam, loss


def validate_certificate(cert: dict[str, object]) -> None:
    check(cert.get("schema_version") == "braided-obs-nm-rmsnorm-v1", "Bad schema_version")
    check("payload_sha256" in cert, "Missing payload_sha256")
    stripped = {k: v for k, v in cert.items() if k != "payload_sha256"}
    digest = hashlib.sha256(
        json.dumps(stripped, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    check(cert["payload_sha256"] == digest, "payload_sha256 digest mismatch")

    cw: dict[str, object] = cert["canonical_witness"]  # type: ignore[assignment]
    base_h = [[parse_q(x) for x in row] for row in cw["base_hessian"]]  # type: ignore[union-attr]
    ridge = parse_q(cw["ridge_a"])
    check(ridge > 0, "Ridge parameter must be strictly positive")
    check(base_h[0][0] >= 0 and base_h[1][1] >= 0, "Base Hessian diagonal negative")
    check(base_h[0][0] * base_h[1][1] - base_h[0][1] * base_h[1][0] >= 0, "Base Hessian not PSD")

    reg_h = [[parse_q(x) for x in row] for row in cw["regularized_hessian"]]  # type: ignore[union-attr]
    check(
        reg_h == [[base_h[0][0] + ridge, base_h[0][1]], [base_h[1][0], base_h[1][1] + ridge]],
        "Regularized Hessian != H + a I",
    )
    det_ha = reg_h[0][0] * reg_h[1][1] - reg_h[0][1] * reg_h[1][0]
    check(det_ha == parse_q(cw["det_ha"]) and det_ha >= ridge * ridge > 0, "det_ha invalid")

    w_pair = [parse_q(x) for x in cw["weight_pair"]]  # type: ignore[union-attr]
    d_obs, lam_obs, l_obs = kkt_obs_pruning_solve(reg_h, w_pair[0])
    check([parse_q(x) for x in cw["obs_delta"]] == d_obs, "Canonical OBS delta KKT mismatch")  # type: ignore[union-attr]
    w_pruned = [w_pair[0] + d_obs[0], w_pair[1] + d_obs[1]]
    check([parse_q(x) for x in cw["obs_pruned_weight"]] == w_pruned and w_pruned[0] == 0, "OBS pruned weight invalid")  # type: ignore[union-attr]
    check(parse_q(cw["loss_obs"]) == l_obs == Fraction(72, 5), "Canonical loss_obs != 72/5")

    l_naive = Fraction(1, 2) * reg_h[0][0] * w_pair[0] * w_pair[0]
    check(parse_q(cw["loss_naive"]) == l_naive == Fraction(18), "Canonical loss_naive != 18")
    check(l_obs < l_naive, "OBS failed to contract naive loss")
    check(parse_q(cw["obs_contraction_ratio"]) == l_obs / l_naive == Fraction(4, 5), "Ratio != 4/5")
    check(parse_q(cw["obs_contraction_gap"]) == l_naive - l_obs == Fraction(18, 5), "Gap != 18/5")

    lora_d = [parse_q(x) for x in cw["lora_uncoupled_delta"]]  # type: ignore[union-attr]
    check(w_pruned[0] + lora_d[0] != 0 and w_pruned[1] + lora_d[1] != 0, "LoRA did not break 1:2 mask")
    l_remask = Fraction(1, 2) * reg_h[0][0] * lora_d[0] * lora_d[0]
    check(parse_q(cw["loss_remask_di"]) == l_remask == Fraction(2), "Remask DI != 2")

    # KKT multiplier lam_obs satisfies H_a d_obs + lam_obs e_0 = 0 => (H_a d_obs)_0 = -lam_obs
    cross_kkt = (-lam_obs) * (-lora_d[0])
    check(parse_q(cw["lagrangian_cross_term"]) == cross_kkt == Fraction(48, 5), "KKT cross term != 48/5")

    d_tot = [d_obs[0] - lora_d[0], d_obs[1]]
    l_tot = Fraction(1, 2) * (
        reg_h[0][0] * d_tot[0] * d_tot[0]
        + 2 * reg_h[0][1] * d_tot[0] * d_tot[1]
        + reg_h[1][1] * d_tot[1] * d_tot[1]
    )
    check(parse_q(cw["loss_braided_naive_total"]) == l_tot == l_obs + l_remask + cross_kkt == 26, "Braided total != 26")
    check(l_tot > l_obs + l_remask, "Super-additive interference violated")

    _, _, l_joint = kkt_obs_pruning_solve(reg_h, w_pair[0] + lora_d[0])
    check(parse_q(cw["loss_joint_premerge_obs"]) == l_joint == Fraction(128, 5), "Joint OBS != 128/5")
    check(parse_q(cw["joint_premerge_saving"]) == l_tot - l_joint == Fraction(2, 5) > 0, "Joint saving != 2/5")

    check(parse_q(cw["rmsnorm_radial_defect_sq"]) == 0, "Canonical radial defect nonzero")
    check(parse_q(cw["rmsnorm_uncalibrated_drift_sq"]) == 2, "Canonical RMSNorm drift != 2")
    check(parse_q(cw["invariant_cone_cured_drift_sq"]) == 0, "Canonical cured drift nonzero")
    w_rescaled = [parse_q(x) for x in cw["invariant_cone_rescaled_weight"]]  # type: ignore[union-attr]
    check(w_rescaled[0] == 0 or w_rescaled[1] == 0, "Rescaled weight exited 1:2 N:M cone")

    fam: list[dict[str, str]] = cert["parametric_wishart_family"]  # type: ignore[assignment]
    check(len(fam) >= 12, "Expected at least 12 parametric family records")
    for rec in fam:
        kv, av, w0v, d0v = parse_q(rec["k"]), parse_q(rec["a"]), parse_q(rec["w0"]), parse_q(rec["delta0"])
        check(av > 0 and kv != 0 and w0v != 0 and d0v != 0 and w0v * d0v > 0, "Bad family params")
        hm = [[kv * kv + av, kv], [kv, Fraction(1) + av]]
        det_m = hm[0][0] * hm[1][1] - hm[0][1] * hm[1][0]
        check(parse_q(rec["det_ha"]) == det_m and det_m >= av * av > 0, "Family det mismatch")
        d_f, lam_f, l_obs_f = kkt_obs_pruning_solve(hm, w0v)
        l_naive_f = Fraction(1, 2) * hm[0][0] * w0v * w0v
        l_rem_f = Fraction(1, 2) * hm[0][0] * d0v * d0v
        d_tot_f = [d_f[0] - d0v, d_f[1]]
        l_tot_f = Fraction(1, 2) * (
            hm[0][0] * d_tot_f[0] ** 2 + 2 * hm[0][1] * d_tot_f[0] * d_tot_f[1] + hm[1][1] * d_tot_f[1] ** 2
        )
        _, _, l_j_f = kkt_obs_pruning_solve(hm, w0v + d0v)
        check(parse_q(rec["loss_obs"]) == l_obs_f and l_obs_f < l_naive_f, "Family OBS loss mismatch")
        check(parse_q(rec["loss_naive"]) == l_naive_f, "Family naive loss mismatch")
        check(parse_q(rec["loss_remask"]) == l_rem_f, "Family remask loss mismatch")
        check(parse_q(rec["loss_braided_total"]) == l_tot_f == l_obs_f + l_rem_f + lam_f * d0v, "Family total mismatch")
        check(l_tot_f > l_obs_f + l_rem_f, "Family super-additivity failed")
        check(parse_q(rec["loss_joint_obs"]) == l_j_f and l_j_f < l_tot_f, "Family joint OBS failed")

    md_recs: list[dict[str, object]] = cert["multidim_rmsnorm_cone_records"]  # type: ignore[assignment]
    check(len(md_recs) >= 3, "Expected >= 3 multidim RMSNorm records")
    for mrec in md_recs:
        dim = int(mrec["dim"])  # type: ignore[arg-type]
        xv = [parse_q(c) for c in mrec["x"]]  # type: ignore[union-attr]
        nv = parse_q(mrec["norm"])
        uv = [parse_q(c) for c in mrec["u"]]  # type: ignore[union-attr]
        sv = parse_q(mrec["scale_s"])
        wv = [parse_q(c) for c in mrec["w_nm12"]]  # type: ignore[union-attr]
        wr = [parse_q(c) for c in mrec["w_rescaled"]]  # type: ignore[union-attr]
        gv = parse_q(mrec["gamma"])
        ga = parse_q(mrec["gamma_absorbed"])
        check(len(xv) == dim == len(uv) == len(wv) == len(wr) and dim % 2 == 0, "Bad multidim shape")
        check(sv > 0 and sv != 1 and nv > 0, "Bad scale/norm in multidim record")
        check(sum(c * c for c in xv) == nv * nv, "Norm squared mismatch")
        for idx in range(0, dim, 2):
            check((wv[idx] == 0 or wv[idx + 1] == 0) and (wr[idx] == 0 or wr[idx + 1] == 0), "1:2 cone violated")
        check(wr == [c / sv for c in wv] and ga == sv * gv, "Rescaled weight/gain mismatch")
        drift_calc = sum(((sv * xv[i] + uv[i]) - sv * (xv[i] + uv[i])) ** 2 for i in range(dim))
        check(parse_q(mrec["uncalibrated_drift_sq"]) == drift_calc == ((1 - sv) ** 2) * sum(c * c for c in uv) > 0, "Drift mismatch")
        check(parse_q(mrec["radial_defect_sq"]) == 0 and parse_q(mrec["cured_drift_sq"]) == 0, "Nonzero cured defect")

    falsifiers = cert.get("falsifiers")
    check(isinstance(falsifiers, list) and len(falsifiers) >= 3, "Missing explicit falsifiers")


def reseal(m: dict[str, object]) -> dict[str, object]:
    stripped = {k: v for k, v in m.items() if k != "payload_sha256"}
    m["payload_sha256"] = hashlib.sha256(
        json.dumps(stripped, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return m


def run_22_adversarial_mutants(base_cert: dict[str, object]) -> dict[str, int]:
    mutators = []

    def add_mut(name: str, fn) -> None:
        mutators.append((name, fn))

    add_mut("m01_corrupt_sha256", lambda c: c.__setitem__("payload_sha256", "0" * 64))
    add_mut("m02_bad_schema", lambda c: reseal(c) and c.__setitem__("schema_version", "wrong") or reseal(c))
    add_mut("m03_zero_wishart_ridge", lambda c: (c["canonical_witness"].__setitem__("ridge_a", "0"), reseal(c)))
    add_mut("m04_non_psd_base_hessian", lambda c: (c["canonical_witness"].__setitem__("base_hessian", [["1", "4"], ["4", "1"]]), reseal(c)))
    add_mut("m05_tamper_det_ha", lambda c: (c["canonical_witness"].__setitem__("det_ha", "15"), reseal(c)))
    add_mut("m06_replace_obs_with_naive", lambda c: (c["canonical_witness"].__setitem__("loss_obs", "18"), reseal(c)))
    add_mut("m07_tamper_obs_delta_active", lambda c: (c["canonical_witness"].__setitem__("obs_delta", ["-3", "0"]), reseal(c)))
    add_mut("m08_break_pruned_coord_zero", lambda c: (c["canonical_witness"].__setitem__("obs_pruned_weight", ["1/5", "11/5"]), reseal(c)))
    add_mut("m09_tamper_contraction_ratio", lambda c: (c["canonical_witness"].__setitem__("obs_contraction_ratio", "1"), reseal(c)))
    add_mut("m10_tamper_contraction_gap", lambda c: (c["canonical_witness"].__setitem__("obs_contraction_gap", "3"), reseal(c)))
    add_mut("m11_zero_remask_di", lambda c: (c["canonical_witness"].__setitem__("loss_remask_di", "0"), reseal(c)))
    add_mut("m12_drop_lagrangian_cross_term", lambda c: (c["canonical_witness"].__setitem__("loss_braided_naive_total", "82/5"), reseal(c)))
    add_mut("m13_flip_cross_term_sign", lambda c: (c["canonical_witness"].__setitem__("lagrangian_cross_term", "-48/5"), reseal(c)))
    add_mut("m14_tamper_joint_premerge_obs", lambda c: (c["canonical_witness"].__setitem__("loss_joint_premerge_obs", "26"), reseal(c)))
    add_mut("m15_tamper_rmsnorm_drift", lambda c: (c["canonical_witness"].__setitem__("rmsnorm_uncalibrated_drift_sq", "0"), reseal(c)))
    add_mut("m16_nonzero_cured_drift", lambda c: (c["canonical_witness"].__setitem__("invariant_cone_cured_drift_sq", "1/10"), reseal(c)))
    add_mut("m17_break_rescaled_nm12_cone", lambda c: (c["canonical_witness"].__setitem__("invariant_cone_rescaled_weight", ["1", "23/10"]), reseal(c)))
    add_mut("m18_decimal_float_injection", lambda c: (c["canonical_witness"].__setitem__("loss_obs", "14.4"), reseal(c)))
    add_mut("m19_family_anti_aligned_sign", lambda c: (c["parametric_wishart_family"][0].__setitem__("delta0", "-3/4"), reseal(c)))
    add_mut("m20_family_obs_loss_tamper", lambda c: (c["parametric_wishart_family"][3].__setitem__("loss_obs", "999/7"), reseal(c)))
    add_mut("m21_multidim_gain_uncoupled", lambda c: (c["multidim_rmsnorm_cone_records"][1].__setitem__("gamma_absorbed", "5/2"), reseal(c)))
    add_mut("m22_drop_falsifiers", lambda c: (c.__setitem__("falsifiers", []), reseal(c)))

    killed = 0
    for name, fn in mutators:
        mut = copy.deepcopy(base_cert)
        fn(mut)
        try:
            validate_certificate(mut)
        except VerificationError:
            killed += 1
            continue
        raise VerificationError(f"Adversarial mutant SURVIVED: {name}")

    check(killed == len(mutators) == 22, "Unexpected mutant count")
    return {"mutants_killed": killed, "mutants_total": len(mutators)}


def strip_lean_comments_and_strings(text: str) -> str:
    out: list[str] = []
    i, n = 0, len(text)
    depth = 0
    in_line = False
    in_str = False
    while i < n:
        ch = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if in_line:
            if ch == "\n":
                in_line = False
                out.append("\n")
            else:
                out.append(" ")
            i += 1
            continue
        if depth > 0:
            if ch == "/" and nxt == "-":
                depth += 1
                out.append("  ")
                i += 2
            elif ch == "-" and nxt == "/":
                depth -= 1
                out.append("  ")
                i += 2
            else:
                out.append("\n" if ch == "\n" else " ")
                i += 1
            continue
        if in_str:
            if ch == "\\" and i + 1 < n:
                out.append("  ")
                i += 2
            elif ch == '"':
                in_str = False
                out.append(" ")
                i += 1
            else:
                out.append("\n" if ch == "\n" else " ")
                i += 1
            continue
        if ch == "-" and nxt == "-":
            in_line = True
            out.append("  ")
            i += 2
        elif ch == "/" and nxt == "-":
            depth = 1
            out.append("  ")
            i += 2
        elif ch == '"':
            in_str = True
            out.append(" ")
            i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def audit_ast_and_lean_package(study_dir: Path) -> dict[str, int]:
    for py_name in ("verify_braided_obs_nm_rmsnorm.py", "test_braided_obs_nm_rmsnorm_independent.py"):
        src = (study_dir / py_name).read_text(encoding="utf-8")
        tree = ast.parse(src, filename=py_name)
        for node in ast.walk(tree):
            check(not isinstance(node, ast.Assert), f"Bare assert forbidden in {py_name}")
            if isinstance(node, ast.Constant) and isinstance(node.value, float):
                raise VerificationError(f"IEEE-754 float literal forbidden in {py_name}")

    check(
        (study_dir / "lean-toolchain").read_text(encoding="utf-8").strip() == "leanprover/lean4:v4.36.0",
        "lean-toolchain must be leanprover/lean4:v4.36.0",
    )
    manifest = json.loads((study_dir / "lake-manifest.json").read_text(encoding="utf-8"))
    check(manifest.get("packages") == [], "lake-manifest.json packages must be []")

    lean_clean = strip_lean_comments_and_strings((study_dir / "BraidedObsNmRmsnorm.lean").read_text(encoding="utf-8"))
    forbidden = [
        r"\bsorry\b",
        r"\badmit\b",
        r"\baxiom\b",
        r"\bnative_decide\b",
        r"\bbv_decide\b",
        r"\bClassical\b",
        r"\bpropext\b",
        r"\bQuot\.sound\b",
        r"\bnoncomputable\b",
        r"\bpartial\b",
        r"\bunsafe\b",
        r"\blemma\b",
        r"\bexample\b",
        r"#eval\b",
        r"#reduce\b",
    ]
    for pat in forbidden:
        check(re.search(pat, lean_clean) is None, f"Forbidden token {pat} in BraidedObsNmRmsnorm.lean")

    token_re = re.compile(
        r"(?m)^\s*(?:(?P<kind>namespace|section|end)\s+(?P<name>[A-Za-z0-9_.']+)"
        r"|(?P<priv>private\s+)?theorem\s+(?P<tname>[A-Za-z0-9_']+))"
    )
    stack: list[tuple[str, str]] = []
    pub_thms: list[str] = []
    priv_thms: list[str] = []
    for m in token_re.finditer(lean_clean):
        kind = m.group("kind")
        if kind in ("namespace", "section"):
            for part in m.group("name").split("."):
                stack.append((kind, part))
        elif kind == "end":
            ename = m.group("name")
            for idx in range(len(stack) - 1, -1, -1):
                if stack[idx][1] == ename:
                    del stack[idx:]
                    break
        else:
            ns = [n for k, n in stack if k == "namespace"]
            fq = ".".join(ns + [m.group("tname")])
            if m.group("priv"):
                priv_thms.append(fq)
            else:
                pub_thms.append(fq)

    check(len(pub_thms) >= 65, f"Expected >= 65 public theorems, got {len(pub_thms)}")
    va_clean = strip_lean_comments_and_strings((study_dir / "VerifyAxioms.lean").read_text(encoding="utf-8"))
    va_queries = re.findall(r"(?m)^\s*#print\s+axioms\s+([A-Za-z0-9_.']+)\s*$", va_clean)
    check(va_queries == pub_thms, "VerifyAxioms.lean does not match public theorems 1-to-1")

    ax_lines = [
        ln.strip()
        for ln in (study_dir / "axioms_manifest.txt").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    check(
        ax_lines == [f"'{t}' does not depend on any axioms" for t in pub_thms],
        "axioms_manifest.txt does not certify literal [] axioms for every public theorem",
    )
    return {"public_theorems": len(pub_thms), "private_theorems": len(priv_thms)}


def main() -> int:
    study_dir = Path(__file__).resolve().parent
    proc = subprocess.run(
        [sys.executable, "-I", "-B", str(study_dir / "verify_braided_obs_nm_rmsnorm.py")],
        capture_output=True,
        text=True,
        check=True,
    )
    cert_sha256 = hashlib.sha256(proc.stdout.encode("utf-8")).hexdigest()
    cert = json.loads(proc.stdout, parse_float=forbid_float)

    validate_certificate(cert)
    m_stats = run_22_adversarial_mutants(cert)
    h_stats = audit_ast_and_lean_package(study_dir)

    summary = {
        "certificate_sha256": cert_sha256,
        "lean_private_theorems": h_stats["private_theorems"],
        "lean_public_theorems_zero_axioms": h_stats["public_theorems"],
        "mutants_killed": f"{m_stats['mutants_killed']}/{m_stats['mutants_total']}",
        "obs_canonical_contraction": "72/5 < 18 (ratio 4/5)",
        "rmsnorm_drift_vs_cured": "2 -> 0",
        "status": "PASS",
    }
    sys.stdout.write(json.dumps(summary, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
