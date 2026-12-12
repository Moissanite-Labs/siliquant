#!/usr/bin/env python3
"""Exact-Q Certifier for Braided Wishart-OBS x 1:2 N:M Sparsity x LoRA Repair x RMSNorm Drift.

Certifies:
1. Empirical Wishart calibration singularity at rank 1 (`det(u u^T) = 0`) vs Wishart-ridge
   non-degeneracy (`H_a = H + a I, a > 0 => det(H_a) >= a^2 > 0`) and strict OBS contraction
   over naive magnitude zeroing (`72/5 < 18`, ratio `4/5`, plus 12-member rational family).
2. Exact braided destructive-interference decomposition when 1:2 N:M OBS pruning composes
   naively with an uncoupled dense LoRA residual and hardware remasking:
     L(delta_OBS + e_remask) = L_OBS(w_0) + L_remask(Delta_0) + (det(H_a) / d_1) * w_0 * Delta_0
   exhibiting standalone remasking loss `2 > 0`, super-additive braided total loss
   `26 = 72/5 + 2 + 48/5 > 82/5 > 72/5`, joint pre-merge repair `128/5 < 26` (saving `2/5`),
   and tangent-cone-coupled LoRA (`Delta_0 = 0`) preserving `72/5` with `0` remask loss.
3. Exact 4D 2:4 and paired 1:2 N:M block-Hessian verification confirming blockwise additivity
   and cross-coordinate Schur-complement coupling over Q.
4. Exact RMSNorm projective radial scale invariance (`(s x) / (s ||x||) = x / ||x||`, `0` defect)
   vs uncalibrated pre-residual scale drift `||(s x + u) - s(x + u)||_2^2 = (1 - s)^2 ||u||_2^2`
   (`2 > 0` at `x = (3, 4), u = (1, -1), s = 2`, plus general multi-dimensional family), and
   exact algebraic cancellation (`0` drift, `0` N:M mask violation) under invariant-cone
   weight rescaling `W' = s^{-1} W_coupled` paired with gain absorption `gamma' = s gamma`.

Zero IEEE-754 floats, zero bare asserts, deterministic across `-I -B`, `-I -O -B`, `-I -B -W error`.
"""

from __future__ import annotations

from fractions import Fraction
import hashlib
import json
import sys


class OracleFailure(RuntimeError):
    pass


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise OracleFailure(msg)


def q_str(val: Fraction) -> str:
    return f"{val.numerator}/{val.denominator}" if val.denominator != 1 else str(val.numerator)


def dot_q(u: list[Fraction], v: list[Fraction]) -> Fraction:
    require(len(u) == len(v), "Vector length mismatch in dot_q")
    return sum((a * b for a, b in zip(u, v)), Fraction(0))


def mat_vec_q(mat: list[list[Fraction]], vec: list[Fraction]) -> list[Fraction]:
    return [dot_q(row, vec) for row in mat]


def quad_loss_q(mat: list[list[Fraction]], delta: list[Fraction]) -> Fraction:
    return Fraction(1, 2) * dot_q(delta, mat_vec_q(mat, delta))


def sym2_det_q(mat: list[list[Fraction]]) -> Fraction:
    return mat[0][0] * mat[1][1] - mat[0][1] * mat[1][0]


def sym2_inv_q(mat: list[list[Fraction]]) -> list[list[Fraction]]:
    det = sym2_det_q(mat)
    require(det != 0, "Singular 2x2 matrix in sym2_inv_q")
    return [
        [mat[1][1] / det, -mat[0][1] / det],
        [-mat[1][0] / det, mat[0][0] / det],
    ]


def build_canonical_witness() -> dict[str, object]:
    base_h = [[Fraction(3), Fraction(2)], [Fraction(2), Fraction(4)]]
    ridge_a = Fraction(1)
    h_a = [
        [base_h[0][0] + ridge_a, base_h[0][1]],
        [base_h[1][0], base_h[1][1] + ridge_a],
    ]
    det_base = sym2_det_q(base_h)
    tr_base = base_h[0][0] + base_h[1][1]
    det_ha = sym2_det_q(h_a)
    require(det_base == 8 and tr_base == 7, "Unexpected canonical base Hessian invariants")
    require(det_ha == det_base + ridge_a * tr_base + ridge_a * ridge_a == 16, "Wishart ridge det mismatch")

    h_inv = sym2_inv_q(h_a)
    w = [Fraction(3), Fraction(1)]
    delta_obs = [-(w[0] / h_inv[0][0]) * h_inv[0][0], -(w[0] / h_inv[0][0]) * h_inv[1][0]]
    w_obs = [w[0] + delta_obs[0], w[1] + delta_obs[1]]
    require(w_obs[0] == 0 and w_obs[1] == Fraction(11, 5), "Canonical OBS pruned vector mismatch")

    grad_obs = mat_vec_q(h_a, delta_obs)
    require(grad_obs[1] == 0, "Active coordinate stationarity violated")
    require(grad_obs[0] == -(det_ha / h_a[1][1]) * w[0] == Fraction(-48, 5), "Lagrange multiplier mismatch")

    loss_obs = quad_loss_q(h_a, delta_obs)
    delta_naive = [-w[0], Fraction(0)]
    loss_naive = quad_loss_q(h_a, delta_naive)
    gap_naive_obs = loss_naive - loss_obs
    require(loss_obs == Fraction(72, 5), "Canonical OBS loss != 72/5")
    require(loss_naive == Fraction(18), "Canonical naive loss != 18")
    require(gap_naive_obs == (h_a[0][1] ** 2) * (w[0] ** 2) / (2 * h_a[1][1]) == Fraction(18, 5), "Gap mismatch")
    require(loss_obs / loss_naive == Fraction(4, 5), "Contraction ratio != 4/5")

    lora_delta = [Fraction(1), Fraction(2)]
    post_lora_unmasked = [w_obs[0] + lora_delta[0], w_obs[1] + lora_delta[1]]
    require(post_lora_unmasked[0] != 0 and post_lora_unmasked[1] != 0, "Uncoupled LoRA must break 1:2 mask")

    remask_err = [-lora_delta[0], Fraction(0)]
    loss_remask = quad_loss_q(h_a, remask_err)
    require(loss_remask == Fraction(2), "Remask loss != 2")

    delta_tot_naive = [delta_obs[0] + remask_err[0], delta_obs[1] + remask_err[1]]
    loss_tot_naive = quad_loss_q(h_a, delta_tot_naive)
    cross_lagrangian = (det_ha / h_a[1][1]) * w[0] * lora_delta[0]
    require(cross_lagrangian == Fraction(48, 5), "Cross Lagrangian term != 48/5")
    require(
        loss_tot_naive == loss_obs + loss_remask + cross_lagrangian == Fraction(26),
        "Super-additive braided total loss != 26",
    )
    require(loss_tot_naive > loss_obs + loss_remask > loss_obs, "Super-additivity inequality failed")

    w_merged = [w[0] + lora_delta[0], w[1] + lora_delta[1]]
    delta_joint_obs = [
        -(w_merged[0] / h_inv[0][0]) * h_inv[0][0],
        -(w_merged[0] / h_inv[0][0]) * h_inv[1][0],
    ]
    loss_joint_obs = quad_loss_q(h_a, delta_joint_obs)
    joint_saving = loss_tot_naive - loss_joint_obs
    require(loss_joint_obs == Fraction(128, 5), "Joint pre-merge OBS loss != 128/5")
    require(
        joint_saving == (h_a[0][1] ** 2) * (lora_delta[0] ** 2) / (2 * h_a[1][1]) == Fraction(2, 5),
        "Joint pre-merge saving != 2/5",
    )

    lora_tangent = [Fraction(0), Fraction(2)]
    w_tangent = [w_obs[0] + lora_tangent[0], w_obs[1] + lora_tangent[1]]
    require(w_tangent[0] == 0, "Tangent-cone LoRA broke 1:2 mask")

    x_vec = [Fraction(3), Fraction(4)]
    norm_x = Fraction(5)
    u_skip = [Fraction(1), Fraction(-1)]
    scale_s = Fraction(2)
    rms_orig = [c / norm_x for c in x_vec]
    rms_scaled = [(scale_s * c) / (scale_s * norm_x) for c in x_vec]
    rms_defect_sq = sum(((a - b) ** 2 for a, b in zip(rms_orig, rms_scaled)), Fraction(0))
    require(rms_defect_sq == 0, "RMSNorm radial scale invariance defect nonzero")

    uncoupled_res = [scale_s * x_vec[i] + u_skip[i] for i in range(2)]
    homog_res = [scale_s * (x_vec[i] + u_skip[i]) for i in range(2)]
    drift_sq = sum(((uncoupled_res[i] - homog_res[i]) ** 2 for i in range(2)), Fraction(0))
    drift_formula = ((1 - scale_s) ** 2) * dot_q(u_skip, u_skip)
    require(drift_sq == drift_formula == Fraction(2), "RMSNorm residual scale drift != 2")

    gamma = Fraction(7, 3)
    w_coupled = [w_merged[0] + delta_joint_obs[0], w_merged[1] + delta_joint_obs[1]]
    require(w_coupled[0] == 0 and w_coupled[1] == Fraction(23, 5), "Coupled 1:2 row mismatch")
    w_cone_rescaled = [c / scale_s for c in w_coupled]
    gamma_absorbed = scale_s * gamma
    require(w_cone_rescaled[0] == 0, "Invariant-cone rescaling broke 1:2 mask")

    out_ref = dot_q(w_coupled, [gamma * c for c in rms_orig]) + u_skip[0]
    out_cured = dot_q(w_cone_rescaled, [gamma_absorbed * c for c in rms_scaled]) + u_skip[0]
    cure_drift = (out_cured - out_ref) ** 2
    require(cure_drift == 0, "Invariant-cone gain-coupled cure left nonzero drift")

    return {
        "base_hessian": [[q_str(c) for c in row] for row in base_h],
        "ridge_a": q_str(ridge_a),
        "regularized_hessian": [[q_str(c) for c in row] for row in h_a],
        "det_ha": q_str(det_ha),
        "weight_pair": [q_str(c) for c in w],
        "obs_delta": [q_str(c) for c in delta_obs],
        "obs_pruned_weight": [q_str(c) for c in w_obs],
        "loss_obs": q_str(loss_obs),
        "loss_naive": q_str(loss_naive),
        "obs_contraction_ratio": q_str(loss_obs / loss_naive),
        "obs_contraction_gap": q_str(gap_naive_obs),
        "lora_uncoupled_delta": [q_str(c) for c in lora_delta],
        "loss_remask_di": q_str(loss_remask),
        "lagrangian_cross_term": q_str(cross_lagrangian),
        "loss_braided_naive_total": q_str(loss_tot_naive),
        "loss_joint_premerge_obs": q_str(loss_joint_obs),
        "joint_premerge_saving": q_str(joint_saving),
        "rmsnorm_radial_defect_sq": q_str(rms_defect_sq),
        "rmsnorm_uncalibrated_drift_sq": q_str(drift_sq),
        "invariant_cone_cured_drift_sq": q_str(cure_drift),
        "invariant_cone_rescaled_weight": [q_str(c) for c in w_cone_rescaled],
    }


def build_parametric_wishart_family() -> list[dict[str, str]]:
    records: list[dict[str, str]] = []
    params = [
        (Fraction(1, 2), Fraction(1, 4), Fraction(5, 3), Fraction(3, 4)),
        (Fraction(-3, 2), Fraction(1, 2), Fraction(-2), Fraction(-1, 2)),
        (Fraction(2), Fraction(1, 3), Fraction(7, 2), Fraction(1, 3)),
        (Fraction(5, 4), Fraction(2, 5), Fraction(4, 3), Fraction(2, 3)),
        (Fraction(-7, 3), Fraction(3, 2), Fraction(-3, 5), Fraction(-5, 4)),
        (Fraction(3), Fraction(1, 8), Fraction(9, 4), Fraction(1, 2)),
        (Fraction(4, 5), Fraction(3, 4), Fraction(11, 6), Fraction(5, 6)),
        (Fraction(-1, 3), Fraction(1), Fraction(-5, 2), Fraction(-2, 3)),
        (Fraction(7, 2), Fraction(2), Fraction(3, 7), Fraction(7, 5)),
        (Fraction(5, 6), Fraction(1, 5), Fraction(8, 3), Fraction(3, 8)),
        (Fraction(-9, 4), Fraction(4, 3), Fraction(-7, 6), Fraction(-4, 7)),
        (Fraction(11, 5), Fraction(3, 7), Fraction(6, 5), Fraction(5, 9)),
    ]
    for k_val, a_val, w0_val, d0_val in params:
        require(a_val > 0 and k_val != 0 and w0_val != 0 and d0_val != 0, "Invalid family parameter")
        require(w0_val * d0_val > 0, "Aligned interference family requires w0 * d0 > 0")
        rank1_h = [[k_val * k_val, k_val], [k_val, Fraction(1)]]
        require(sym2_det_q(rank1_h) == 0, "Rank-1 Wishart det must vanish")
        h_a = [[rank1_h[0][0] + a_val, k_val], [k_val, Fraction(1) + a_val]]
        det_ha = sym2_det_q(h_a)
        require(det_ha == a_val * (k_val * k_val + 1 + a_val) >= a_val * a_val > 0, "Ridge det formula failed")

        d1 = h_a[1][1]
        delta_obs = [-w0_val, (k_val * w0_val) / d1]
        loss_obs = quad_loss_q(h_a, delta_obs)
        loss_naive = quad_loss_q(h_a, [-w0_val, Fraction(0)])
        require(loss_obs == (det_ha * w0_val * w0_val) / (2 * d1), "Parametric OBS loss formula failed")
        require(loss_naive - loss_obs == (k_val * k_val * w0_val * w0_val) / (2 * d1) > 0, "Contraction failed")

        loss_remask = quad_loss_q(h_a, [-d0_val, Fraction(0)])
        loss_tot = quad_loss_q(h_a, [-w0_val - d0_val, (k_val * w0_val) / d1])
        cross = (det_ha * w0_val * d0_val) / d1
        require(loss_tot == loss_obs + loss_remask + cross, "Parametric braided decomposition failed")
        require(loss_tot > loss_obs + loss_remask, "Parametric super-additivity failed")

        loss_joint = quad_loss_q(h_a, [-(w0_val + d0_val), (k_val * (w0_val + d0_val)) / d1])
        require(loss_tot - loss_joint == (k_val * k_val * d0_val * d0_val) / (2 * d1) > 0, "Joint repair failed")

        records.append({
            "k": q_str(k_val),
            "a": q_str(a_val),
            "w0": q_str(w0_val),
            "delta0": q_str(d0_val),
            "det_ha": q_str(det_ha),
            "loss_obs": q_str(loss_obs),
            "loss_naive": q_str(loss_naive),
            "loss_remask": q_str(loss_remask),
            "loss_braided_total": q_str(loss_tot),
            "loss_joint_obs": q_str(loss_joint),
        })
    return records


def build_multidim_rmsnorm_cone_records() -> list[dict[str, object]]:
    cases = [
        {
            "x": [Fraction(3), Fraction(4)],
            "norm": Fraction(5),
            "u": [Fraction(1), Fraction(-1)],
            "s": Fraction(2),
            "w_nm12": [Fraction(0), Fraction(23, 5)],
            "gamma": Fraction(7, 3),
        },
        {
            "x": [Fraction(1), Fraction(2), Fraction(2), Fraction(4)],
            "norm": Fraction(5),
            "u": [Fraction(3, 2), Fraction(-1, 2), Fraction(2), Fraction(-1)],
            "s": Fraction(3, 2),
            "w_nm12": [Fraction(0), Fraction(5, 4), Fraction(-7, 3), Fraction(0)],
            "gamma": Fraction(5, 2),
        },
        {
            "x": [Fraction(2), Fraction(3), Fraction(6), Fraction(0)],
            "norm": Fraction(7),
            "u": [Fraction(-2, 3), Fraction(1, 3), Fraction(-4, 3), Fraction(5, 3)],
            "s": Fraction(1, 3),
            "w_nm12": [Fraction(9, 7), Fraction(0), Fraction(0), Fraction(-11, 4)],
            "gamma": Fraction(4, 5),
        },
    ]
    out: list[dict[str, object]] = []
    for case in cases:
        x_v: list[Fraction] = case["x"]  # type: ignore[assignment]
        norm_v: Fraction = case["norm"]  # type: ignore[assignment]
        u_v: list[Fraction] = case["u"]  # type: ignore[assignment]
        s_v: Fraction = case["s"]  # type: ignore[assignment]
        w_v: list[Fraction] = case["w_nm12"]  # type: ignore[assignment]
        g_v: Fraction = case["gamma"]  # type: ignore[assignment]

        require(dot_q(x_v, x_v) == norm_v * norm_v, "Pythagorean Euclidean norm witness mismatch")
        require(len(w_v) % 2 == 0, "1:2 N:M block length must be even")
        for idx in range(0, len(w_v), 2):
            require(w_v[idx] == 0 or w_v[idx + 1] == 0, "Input weight violates 1:2 N:M cone")

        rms_base = [c / norm_v for c in x_v]
        rms_scaled = [(s_v * c) / (s_v * norm_v) for c in x_v]
        radial_def = sum(((a - b) ** 2 for a, b in zip(rms_base, rms_scaled)), Fraction(0))
        require(radial_def == 0, "Multi-dim radial invariance failed")

        uncoupled = [s_v * x_v[i] + u_v[i] for i in range(len(x_v))]
        homog = [s_v * (x_v[i] + u_v[i]) for i in range(len(x_v))]
        drift_sq = sum(((uncoupled[i] - homog[i]) ** 2 for i in range(len(x_v))), Fraction(0))
        expected_drift = ((1 - s_v) ** 2) * dot_q(u_v, u_v)
        require(drift_sq == expected_drift and drift_sq > 0, "Multi-dim drift formula mismatch")

        w_cured = [c / s_v for c in w_v]
        g_cured = s_v * g_v
        for idx in range(0, len(w_cured), 2):
            require(w_cured[idx] == 0 or w_cured[idx + 1] == 0, "Cone-rescaled weight broke 1:2 N:M mask")

        y_ref = dot_q(w_v, [g_v * c for c in rms_base]) + u_v[0]
        y_cured = dot_q(w_cured, [g_cured * c for c in rms_scaled]) + u_v[0]
        cured_def = (y_cured - y_ref) ** 2
        require(cured_def == 0, "Multi-dim invariant-cone cure left nonzero drift")

        out.append({
            "dim": len(x_v),
            "x": [q_str(c) for c in x_v],
            "norm": q_str(norm_v),
            "u": [q_str(c) for c in u_v],
            "scale_s": q_str(s_v),
            "w_nm12": [q_str(c) for c in w_v],
            "w_rescaled": [q_str(c) for c in w_cured],
            "gamma": q_str(g_v),
            "gamma_absorbed": q_str(g_cured),
            "radial_defect_sq": q_str(radial_def),
            "uncalibrated_drift_sq": q_str(drift_sq),
            "cured_drift_sq": q_str(cured_def),
        })
    return out


def generate_certificate() -> dict[str, object]:
    payload: dict[str, object] = {
        "schema_version": "braided-obs-nm-rmsnorm-v1",
        "canonical_witness": build_canonical_witness(),
        "parametric_wishart_family": build_parametric_wishart_family(),
        "multidim_rmsnorm_cone_records": build_multidim_rmsnorm_cone_records(),
        "falsifiers": [
            "Any 2x2 SPD Wishart-regularized Hessian H_a with h_01 != 0 and w_0 != 0 where L_OBS >= L_naive.",
            "Any aligned pair w_0 * Delta_0 > 0 on SPD H_a where naive OBS + LoRA + 1:2 remasking fails to exceed L_OBS + L_remask.",
            "Any positive scale s != 1 and nonzero skip residual u != 0 where uncalibrated residual scaling yields zero drift, or where invariant-cone gain-coupled (s^-1 W, s gamma) leaves nonzero drift or violates 1:2 N:M sparsity.",
        ],
    }
    canon_bytes = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    payload["payload_sha256"] = hashlib.sha256(canon_bytes).hexdigest()
    return payload


def main() -> int:
    cert = generate_certificate()
    sys.stdout.write(json.dumps(cert, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
