# KV-Cache Linear-RoPE k_bias Separation, Full-128D Hadamard and Paley vs. V720-64B Pareto Showdown, and Zero-Label QA Self-Distillation Falsification

Pure-stdlib exact algebraic verifier, adversarial offline test suite, and live RTX 3080 empirical evaluation covering four linked findings on `Qwen/Qwen2.5-1.5B-Instruct` (BF16) and `SiliQwen 2.0` (`siliqwen_2.0_u1_mxfp8.slqw`, `4.7304 bpw`):

1. **`0-bpw` Linear-RoPE `k_bias` Separation (`PARTIAL_UNLOCK`):** Separating `RoPE_t(W_k h_t + b_k) = RoPE_t(W_k h_t) + RoPE_t(b_k)` at zero additional cache bits eliminates **`99.9820%`** of the 2-bit KV quantization collapse (`WT2 PPL 21,926.249 -> 14.242` at `2.0897 bpw` / `7.66x` compression; `SiliQwen 2.0` reaches `100.0%` Passkey at `3.560 GiB` peak VRAM).
2. **Full-128D `H_8 kron Had.16.3` Orthogonal RHT (`PARTIAL_UNLOCK`):** Extending block-16 `Sloane Had.16.3` across the full `128-D` KV head flattens single-channel spike crest from `3.0` to `1.0`, achieves **`100.0% (40/40)` Passkey** at `2.5625 bpw` (`3bK/2bV`, `WT2 = 11.862`) and `3.0625 bpw` (`3bK/3bV`, `WT2 = 10.914`), and delivers **`+9.64 dB`** K-channel adversarial Walsh resilience over plain `H_128`.
3. **26-Arm KV Pareto Showdown, `4-tok` Sink Redundancy, and Certified Pruning Soundness (`FALSIFIED`):**
   - **Pareto Frontier:** `Paley P_128` (`2.56–2.59 bpw`), `H_8 kron Had.16.3` (`3.06–3.09 bpw`), and `V720-64B` (`4.00–4.02 bpw`) define the empirical frontier, while `V120` (`5.75–5.77 bpw`) is **strictly dominated** by every lower-bitwidth frontier arm.
   - **`4-tok` Sink Redundancy (`FALSIFIED`):** Once `0-bpw k_bias` separation is applied, adding a `4`-token BF16 attention sink produces no statistically significant WikiText-2 gain over `sink=0` (`p = 0.45675` at `3bK/2bV`, `p = 0.07799` at `3bK/3bV`).
   - **Certified Softmax Pruning Soundness:** The exact 600-cell `V120` covering radius is **`22.2388 deg`** (not the `18.0 deg` packing half-angle, which underestimates worst-case chord error by `+23.28%` and is exceeded on **`22.505%`** of live 4D blocks). `V720` refines the exact Voronoi covering radius to **`13.8923 deg`** (`0.000%` exceedance vs `0.020%` at `13.5231 deg`) in an exact `32 x uint16_t = 64 B` cache-line packet (contrasting with a `66 B` 528-bit misaligned layout).
4. **Honest Negative Result — Zero-Label QA `4`-Choice `head_logprobs` Self-Distillation on `SiliQwen 2.0 K=2` (`FALSIFIED`):** Across `3` seeds with `0 B` backprop (`ZO-BOLT`), the best zero-label QA arm (`LF_QA_CHOICE_KL_WT2`) scored **`75.08% +/- 0.26%`** on held-out `ARC-Easy` (`-0.42 pp` vs `K2_FROZEN` `75.50%`, `p = 0.85891`, **`-100.0%`** capture of supervised `+0.42 pp`, Step-0 `SNR < 0.71`), even though `ZO-BOLT` cut finite-difference variance **`144.5x`** and `Q-RGE2` cut diagonal bias to `0.0064` (vs `Q-RGE1` `0.0330`).

Full technical ledger and per-arm tables: [`REPORT.md`](REPORT.md).

## Uncontrolled Laptop Telemetry Disclosure

All GPU measurements were collected on a single consumer RTX 3080 laptop (`UNCONTROLLED_LAPTOP_NOT_CLAIMED`). Power and thermal readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits) and are not claimed as controlled benchmarks.

## Bundle Contents

- `README.md`, `REPORT.md`: Study overview, honest verdicts, and complete per-arm tables.
- `kbias_had16_verdict.json`: Recorded `0-bpw` Linear-RoPE `k_bias` + `2.090 bpw` KV-cache outcomes.
- `full128_had16_verdict.json`: Recorded Full-128D `H_8 kron Had.16.3` (`2.5625` / `3.0625 bpw`) outcomes.
- `kv_26arm_showdown_verdict.json`: Recorded 26-arm KV showdown, Pareto dominance sets, `4-tok` sink redundancy p-values, and certified pruning soundness audit.
- `qa_selfdistill_negative_verdict.json`: Recorded `SiliQwen 2.0 K=2` zero-label QA self-distillation honest negative verdict and `ZO-BOLT` / `Q-RGE2` step-0 diagnostics.
- `verify_kv_showdown_offline.py`: Pure-stdlib CPU-only verifier (`--check`, `--json`) re-proving all exact algebraic identities, covering radii, exact bitwidths, Pareto frontiers, and negative-result summaries.
- `test_kv_showdown_r5.py`: Adversarial offline tamper-detection and 3-mode isolation test suite.

## CPU-Only Offline Verification

```bash
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B verify_kv_showdown_offline.py --check
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -O -B verify_kv_showdown_offline.py --check
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B -W error verify_kv_showdown_offline.py --check
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B test_kv_showdown_r5.py
```
