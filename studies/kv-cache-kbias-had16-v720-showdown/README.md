# KV-Cache Linear-RoPE k_bias Separation, Full-128D Hadamard and Paley vs. V720-64B Pareto Showdown, and Zero-Label QA Self-Distillation Falsification

Pure-stdlib exact algebraic verifier, adversarial offline test suite, and live RTX 3080 empirical evaluation covering four linked findings on `Qwen/Qwen2.5-1.5B-Instruct` (BF16) and `SiliQwen 2.0` (`siliqwen_2.0_u1_mxfp8.slqw`, `4.7304 bpw`):

1. **`0-bpw` Linear-RoPE `k_bias` Separation (`PARTIAL_UNLOCK`):** Separating `RoPE_t(W_k h_t + b_k) = RoPE_t(W_k h_t) + RoPE_t(b_k)` at zero additional cache bits takes WikiText-2 perplexity from `21,926.249` to `14.242` at `2.0897 bpw` / `7.66x` compression. That is `99.9820%` of the 2-bit collapse measured in perplexity, but only `95.8%` of it in log-perplexity (mean NLL): `14.242` is still `38%` above the BF16 KV cache's `10.303`. The clean `k_bias`-only ablation, with no sink, scores `15.128` ( `SiliQwen 2.0` reaches `100.0%` Passkey at `3.560 GiB` peak VRAM).
2. **Full-128D `H_8 kron Had.16.3` Orthogonal RHT (`PARTIAL_UNLOCK`):** Extending block-16 `Sloane Had.16.3` across the full `128-D` KV head flattens single-channel spike crest from `3.0` to `1.0`, achieves **`100.0% (40/40)` Passkey** at `2.5625 bpw` (`3bK/2bV`, `WT2 = 11.862`) and `3.0625 bpw` (`3bK/3bV`, `WT2 = 10.914`), (plain Sylvester `H_128` at the same `2.5625 bpw` scores slightly better on WikiText-2, `11.819` against `11.862`, and on ARC, `0.4467` against `0.4267`), and delivers **`+9.64 dB`** K-channel adversarial Walsh resilience over plain `H_128`.
3. **26-Arm KV Pareto Showdown, `4-tok` Sink Redundancy, and Certified Pruning Soundness (`FALSIFIED`):**
   - **Pareto Frontier (BF16 weights, from `pareto_analysis` in `kv_26arm_showdown_verdict.json`):** `Paley P_128` 3bK/2bV (`2.56` and `2.59 bpw`), `H_8 kron Had.16.3` 3bK/3bV (`3.06` and `3.09 bpw`) and `V720-64B` with the 4-token sink (`4.02 bpw`, WT2 `10.205`). `V720-64B` without the sink (`4.00 bpw`, `10.321`) is dominated by `H_8 kron Had.16.3` 3bK/3bV at `3.06 bpw` (`10.284`). `V120` (`5.75–5.77 bpw`) is dominated. In this part's setup the BF16 KV cache scores `9.708`, below every arm; compare numbers within a part, not across parts (see Provenance and limits).
   - **`4-tok` Sink (gate `FALSIFIED`):** Once `0-bpw k_bias` separation is applied, adding a `4`-token BF16 attention sink gives no statistically significant WikiText-2 gain over `sink=0` (`p = 0.45675` at `3bK/2bV`, `p = 0.07799` at `3bK/3bV`). The gate required a significant gain, and that requirement failed. This is not evidence that the sink does nothing: in the committed arms the sink lowers WT2 in 6 of 7 matched pairs (by `0.005` to `0.116`), and 3 of the 5 BF16 frontier arms carry it.
   - **Certified Softmax Pruning Soundness:** The exact 600-cell `V120` covering radius is **`22.2388 deg`** (not the `18.0 deg` packing half-angle, which underestimates worst-case chord error by `+23.28%` and is exceeded on **`22.505%`** of live 4D blocks). `V720` refines the exact Voronoi covering radius to **`13.8923 deg`** (`0.000%` exceedance vs `0.020%` at `13.5231 deg`) in an exact `32 x uint16_t = 64 B` cache-line packet (contrasting with a `66 B` 528-bit misaligned layout).
4. **Honest Negative Result — Zero-Label QA `4`-Choice `head_logprobs` Self-Distillation on `SiliQwen 2.0 K=2` (`FALSIFIED`):** Across `3` seeds with `0 B` backprop (`ZO-BOLT`), the best zero-label QA arm (`LF_QA_CHOICE_KL_WT2`) scored **`75.08% +/- 0.26%`** on held-out `ARC-Easy` (`-0.42 pp` vs `K2_FROZEN` `75.50%`, `p = 0.85891`, **`-100.0%`** capture of supervised `+0.42 pp`, Step-0 `SNR < 0.71`), even though `ZO-BOLT` cut finite-difference variance **`144.5x`** and `Q-RGE2` cut diagonal bias to `0.0064` (vs `Q-RGE1` `0.0330`).

Full technical ledger and per-arm tables: [`REPORT.md`](REPORT.md).

## Uncontrolled Laptop Telemetry Disclosure

All GPU measurements were collected on a single consumer RTX 3080 laptop (`UNCONTROLLED_LAPTOP_NOT_CLAIMED`). Power and thermal readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits) and are not claimed as controlled benchmarks.

## Bundle Contents

- `README.md`, `REPORT.md`: Study overview, verdicts, and per-arm tables for Parts 1, 2 and 4. The 26 arms of Part 3 are listed in `kv_26arm_showdown_verdict.json` (`arm_summaries`).
- `kbias_had16_verdict.json`: Recorded `0-bpw` Linear-RoPE `k_bias` + `2.090 bpw` KV-cache outcomes.
- `full128_had16_verdict.json`: Recorded Full-128D `H_8 kron Had.16.3` (`2.5625` / `3.0625 bpw`) outcomes.
- `kv_26arm_showdown_verdict.json`: Recorded 26-arm KV showdown, Pareto dominance sets, `4-tok` sink redundancy p-values, and certified pruning soundness audit.
- `qa_selfdistill_negative_verdict.json`: Recorded `SiliQwen 2.0 K=2` zero-label QA self-distillation honest negative verdict and `ZO-BOLT` / `Q-RGE2` step-0 diagnostics.
- `verify_kv_showdown_offline.py`: Pure-stdlib CPU-only verifier (`--check`, `--json`). It re-proves the exact algebraic identities, covering radii and bitwidths. Against the verdict files it checks internal consistency and the gates; it does not pin their contents, and its receipt hashes its own summary, so a changed measurement can pass it.
- `RECEIPTS.sha256`: SHA-256 of the four verdict files, checked by `sha256sum -c` in CI, so that a changed measurement fails.
- `test_kv_showdown_r5.py`: Adversarial offline tamper-detection and 3-mode isolation test suite.

## Provenance and limits (added in review, 2026-12-01)

- **The GPU numbers are carried, not reproducible from this repository.** The program that ran the model (WikiText-2, passkey, ARC, the zero-label training) is not committed. Perplexity, accuracy, SQNR, VRAM and power figures are as recorded in the four verdict files. The p-values are carried too: the per-window and per-item data they come from are not committed.
- **Single runs, no confidence intervals.** Some dominance calls are at noise level; for example, `b1_paley_s4_k3v3` is dominated by `0.0016` perplexity.
- **The setups differ between parts.**
  - The BF16 KV cache scores `10.303` in Parts 1 and 2 and `9.708` in Part 3.
  - The same `H_8 kron Had.16.3` 3bK/2bV arm with no sink reads `11.862` in Part 2 and `11.216` in Part 3.
  - ARC moves from about `0.43` to about `0.77`.
  - The Part 3 evaluation setup is not described.
- **Part 4's deltas are within noise.**
  - With `N = 800`, the standard error of an ARC-Easy accuracy near `75%` is about `1.5 pp`. The zero-label arms are `0.42` to `0.67 pp` under `K2_FROZEN`.
  - The supervised gain of `+0.42 pp` has `p = 0.26`, so "`-100%` capture" is a ratio of two non-significant deltas.
- **Not preregistered.** No plan was committed before the runs.
- **Undefined terms.** `SiliQwen 2.0`, `u1`, `K=2`, `ZO-BOLT` and `Q-RGE1/2` are not defined elsewhere in this repository.
- **Telemetry.** The verdict files record average power and energy per run. They do not record the peak temperatures, sample counts or sample rates that an earlier version of `REPORT.md` gave, so those figures are removed.

## CPU-Only Offline Verification

```bash
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B verify_kv_showdown_offline.py --check
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -O -B verify_kv_showdown_offline.py --check
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B -W error verify_kv_showdown_offline.py --check
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 python3 -I -B test_kv_showdown_r5.py
sha256sum -c RECEIPTS.sha256
```
