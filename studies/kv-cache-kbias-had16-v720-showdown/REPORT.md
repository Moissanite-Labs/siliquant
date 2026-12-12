# Technical Report: KV-Cache Linear-RoPE `k_bias` Separation, Full-128D Hadamard/Paley vs. `V720-64B` Showdown, and Zero-Label QA Self-Distillation Falsification

- **Models Evaluated:** `Qwen/Qwen2.5-1.5B-Instruct` (BF16, snapshot `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`) and `SiliQwen 2.0` (`siliqwen_2.0_u1_mxfp8.slqw`, `4.7304 bpw`, SHA-256 `b3746ebdf3a2bc6849373938b5a1e354e10d192b60a210deb95838d3ef3a0564`).
- **Telemetry Status:** `UNCONTROLLED_LAPTOP_NOT_CLAIMED` — Power and thermal readings are not guaranteed to be consistent due to uncontrollable variables (thermal state, ambient temperature, fan curve, and dynamic power limits) and are not claimed as controlled benchmarks.
- **Verification Scope:** `verify_kv_showdown_offline.py --check` re-proves the exact rational/integer algebraic identities, the `Q(sqrt(5))` 600-cell/`V720` covering radii and the exact bitwidth ratios, on CPU in pure Python stdlib. Against the verdict files it checks internal consistency and the gates only: it does not pin their contents. Their SHA-256 digests are in `RECEIPTS.sha256`, checked in CI. The GPU metrics (`WT2 PPL`, `Passkey`, `ARC`, `SQNR`, `VRAM`, power) are carried from the RTX 3080 runs. The program that produced them is not in this repository (see the README's Provenance and limits).

---

## Part 1 — `0-bpw` Linear-RoPE `k_bias` Separation at `2.090 bpw` (`7.66x` KV Compression)

- **Decision:** `PARTIAL_UNLOCK` (`overall_pass = False`; Gate 1 PASS, Gate 2 FAIL, Gate 3 PASS, Gate 4 PASS).
- **Exact Bitwidth Accounting (`L = 2048`):** `0.0000 bpw` for `k_bias` (already resident in frozen attention weights) + `2044` body tokens at `33 B` (`33/16 = 2.0625 bpw`) + `4` BF16 sink tokens at `256 B` (`+0.0272 bpw`) = **`17119/8192 = 2.0897 bpw`** (**`7.6565x`** exact bit-packed KV compression; `68,476 B` vs `524,288 B` BF16 per head).
- **Key Finding:** Separating the linear rotary bias `RoPE_t(W_k h_t + b_k) = RoPE_t(W_k h_t) + RoPE_t(b_k)` takes WT2 perplexity from `21,926.249` to `14.242`: `99.9820%` of the raw 2-bit KV collapse in perplexity, `95.8%` in log-perplexity, and still `38%` above `bf16_kv` (`10.303`), whereas a `4`-token BF16 sink alone without `k_bias` separation collapses (`WT2 PPL 27,286.695`, `Passkey 0.0%`).

| Arm | `bpw` | `WT2 PPL (L=2048)` | `Passkey (N=40)` | `ARC-Chal acc_norm` | `K_full / K_sig (dB)` | `L0 K_sig (dB)` | `V SQNR (dB)` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `bf16_kv` | `16.0000` | `10.303` | `100.0% (40/40)` | `0.4300` | `--` | `--` | `--` |
| `raw_had163_no_kbias` | `2.0625` | `21926.249` | `0.0% (0/40)` | `0.2733` | `8.89 / -10.85` | `-27.04` | `9.36` |
| `ablation_a_had163_kbias_only` | `2.0625` | `15.128` | `95.0% (38/40)` | `0.4033` | `29.13 / 9.39` | `8.72` | `9.36` |
| `ablation_b_had163_sink4_only` | `2.0897` | `27286.695` | `0.0% (0/40)` | `0.2400` | `8.90 / -10.83` | `-27.02` | `9.37` |
| `unrot_kbias_sink4` | `2.0897` | `3647.387` | `0.0% (0/40)` | `0.2267` | `27.19 / 7.46` | `7.25` | `8.39` |
| `sylvester_rht_kbias_sink4` | `2.0897` | `13.977` | `92.5% (37/40)` | `0.4233` | `29.13 / 9.40` | `8.73` | `9.40` |
| **`had163_kbias_sink4`** | `2.0897` | `14.242` | `92.5% (37/40)` | `0.3967` | `29.13 / 9.40` | `8.73` | `9.37` |
| `neg_decoy_kbias_sink4` | `2.0897` | `1508836.457` | `0.0% (0/40)` | `0.2367` | `-5.98 / -25.71` | `-41.92` | `-2.77` |
| `slqw_bf16_kv` | `16.0000` | `10.707` | `100.0% (40/40)` | `0.4333` | `--` | `--` | `--` |
| `slqw_unrot_kbias_sink4` | `2.0897` | `3757.210` | `0.0% (0/40)` | `0.2300` | `27.19 / 7.46` | `7.27` | `8.40` |
| **`slqw_had163_kbias_sink4`** | `2.0897` | `15.345` | `100.0% (40/40)` | `0.3700` | `29.12 / 9.40` | `8.73` | `9.37` |

- **Hardware (`UNCONTROLLED_LAPTOP_NOT_CLAIMED`):** Peak VRAM `3.594 GiB` (`SiliQwen 2.0`: `3.560 GiB`, `backprop_bytes = 0 B`, `cuda_alloc_after = 0 B`), avg power `69.39 W`, peak temperature and sample counts not recorded in the verdict file.

---

## Part 2 — Full-128D `H_8 kron Had.16.3` Orthogonal RHT (`2.5625` / `3.0625 bpw`, `sink = 0`)

- **Decision:** `PARTIAL_UNLOCK` (`overall_pass = False`; Gate 1 FAIL on `11.862 > 11.85` WT2 target, Gate 2 FAIL on `10.914 > 10.75` (thresholds as stated by the author; the verdict file records only the gate outcomes), Gate 3 PASS, Gate 4 PASS).
- **Exact Construction:** `H_8_Had16_3 = (H_8 kron I_16) * diag(s) * (I_8 kron Had.16.3)` satisfies `M^T M = 128 I_128` with flat `+-1/sqrt(128)` entries (single-channel spike crest `1.0` vs block-16 `3.0`).
- **Adversarial Resilience:** `+9.64 dB` (3-bit K) and `+8.52 dB` (2-bit V) composite Walsh gain over plain `H_128`, plus `+7.97 dB` (K) / `+10.40 dB` (V) single-channel spike gain over block-16 rotation.

| Arm | `K/V Bits` | `Live bpw` | `WT2 PPL` | `Passkey (N=40)` | `ARC-Chal acc_norm` | `K_sig / L0 (dB)` | `V (dB)` |
|---|---|---:|---:|---:|---:|---:|---:|
| `bf16_kv` | `16b/16b` | `16.0000` | `10.303` | `100.0% (40/40)` | `0.4300` | `--` | `--` |
| `blk16_had163_k3v2` | `3b/2b` | `2.5625` | `12.251` | `100.0% (40/40)` | `0.3900` | `14.83 / 13.35` | `9.36` |
| `sylv_rht_h128_k3v2` | `3b/2b` | `2.5625` | `11.819` | `100.0% (40/40)` | `0.4467` | `14.84 / 13.35` | `9.40` |
| **`primary_full128_h8had163_k3v2`** | `3b/2b` | `2.5625` | `11.862` | `100.0% (40/40)` | `0.4267` | `14.85 / 13.35` | `9.40` |
| **`ceiling_full128_h8had163_k3v3`** | `3b/3b` | `3.0625` | `10.914` | `100.0% (40/40)` | `0.4500` | `14.85 / 13.35` | `14.85` |
| `neg_wrong_inv_decoy_k3v2` | `3b/2b` | `2.5625` | `2302479.096` | `0.0% (0/40)` | `0.2633` | `-25.72 / -41.93` | `-2.80` |
| `slqw_bf16_kv` | `16b/16b` | `16.0000` | `10.707` | `100.0% (40/40)` | `0.4367` | `--` | `--` |
| **`slqw_primary_full128_h8had163_k3v2`** | `3b/2b` | `2.5625` | `12.614` | `100.0% (40/40)` | `0.4100` | `14.85 / 13.33` | `9.40` |
| **`slqw_ceiling_full128_h8had163_k3v3`** | `3b/3b` | `3.0625` | `11.507` | `100.0% (40/40)` | `0.4133` | `14.85 / 13.33` | `14.84` |
| `slqw_neg_wrong_inv_decoy_k3v2` | `3b/2b` | `2.5625` | `2404844.429` | `0.0% (0/40)` | `0.2800` | `-25.71 / -41.97` | `-2.79` |

- **Hardware (`UNCONTROLLED_LAPTOP_NOT_CLAIMED`):** Peak VRAM `3.581 GiB` (`SiliQwen 2.0`: `3.567 GiB`, `backprop_bytes = 0 B`, `cuda_alloc_after = 0 B`), avg power `68.06 W`, peak temperature and sample counts not recorded in the verdict file.

---

## Part 3 — 26-Arm KV Showdown: `Paley P_128` vs. `H_8 kron Had.16.3` vs. `V120/V720-64B`, `4-tok` Sink Redundancy, & Pruning Soundness

- **Decision:** `FALSIFIED` (`overall_pass = False`; Gate 1 FAIL on `4-tok` sink redundancy, Gate 2 PASS on `k_bias` universality, Gate 3 PASS on Pareto/Walsh/pruning, Gate 4 FAIL on `4.515 GiB > 4.500 GiB` peak VRAM; the threshold is as stated by the author, and the verdict file records only the outcome).
- **Pareto Frontier (BF16):** `b1_paley_s0_k3v2` (`2.5625 bpw`, `WT2 11.176`), `b1_paley_s4_k3v2` (`2.5887 bpw`, `WT2 11.110`), `a1_h8had163_s0_k3v3` (`3.0625 bpw`, `WT2 10.284`), `a2_h8had163_s4_k3v3` (`3.0878 bpw`, `WT2 10.250`), `c2_v720_s4_64b` (`4.0234 bpw`, `WT2 10.205`). All `V120` arms (`5.75–5.77 bpw`) are strictly dominated.
- **Pareto Frontier (`SiliQwen 2.0`):** `slqw_a1_h8had163_s0_k3v2` (`2.5625 bpw`, `WT2 11.984`), `slqw_b1_paley_s4_k3v2` (`2.5887 bpw`, `WT2 11.821`), `slqw_a1_h8had163_s0_k3v3` (`3.0625 bpw`, `WT2 10.831`), `slqw_a2_h8had163_s4_k3v3` (`3.0878 bpw`, `WT2 10.768`), `slqw_c2_v720_s4_64b` (`4.0234 bpw`, `WT2 10.715`). `slqw_c1_v120_s4_kv` is strictly dominated.
- **`4-tok` Sink Redundancy Finding:** After `0-bpw k_bias` separation, adding `4` BF16 sink tokens fails to improve `H_8 kron Had.16.3` significantly (`BF16 3bK/2bV`: `11.211` vs `11.216`, perm `p = 0.45675`; `3bK/3bV`: `10.250` vs `10.284`, perm `p = 0.07799`; `SiliQwen 2.0 3bK/2bV`: `12.005` vs `11.984`; `SiliQwen 2.0 3bK/3bV`: `10.768` vs `10.831`). A non-significant p is not evidence of no effect: across the 7 matched pairs of the showdown, the sink lowers WT2 in 6.
- **`0-bpw k_bias` Universality Across Geometries:** Removing `k_bias` collapses BOTH `Paley P_128` (`11,588.137 -> 11.110` BF16; `11,896.152 -> 11.821` SiliQwen, `99.90%` WT2 cut, `0% -> 100%` Passkey) and `V120` (`53,666.126 -> 11.704` BF16; `56,135.670 -> 12.412` SiliQwen, `99.98%` WT2 cut).

### Certified Softmax Pruning Soundness Audit (`L0..L27`, `4 x 2048` Contexts)

| Model / Codebook / Bound | `Angle (deg)` | `4D Blocks > Bound` | `Delta=6 Pruned` | `Delta=6 Retained` | `Delta=6 FN Keys (Exact Rad)` |
|---|---:|---:|---:|---:|---:|
| `BF16 / v120 / unsound_18deg` | `18.0000` | `22.505%` | `17.92%` | `82.08%` | `0` |
| `BF16 / v120 / exact_22p2388deg` | `22.2388` | `0.000%` | `8.39%` | `91.61%` | `0` |
| `BF16 / v720 / empirical_13p5231deg` | `13.5231` | `0.020%` | `35.45%` | `64.55%` | `0` |
| `BF16 / v720 / exact_13p8923deg` | `13.8923` | `0.000%` | `33.84%` | `66.16%` | `0` |
| `SiliQwen2 / v120 / unsound_18deg` | `18.0000` | `22.504%` | `17.81%` | `82.19%` | `0` |
| `SiliQwen2 / v120 / exact_22p2388deg` | `22.2388` | `0.000%` | `8.35%` | `91.65%` | `0` |
| `SiliQwen2 / v720 / empirical_13p5231deg` | `13.5231` | `0.021%` | `35.31%` | `64.69%` | `0` |
| `SiliQwen2 / v720 / exact_13p8923deg` | `13.8923` | `0.000%` | `33.70%` | `66.30%` | `0` |

- **Hardware (`UNCONTROLLED_LAPTOP_NOT_CLAIMED`):** Peak VRAM `4.515 GiB` (`SiliQwen 2.0`: `4.492 GiB`, `backprop_bytes = 0 B`, `cuda_alloc_after = 0 B`), avg power `77.96 W`, peak temperature and sample counts not recorded in the verdict file.

---

## Part 4 — Honest Negative Finding: Zero-Label QA 4-Choice `head_logprobs` Self-Distillation on `SiliQwen 2.0 K=2`

- **Decision:** `FALSIFIED` (`overall_pass = False`; Gate 1 FAIL, Gate 2 FAIL, Gate 3 FAIL, Gate 4 PASS).
- **Setup:** `SiliQwen 2.0 K=2` (`4.7304 bpw`, `0 B` backprop `ZO-BOLT`), `192+64` strictly unlabeled 4-choice `ARC-Easy` calibration prompts (`ZERO` ground-truth labels, `ZERO` test access), evaluated on held-out `ARC-Easy` (`N = 800`), `ARC-Challenge` (`N = 300`), and `WT2_eval` (`32 x 128`) across `3` seeds (`101`, `202`, `303`).
- **Mechanistic Resolution:** Although `ZO-BOLT` cuts step-0 finite-difference variance by **`144.5x`** (`1.5452 -> 0.0107`) and `Q-RGE2` cuts diagonal estimator bias from `0.0330` (`Q-RGE1`) to **`0.0064`**, all three zero-label QA objectives exhibit weak step-0 signal-to-noise ratio (`SNR <= 0.705`) and score `0.42` to `0.67 pp` below `K2_FROZEN` (`75.50%`) on held-out `ARC-Easy`, within noise (standard error about `1.5 pp` at `N = 800`). The best one captures **`-100.0%`** of the supervised `SUP_L_ANS` gain (`+0.42 pp`), which is itself not significant (`p = 0.26007`).

| Family / Baseline | Labels | `ARC-Easy (N=800)` | `Delta vs K2_FROZEN` | `p (vs K2)` | `ARC-Chal (N=300)` | `WT2 PPL` | `Best ||theta||` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `K1_FROZEN` | `0` | `74.38%` | `-1.12 pp` | `--` | `43.00%` | `25.177` | `0.000` |
| `K2_FROZEN` | `0` | `75.50%` | `+0.00 pp` | `--` | `43.33%` | `25.680` | `0.000` |
| `K2_LQ_ONLY` | `0` | `75.00%` | `-0.50 pp` | `--` | `43.33%` | `25.605` | `0.000` |
| `LF_QA_CHOICE_KL` | `0` | `74.87% +/- 0.12%` | `-0.63 pp` | `0.94111` | `43.89%` | `25.557` | `1.531` |
| `LF_QA_CHOICE_ENT` | `0` | `74.83% +/- 0.40%` | `-0.67 pp` | `0.95270` | `44.11%` | `25.608` | `1.350` |
| **`LF_QA_CHOICE_KL_WT2`** | `0` | `75.08% +/- 0.26%` | `-0.42 pp` | `0.85891` | `43.78%` | `24.875` | `1.138` |
| `SUP_L_ANS` | `cal` | `75.92% +/- 0.31%` | `+0.42 pp` | `0.26007` | `44.44%` | `26.051` | `3.859` |
| `CTRL_QA_SHUF_LABELS` | `shuf` | `75.46% +/- 0.29%` | `-0.04 pp` | `0.55624` | `44.56%` | `25.906` | `4.375` |
| `CTRL_NOISE_CHOICE` | `0` | `75.29% +/- 0.29%` | `-0.21 pp` | `0.68693` | `43.89%` | `26.679` | `6.000` |
| `CTRL_K1_QA_ENT` | `0` | `74.38% +/- 0.00%` | `-1.12 pp` | `0.91411` | `43.00%` | `25.177` | `0.000` |

- **Hardware (`UNCONTROLLED_LAPTOP_NOT_CLAIMED`):** Peak VRAM `5.786 GiB` (`backprop_bytes = 0 B`, `cuda_alloc_after = 0 B`, `92` adversarial probes blocked), avg power `78.17 W`, peak temperature and sample counts not recorded in the verdict file.
