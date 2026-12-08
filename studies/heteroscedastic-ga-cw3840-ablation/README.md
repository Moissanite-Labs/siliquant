# Heteroscedastic `[H_8, D] != 0` Commutator Fix, Top-2% G&A KV Allocator, and `CW(3840, 100)` Regime Study

Rotating weights before applying heteroscedastic column importances breaks the weighted quantization objective because diagonal scaling $D = \operatorname{diag}(d_0, \dots, d_{c-1})$ does not commute with the order-8 Walsh–Hadamard transform $H_8$. This study pairs the live fix in `experiments/model-output-gemma-ball-2026-11-23/run.py` (`group_ball_round`) with two companion exact-$\mathbb{Q}$ and CPU-ablation modules: a top-$\le 2\%$ Gather-and-Aggregate (`G&A`) head-protection budget allocator alongside `0-bpw` linear-RoPE `k_bias` KV quantization, and a clean `CW(3840, 100)` ($Q = \frac{1}{10}W$) rational orthogonal transform benchmarked against block-local $I_{15} \otimes \frac{1}{16}H_{256}$ on Gemma-3 12B's native hidden width (`d = 3840 = 120 × 32`).

## Components

1. **Heteroscedastic commutator fix (`experiments/model-output-gemma-ball-2026-11-23/run.py`, `test_commutator_fix.py`, `commutator_core.py`):**
   - `group_ball_round(..., colscale=D, hadamard=True)` previously applied `(W H_8) D` before ball rounding and inverted `D^{-1}` before the inverse `H_8`, minimizing $\|(W - \hat W)(H_8 D H_8)\|_F^2$ instead of $\|(W - \hat W) D\|_F^2$.
   - Scaling before rotation—`(W D) H_8` forward, `(Y_{\mathrm{rot}} H_8) D^{-1}` inverse—preserves the exact isometric weighted Frobenius objective $\|(W - \hat W) D H_8\|_F^2 = \|(W - \hat W) D\|_F^2$ while keeping unweighted `HBG` and isotropic $D = c I$ invariant.
   - Reproduces the machine-checked exact-$\mathbb{Q}$ witnesses from `Foundation-0/math0#82` (`HeteroscedasticCommutator.lean`): $Q_4 = \frac{1}{2}H_4$ Pythagorean variance migration $\|\operatorname{offdiag}(Q_4 D Q_4^\top)\|_F^2 = \sum (d_i - \bar d)^2 = 27651/4$ at $D = \operatorname{diag}(100, 10, 2, 1)$ ($\bar d = 113/4$), exact rational $O(2)$ Cayley retraction $(15/17, -8/17)$ / $(8/17, 15/17)$, and $H_8$ witness $D = \operatorname{diag}(8, 1, \dots, 1)$ where $\|e_0^\top D Q_8\|^2 = 64$ vs legacy $\|e_0^\top Q_8 D\|^2 = 71/8$ (`512/71` loud-column under-weighting).

2. **Top-$\le 2\%$ Gather-and-Aggregate head protection & `0-bpw` linear-RoPE `k_bias` allocator (`ga_budget_allocator.py`):**
   - Exact-$\mathbb{Q}$ (`fractions.Fraction`) mixed-precision allocator protecting at most $\lfloor \frac{1}{50} H \rfloor$ delimiter-aggregation heads (`arXiv:2504.18574`) at `16 bpw` alongside `0-bpw` linear-RoPE `k_bias` quantized KV heads:
     - 2-bit sink-4 (`20897/10000` 4-decimal -> `1183953/500000 = 2.367906 bpw`; exact byte-level `L=2048, d_head=128, sink=4` `17119/8192` -> `969903/409600 = 2.367927 bpw`, `6.7570×` vs BF16).
     - Asymmetric `3b K / 2b V` (`K3V2`, `41/16 = 2.5625 bpw`) -> `453/160 = 2.83125 bpw` (`5.6512×` vs BF16).
   - Verifies exact hybrid exponential–linear `k_bias` log-mass gauge correction ($+q^\top b_k$ on $\log Z_{\mathrm{exp}}$, `0` error vs `5376/8023` naive-centering corruption, `Foundation-0/math0#82` `KeyBiasGauge.lean`) and the rotary $SO(2)$ linear-branch negative inner-product obstruction (`-394/125 < 0`).

3. **`CW(3840, 100)` vs `I_15 (x) H_256` global-vs-local regime benchmark (`cw3840_transform.py`, `data/pairs_120_100.json`, `bench_gemma3_12b_cloud.py`):**
   - Bundles the Apache-2.0 `16 × 11 = 176` verified `(B_i, C_j)` pairs (`Generalised-Superintelligence/Circulant-Weighing-Matrices`, `GSI-R-0023`) lifting to proper circulant weighing matrices `CW(120r, 100)` for all $r \ge 2$ (`r = 32` gives $d = 3840$, `r = 128` gives $d = 15360$, matching Gemma-3 12B natively without padding; $r = 1$ collapses with `6` non-ternary entries).
   - Maps both sides of the regime boundary honestly on CPU (`d = 3840`, 4-bit symmetric per-128-group and per-row quantization): `CW(3840, 100)` beats $I_{15} \otimes H_{256}$ on cross-block correlated Walsh/DC spikes (`+20.53 dB` g128 / `+25.25 dB` row) and block-concentrated bursts (`+12.50 dB` row, `7.09×` tighter group-128 RMS balance), whereas $I_{15} \otimes H_{256}$ wins decisively on block-local isolated spikes (`-12.57 dB` g128 / `-3.61 dB` row; `1/256` vs `1/100` one-hot peak energy, `8` FWHT adds vs `100` sparse taps/coord) and stride-32 polyphase-aligned spikes (`-16.54 dB` g128 / `-26.84 dB` row).
   - Stages `bench_gemma3_12b_cloud.py` as a fail-closed `--dry-run`-only Modal/Brev harness (`$0` spent, zero local LLM weights loaded) ready for live Gemma-3 12B GPU evaluation once authorized.

## Honest Scope Disclosure

All numerical ablations in `ablation_results.json` are deterministic CPU exact-$\mathbb{Q}$ and synthetic small-tensor NumPy runs (`peak RSS < 100 MiB`, zero multi-GB LLM weights loaded, `$0.00` cloud spend). No new live Gemma-3 12B GPU evaluation is claimed here; live GPU verification awaits explicit budget approval via `bench_gemma3_12b_cloud.py`.

## Attribution

- `data/pairs_120_100.json` (`sha256: aef9459d34221ecf5dcfa770fd1638c0a43cf45bdfd80a2d8db4278a083760ad`) is redistributed under Apache-2.0 from `Generalised-Superintelligence/Circulant-Weighing-Matrices` (`checks/gsi-r-0023/data/pairs_120_100.json`).

## Replay

```bash
export CUDA_VISIBLE_DEVICES=""
export PYTHONDONTWRITEBYTECODE=1
python3 -I -B experiments/model-output-gemma-ball-2026-11-23/test_commutator_fix.py -v
python3 -I -B studies/heteroscedastic-ga-cw3840-ablation/verify_exact_q_oracle.py
python3 -I -O -B studies/heteroscedastic-ga-cw3840-ablation/verify_exact_q_oracle.py
python3 -I -B -W error studies/heteroscedastic-ga-cw3840-ablation/verify_exact_q_oracle.py
python3 -I -B studies/heteroscedastic-ga-cw3840-ablation/run_cpu_ablations.py --check
python3 -I -B studies/heteroscedastic-ga-cw3840-ablation/bench_gemma3_12b_cloud.py --dry-run
```
