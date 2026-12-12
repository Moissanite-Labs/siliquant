# Braided Wishart-OBS, 1:2 N:M Sparsity, LoRA Repair, and Invariant-Cone RMSNorm Cancellation

Second-order Optimal Brain Surgeon (OBS) pruning, low-rank adapter (LoRA) residual repair, and post-pruning RMSNorm channel rescaling each preserve model fidelity in isolation, yet composing them sequentially without coupling their underlying support and gauge symmetries produces super-additive distortion. This study proves the exact algebraic interference law governing that three-way composition over $\mathbb{Q}$ and formalises the complete Wishart-regularized OBS contraction and invariant-cone RMSNorm cancellation cure in Lean `4.36.0`'s bare `Init` kernel (`packages: []`, `warningAsError = true`, `131/131` public theorems and `141/141` total user theorems at **literal `[]` axioms**, verified out-of-process with `leanchecker --fresh`).

## 1. Wishart-Regularized Hessian Non-Degeneracy and Strict OBS Contraction

Empirical calibration Hessians $H = \sum_{m} x_m x_m^\top$ collapse at low sample rank (`wishart_rank1_det_zero_singular`: $\det(u u^\top) = 0$) while remaining positive semidefinite at higher rank through the Cauchy-Binet square identity (`wishart_two_sample_det_lagrange_sq`: $\det(u u^\top + v v^\top) = (u_0 v_1 - u_1 v_0)^2 \ge 0$). Adding any positive Wishart ridge $a > 0$ yields $H_a = H + a I$ with positive diagonal entries $d_0 = h_{00} + a > 0$, $d_1 = h_{11} + a > 0$ and determinant strictly bounded below by the ridge square (`wishart_reg_det_expansion`, `wishart_reg_det_ge_ridge_sq`, `wishart_reg_det_strict_pos`):

$$\det(H + a I) = (h_{00} h_{11} - h_{01}^2) + a(h_{00} + h_{11}) + a^2 \ge a^2 > 0.$$

To zero coordinate $0$ of a 1:2 N:M weight pair $w = (w_0, w_1)$, the coordinated OBS update $\delta_{\mathrm{OBS}} = \bigl(-w_0, \frac{h_{01}}{d_1} w_0\bigr)$ annihilates the active-coordinate gradient $(H_a \delta_{\mathrm{OBS}})_1 = 0$ (`obs_active_stationarity_zero`) and concentrates the entire restoring force into the pruned-coordinate Lagrange multiplier $(H_a \delta_{\mathrm{OBS}})_0 = -\frac{\det(H_a)}{d_1} w_0$ (`obs_lagrange_multiplier_coord0`). Because $(H_a \delta_{\mathrm{OBS}})_1 = 0$, any competing mask-valid perturbation $\delta = \delta_{\mathrm{OBS}} + (0, \eta / d_1)$ splits orthogonally (`obs_completion_of_squares_identity`, `obs_global_unique_minimizer`):

$$\frac{1}{2}\delta^\top H_a \delta = \frac{\det(H_a)\,w_0^2}{2 d_1} + \frac{\eta^2}{2 d_1}.$$

Setting $\eta = -h_{01} w_0$ recovers naive magnitude zeroing $\delta_{\mathrm{naive}} = (-w_0, 0)$ and establishes strict Hessian contraction whenever $h_{01} \neq 0$ and $w_0 \neq 0$ (`obs_vs_naive_exact_gap_identity`, `obs_strict_hessian_contraction`):

$$L_{\mathrm{naive}}(w_0) - L_{\mathrm{OBS}}(w_0) = \frac{h_{01}^2 w_0^2}{2 d_1} > 0, \qquad \frac{L_{\mathrm{OBS}}(w_0)}{L_{\mathrm{naive}}(w_0)} = \frac{\det(H_a)}{d_0 d_1} = 1 - \frac{h_{01}^2}{d_0 d_1} < 1.$$

On the canonical witness $H_a = \begin{pmatrix} 3 & 2 \\ 2 & 4 \end{pmatrix} + I = \begin{pmatrix} 4 & 2 \\ 2 & 5 \end{pmatrix}$ ($\det H_a = 16$) at $w = (3, 1)$, OBS lowers quadratic distortion from $L_{\mathrm{naive}} = 18$ to $L_{\mathrm{OBS}} = 72/5 < 18$ (`obs_canonical_witness_72_5_lt_18`, ratio $4/5$, gap $18/5$), alongside the all-parameter infinite family $H(k, a) = \begin{pmatrix} k^2 + a & k \\ k & 1 + a \end{pmatrix}$ for every $k \neq 0, a > 0$ (`obs_infinite_parametric_family_contraction`).

## 2. Braided Destructive Interference: Naive 1:2 N:M Remasking and Uncalibrated RMSNorm Drift

Adding an uncoupled dense LoRA update $\Delta = (\Delta_0, \Delta_1)$ ($\Delta_0 \neq 0$) to an OBS-pruned pair $w_{\mathrm{OBS}} = \bigl(0, w_1 + \frac{h_{01}}{d_1} w_0\bigr)$ exits the 1:2 N:M sparsity locus $\mathcal{M}_{1:2} = \{(0, y)\} \cup \{(x, 0)\}$ (`nm12_not_additive_subspace`). Re-enforcing the hardware mask drops coordinate $0$ via $e_{\mathrm{remask}} = (-\Delta_0, 0)$, injecting standalone remasking loss $L_{\mathrm{remask}}(\Delta_0) = \frac{1}{2} d_0 \Delta_0^2 > 0$. Because $e_{\mathrm{remask}}$ points along the pruned coordinate where OBS concentrated its Lagrange multiplier, the combined perturbation $\delta_{\mathrm{tot}} = \delta_{\mathrm{OBS}} + e_{\mathrm{remask}}$ obeys the exact braided decomposition (`braided_obs_lora_remask_decomposition`, `braided_superadditive_destructive_interference`):

$$L(\delta_{\mathrm{OBS}} + e_{\mathrm{remask}}) = L_{\mathrm{OBS}}(w_0) + L_{\mathrm{remask}}(\Delta_0) + \frac{\det(H_a)}{d_1} w_0 \Delta_0.$$

Whenever $w_0 \Delta_0 > 0$, the cross term is strictly positive and total distortion exceeds even the sum of the two component losses ($L_{\mathrm{tot}} = 72/5 + 2 + 48/5 = 26 > 82/5 > 72/5$ at $w = (3, 1), \Delta = (1, 2)$, `braided_lora_nm_witness_di_eq_2_and_tot_26`). Merging LoRA prior to OBS (`joint_premerge_obs_beats_naive_post_remask`: $128/5 < 26$, saving $\frac{h_{01}^2 \Delta_0^2}{2 d_1} = 2/5$) or constraining LoRA to the active tangent ray $\Delta_0 = 0$ (`tangent_cone_lora_zero_remask_loss`) eliminates that penalty.

In parallel, RMSNorm radial projection $x \mapsto x / \|x\|$ is invariant under positive input dilation $s > 0$ (`rmsnorm_radial_scale_invariance`, `rmsnorm_arbitrary_dim_radial_invariance`: $(s x) / (s r) = x / r$), yet scaling a pre-residual branch by $s \neq 1$ without coupling the skip connection $u$ injects squared Euclidean drift (`rmsnorm_uncalibrated_residual_drift_formula`, `rmsnorm_arbitrary_dim_residual_drift_law`):

$$\bigl\|(s x + u) - s(x + u)\bigr\|_2^2 = (1 - s)^2 \|u\|_2^2 > 0$$

(`2 > 0` at $x = (3, 4), \|x\| = 5, u = (1, -1), s = 2$, `rmsnorm_canonical_witness_drift_eq_2`). Because $\mathcal{M}_{1:2}$ (and any general $N:M$ block mask, `general_nm_block_cone_scale_preserves_zeros`) is closed under scalar multiplication (`nm12_cone_scale_invariant`), rescaling the coupled sparse weight inside its invariant cone $W' = s^{-1} W_{\mathrm{coupled}}$ while absorbing $s$ into the RMSNorm gain $\gamma' = s \gamma$ preserves 1:2 N:M hardware sparsity and cancels residual scale drift identically to zero (`invariant_cone_gain_coupled_exact_cancellation`, `master_braided_obs_nm_rmsnorm_theorem`).

## 3. Recursive Mechanism Analysis: Why Naive Composition Interferes

1. **Surface failure:** Chaining OBS 1:2 pruning, dense LoRA updates, and channel rescaling causes super-additive Hessian distortion ($26 > 72/5 + 2$) alongside skip-branch drift ($2 > 0$).
2. **Operator mismatch:** Dense low-rank updates populate pruned coordinates and trigger hardware remasking, while rescaling one summand of $y = W\,\mathrm{RMSNorm}(x) + u$ alters its ratio against $u$.
3. **Underlying geometry:** $\mathcal{M}_{1:2}$ is a non-convex union of coordinate cones rather than a vector subspace, and OBS optimality orthogonalizes $\delta_{\mathrm{OBS}}$ against the active subspace so that $H_a \delta_{\mathrm{OBS}}$ aligns strictly with the pruned normal axis where remasking acts. Simultaneously, RMSNorm quotients out the multiplicative gauge $\mathbb{Q}_{>0}$ only inside the normalizer, leaving the additive residual junction gauge-sensitive.
4. **Hidden assumption and structural cure:** Sequential pipelines treat compressed weights as living in a single flat Euclidean space with translation-invariant coordinates and scale-free norms. Respecting the cone structure of $\mathcal{M}_{1:2}$ (merge-before-OBS or tangent-cone LoRA, followed by $(W', \gamma') = (s^{-1} W_{\mathrm{coupled}}, s \gamma)$) aligns all three operators to the same support cone and projective scale gauge.

## 4. Explicit Falsifiers

- **Falsifier 1 (OBS contraction):** Any $2 \times 2$ positive-definite matrix $H_a$ with $h_{01} \neq 0$ and $w_0 \neq 0$ for which $L_{\mathrm{OBS}}(w_0; H_a) \ge L_{\mathrm{naive}}(w_0; H_a)$ (formally excluded for all $d_1 \ge 0$ by `falsifier_exclusion_naive_never_beats_obs`).
- **Falsifier 2 (Super-additive remasking):** Any positive-definite $H_a$ and aligned pair $w_0 \Delta_0 > 0$ where naive OBS + dense LoRA + 1:2 remasking achieves $L(\delta_{\mathrm{OBS}} + e_{\mathrm{remask}}) \le L_{\mathrm{OBS}}(w_0) + L_{\mathrm{remask}}(\Delta_0)$.
- **Falsifier 3 (Invariant-cone RMSNorm gauge):** Any scale $s \in \mathbb{Q}_{>0} \setminus \{1\}$ and nonzero skip vector $u \neq 0$ where uncalibrated scaling $(s x + u) - s(x + u)$ vanishes, or where coupled $(s^{-1} W_{\mathrm{coupled}}, s \gamma)$ either alters the pre-residual output or changes the zero count of any $N:M$ block.

## 5. Reproduction

```bash
cd studies/braided-obs-nm-rmsnorm-lean
chmod +x reproduce.sh
./reproduce.sh
```
