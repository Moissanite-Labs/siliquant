/-
  BraidedObsNmRmsnorm.lean — Pure-Init Lean 4.36.0 (`[]` Axioms) Formalisation of:
  1. Constructive Signed Integers `Z` and Exact Positive-Denominator Rationals `Q`
     with zero `propext`, zero `Classical.choice`, zero `Quot.sound`, and zero external packages.
  2. Empirical Wishart Calibration Geometry & Regularized Optimal Brain Surgeon (`H_a = H + a I`, `a > 0`):
     - Rank-1 unregularized Wishart singularity (`det(u u^T) = 0`) vs two-sample Lagrange-square PSD law
       (`det(u u^T + v v^T) = (u_0 v_1 - u_1 v_0)^2 >= 0`) and PSD cone closure.
     - Exact non-degeneracy of Wishart-regularized `H_a = H + a I` (`a > 0`):
       `d_0 = h_{00} + a > 0`, `d_1 = h_{11} + a > 0`, `det(H_a) = det(H) + a * tr(H) + a^2 >= a^2 > 0`.
     - Exact OBS 1:2 N:M pruning update `delta_OBS = (-w_0, (h_{01} / d_1) w_0)`, active-coordinate
       stationarity `(H_a delta_OBS)_1 = 0`, pruned-coordinate Lagrange multiplier
       `(H_a delta_OBS)_0 = -(det(H_a) / d_1) w_0`, orthogonal completion-of-squares global optimality
       over all mask-valid perturbations `(-w_0, delta_1)`, and strict Hessian-metric contraction
       `L_naive - L_OBS = (h_{01}^2 w_0^2) / (2 d_1) > 0` (`72/5 < 18` witness + infinite rational family).
  3. Braided Destructive-Interference Identity (1:2 N:M Sparsity x Uncoupled LoRA x Uncalibrated RMSNorm):
     - Non-convex cone geometry of 1:2 N:M support `M_{1:2}`: closed under arbitrary scalar dilation
       (`s * M_{1:2} <= M_{1:2}`), not closed under vector addition (`(0, y) + (x, 0) = (x, y)` exits `M_{1:2}`).
     - Exact post-LoRA hardware remasking distortion `L_remask = (1/2) d_0 Delta_0^2 > 0` (`DI = 2` witness)
       and super-additive Lagrangian cross-term identity:
       `L(delta_OBS + e_remask) = L_OBS(w_0) + L_remask(Delta_0) + (det(H_a) / d_1) w_0 Delta_0`,
       strictly exceeding `L_OBS + L_remask` whenever `w_0 * Delta_0 > 0` (`26 = 72/5 + 2 + 48/5 > 82/5 > 72/5`).
     - Pre-merged OBS vs naive OBS + LoRA + remask exact gap (`(h_{01}^2 Delta_0^2) / (2 d_1) > 0`)
       and tangent-cone-aligned LoRA (`Delta_0 = 0`) zero-remask preservation.
  4. RMSNorm Projective Radial Invariance vs Uncalibrated Residual Scale Drift & Invariant-Cone Cure:
     - Exact projective scale invariance `(s x) / (s r) = x / r` (`0` Euclidean defect for all `s > 0, r > 0`).
     - Exact uncalibrated residual drift identity `||(s x + u) - s (x + u)||_2^2 = (1 - s)^2 ||u||_2^2 > 0`
       whenever `s != 1` and `u != 0` (`drift^2 = 2` canonical witness at `x = (3, 4), u = (1, -1), s = 2`).
     - Exact algebraic cancellation of RMSNorm scale drift under invariant-cone weight rescaling
       `W' = s^{-1} W_coupled` paired with gain absorption `gamma' = s gamma`, preserving 1:2 N:M sparsity,
       zero remasking distortion, OBS Hessian optimality, and identically zero residual drift.
-/

namespace BraidedObsNmRmsnorm

/-! ## Section 1: Pure-`Init` Natural-Number Helpers (Zero `propext`) -/

private theorem nat_add_mul_local (a b c : Nat) : (a + b) * c = a * c + b * c := by
  rw [Nat.mul_comm (a + b) c, Nat.mul_add, Nat.mul_comm c a, Nat.mul_comm c b]

private theorem nat_mul_assoc_local (a b : Nat) : ∀ (c : Nat), (a * b) * c = a * (b * c)
  | 0 => rfl
  | c + 1 => by
    rw [Nat.mul_succ (a * b) c, Nat.mul_succ b c, Nat.mul_add a (b * c) b, nat_mul_assoc_local a b c]

private theorem nat_add4_swap (a b c d : Nat) : (a + b) + (c + d) = (a + c) + (b + d) := by
  rw [Nat.add_assoc, ← Nat.add_assoc b c d, Nat.add_comm b c, Nat.add_assoc c b d, ← Nat.add_assoc]

private theorem nat_add_right_cancel_local {a b : Nat} : ∀ {k}, a + k = b + k → a = b
  | 0, h => h
  | _ + 1, h => nat_add_right_cancel_local (Nat.succ.inj h)

private theorem nat_exists_eq_add_of_le_local {a b : Nat} (h : a ≤ b) : ∃ d, b = a + d := by
  induction h with
  | refl => exact ⟨0, rfl⟩
  | step _ ih =>
    obtain ⟨d, hd⟩ := ih
    exact ⟨d + 1, congrArg Nat.succ hd⟩

private theorem nat_le_of_add_le_add_right_local {a b k : Nat} (h : a + k ≤ b + k) : a ≤ b := by
  obtain ⟨d, hd⟩ := nat_exists_eq_add_of_le_local h
  have hre : (a + k) + d = (a + d) + k := by
    rw [Nat.add_assoc a k d, Nat.add_comm k d, ← Nat.add_assoc a d k]
  rw [hre] at hd
  have hba : b = a + d := nat_add_right_cancel_local hd
  rw [hba]
  exact Nat.le_add_right a d

private theorem nat_lt_of_add_lt_add_right_local {a b k : Nat} (h : a + k < b + k) : a < b := by
  have hle : (a + 1) + k ≤ b + k := by
    rw [Nat.add_assoc a 1 k, Nat.add_comm 1 k, ← Nat.add_assoc a k 1]
    exact Nat.succ_le_of_lt h
  exact nat_le_of_add_le_add_right_local hle

private theorem nat_mul_pos_local {a b : Nat} (ha : 0 < a) (hb : 0 < b) : 0 < a * b := by
  obtain ⟨ka, hka⟩ := nat_exists_eq_add_of_le_local (Nat.succ_le_of_lt ha)
  obtain ⟨kb, hkb⟩ := nat_exists_eq_add_of_le_local (Nat.succ_le_of_lt hb)
  rw [hka, hkb, Nat.one_add, Nat.one_add, Nat.succ_mul, Nat.add_succ]
  exact Nat.zero_lt_succ _

private theorem nat_beq_true_local : ∀ {x y : Nat}, Nat.beq x y = true → x = y
  | 0, 0, _ => rfl
  | 0, _ + 1, h => Bool.noConfusion h
  | _ + 1, 0, h => Bool.noConfusion h
  | _ + 1, _ + 1, h => congrArg Nat.succ (nat_beq_true_local h)

private theorem nat_ble_true_local : ∀ {x y : Nat}, Nat.ble x y = true → x ≤ y
  | 0, _, _ => Nat.zero_le _
  | _ + 1, 0, h => Bool.noConfusion h
  | _ + 1, _ + 1, h => Nat.succ_le_succ (nat_ble_true_local h)

/-! ## Section 2: Constructive Ordered Integral Domain `Z` (`p - n`, Literal `[]` Axioms) -/

set_option genInjectivity false in
/-- Constructive signed integer represented by `(p, n)` encoding `p - n`. -/
structure Z where
  p : Nat
  n : Nat

namespace Z

def ofNat (k : Nat) : Z := ⟨k, 0⟩
def negOfNat (k : Nat) : Z := ⟨0, k⟩
def zero : Z := ⟨0, 0⟩
def one : Z := ⟨1, 0⟩
def two : Z := ⟨2, 0⟩
def add (a b : Z) : Z := ⟨a.p + b.p, a.n + b.n⟩
def neg (a : Z) : Z := ⟨a.n, a.p⟩
def sub (a b : Z) : Z := add a (neg b)
def mul (a b : Z) : Z := ⟨a.p * b.p + a.n * b.n, a.p * b.n + a.n * b.p⟩
def sq (a : Z) : Z := mul a a

def eq (a b : Z) : Prop := a.p + b.n = b.p + a.n
def le (a b : Z) : Prop := a.p + b.n ≤ b.p + a.n
def lt (a b : Z) : Prop := a.p + b.n < b.p + a.n

def eqBool (a b : Z) : Bool := Nat.beq (a.p + b.n) (b.p + a.n)
def leBool (a b : Z) : Bool := Nat.ble (a.p + b.n) (b.p + a.n)
def ltBool (a b : Z) : Bool := Nat.ble (a.p + b.n + 1) (b.p + a.n)

theorem eq_of_eqBool {a b : Z} (h : eqBool a b = true) : eq a b :=
  nat_beq_true_local h

theorem le_of_leBool {a b : Z} (h : leBool a b = true) : le a b :=
  nat_ble_true_local h

theorem lt_of_ltBool {a b : Z} (h : ltBool a b = true) : lt a b :=
  nat_ble_true_local h

theorem eq_refl (a : Z) : eq a a := rfl
theorem eq_symm {a b : Z} (h : eq a b) : eq b a := h.symm

theorem eq_trans {a b c : Z} (h1 : eq a b) (h2 : eq b c) : eq a c := by
  unfold eq at *
  have hsum : (a.p + b.n) + (b.p + c.n) = (b.p + a.n) + (c.p + b.n) := by rw [h1, h2]
  have hl : (a.p + b.n) + (b.p + c.n) = (a.p + c.n) + (b.p + b.n) := by
    rw [Nat.add_comm b.p c.n, nat_add4_swap a.p b.n c.n b.p, Nat.add_comm b.n b.p]
  have hr : (b.p + a.n) + (c.p + b.n) = (c.p + a.n) + (b.p + b.n) := by
    rw [Nat.add_comm b.p a.n, nat_add4_swap a.n b.p c.p b.n, Nat.add_comm a.n c.p]
  rw [hl, hr] at hsum
  exact nat_add_right_cancel_local hsum

theorem eq_add {a b c d : Z} (h1 : eq a b) (h2 : eq c d) : eq (add a c) (add b d) := by
  unfold eq add at *
  rw [nat_add4_swap a.p c.p b.n d.n, nat_add4_swap b.p d.p a.n c.n, h1, h2]

theorem eq_neg {a b : Z} (h : eq a b) : eq (neg a) (neg b) := by
  unfold eq neg at *
  rw [Nat.add_comm a.n b.p, Nat.add_comm b.n a.p]
  exact h.symm

theorem eq_sub {a b c d : Z} (h1 : eq a b) (h2 : eq c d) : eq (sub a c) (sub b d) :=
  eq_add h1 (eq_neg h2)

theorem add_comm (a b : Z) : eq (add a b) (add b a) := by
  unfold eq add
  rw [Nat.add_comm a.p b.p, Nat.add_comm a.n b.n]

theorem add_assoc (a b c : Z) : eq (add (add a b) c) (add a (add b c)) := by
  unfold eq add
  rw [Nat.add_assoc a.p b.p c.p, Nat.add_assoc a.n b.n c.n]

theorem add4_swap (a b c d : Z) : eq (add (add a b) (add c d)) (add (add a c) (add b d)) := by
  unfold eq add
  rw [nat_add4_swap a.p b.p c.p d.p, nat_add4_swap a.n b.n c.n d.n]

theorem add_zero (a : Z) : eq (add a zero) a := by
  unfold eq add zero
  rw [Nat.add_zero, Nat.add_zero]

theorem zero_add (a : Z) : eq (add zero a) a :=
  eq_trans (add_comm zero a) (add_zero a)

theorem add_neg_cancel (a : Z) : eq (add a (neg a)) zero := by
  unfold eq add neg zero
  rw [Nat.add_zero, Nat.zero_add, Nat.add_comm a.p a.n]

theorem neg_add_cancel (a : Z) : eq (add (neg a) a) zero :=
  eq_trans (add_comm (neg a) a) (add_neg_cancel a)

theorem neg_neg (a : Z) : eq (neg (neg a)) a := rfl

theorem neg_add (a b : Z) : eq (neg (add a b)) (add (neg a) (neg b)) := rfl

theorem neg_sub (a b : Z) : eq (neg (sub a b)) (sub b a) :=
  add_comm (neg a) b

theorem sub_self (a : Z) : eq (sub a a) zero :=
  add_neg_cancel a

theorem sub_zero (a : Z) : eq (sub a zero) a :=
  add_zero a

theorem zero_sub (a : Z) : eq (sub zero a) (neg a) :=
  zero_add (neg a)

theorem sub_add_cancel (a b : Z) : eq (add (sub a b) b) a :=
  eq_trans (add_assoc a (neg b) b) (eq_trans (eq_add (eq_refl a) (neg_add_cancel b)) (add_zero a))

theorem add_sub_cancel (a b : Z) : eq (sub (add a b) b) a :=
  eq_trans (add_assoc a b (neg b)) (eq_trans (eq_add (eq_refl a) (add_neg_cancel b)) (add_zero a))

theorem mul_comm (a b : Z) : eq (mul a b) (mul b a) := by
  unfold eq mul
  rw [Nat.mul_comm a.p b.p, Nat.mul_comm a.n b.n,
      Nat.mul_comm a.p b.n, Nat.mul_comm a.n b.p,
      Nat.add_comm (b.n * a.p) (b.p * a.n)]

theorem mul_zero (a : Z) : eq (mul a zero) zero := by
  unfold eq mul zero
  rw [Nat.mul_zero, Nat.mul_zero, Nat.add_zero, Nat.add_zero]

theorem zero_mul (a : Z) : eq (mul zero a) zero :=
  eq_trans (mul_comm zero a) (mul_zero a)

theorem mul_one (a : Z) : eq (mul a one) a := by
  unfold eq mul one
  rw [Nat.mul_one, Nat.mul_zero, Nat.mul_zero, Nat.mul_one, Nat.add_zero, Nat.zero_add]

theorem one_mul (a : Z) : eq (mul one a) a :=
  eq_trans (mul_comm one a) (mul_one a)

theorem mul_add (a b c : Z) : eq (mul a (add b c)) (add (mul a b) (mul a c)) := by
  unfold eq mul add
  rw [Nat.mul_add, Nat.mul_add, Nat.mul_add, Nat.mul_add]
  rw [nat_add4_swap (a.p * b.p) (a.p * c.p) (a.n * b.n) (a.n * c.n)]
  rw [nat_add4_swap (a.p * b.n) (a.p * c.n) (a.n * b.p) (a.n * c.p)]

theorem add_mul (a b c : Z) : eq (mul (add a b) c) (add (mul a c) (mul b c)) :=
  eq_trans (mul_comm (add a b) c)
    (eq_trans (mul_add c a b) (eq_add (mul_comm c a) (mul_comm c b)))

theorem mul_neg_right (a b : Z) : eq (mul a (neg b)) (neg (mul a b)) := by
  unfold eq mul neg
  rw [Nat.add_comm (a.p * b.p) (a.n * b.n), Nat.add_comm (a.p * b.n) (a.n * b.p)]

theorem mul_neg_left (a b : Z) : eq (mul (neg a) b) (neg (mul a b)) :=
  eq_trans (mul_comm (neg a) b) (eq_trans (mul_neg_right b a) (eq_neg (mul_comm b a)))

theorem neg_mul_neg (a b : Z) : eq (mul (neg a) (neg b)) (mul a b) :=
  eq_trans (mul_neg_left a (neg b)) (eq_trans (eq_neg (mul_neg_right a b)) (neg_neg (mul a b)))

theorem mul_sub (a b c : Z) : eq (mul a (sub b c)) (sub (mul a b) (mul a c)) :=
  eq_trans (mul_add a b (neg c)) (eq_add (eq_refl _) (mul_neg_right a c))

theorem sub_mul (a b c : Z) : eq (mul (sub a b) c) (sub (mul a c) (mul b c)) :=
  eq_trans (add_mul a (neg b) c) (eq_add (eq_refl _) (mul_neg_left b c))

theorem eq_mul_right {a b : Z} (c : Z) (h : eq a b) : eq (mul a c) (mul b c) := by
  change a.p + b.n = b.p + a.n at h
  change (a.p * c.p + a.n * c.n) + (b.p * c.n + b.n * c.p)
       = (b.p * c.p + b.n * c.n) + (a.p * c.n + a.n * c.p)
  have h1 : (a.p + b.n) * c.p = (b.p + a.n) * c.p := congrArg (fun t => t * c.p) h
  have h2 : (b.p + a.n) * c.n = (a.p + b.n) * c.n := congrArg (fun t => t * c.n) h.symm
  rw [nat_add_mul_local, nat_add_mul_local] at h1 h2
  have hsum : (a.p * c.p + b.n * c.p) + (b.p * c.n + a.n * c.n) =
              (b.p * c.p + a.n * c.p) + (a.p * c.n + b.n * c.n) := by rw [h1, h2]
  rw [nat_add4_swap (a.p * c.p) (b.n * c.p) (b.p * c.n) (a.n * c.n)] at hsum
  rw [nat_add4_swap (b.p * c.p) (a.n * c.p) (a.p * c.n) (b.n * c.n)] at hsum
  rw [Nat.add_comm (a.p * c.p) (b.p * c.n)] at hsum
  have hl :
      (a.p * c.p + a.n * c.n) + (b.p * c.n + b.n * c.p)
      = (b.p * c.n + a.p * c.p) + (b.n * c.p + a.n * c.n) := by
    rw [nat_add4_swap (a.p * c.p) (a.n * c.n) (b.p * c.n) (b.n * c.p),
        Nat.add_comm (a.p * c.p) (b.p * c.n), Nat.add_comm (a.n * c.n) (b.n * c.p)]
  have hr :
      (b.p * c.p + b.n * c.n) + (a.p * c.n + a.n * c.p)
      = (b.p * c.p + a.p * c.n) + (a.n * c.p + b.n * c.n) := by
    rw [nat_add4_swap (b.p * c.p) (b.n * c.n) (a.p * c.n) (a.n * c.p),
        Nat.add_comm (b.n * c.n) (a.n * c.p)]
  rw [hl, hr]
  exact hsum

theorem eq_mul_left (a : Z) {b c : Z} (h : eq b c) : eq (mul a b) (mul a c) :=
  eq_trans (mul_comm a b) (eq_trans (eq_mul_right a h) (mul_comm c a))

theorem eq_mul {a b c d : Z} (h1 : eq a b) (h2 : eq c d) : eq (mul a c) (mul b d) :=
  eq_trans (eq_mul_right c h1) (eq_mul_left b h2)

theorem mul_assoc (a b c : Z) : eq (mul (mul a b) c) (mul a (mul b c)) := by
  unfold eq mul
  have lp : (a.p * b.p + a.n * b.n) * c.p + (a.p * b.n + a.n * b.p) * c.n =
      (a.p * (b.p * c.p) + a.p * (b.n * c.n)) + (a.n * (b.n * c.p) + a.n * (b.p * c.n)) := by
    rw [nat_add_mul_local, nat_add_mul_local,
        nat_mul_assoc_local, nat_mul_assoc_local, nat_mul_assoc_local, nat_mul_assoc_local]
    exact nat_add4_swap _ _ _ _
  have rp : a.p * (b.p * c.p + b.n * c.n) + a.n * (b.p * c.n + b.n * c.p) =
      (a.p * (b.p * c.p) + a.p * (b.n * c.n)) + (a.n * (b.n * c.p) + a.n * (b.p * c.n)) := by
    rw [Nat.mul_add, Nat.mul_add, Nat.add_comm (a.n * (b.p * c.n)) (a.n * (b.n * c.p))]
  have ln : (a.p * b.p + a.n * b.n) * c.n + (a.p * b.n + a.n * b.p) * c.p =
      (a.p * (b.p * c.n) + a.p * (b.n * c.p)) + (a.n * (b.p * c.p) + a.n * (b.n * c.n)) := by
    rw [nat_add_mul_local, nat_add_mul_local,
        nat_mul_assoc_local, nat_mul_assoc_local, nat_mul_assoc_local, nat_mul_assoc_local]
    rw [nat_add4_swap (a.p * (b.p * c.n)) (a.n * (b.n * c.n))
                      (a.p * (b.n * c.p)) (a.n * (b.p * c.p)),
        Nat.add_comm (a.n * (b.n * c.n)) (a.n * (b.p * c.p))]
  have rn : a.p * (b.p * c.n + b.n * c.p) + a.n * (b.p * c.p + b.n * c.n) =
      (a.p * (b.p * c.n) + a.p * (b.n * c.p)) + (a.n * (b.p * c.p) + a.n * (b.n * c.n)) := by
    rw [Nat.mul_add, Nat.mul_add]
  rw [lp, rp, ln, rn]

theorem ofNat_add (a b : Nat) : eq (ofNat (a + b)) (add (ofNat a) (ofNat b)) := rfl

theorem ofNat_mul (a b : Nat) : eq (ofNat (a * b)) (mul (ofNat a) (ofNat b)) := by
  change (a * b) + (0 + 0 * b) = a * b
  rw [Nat.zero_mul, Nat.add_zero]

theorem le_refl (a : Z) : le a a := Nat.le_refl _

theorem le_of_eq {a b : Z} (h : eq a b) : le a b := by
  unfold eq le at *
  rw [h]
  exact Nat.le_refl _

theorem le_of_lt {a b : Z} (h : lt a b) : le a b := Nat.le_of_lt h

theorem le_trans {a b c : Z} (h1 : le a b) (h2 : le b c) : le a c := by
  unfold le at *
  have hsum : (a.p + b.n) + (b.p + c.n) ≤ (b.p + a.n) + (c.p + b.n) :=
    Nat.add_le_add h1 h2
  have hl : (a.p + b.n) + (b.p + c.n) = (a.p + c.n) + (b.p + b.n) := by
    rw [Nat.add_comm b.p c.n, nat_add4_swap a.p b.n c.n b.p, Nat.add_comm b.n b.p]
  have hr : (b.p + a.n) + (c.p + b.n) = (c.p + a.n) + (b.p + b.n) := by
    rw [Nat.add_comm b.p a.n, nat_add4_swap a.n b.p c.p b.n, Nat.add_comm a.n c.p]
  rw [hl, hr] at hsum
  exact nat_le_of_add_le_add_right_local hsum

theorem lt_of_le_of_lt {a b c : Z} (h1 : le a b) (h2 : lt b c) : lt a c := by
  unfold le lt at *
  have hsum : (a.p + b.n) + (b.p + c.n) < (b.p + a.n) + (c.p + b.n) :=
    Nat.add_lt_add_of_le_of_lt h1 h2
  have hl : (a.p + b.n) + (b.p + c.n) = (a.p + c.n) + (b.p + b.n) := by
    rw [Nat.add_comm b.p c.n, nat_add4_swap a.p b.n c.n b.p, Nat.add_comm b.n b.p]
  have hr : (b.p + a.n) + (c.p + b.n) = (c.p + a.n) + (b.p + b.n) := by
    rw [Nat.add_comm b.p a.n, nat_add4_swap a.n b.p c.p b.n, Nat.add_comm a.n c.p]
  rw [hl, hr] at hsum
  exact nat_lt_of_add_lt_add_right_local hsum

theorem lt_of_lt_of_le {a b c : Z} (h1 : lt a b) (h2 : le b c) : lt a c := by
  unfold le lt at *
  have hsum : (a.p + b.n) + (b.p + c.n) < (b.p + a.n) + (c.p + b.n) :=
    Nat.add_lt_add_of_lt_of_le h1 h2
  have hl : (a.p + b.n) + (b.p + c.n) = (a.p + c.n) + (b.p + b.n) := by
    rw [Nat.add_comm b.p c.n, nat_add4_swap a.p b.n c.n b.p, Nat.add_comm b.n b.p]
  have hr : (b.p + a.n) + (c.p + b.n) = (c.p + a.n) + (b.p + b.n) := by
    rw [Nat.add_comm b.p a.n, nat_add4_swap a.n b.p c.p b.n, Nat.add_comm a.n c.p]
  rw [hl, hr] at hsum
  exact nat_lt_of_add_lt_add_right_local hsum

theorem lt_trans {a b c : Z} (h1 : lt a b) (h2 : lt b c) : lt a c :=
  lt_of_lt_of_le h1 (le_of_lt h2)

theorem lt_of_eq_left {a b c : Z} (hab : eq a b) (hbc : lt b c) : lt a c :=
  lt_of_le_of_lt (le_of_eq hab) hbc

theorem lt_of_eq_right {a b c : Z} (hab : lt a b) (hbc : eq b c) : lt a c :=
  lt_of_lt_of_le hab (le_of_eq hbc)

theorem le_of_eq_left {a b c : Z} (hab : eq a b) (hbc : le b c) : le a c :=
  le_trans (le_of_eq hab) hbc

theorem le_of_eq_right {a b c : Z} (hab : le a b) (hbc : eq b c) : le a c :=
  le_trans hab (le_of_eq hbc)

theorem lt_irrefl_eq {a b : Z} (hlt : lt a b) (heq : eq a b) : False := by
  unfold lt eq at *
  rw [heq] at hlt
  exact Nat.lt_irrefl _ hlt

theorem le_add {a b c d : Z} (h1 : le a b) (h2 : le c d) : le (add a c) (add b d) := by
  unfold le add at *
  rw [nat_add4_swap a.p c.p b.n d.n, nat_add4_swap b.p d.p a.n c.n]
  exact Nat.add_le_add h1 h2

theorem lt_add_of_le_of_lt {a b c d : Z} (h1 : le a b) (h2 : lt c d) : lt (add a c) (add b d) := by
  unfold le lt add at *
  rw [nat_add4_swap a.p c.p b.n d.n, nat_add4_swap b.p d.p a.n c.n]
  exact Nat.add_lt_add_of_le_of_lt h1 h2

theorem lt_add_of_lt_of_le {a b c d : Z} (h1 : lt a b) (h2 : le c d) : lt (add a c) (add b d) := by
  unfold le lt add at *
  rw [nat_add4_swap a.p c.p b.n d.n, nat_add4_swap b.p d.p a.n c.n]
  exact Nat.add_lt_add_of_lt_of_le h1 h2

theorem lt_neg_swap {a b : Z} (h : lt a b) : lt (neg b) (neg a) := by
  unfold lt neg at *
  rw [Nat.add_comm b.n a.p, Nat.add_comm a.n b.p]
  exact h

theorem sub_pos_iff_lt {a b : Z} : lt zero (sub b a) ↔ lt a b := by
  constructor
  · intro h
    change 0 + (b.n + a.p) < (b.p + a.n) + 0 at h
    rw [Nat.zero_add, Nat.add_zero, Nat.add_comm b.n a.p] at h
    exact h
  · intro h
    change 0 + (b.n + a.p) < (b.p + a.n) + 0
    rw [Nat.zero_add, Nat.add_zero, Nat.add_comm b.n a.p]
    exact h

theorem sub_nonneg_iff_le {a b : Z} : le zero (sub b a) ↔ le a b := by
  constructor
  · intro h
    change 0 + (b.n + a.p) ≤ (b.p + a.n) + 0 at h
    rw [Nat.zero_add, Nat.add_zero, Nat.add_comm b.n a.p] at h
    exact h
  · intro h
    change 0 + (b.n + a.p) ≤ (b.p + a.n) + 0
    rw [Nat.zero_add, Nat.add_zero, Nat.add_comm b.n a.p]
    exact h

theorem trichotomy_zero (a : Z) : lt a zero ∨ eq a zero ∨ lt zero a := by
  change a.p + 0 < 0 + a.n ∨ a.p + 0 = 0 + a.n ∨ 0 + a.n < a.p + 0
  rw [Nat.add_zero, Nat.zero_add]
  cases Nat.lt_or_ge a.p a.n with
  | inl hlt => exact Or.inl hlt
  | inr hge =>
    cases Nat.lt_or_eq_of_le hge with
    | inl hgt => exact Or.inr (Or.inr hgt)
    | inr heq => exact Or.inr (Or.inl heq.symm)

theorem mul_pos {a b : Z} (ha : lt zero a) (hb : lt zero b) : lt zero (mul a b) := by
  change 0 + a.n < a.p + 0 at ha
  change 0 + b.n < b.p + 0 at hb
  rw [Nat.zero_add, Nat.add_zero] at ha hb
  obtain ⟨ka, hka⟩ := nat_exists_eq_add_of_le_local (Nat.succ_le_of_lt ha)
  obtain ⟨kb, hkb⟩ := nat_exists_eq_add_of_le_local (Nat.succ_le_of_lt hb)
  have hap : a.p = a.n + (ka + 1) := by
    rw [hka, Nat.succ_add a.n ka, ← Nat.add_succ a.n ka]
  have hbp : b.p = b.n + (kb + 1) := by
    rw [hkb, Nat.succ_add b.n kb, ← Nat.add_succ b.n kb]
  change 0 + (a.p * b.n + a.n * b.p) < (a.p * b.p + a.n * b.n) + 0
  rw [Nat.zero_add, Nat.add_zero, hap, hbp]
  have hexp1 : ((a.n + (ka + 1)) * (b.n + (kb + 1)) + a.n * b.n) =
      ((a.n + (ka + 1)) * b.n + a.n * (b.n + (kb + 1))) + (ka + 1) * (kb + 1) := by
    rw [nat_add_mul_local a.n (ka + 1) (b.n + (kb + 1)),
        Nat.mul_add a.n b.n (kb + 1),
        Nat.mul_add (ka + 1) b.n (kb + 1),
        nat_add_mul_local a.n (ka + 1) b.n]
    let U := a.n * b.n + a.n * (kb + 1)
    let V := (ka + 1) * b.n
    let W := (ka + 1) * (kb + 1)
    let Z0 := a.n * b.n
    change (U + (V + W)) + Z0 = (Z0 + V) + U + W
    rw [← Nat.add_assoc U V W,
        Nat.add_assoc (U + V) W Z0,
        Nat.add_comm W Z0,
        ← Nat.add_assoc (U + V) Z0 W,
        Nat.add_comm (U + V) Z0,
        Nat.add_comm U V,
        ← Nat.add_assoc Z0 V U]
  rw [hexp1]
  have hpos : 0 < (ka + 1) * (kb + 1) :=
    nat_mul_pos_local (Nat.zero_lt_succ ka) (Nat.zero_lt_succ kb)
  have hlt_add := Nat.add_lt_add_left hpos ((a.n + (ka + 1)) * b.n + a.n * (b.n + (kb + 1)))
  rw [Nat.add_zero] at hlt_add
  exact hlt_add

theorem mul_neg_of_pos_neg {a b : Z} (ha : lt zero a) (hb : lt b zero) : lt (mul a b) zero := by
  have hnb : lt zero (neg b) := lt_neg_swap hb
  have hp : lt zero (mul a (neg b)) := mul_pos ha hnb
  have hp2 : lt zero (neg (mul a b)) := lt_of_eq_right hp (mul_neg_right a b)
  exact lt_neg_swap hp2

theorem mul_pos_of_neg_neg {a b : Z} (ha : lt a zero) (hb : lt b zero) : lt zero (mul a b) := by
  have hna : lt zero (neg a) := lt_neg_swap ha
  have hnb : lt zero (neg b) := lt_neg_swap hb
  have hp : lt zero (mul (neg a) (neg b)) := mul_pos hna hnb
  exact lt_of_eq_right hp (neg_mul_neg a b)

theorem mul_nonneg {a b : Z} (ha : le zero a) (hb : le zero b) : le zero (mul a b) := by
  cases trichotomy_zero a with
  | inl ha_neg =>
    exact False.elim (Nat.not_lt_of_ge ha ha_neg)
  | inr ha_rest =>
    cases ha_rest with
    | inl ha0 =>
      exact le_of_eq (eq_symm (eq_trans (eq_mul_right b ha0) (zero_mul b)))
    | inr ha_pos =>
      cases trichotomy_zero b with
      | inl hb_neg =>
        exact False.elim (Nat.not_lt_of_ge hb hb_neg)
      | inr hb_rest =>
        cases hb_rest with
        | inl hb0 =>
          exact le_of_eq (eq_symm (eq_trans (eq_mul_left a hb0) (mul_zero a)))
        | inr hb_pos =>
          exact le_of_lt (mul_pos ha_pos hb_pos)

theorem sq_nonneg (a : Z) : le zero (sq a) := by
  unfold sq
  cases trichotomy_zero a with
  | inl hneg => exact le_of_lt (mul_pos_of_neg_neg hneg hneg)
  | inr hrest =>
    cases hrest with
    | inl h0 => exact le_of_eq (eq_symm (eq_trans (eq_mul_right a h0) (zero_mul a)))
    | inr hpos => exact le_of_lt (mul_pos hpos hpos)

theorem sq_pos_of_ne_zero {a : Z} (hne : ¬ eq a zero) : lt zero (sq a) := by
  unfold sq
  cases trichotomy_zero a with
  | inl hneg => exact mul_pos_of_neg_neg hneg hneg
  | inr hrest =>
    cases hrest with
    | inl h0 => exact False.elim (hne h0)
    | inr hpos => exact mul_pos hpos hpos

theorem mul_eq_zero_imp {a b : Z} (hab : eq (mul a b) zero) : eq a zero ∨ eq b zero := by
  cases trichotomy_zero a with
  | inr ha_rest =>
    cases ha_rest with
    | inl ha0 => exact Or.inl ha0
    | inr ha_pos =>
      cases trichotomy_zero b with
      | inl hb_neg =>
        exact absurd hab (fun h0 => lt_irrefl_eq (mul_neg_of_pos_neg ha_pos hb_neg) h0)
      | inr hb_rest =>
        cases hb_rest with
        | inl hb0 => exact Or.inr hb0
        | inr hb_pos =>
          exact absurd (eq_symm hab) (fun h0 => lt_irrefl_eq (mul_pos ha_pos hb_pos) h0)
  | inl ha_neg =>
    cases trichotomy_zero b with
    | inl hb_neg =>
      exact absurd (eq_symm hab) (fun h0 => lt_irrefl_eq (mul_pos_of_neg_neg ha_neg hb_neg) h0)
    | inr hb_rest =>
      cases hb_rest with
      | inl hb0 => exact Or.inr hb0
      | inr hb_pos =>
        have hba : eq (mul b a) zero := eq_trans (mul_comm b a) hab
        exact absurd hba (fun h0 => lt_irrefl_eq (mul_neg_of_pos_neg hb_pos ha_neg) h0)

theorem mul_lt_mul_pos_left {c a b : Z} (hc : lt zero c) (hab : lt a b) : lt (mul c a) (mul c b) := by
  have hsub : lt zero (sub b a) := (sub_pos_iff_lt).mpr hab
  have hm : lt zero (mul c (sub b a)) := mul_pos hc hsub
  have hm2 : lt zero (sub (mul c b) (mul c a)) := lt_of_eq_right hm (mul_sub c b a)
  exact (sub_pos_iff_lt).mp hm2

theorem mul_le_mul_nonneg_left {c a b : Z} (hc : le zero c) (hab : le a b) : le (mul c a) (mul c b) := by
  have hsub : le zero (sub b a) := (sub_nonneg_iff_le).mpr hab
  have hm : le zero (mul c (sub b a)) := mul_nonneg hc hsub
  have hm2 : le zero (sub (mul c b) (mul c a)) := le_of_eq_right hm (mul_sub c b a)
  exact (sub_nonneg_iff_le).mp hm2

theorem cancel_mul_pos_left {c a b : Z} (hc : lt zero c) (h : eq (mul c a) (mul c b)) : eq a b := by
  have h0 : eq (sub (mul c a) (mul c b)) zero :=
    eq_trans (eq_sub h (eq_refl (mul c b))) (sub_self (mul c b))
  have h1 : eq (mul c (sub a b)) zero :=
    eq_trans (mul_sub c a b) h0
  cases mul_eq_zero_imp h1 with
  | inl hc0 => exact False.elim (lt_irrefl_eq hc (eq_symm hc0))
  | inr hsub0 =>
    have hadd : eq (add (sub a b) b) (add zero b) := eq_add hsub0 (eq_refl b)
    exact eq_trans (eq_symm (sub_add_cancel a b)) (eq_trans hadd (zero_add b))

end Z

/-! ## Section 3: Constructive Exact Rationals `Q` (`num / (denPred + 1)`, Literal `[]` Axioms) -/

set_option genInjectivity false in
/-- Exact rational number `num / (denPred + 1)` with unconditionally positive denominator. -/
structure Q where
  num : Z
  denPred : Nat

namespace Q

def denNat (q : Q) : Nat := q.denPred + 1
def den (q : Q) : Z := Z.ofNat (q.denPred + 1)

def ofZ (z : Z) : Q := ⟨z, 0⟩
def ofNat (k : Nat) : Q := ⟨Z.ofNat k, 0⟩

def zero : Q := ⟨Z.zero, 0⟩
def one : Q := ⟨Z.one, 0⟩
def half : Q := ⟨Z.one, 1⟩

def mulDenPred (a b : Nat) : Nat := a * b + a + b

theorem mulDenPred_succ (a b : Nat) : mulDenPred a b + 1 = (a + 1) * (b + 1) := by
  unfold mulDenPred
  rw [Nat.mul_succ (a + 1) b, nat_add_mul_local a 1 b, Nat.one_mul,
      Nat.add_assoc (a * b) b (a + 1), ← Nat.add_assoc b a 1, Nat.add_comm b a,
      Nat.add_assoc a b 1, ← Nat.add_assoc (a * b) a (b + 1), ← Nat.add_assoc (a * b + a) b 1]

def eq (x y : Q) : Prop := Z.eq (Z.mul x.num y.den) (Z.mul y.num x.den)
def le (x y : Q) : Prop := Z.le (Z.mul x.num y.den) (Z.mul y.num x.den)
def lt (x y : Q) : Prop := Z.lt (Z.mul x.num y.den) (Z.mul y.num x.den)

def eqBool (x y : Q) : Bool := Z.eqBool (Z.mul x.num y.den) (Z.mul y.num x.den)
def leBool (x y : Q) : Bool := Z.leBool (Z.mul x.num y.den) (Z.mul y.num x.den)
def ltBool (x y : Q) : Bool := Z.ltBool (Z.mul x.num y.den) (Z.mul y.num x.den)

def neg (x : Q) : Q := ⟨Z.neg x.num, x.denPred⟩
def add (x y : Q) : Q :=
  ⟨Z.add (Z.mul x.num y.den) (Z.mul y.num x.den), mulDenPred x.denPred y.denPred⟩
def sub (x y : Q) : Q := add x (neg y)
def mul (x y : Q) : Q :=
  ⟨Z.mul x.num y.num, mulDenPred x.denPred y.denPred⟩
def sq (x : Q) : Q := mul x x

theorem eq_of_eqBool {x y : Q} (h : eqBool x y = true) : eq x y := Z.eq_of_eqBool h
theorem le_of_leBool {x y : Q} (h : leBool x y = true) : le x y := Z.le_of_leBool h
theorem lt_of_ltBool {x y : Q} (h : ltBool x y = true) : lt x y := Z.lt_of_ltBool h

theorem den_pos (x : Q) : Z.lt Z.zero x.den := by
  change 0 + 0 < (x.denPred + 1) + 0
  exact Nat.zero_lt_succ x.denPred

theorem den_mul_eq (a b : Nat) :
    Z.eq (Z.ofNat (mulDenPred a b + 1)) (Z.mul (Z.ofNat (a + 1)) (Z.ofNat (b + 1))) := by
  rw [mulDenPred_succ a b]
  exact Z.ofNat_mul (a + 1) (b + 1)

theorem eq_refl (x : Q) : eq x x := Z.eq_refl _
theorem eq_symm {x y : Q} (h : eq x y) : eq y x := Z.eq_symm h

theorem eq_trans {x y z : Q} (h1 : eq x y) (h2 : eq y z) : eq x z := by
  unfold eq at *
  have h1z : Z.eq (Z.mul y.den (Z.mul x.num z.den)) (Z.mul y.den (Z.mul z.num x.den)) := by
    have lhs : Z.eq (Z.mul y.den (Z.mul x.num z.den)) (Z.mul (Z.mul x.num y.den) z.den) :=
      Z.eq_trans (Z.eq_symm (Z.mul_assoc y.den x.num z.den))
        (Z.eq_mul_right z.den (Z.mul_comm y.den x.num))
    have mid : Z.eq (Z.mul (Z.mul x.num y.den) z.den) (Z.mul (Z.mul y.num x.den) z.den) :=
      Z.eq_mul_right z.den h1
    have mid2 : Z.eq (Z.mul (Z.mul y.num x.den) z.den) (Z.mul (Z.mul y.num z.den) x.den) :=
      Z.eq_trans (Z.mul_assoc y.num x.den z.den)
        (Z.eq_trans (Z.eq_mul_left y.num (Z.mul_comm x.den z.den))
          (Z.eq_symm (Z.mul_assoc y.num z.den x.den)))
    have mid3 : Z.eq (Z.mul (Z.mul y.num z.den) x.den) (Z.mul (Z.mul z.num y.den) x.den) :=
      Z.eq_mul_right x.den h2
    have rhs : Z.eq (Z.mul (Z.mul z.num y.den) x.den) (Z.mul y.den (Z.mul z.num x.den)) :=
      Z.eq_trans (Z.eq_mul_right x.den (Z.mul_comm z.num y.den))
        (Z.mul_assoc y.den z.num x.den)
    exact Z.eq_trans lhs (Z.eq_trans mid (Z.eq_trans mid2 (Z.eq_trans mid3 rhs)))
  exact Z.cancel_mul_pos_left (den_pos y) h1z

theorem add_comm (x y : Q) : eq (add x y) (add y x) := by
  unfold eq add den
  have hden : mulDenPred x.denPred y.denPred = mulDenPred y.denPred x.denPred := by
    unfold mulDenPred
    rw [Nat.mul_comm x.denPred y.denPred, Nat.add_assoc (y.denPred * x.denPred) x.denPred y.denPred,
        Nat.add_comm x.denPred y.denPred, ← Nat.add_assoc]
  rw [hden]
  exact Z.eq_mul_right (Z.ofNat (mulDenPred y.denPred x.denPred + 1))
    (Z.add_comm (Z.mul x.num y.den) (Z.mul y.num x.den))

theorem mul_comm (x y : Q) : eq (mul x y) (mul y x) := by
  unfold eq mul den
  have hden : mulDenPred x.denPred y.denPred = mulDenPred y.denPred x.denPred := by
    unfold mulDenPred
    rw [Nat.mul_comm x.denPred y.denPred, Nat.add_assoc (y.denPred * x.denPred) x.denPred y.denPred,
        Nat.add_comm x.denPred y.denPred, ← Nat.add_assoc]
  rw [hden]
  exact Z.eq_mul_right (Z.ofNat (mulDenPred y.denPred x.denPred + 1)) (Z.mul_comm x.num y.num)

theorem sq_nonneg (x : Q) : le zero (sq x) := by
  change Z.le (Z.mul Z.zero (Z.ofNat (mulDenPred x.denPred x.denPred + 1)))
              (Z.mul (Z.mul x.num x.num) (Z.ofNat 1))
  have hz : Z.eq (Z.mul Z.zero (Z.ofNat (mulDenPred x.denPred x.denPred + 1))) Z.zero :=
    Z.zero_mul _
  have hr : Z.eq (Z.mul (Z.mul x.num x.num) (Z.ofNat 1)) (Z.sq x.num) :=
    Z.mul_one (Z.mul x.num x.num)
  exact Z.le_of_eq_left hz
    (Z.le_of_eq_right (Z.sq_nonneg x.num) (Z.eq_symm hr))

theorem mul_assoc (a b c : Q) : eq (mul (mul a b) c) (mul a (mul b c)) := by
  unfold eq mul den
  have hd : mulDenPred (mulDenPred a.denPred b.denPred) c.denPred + 1 =
            mulDenPred a.denPred (mulDenPred b.denPred c.denPred) + 1 := by
    rw [mulDenPred_succ (mulDenPred a.denPred b.denPred) c.denPred,
        mulDenPred_succ a.denPred b.denPred,
        mulDenPred_succ a.denPred (mulDenPred b.denPred c.denPred),
        mulDenPred_succ b.denPred c.denPred]
    exact nat_mul_assoc_local (a.denPred + 1) (b.denPred + 1) (c.denPred + 1)
  rw [hd]
  exact Z.eq_mul_right _ (Z.mul_assoc a.num b.num c.num)

theorem eq_mul_left (a : Q) {b c : Q} (hbc : eq b c) : eq (mul a b) (mul a c) := by
  unfold eq mul den at *
  have hdb := den_mul_eq a.denPred b.denPred
  have hdc := den_mul_eq a.denPred c.denPred
  have p1 : Z.eq (Z.mul (Z.mul a.num b.num) (Z.mul a.den c.den))
      (Z.mul (Z.mul a.num a.den) (Z.mul b.num c.den)) :=
    Z.eq_trans (Z.mul_assoc a.num b.num (Z.mul a.den c.den))
      (Z.eq_trans (Z.eq_mul_left a.num (Z.eq_trans (Z.eq_symm (Z.mul_assoc b.num a.den c.den))
        (Z.eq_trans (Z.eq_mul_right c.den (Z.mul_comm b.num a.den))
          (Z.mul_assoc a.den b.num c.den))))
        (Z.eq_symm (Z.mul_assoc a.num a.den (Z.mul b.num c.den))))
  have p2 : Z.eq (Z.mul (Z.mul a.num a.den) (Z.mul c.num b.den))
      (Z.mul (Z.mul a.num c.num) (Z.mul a.den b.den)) :=
    Z.eq_trans (Z.mul_assoc a.num a.den (Z.mul c.num b.den))
      (Z.eq_trans (Z.eq_mul_left a.num (Z.eq_trans (Z.eq_symm (Z.mul_assoc a.den c.num b.den))
        (Z.eq_trans (Z.eq_mul_right b.den (Z.mul_comm a.den c.num))
          (Z.mul_assoc c.num a.den b.den))))
        (Z.eq_symm (Z.mul_assoc a.num c.num (Z.mul a.den b.den))))
  exact Z.eq_trans (Z.eq_mul_left _ hdc)
    (Z.eq_trans p1 (Z.eq_trans (Z.eq_mul_left _ hbc)
      (Z.eq_trans p2 (Z.eq_mul_left _ (Z.eq_symm hdb)))))

theorem eq_mul_right {a b : Q} (c : Q) (hab : eq a b) : eq (mul a c) (mul b c) :=
  eq_trans (mul_comm a c) (eq_trans (eq_mul_left c hab) (mul_comm c b))

theorem eq_mul {a b c d : Q} (h1 : eq a b) (h2 : eq c d) : eq (mul a c) (mul b d) :=
  eq_trans (eq_mul_right c h1) (eq_mul_left b h2)

theorem eq_neg {a b : Q} (h : eq a b) : eq (neg a) (neg b) := by
  unfold eq neg den at *
  exact Z.eq_trans (Z.mul_neg_left a.num b.den)
    (Z.eq_trans (Z.eq_neg h) (Z.eq_symm (Z.mul_neg_left b.num a.den)))

theorem eq_add {a b c d : Q} (hab : eq a b) (hcd : eq c d) : eq (add a c) (add b d) := by
  unfold eq add den at *
  have hda : Z.eq (Z.ofNat (mulDenPred a.denPred c.denPred + 1)) (Z.mul a.den c.den) :=
    den_mul_eq a.denPred c.denPred
  have hdb : Z.eq (Z.ofNat (mulDenPred b.denPred d.denPred + 1)) (Z.mul b.den d.den) :=
    den_mul_eq b.denPred d.denPred
  have t1 : Z.eq (Z.mul (Z.mul a.num c.den) (Z.mul b.den d.den))
      (Z.mul (Z.mul b.num d.den) (Z.mul a.den c.den)) := by
    have p1 : Z.eq (Z.mul (Z.mul a.num c.den) (Z.mul b.den d.den))
        (Z.mul (Z.mul a.num b.den) (Z.mul c.den d.den)) :=
      Z.eq_trans (Z.mul_assoc a.num c.den (Z.mul b.den d.den))
        (Z.eq_trans (Z.eq_mul_left a.num (Z.eq_trans (Z.eq_symm (Z.mul_assoc c.den b.den d.den))
          (Z.eq_trans (Z.eq_mul_right d.den (Z.mul_comm c.den b.den))
            (Z.mul_assoc b.den c.den d.den))))
          (Z.eq_symm (Z.mul_assoc a.num b.den (Z.mul c.den d.den))))
    have p2 : Z.eq (Z.mul (Z.mul b.num a.den) (Z.mul c.den d.den))
        (Z.mul (Z.mul b.num d.den) (Z.mul a.den c.den)) :=
      Z.eq_trans (Z.mul_assoc b.num a.den (Z.mul c.den d.den))
        (Z.eq_trans (Z.eq_mul_left b.num (Z.eq_trans (Z.mul_comm a.den (Z.mul c.den d.den))
          (Z.eq_trans (Z.mul_assoc c.den d.den a.den)
            (Z.eq_trans (Z.mul_comm c.den (Z.mul d.den a.den))
              (Z.mul_assoc d.den a.den c.den)))))
          (Z.eq_symm (Z.mul_assoc b.num d.den (Z.mul a.den c.den))))
    exact Z.eq_trans p1 (Z.eq_trans (Z.eq_mul_right _ hab) p2)
  have t2 : Z.eq (Z.mul (Z.mul c.num a.den) (Z.mul b.den d.den))
      (Z.mul (Z.mul d.num b.den) (Z.mul a.den c.den)) := by
    have p1 : Z.eq (Z.mul (Z.mul c.num a.den) (Z.mul b.den d.den))
        (Z.mul (Z.mul c.num d.den) (Z.mul a.den b.den)) :=
      Z.eq_trans (Z.mul_assoc c.num a.den (Z.mul b.den d.den))
        (Z.eq_trans (Z.eq_mul_left c.num (Z.eq_trans (Z.mul_comm a.den (Z.mul b.den d.den))
          (Z.eq_trans (Z.mul_assoc b.den d.den a.den)
            (Z.eq_trans (Z.mul_comm b.den (Z.mul d.den a.den))
              (Z.mul_assoc d.den a.den b.den)))))
          (Z.eq_symm (Z.mul_assoc c.num d.den (Z.mul a.den b.den))))
    have p2 : Z.eq (Z.mul (Z.mul d.num c.den) (Z.mul a.den b.den))
        (Z.mul (Z.mul d.num b.den) (Z.mul a.den c.den)) := by
      have s1 : Z.eq (Z.mul c.den (Z.mul a.den b.den)) (Z.mul b.den (Z.mul a.den c.den)) :=
        Z.eq_trans (Z.mul_comm c.den (Z.mul a.den b.den))
          (Z.eq_trans (Z.eq_mul_right c.den (Z.mul_comm a.den b.den))
            (Z.mul_assoc b.den a.den c.den))
      exact Z.eq_trans (Z.mul_assoc d.num c.den (Z.mul a.den b.den))
        (Z.eq_trans (Z.eq_mul_left d.num s1)
          (Z.eq_symm (Z.mul_assoc d.num b.den (Z.mul a.den c.den))))
    exact Z.eq_trans p1 (Z.eq_trans (Z.eq_mul_right _ hcd) p2)
  exact Z.eq_trans (Z.eq_mul_left _ hdb)
    (Z.eq_trans (Z.add_mul (Z.mul a.num c.den) (Z.mul c.num a.den) (Z.mul b.den d.den))
      (Z.eq_trans (Z.eq_add t1 t2)
        (Z.eq_trans (Z.eq_symm (Z.add_mul (Z.mul b.num d.den) (Z.mul d.num b.den) (Z.mul a.den c.den)))
          (Z.eq_mul_left _ (Z.eq_symm hda)))))

theorem lt_trans {x y z : Q} (h1 : lt x y) (h2 : lt y z) : lt x z := by
  unfold lt at *
  have h1z : Z.lt (Z.mul (Z.mul x.num y.den) z.den) (Z.mul (Z.mul y.num x.den) z.den) := by
    have c1 := Z.mul_lt_mul_pos_left (den_pos z) h1
    exact Z.lt_of_eq_left (Z.mul_comm (Z.mul x.num y.den) z.den)
      (Z.lt_of_eq_right c1 (Z.mul_comm z.den (Z.mul y.num x.den)))
  have h2z : Z.lt (Z.mul (Z.mul y.num z.den) x.den) (Z.mul (Z.mul z.num y.den) x.den) := by
    have c2 := Z.mul_lt_mul_pos_left (den_pos x) h2
    exact Z.lt_of_eq_left (Z.mul_comm (Z.mul y.num z.den) x.den)
      (Z.lt_of_eq_right c2 (Z.mul_comm x.den (Z.mul z.num y.den)))
  have midEq : Z.eq (Z.mul (Z.mul y.num x.den) z.den) (Z.mul (Z.mul y.num z.den) x.den) :=
    Z.eq_trans (Z.mul_assoc y.num x.den z.den)
      (Z.eq_trans (Z.eq_mul_left y.num (Z.mul_comm x.den z.den))
        (Z.eq_symm (Z.mul_assoc y.num z.den x.den)))
  have hCombined : Z.lt (Z.mul y.den (Z.mul x.num z.den)) (Z.mul y.den (Z.mul z.num x.den)) := by
    have l1 : Z.eq (Z.mul y.den (Z.mul x.num z.den)) (Z.mul (Z.mul x.num y.den) z.den) :=
      Z.eq_trans (Z.eq_symm (Z.mul_assoc y.den x.num z.den))
        (Z.eq_mul_right z.den (Z.mul_comm y.den x.num))
    have r1 : Z.eq (Z.mul (Z.mul z.num y.den) x.den) (Z.mul y.den (Z.mul z.num x.den)) :=
      Z.eq_trans (Z.eq_mul_right x.den (Z.mul_comm z.num y.den))
        (Z.mul_assoc y.den z.num x.den)
    exact Z.lt_of_eq_left l1 (Z.lt_trans (Z.lt_of_eq_right h1z midEq) (Z.lt_of_eq_right h2z r1))
  cases Z.trichotomy_zero (Z.sub (Z.mul z.num x.den) (Z.mul x.num z.den)) with
  | inr hrest =>
    cases hrest with
    | inr hpos => exact (Z.sub_pos_iff_lt).mp hpos
    | inl h0 =>
      have heq : Z.eq (Z.mul z.num x.den) (Z.mul x.num z.den) :=
        Z.eq_trans (Z.eq_symm (Z.sub_add_cancel _ _))
          (Z.eq_trans (Z.eq_add h0 (Z.eq_refl _)) (Z.zero_add _))
      exact False.elim (Z.lt_irrefl_eq hCombined (Z.eq_mul_left y.den (Z.eq_symm heq)))
  | inl hneg =>
    have hltRev : Z.lt (Z.mul z.num x.den) (Z.mul x.num z.den) := by
      have hp : Z.lt Z.zero (Z.neg (Z.sub (Z.mul z.num x.den) (Z.mul x.num z.den))) :=
        Z.lt_neg_swap hneg
      have hp2 : Z.lt Z.zero (Z.sub (Z.mul x.num z.den) (Z.mul z.num x.den)) :=
        Z.lt_of_eq_right hp (Z.neg_sub _ _)
      exact (Z.sub_pos_iff_lt).mp hp2
    have hRev2 := Z.mul_lt_mul_pos_left (den_pos y) hltRev
    exact False.elim (Z.lt_irrefl_eq (Z.lt_trans hCombined hRev2) (Z.eq_refl _))

/-- Projective rational scaling invariance: `(s * num) / (s * den) == num / den` for any `s > 0`. -/
theorem projective_scale_invariance (num : Z) (dPred sPred : Nat) :
    eq ⟨Z.mul (Z.ofNat (sPred + 1)) num, mulDenPred sPred dPred⟩ ⟨num, dPred⟩ := by
  unfold eq den
  have hd : Z.eq (Z.ofNat (mulDenPred sPred dPred + 1))
      (Z.mul (Z.ofNat (sPred + 1)) (Z.ofNat (dPred + 1))) := den_mul_eq sPred dPred
  have hr : Z.eq (Z.mul num (Z.ofNat (mulDenPred sPred dPred + 1)))
      (Z.mul (Z.mul (Z.ofNat (sPred + 1)) num) (Z.ofNat (dPred + 1))) :=
    Z.eq_trans (Z.eq_mul_left num hd)
      (Z.eq_trans (Z.eq_symm (Z.mul_assoc num (Z.ofNat (sPred + 1)) (Z.ofNat (dPred + 1))))
        (Z.eq_mul_right (Z.ofNat (dPred + 1)) (Z.mul_comm num (Z.ofNat (sPred + 1)))))
  exact Z.eq_symm hr

end Q

/-! ## Section 4: Empirical Wishart Calibration & Regularized `2x2` OBS Hessian Geometry -/

set_option genInjectivity false in
/-- Symmetric `2 x 2` quadratic Hessian `[[h00, h01], [h01, h11]]` over constructive `Z`
    (representing any rational symmetric matrix cleared by a common positive denominator `D > 0`). -/
structure Sym2 where
  h00 : Z
  h01 : Z
  h11 : Z

def sym2Trace (H : Sym2) : Z := Z.add H.h00 H.h11
def sym2Det (H : Sym2) : Z := Z.sub (Z.mul H.h00 H.h11) (Z.sq H.h01)

def sym2IsPSD (H : Sym2) : Prop :=
  Z.le Z.zero H.h00 ∧ Z.le Z.zero H.h11 ∧ Z.le Z.zero (sym2Det H)

def sym2AddRidge (H : Sym2) (a : Z) : Sym2 :=
  ⟨Z.add H.h00 a, H.h01, Z.add H.h11 a⟩

def sym2Add (A B : Sym2) : Sym2 :=
  ⟨Z.add A.h00 B.h00, Z.add A.h01 B.h01, Z.add A.h11 B.h11⟩

def sym2Quad (H : Sym2) (x0 x1 : Z) : Z :=
  Z.add (Z.add (Z.mul H.h00 (Z.sq x0)) (Z.mul (Z.mul Z.two H.h01) (Z.mul x0 x1)))
        (Z.mul H.h11 (Z.sq x1))

def rank1Wishart (u0 u1 : Z) : Sym2 :=
  ⟨Z.sq u0, Z.mul u0 u1, Z.sq u1⟩

/-- Rank-1 empirical calibration matrix `H = u u^T` has `det(u u^T) = 0` (singular without Wishart ridge!). -/
theorem wishart_rank1_det_zero_singular (u0 u1 : Z) :
    Z.eq (sym2Det (rank1Wishart u0 u1)) Z.zero := by
  unfold sym2Det rank1Wishart Z.sq
  have h1 : Z.eq (Z.mul (Z.mul u0 u0) (Z.mul u1 u1)) (Z.mul (Z.mul u0 u1) (Z.mul u0 u1)) := by
    have step1 : Z.eq (Z.mul (Z.mul u0 u0) (Z.mul u1 u1)) (Z.mul u0 (Z.mul u0 (Z.mul u1 u1))) :=
      Z.mul_assoc u0 u0 (Z.mul u1 u1)
    have step2 : Z.eq (Z.mul u0 (Z.mul u1 u1)) (Z.mul (Z.mul u0 u1) u1) :=
      Z.eq_symm (Z.mul_assoc u0 u1 u1)
    have step3 : Z.eq (Z.mul (Z.mul u0 u1) u1) (Z.mul u1 (Z.mul u0 u1)) :=
      Z.mul_comm (Z.mul u0 u1) u1
    have step4 : Z.eq (Z.mul u0 (Z.mul u0 (Z.mul u1 u1))) (Z.mul u0 (Z.mul u1 (Z.mul u0 u1))) :=
      Z.eq_mul_left u0 (Z.eq_trans step2 step3)
    exact Z.eq_trans step1 (Z.eq_trans step4 (Z.eq_symm (Z.mul_assoc u0 u1 (Z.mul u0 u1))))
  exact Z.eq_trans (Z.eq_sub h1 (Z.eq_refl _)) (Z.sub_self _)

/-- Rank-1 empirical Wishart matrix has nonnegative diagonal entries. -/
theorem wishart_rank1_is_psd (u0 u1 : Z) : sym2IsPSD (rank1Wishart u0 u1) := by
  refine ⟨Z.sq_nonneg u0, Z.sq_nonneg u1, ?_⟩
  exact Z.le_of_eq (Z.eq_symm (wishart_rank1_det_zero_singular u0 u1))

/-- Two-sample empirical Wishart Gram matrix `H = u u^T + v v^T` satisfies Cauchy-Binet / Lagrange
    identity `det(u u^T + v v^T) = (u_0 v_1 - u_1 v_0)^2 >= 0`. -/
theorem wishart_two_sample_det_lagrange_sq (u0 u1 v0 v1 : Z) :
    Z.eq (sym2Det (sym2Add (rank1Wishart u0 u1) (rank1Wishart v0 v1)))
         (Z.sq (Z.sub (Z.mul u0 v1) (Z.mul u1 v0))) := by
  unfold sym2Det sym2Add rank1Wishart Z.sq
  have hL : Z.eq (Z.mul (Z.add (Z.mul u0 u0) (Z.mul v0 v0)) (Z.add (Z.mul u1 u1) (Z.mul v1 v1)))
      (Z.add (Z.add (Z.mul (Z.mul u0 u0) (Z.mul u1 u1)) (Z.mul (Z.mul u0 u0) (Z.mul v1 v1)))
             (Z.add (Z.mul (Z.mul v0 v0) (Z.mul u1 u1)) (Z.mul (Z.mul v0 v0) (Z.mul v1 v1)))) :=
    Z.eq_trans (Z.add_mul (Z.mul u0 u0) (Z.mul v0 v0) (Z.add (Z.mul u1 u1) (Z.mul v1 v1)))
      (Z.eq_add (Z.mul_add (Z.mul u0 u0) (Z.mul u1 u1) (Z.mul v1 v1))
                (Z.mul_add (Z.mul v0 v0) (Z.mul u1 u1) (Z.mul v1 v1)))
  have hR1 : Z.eq (Z.mul (Z.add (Z.mul u0 u1) (Z.mul v0 v1)) (Z.add (Z.mul u0 u1) (Z.mul v0 v1)))
      (Z.add (Z.add (Z.mul (Z.mul u0 u1) (Z.mul u0 u1)) (Z.mul (Z.mul u0 u1) (Z.mul v0 v1)))
             (Z.add (Z.mul (Z.mul v0 v1) (Z.mul u0 u1)) (Z.mul (Z.mul v0 v1) (Z.mul v0 v1)))) :=
    Z.eq_trans (Z.add_mul (Z.mul u0 u1) (Z.mul v0 v1) (Z.add (Z.mul u0 u1) (Z.mul v0 v1)))
      (Z.eq_add (Z.mul_add (Z.mul u0 u1) (Z.mul u0 u1) (Z.mul v0 v1))
                (Z.mul_add (Z.mul v0 v1) (Z.mul u0 u1) (Z.mul v0 v1)))
  have hTarget : Z.eq (Z.mul (Z.sub (Z.mul u0 v1) (Z.mul u1 v0)) (Z.sub (Z.mul u0 v1) (Z.mul u1 v0)))
      (Z.add (Z.sub (Z.mul (Z.mul u0 v1) (Z.mul u0 v1)) (Z.mul (Z.mul u0 v1) (Z.mul u1 v0)))
             (Z.sub (Z.mul (Z.mul u1 v0) (Z.mul u1 v0)) (Z.mul (Z.mul u1 v0) (Z.mul u0 v1)))) := by
    have s1 := Z.sub_mul (Z.mul u0 v1) (Z.mul u1 v0) (Z.sub (Z.mul u0 v1) (Z.mul u1 v0))
    have s2 := Z.mul_sub (Z.mul u0 v1) (Z.mul u0 v1) (Z.mul u1 v0)
    have s3 := Z.mul_sub (Z.mul u1 v0) (Z.mul u0 v1) (Z.mul u1 v0)
    have s4 := Z.neg_sub (Z.mul (Z.mul u1 v0) (Z.mul u0 v1)) (Z.mul (Z.mul u1 v0) (Z.mul u1 v0))
    exact Z.eq_trans s1 (Z.eq_add s2 (Z.eq_trans (Z.eq_neg s3) s4))
  have eqA : Z.eq (Z.mul (Z.mul u0 u0) (Z.mul u1 u1)) (Z.mul (Z.mul u0 u1) (Z.mul u0 u1)) := by
    have d0 := wishart_rank1_det_zero_singular u0 u1
    have hadd := Z.eq_add d0 (Z.eq_refl (Z.sq (Z.mul u0 u1)))
    exact Z.eq_trans (Z.eq_symm (Z.sub_add_cancel _ _)) (Z.eq_trans hadd (Z.zero_add _))
  have eqD : Z.eq (Z.mul (Z.mul v0 v0) (Z.mul v1 v1)) (Z.mul (Z.mul v0 v1) (Z.mul v0 v1)) := by
    have d0 := wishart_rank1_det_zero_singular v0 v1
    have hadd := Z.eq_add d0 (Z.eq_refl (Z.sq (Z.mul v0 v1)))
    exact Z.eq_trans (Z.eq_symm (Z.sub_add_cancel _ _)) (Z.eq_trans hadd (Z.zero_add _))
  have eqB : Z.eq (Z.mul (Z.mul u0 u0) (Z.mul v1 v1)) (Z.mul (Z.mul u0 v1) (Z.mul u0 v1)) := by
    have d0 := wishart_rank1_det_zero_singular u0 v1
    have hadd := Z.eq_add d0 (Z.eq_refl (Z.sq (Z.mul u0 v1)))
    exact Z.eq_trans (Z.eq_symm (Z.sub_add_cancel _ _)) (Z.eq_trans hadd (Z.zero_add _))
  have eqC : Z.eq (Z.mul (Z.mul v0 v0) (Z.mul u1 u1)) (Z.mul (Z.mul v0 u1) (Z.mul v0 u1)) := by
    have d0 := wishart_rank1_det_zero_singular v0 u1
    have hadd := Z.eq_add d0 (Z.eq_refl (Z.sq (Z.mul v0 u1)))
    exact Z.eq_trans (Z.eq_symm (Z.sub_add_cancel _ _)) (Z.eq_trans hadd (Z.zero_add _))
  have eqC2 : Z.eq (Z.mul (Z.mul v0 v0) (Z.mul u1 u1)) (Z.mul (Z.mul u1 v0) (Z.mul u1 v0)) :=
    Z.eq_trans eqC (Z.eq_mul (Z.mul_comm v0 u1) (Z.mul_comm v0 u1))
  have eqM1 : Z.eq (Z.mul (Z.mul u0 u1) (Z.mul v0 v1)) (Z.mul (Z.mul u0 v1) (Z.mul u1 v0)) := by
    have t1 : Z.eq (Z.mul (Z.mul u0 u1) (Z.mul v0 v1)) (Z.mul u0 (Z.mul u1 (Z.mul v0 v1))) :=
      Z.mul_assoc u0 u1 (Z.mul v0 v1)
    have t2 : Z.eq (Z.mul u1 (Z.mul v0 v1)) (Z.mul v1 (Z.mul u1 v0)) :=
      Z.eq_trans (Z.eq_symm (Z.mul_assoc u1 v0 v1)) (Z.mul_comm (Z.mul u1 v0) v1)
    exact Z.eq_trans t1 (Z.eq_trans (Z.eq_mul_left u0 t2) (Z.eq_symm (Z.mul_assoc u0 v1 (Z.mul u1 v0))))
  have eqM2 : Z.eq (Z.mul (Z.mul v0 v1) (Z.mul u0 u1)) (Z.mul (Z.mul u1 v0) (Z.mul u0 v1)) :=
    Z.eq_trans (Z.mul_comm (Z.mul v0 v1) (Z.mul u0 u1))
      (Z.eq_trans eqM1 (Z.mul_comm (Z.mul u0 v1) (Z.mul u1 v0)))
  have hL2 : Z.eq (Z.mul (Z.add (Z.mul u0 u0) (Z.mul v0 v0)) (Z.add (Z.mul u1 u1) (Z.mul v1 v1)))
      (Z.add (Z.add (Z.mul (Z.mul u0 u1) (Z.mul u0 u1)) (Z.mul (Z.mul u0 v1) (Z.mul u0 v1)))
             (Z.add (Z.mul (Z.mul u1 v0) (Z.mul u1 v0)) (Z.mul (Z.mul v0 v1) (Z.mul v0 v1)))) :=
    Z.eq_trans hL (Z.eq_add (Z.eq_add eqA eqB) (Z.eq_add eqC2 eqD))
  have hR2 : Z.eq (Z.mul (Z.add (Z.mul u0 u1) (Z.mul v0 v1)) (Z.add (Z.mul u0 u1) (Z.mul v0 v1)))
      (Z.add (Z.add (Z.mul (Z.mul u0 u1) (Z.mul u0 u1)) (Z.mul (Z.mul u0 v1) (Z.mul u1 v0)))
             (Z.add (Z.mul (Z.mul u1 v0) (Z.mul u0 v1)) (Z.mul (Z.mul v0 v1) (Z.mul v0 v1)))) :=
    Z.eq_trans hR1 (Z.eq_add (Z.eq_add (Z.eq_refl _) eqM1) (Z.eq_add eqM2 (Z.eq_refl _)))
  let A := Z.mul (Z.mul u0 u1) (Z.mul u0 u1)
  let B := Z.mul (Z.mul u0 v1) (Z.mul u0 v1)
  let C := Z.mul (Z.mul u1 v0) (Z.mul u1 v0)
  let D := Z.mul (Z.mul v0 v1) (Z.mul v0 v1)
  let M1 := Z.mul (Z.mul u0 v1) (Z.mul u1 v0)
  let M2 := Z.mul (Z.mul u1 v0) (Z.mul u0 v1)
  have hSubPair : ∀ (X Y U V : Z),
      Z.eq (Z.sub (Z.add X Y) (Z.add U V)) (Z.add (Z.sub X U) (Z.sub Y V)) := by
    intro X Y U V
    exact Z.add4_swap X Y (Z.neg U) (Z.neg V)
  have hCancelLeft : ∀ (X Y U : Z), Z.eq (Z.sub (Z.add X Y) (Z.add X U)) (Z.sub Y U) := by
    intro X Y U
    exact Z.eq_trans (hSubPair X Y X U)
      (Z.eq_trans (Z.eq_add (Z.sub_self X) (Z.eq_refl _)) (Z.zero_add _))
  have hCancelRight : ∀ (X Y V : Z), Z.eq (Z.sub (Z.add X V) (Z.add Y V)) (Z.sub X Y) := by
    intro X Y V
    exact Z.eq_trans (hSubPair X V Y V)
      (Z.eq_trans (Z.eq_add (Z.eq_refl _) (Z.sub_self V)) (Z.add_zero _))
  have hDiff : Z.eq (Z.sub (Z.add (Z.add A B) (Z.add C D)) (Z.add (Z.add A M1) (Z.add M2 D)))
      (Z.add (Z.sub B M1) (Z.sub C M2)) :=
    Z.eq_trans (hSubPair (Z.add A B) (Z.add C D) (Z.add A M1) (Z.add M2 D))
      (Z.eq_add (hCancelLeft A B M1) (hCancelRight C M2 D))
  exact Z.eq_trans (Z.eq_sub hL2 hR2) (Z.eq_trans hDiff (Z.eq_symm hTarget))

/-- Two-sample empirical Wishart calibration matrix is positive semidefinite. -/
theorem wishart_two_sample_is_psd (u0 u1 v0 v1 : Z) :
    sym2IsPSD (sym2Add (rank1Wishart u0 u1) (rank1Wishart v0 v1)) := by
  refine ⟨Z.le_add (Z.sq_nonneg u0) (Z.sq_nonneg v0),
          Z.le_add (Z.sq_nonneg u1) (Z.sq_nonneg v1), ?_⟩
  exact Z.le_of_eq_right (Z.sq_nonneg _) (Z.eq_symm (wishart_two_sample_det_lagrange_sq u0 u1 v0 v1))

/-- Exact Wishart-ridge determinant expansion: `det(H + a I) = det(H) + a * tr(H) + a^2`. -/
theorem wishart_reg_det_expansion (H : Sym2) (a : Z) :
    Z.eq (sym2Det (sym2AddRidge H a))
         (Z.add (Z.add (sym2Det H) (Z.mul a (sym2Trace H))) (Z.sq a)) := by
  unfold sym2Det sym2AddRidge sym2Trace Z.sq
  have h1 : Z.eq (Z.mul (Z.add H.h00 a) (Z.add H.h11 a))
      (Z.add (Z.add (Z.mul H.h00 H.h11) (Z.mul a (Z.add H.h00 H.h11))) (Z.mul a a)) := by
    have e1 := Z.add_mul H.h00 a (Z.add H.h11 a)
    have e2 := Z.mul_add H.h00 H.h11 a
    have e3 := Z.mul_add a H.h11 a
    have e4 : Z.eq (Z.add (Z.add (Z.mul H.h00 H.h11) (Z.mul H.h00 a)) (Z.add (Z.mul a H.h11) (Z.mul a a)))
        (Z.add (Z.add (Z.mul H.h00 H.h11) (Z.add (Z.mul a H.h00) (Z.mul a H.h11))) (Z.mul a a)) := by
      have p1 : Z.eq (Z.mul H.h00 a) (Z.mul a H.h00) := Z.mul_comm H.h00 a
      have p2 : Z.eq (Z.add (Z.add (Z.mul H.h00 H.h11) (Z.mul a H.h00)) (Z.add (Z.mul a H.h11) (Z.mul a a)))
          (Z.add (Z.add (Z.add (Z.mul H.h00 H.h11) (Z.mul a H.h00)) (Z.mul a H.h11)) (Z.mul a a)) :=
        Z.eq_symm (Z.add_assoc _ (Z.mul a H.h11) (Z.mul a a))
      have p3 : Z.eq (Z.add (Z.add (Z.mul H.h00 H.h11) (Z.mul a H.h00)) (Z.mul a H.h11))
          (Z.add (Z.mul H.h00 H.h11) (Z.add (Z.mul a H.h00) (Z.mul a H.h11))) :=
        Z.add_assoc (Z.mul H.h00 H.h11) (Z.mul a H.h00) (Z.mul a H.h11)
      exact Z.eq_trans (Z.eq_add (Z.eq_add (Z.eq_refl _) p1) (Z.eq_refl _))
        (Z.eq_trans p2 (Z.eq_add p3 (Z.eq_refl _)))
    exact Z.eq_trans e1 (Z.eq_trans (Z.eq_add e2 e3)
      (Z.eq_trans e4 (Z.eq_add (Z.eq_add (Z.eq_refl _) (Z.eq_symm (Z.mul_add a H.h00 H.h11))) (Z.eq_refl _))))
  let P := Z.mul H.h00 H.h11
  let Q1 := Z.mul a (Z.add H.h00 H.h11)
  let R := Z.mul a a
  let S := Z.mul H.h01 H.h01
  have h2 : Z.eq (Z.sub (Z.add (Z.add P Q1) R) S) (Z.add (Z.add (Z.sub P S) Q1) R) := by
    have r1 : Z.eq (Z.add (Z.add (Z.add P Q1) R) (Z.neg S))
        (Z.add (Z.add P Q1) (Z.add R (Z.neg S))) := Z.add_assoc _ R (Z.neg S)
    have r2 : Z.eq (Z.add R (Z.neg S)) (Z.add (Z.neg S) R) := Z.add_comm R (Z.neg S)
    have r3 : Z.eq (Z.add (Z.add P Q1) (Z.add (Z.neg S) R))
        (Z.add (Z.add (Z.add P Q1) (Z.neg S)) R) := Z.eq_symm (Z.add_assoc _ (Z.neg S) R)
    have r4 : Z.eq (Z.add (Z.add P Q1) (Z.neg S)) (Z.add (Z.add P (Z.neg S)) Q1) :=
      Z.eq_trans (Z.add_assoc P Q1 (Z.neg S))
        (Z.eq_trans (Z.eq_add (Z.eq_refl P) (Z.add_comm Q1 (Z.neg S)))
          (Z.eq_symm (Z.add_assoc P (Z.neg S) Q1)))
    exact Z.eq_trans r1 (Z.eq_trans (Z.eq_add (Z.eq_refl _) r2)
      (Z.eq_trans r3 (Z.eq_add r4 (Z.eq_refl R))))
  exact Z.eq_trans (Z.eq_sub h1 (Z.eq_refl S)) h2

/-- Under any positive Wishart ridge `a > 0`, `d_0 = h00 + a > 0`. -/
theorem wishart_reg_diag0_pos {H : Sym2} {a : Z} (hPSD : sym2IsPSD H) (ha : Z.lt Z.zero a) :
    Z.lt Z.zero (sym2AddRidge H a).h00 :=
  Z.lt_of_eq_left (Z.eq_symm (Z.add_zero Z.zero)) (Z.lt_add_of_le_of_lt hPSD.1 ha)

/-- Under any positive Wishart ridge `a > 0`, `d_1 = h11 + a > 0`. -/
theorem wishart_reg_diag1_pos {H : Sym2} {a : Z} (hPSD : sym2IsPSD H) (ha : Z.lt Z.zero a) :
    Z.lt Z.zero (sym2AddRidge H a).h11 :=
  Z.lt_of_eq_left (Z.eq_symm (Z.add_zero Z.zero)) (Z.lt_add_of_le_of_lt hPSD.2.1 ha)

/-- Under any positive Wishart ridge `a > 0`, `det(H + a I) >= a^2`. -/
theorem wishart_reg_det_ge_ridge_sq {H : Sym2} {a : Z} (hPSD : sym2IsPSD H) (ha : Z.lt Z.zero a) :
    Z.le (Z.sq a) (sym2Det (sym2AddRidge H a)) := by
  have htr : Z.le Z.zero (sym2Trace H) :=
    Z.le_of_eq_left (Z.eq_symm (Z.add_zero Z.zero)) (Z.le_add hPSD.1 hPSD.2.1)
  have hmul : Z.le Z.zero (Z.mul a (sym2Trace H)) := Z.mul_nonneg (Z.le_of_lt ha) htr
  have hsum : Z.le Z.zero (Z.add (sym2Det H) (Z.mul a (sym2Trace H))) :=
    Z.le_of_eq_left (Z.eq_symm (Z.add_zero Z.zero)) (Z.le_add hPSD.2.2 hmul)
  have hge : Z.le (Z.add Z.zero (Z.sq a))
      (Z.add (Z.add (sym2Det H) (Z.mul a (sym2Trace H))) (Z.sq a)) :=
    Z.le_add hsum (Z.le_refl (Z.sq a))
  exact Z.le_of_eq_left (Z.eq_symm (Z.zero_add (Z.sq a)))
    (Z.le_of_eq_right hge (Z.eq_symm (wishart_reg_det_expansion H a)))

/-- Exact Non-Degeneracy of Wishart-Regularized OBS (`det(H + a I) > 0` for all PSD `H` and `a > 0`). -/
theorem wishart_reg_det_strict_pos {H : Sym2} {a : Z} (hPSD : sym2IsPSD H) (ha : Z.lt Z.zero a) :
    Z.lt Z.zero (sym2Det (sym2AddRidge H a)) :=
  Z.lt_of_lt_of_le (Z.mul_pos ha ha) (wishart_reg_det_ge_ridge_sq hPSD ha)

/-! ## Section 5: Exact OBS Stationarity, Global Optimality, and Strict Hessian Contraction -/

/-- Cleared OBS active-coordinate update: `d_1 * delta_1^* = h01 * w0` (whilst `delta_0 = -w0`).
    We formulate the Lagrangian & quadratic loss identities multiplied by `d_1^2` (or `d_1`) so
    every theorem holds universally without division side-conditions, AND pair them with exact
    rational `Q` ratios! -/
def obsScaledDelta0 (G : Sym2) (w0 : Z) : Z := Z.neg (Z.mul G.h11 w0)
def obsScaledDelta1 (G : Sym2) (w0 : Z) : Z := Z.mul G.h01 w0

/-- Pruned coordinate after `d_1`-scaled OBS update: `d_1 * w_0 + (-d_1 * w_0) == 0`. -/
theorem obs_pruned_coord_exact_zero (G : Sym2) (w0 : Z) :
    Z.eq (Z.add (Z.mul G.h11 w0) (obsScaledDelta0 G w0)) Z.zero :=
  Z.add_neg_cancel (Z.mul G.h11 w0)

/-- Active-coordinate stationarity `(G * (d_1 * delta_OBS))_1 = h01 * (-d_1 w_0) + d_1 * (h01 w_0) == 0`. -/
theorem obs_active_stationarity_zero (G : Sym2) (w0 : Z) :
    Z.eq (Z.add (Z.mul G.h01 (obsScaledDelta0 G w0)) (Z.mul G.h11 (obsScaledDelta1 G w0))) Z.zero := by
  unfold obsScaledDelta0 obsScaledDelta1
  have h1 : Z.eq (Z.mul G.h01 (Z.neg (Z.mul G.h11 w0))) (Z.neg (Z.mul G.h11 (Z.mul G.h01 w0))) :=
    Z.eq_trans (Z.mul_neg_right G.h01 (Z.mul G.h11 w0))
      (Z.eq_neg (Z.eq_trans (Z.eq_symm (Z.mul_assoc G.h01 G.h11 w0))
        (Z.eq_trans (Z.eq_mul_right w0 (Z.mul_comm G.h01 G.h11))
          (Z.mul_assoc G.h11 G.h01 w0))))
  exact Z.eq_trans (Z.eq_add h1 (Z.eq_refl _)) (Z.neg_add_cancel _)

/-- Pruned-coordinate Lagrange multiplier `(G * (d_1 * delta_OBS))_0 = -det(G) * w_0`. -/
theorem obs_lagrange_multiplier_coord0 (G : Sym2) (w0 : Z) :
    Z.eq (Z.add (Z.mul G.h00 (obsScaledDelta0 G w0)) (Z.mul G.h01 (obsScaledDelta1 G w0)))
         (Z.neg (Z.mul (sym2Det G) w0)) := by
  unfold obsScaledDelta0 obsScaledDelta1 sym2Det Z.sq
  have t1 : Z.eq (Z.mul G.h00 (Z.neg (Z.mul G.h11 w0))) (Z.neg (Z.mul (Z.mul G.h00 G.h11) w0)) :=
    Z.eq_trans (Z.mul_neg_right G.h00 (Z.mul G.h11 w0))
      (Z.eq_neg (Z.eq_symm (Z.mul_assoc G.h00 G.h11 w0)))
  have t2 : Z.eq (Z.mul G.h01 (Z.mul G.h01 w0)) (Z.mul (Z.mul G.h01 G.h01) w0) :=
    Z.eq_symm (Z.mul_assoc G.h01 G.h01 w0)
  have t3 : Z.eq (Z.neg (Z.mul (Z.sub (Z.mul G.h00 G.h11) (Z.mul G.h01 G.h01)) w0))
      (Z.add (Z.neg (Z.mul (Z.mul G.h00 G.h11) w0)) (Z.mul (Z.mul G.h01 G.h01) w0)) :=
    Z.eq_trans (Z.eq_neg (Z.sub_mul (Z.mul G.h00 G.h11) (Z.mul G.h01 G.h01) w0))
      (Z.eq_trans (Z.neg_sub (Z.mul (Z.mul G.h00 G.h11) w0) (Z.mul (Z.mul G.h01 G.h01) w0))
        (Z.add_comm (Z.mul (Z.mul G.h01 G.h01) w0) (Z.neg (Z.mul (Z.mul G.h00 G.h11) w0))))
  exact Z.eq_trans (Z.eq_add t1 t2) (Z.eq_symm t3)

/-- Sym2 bilinear polarization identity:
    `sym2Quad G (u0 + v0) (u1 + v1) == sym2Quad G u0 u1 + sym2Quad G v0 v1
      + 2 * (u0 * (G.h00 * v0 + G.h01 * v1) + u1 * (G.h01 * v0 + G.h11 * v1))`
    specialized to orthogonal active variation `v = (0, eta)`:
    `sym2Quad G u0 (u1 + eta) == sym2Quad G u0 u1 + G.h11 * eta^2 + 2 * eta * (G.h01 * u0 + G.h11 * u1)`. -/
theorem sym2Quad_shift_coord1 (G : Sym2) (u0 u1 eta : Z) :
    Z.eq (sym2Quad G u0 (Z.add u1 eta))
         (Z.add (Z.add (sym2Quad G u0 u1) (Z.mul G.h11 (Z.sq eta)))
                (Z.mul (Z.mul Z.two eta) (Z.add (Z.mul G.h01 u0) (Z.mul G.h11 u1)))) := by
  unfold sym2Quad Z.sq
  have hsq : Z.eq (Z.mul (Z.add u1 eta) (Z.add u1 eta))
      (Z.add (Z.add (Z.mul u1 u1) (Z.mul eta eta)) (Z.mul (Z.mul Z.two eta) u1)) := by
    have s1 := Z.add_mul u1 eta (Z.add u1 eta)
    have s2 := Z.mul_add u1 u1 eta
    have s3 := Z.mul_add eta u1 eta
    have s4 : Z.eq (Z.add (Z.mul u1 eta) (Z.mul eta u1)) (Z.mul (Z.mul Z.two eta) u1) := by
      have two_eq : Z.eq Z.two (Z.add Z.one Z.one) := Z.eq_refl Z.two
      have m1 : Z.eq (Z.mul (Z.mul Z.two eta) u1) (Z.add (Z.mul eta u1) (Z.mul eta u1)) :=
        Z.eq_trans (Z.eq_mul_right u1 (Z.eq_trans (Z.eq_mul_right eta two_eq)
          (Z.eq_trans (Z.add_mul Z.one Z.one eta) (Z.eq_add (Z.one_mul eta) (Z.one_mul eta)))))
          (Z.add_mul eta eta u1)
      exact Z.eq_trans (Z.eq_add (Z.mul_comm u1 eta) (Z.eq_refl _)) (Z.eq_symm m1)
    have s5 : Z.eq (Z.add (Z.add (Z.mul u1 u1) (Z.mul u1 eta)) (Z.add (Z.mul eta u1) (Z.mul eta eta)))
        (Z.add (Z.add (Z.mul u1 u1) (Z.mul eta eta)) (Z.add (Z.mul u1 eta) (Z.mul eta u1))) := by
      exact Z.eq_trans (Z.add4_swap (Z.mul u1 u1) (Z.mul u1 eta) (Z.mul eta u1) (Z.mul eta eta))
        (Z.eq_trans (Z.eq_add (Z.eq_refl _) (Z.add_comm (Z.mul u1 eta) (Z.mul eta eta)))
          (Z.eq_trans (Z.add4_swap (Z.mul u1 u1) (Z.mul eta u1) (Z.mul eta eta) (Z.mul u1 eta))
            (Z.eq_add (Z.eq_refl _) (Z.add_comm (Z.mul eta u1) (Z.mul u1 eta)))))
    exact Z.eq_trans s1 (Z.eq_trans (Z.eq_add s2 s3) (Z.eq_trans s5 (Z.eq_add (Z.eq_refl _) s4)))
  have h11_term : Z.eq (Z.mul G.h11 (Z.mul (Z.add u1 eta) (Z.add u1 eta)))
      (Z.add (Z.add (Z.mul G.h11 (Z.mul u1 u1)) (Z.mul G.h11 (Z.mul eta eta)))
             (Z.mul (Z.mul Z.two eta) (Z.mul G.h11 u1))) := by
    have m1 := Z.eq_trans (Z.eq_mul_left G.h11 hsq)
      (Z.eq_trans (Z.mul_add G.h11 (Z.add (Z.mul u1 u1) (Z.mul eta eta)) (Z.mul (Z.mul Z.two eta) u1))
        (Z.eq_add (Z.mul_add G.h11 (Z.mul u1 u1) (Z.mul eta eta)) (Z.eq_refl _)))
    have m2 : Z.eq (Z.mul G.h11 (Z.mul (Z.mul Z.two eta) u1))
        (Z.mul (Z.mul Z.two eta) (Z.mul G.h11 u1)) :=
      Z.eq_trans (Z.eq_symm (Z.mul_assoc G.h11 (Z.mul Z.two eta) u1))
        (Z.eq_trans (Z.eq_mul_right u1 (Z.mul_comm G.h11 (Z.mul Z.two eta)))
          (Z.mul_assoc (Z.mul Z.two eta) G.h11 u1))
    exact Z.eq_trans m1 (Z.eq_add (Z.eq_refl _) m2)
  have h01_term : Z.eq (Z.mul (Z.mul Z.two G.h01) (Z.mul u0 (Z.add u1 eta)))
      (Z.add (Z.mul (Z.mul Z.two G.h01) (Z.mul u0 u1))
             (Z.mul (Z.mul Z.two eta) (Z.mul G.h01 u0))) := by
    have m1 := Z.eq_trans (Z.eq_mul_left (Z.mul Z.two G.h01) (Z.mul_add u0 u1 eta))
      (Z.mul_add (Z.mul Z.two G.h01) (Z.mul u0 u1) (Z.mul u0 eta))
    have m2 : Z.eq (Z.mul (Z.mul Z.two G.h01) (Z.mul u0 eta))
        (Z.mul (Z.mul Z.two eta) (Z.mul G.h01 u0)) := by
      have c1 : Z.eq (Z.mul (Z.mul Z.two G.h01) (Z.mul u0 eta))
          (Z.mul Z.two (Z.mul G.h01 (Z.mul eta u0))) :=
        Z.eq_trans (Z.mul_assoc Z.two G.h01 (Z.mul u0 eta))
          (Z.eq_mul_left Z.two (Z.eq_mul_left G.h01 (Z.mul_comm u0 eta)))
      have c2 : Z.eq (Z.mul G.h01 (Z.mul eta u0)) (Z.mul eta (Z.mul G.h01 u0)) :=
        Z.eq_trans (Z.eq_symm (Z.mul_assoc G.h01 eta u0))
          (Z.eq_trans (Z.eq_mul_right u0 (Z.mul_comm G.h01 eta))
            (Z.mul_assoc eta G.h01 u0))
      exact Z.eq_trans c1 (Z.eq_trans (Z.eq_mul_left Z.two c2)
        (Z.eq_symm (Z.mul_assoc Z.two eta (Z.mul G.h01 u0))))
    exact Z.eq_trans m1 (Z.eq_add (Z.eq_refl _) m2)
  let T0 := Z.mul G.h00 (Z.mul u0 u0)
  let C0 := Z.mul (Z.mul Z.two G.h01) (Z.mul u0 u1)
  let C1 := Z.mul (Z.mul Z.two eta) (Z.mul G.h01 u0)
  let Q0 := Z.mul G.h11 (Z.mul u1 u1)
  let Q1 := Z.mul G.h11 (Z.mul eta eta)
  let Q2 := Z.mul (Z.mul Z.two eta) (Z.mul G.h11 u1)
  have hCombine : Z.eq (Z.add (Z.add T0 (Z.add C0 C1)) (Z.add (Z.add Q0 Q1) Q2))
      (Z.add (Z.add (Z.add (Z.add T0 C0) Q0) Q1) (Z.add C1 Q2)) := by
    have a1 : Z.eq (Z.add T0 (Z.add C0 C1)) (Z.add (Z.add T0 C0) C1) :=
      Z.eq_symm (Z.add_assoc T0 C0 C1)
    have a2 : Z.eq (Z.add (Z.add (Z.add T0 C0) C1) (Z.add (Z.add Q0 Q1) Q2))
        (Z.add (Z.add (Z.add T0 C0) (Z.add Q0 Q1)) (Z.add C1 Q2)) :=
      Z.add4_swap (Z.add T0 C0) C1 (Z.add Q0 Q1) Q2
    have a3 : Z.eq (Z.add (Z.add T0 C0) (Z.add Q0 Q1))
        (Z.add (Z.add (Z.add T0 C0) Q0) Q1) :=
      Z.eq_symm (Z.add_assoc (Z.add T0 C0) Q0 Q1)
    exact Z.eq_trans (Z.eq_add a1 (Z.eq_refl _))
      (Z.eq_trans a2 (Z.eq_add a3 (Z.eq_refl _)))
  exact Z.eq_trans (Z.eq_add (Z.eq_add (Z.eq_refl T0) h01_term) h11_term)
    (Z.eq_trans hCombine (Z.eq_add (Z.eq_refl _)
      (Z.eq_symm (Z.mul_add (Z.mul Z.two eta) (Z.mul G.h01 u0) (Z.mul G.h11 u1)))))

/-- Sym2 quadratic value at the `d_1`-scaled OBS update:
    `sym2Quad G (-d_1 w_0) (h01 w_0) == d_1 * det(G) * w_0^2`. -/
theorem obs_scaled_quad_exact_formula (G : Sym2) (w0 : Z) :
    Z.eq (sym2Quad G (obsScaledDelta0 G w0) (obsScaledDelta1 G w0))
         (Z.mul G.h11 (Z.mul (sym2Det G) (Z.sq w0))) := by
  let u0 := obsScaledDelta0 G w0
  let u1 := obsScaledDelta1 G w0
  have hFactor : Z.eq (sym2Quad G u0 u1)
      (Z.add (Z.mul u0 (Z.add (Z.mul G.h00 u0) (Z.mul G.h01 u1)))
             (Z.mul u1 (Z.add (Z.mul G.h01 u0) (Z.mul G.h11 u1)))) := by
    unfold sym2Quad Z.sq
    have p1 : Z.eq (Z.mul (Z.mul Z.two G.h01) (Z.mul u0 u1))
        (Z.add (Z.mul u0 (Z.mul G.h01 u1)) (Z.mul u1 (Z.mul G.h01 u0))) := by
      have two_eq : Z.eq (Z.mul (Z.mul Z.two G.h01) (Z.mul u0 u1))
          (Z.add (Z.mul G.h01 (Z.mul u0 u1)) (Z.mul G.h01 (Z.mul u0 u1))) :=
        Z.eq_trans (Z.eq_mul_right (Z.mul u0 u1) (Z.eq_trans (Z.add_mul Z.one Z.one G.h01)
          (Z.eq_add (Z.one_mul G.h01) (Z.one_mul G.h01))))
          (Z.add_mul G.h01 G.h01 (Z.mul u0 u1))
      have l1 : Z.eq (Z.mul G.h01 (Z.mul u0 u1)) (Z.mul u0 (Z.mul G.h01 u1)) :=
        Z.eq_trans (Z.eq_symm (Z.mul_assoc G.h01 u0 u1))
          (Z.eq_trans (Z.eq_mul_right u1 (Z.mul_comm G.h01 u0)) (Z.mul_assoc u0 G.h01 u1))
      have r1 : Z.eq (Z.mul G.h01 (Z.mul u0 u1)) (Z.mul u1 (Z.mul G.h01 u0)) :=
        Z.eq_trans (Z.eq_mul_left G.h01 (Z.mul_comm u0 u1))
          (Z.eq_trans (Z.eq_symm (Z.mul_assoc G.h01 u1 u0))
            (Z.eq_trans (Z.eq_mul_right u0 (Z.mul_comm G.h01 u1)) (Z.mul_assoc u1 G.h01 u0)))
      exact Z.eq_trans two_eq (Z.eq_add l1 r1)
    have l0 : Z.eq (Z.mul G.h00 (Z.mul u0 u0)) (Z.mul u0 (Z.mul G.h00 u0)) :=
      Z.eq_trans (Z.eq_symm (Z.mul_assoc G.h00 u0 u0))
        (Z.eq_trans (Z.eq_mul_right u0 (Z.mul_comm G.h00 u0)) (Z.mul_assoc u0 G.h00 u0))
    have r0 : Z.eq (Z.mul G.h11 (Z.mul u1 u1)) (Z.mul u1 (Z.mul G.h11 u1)) :=
      Z.eq_trans (Z.eq_symm (Z.mul_assoc G.h11 u1 u1))
        (Z.eq_trans (Z.eq_mul_right u1 (Z.mul_comm G.h11 u1)) (Z.mul_assoc u1 G.h11 u1))
    let A0 := Z.mul u0 (Z.mul G.h00 u0)
    let A1 := Z.mul u0 (Z.mul G.h01 u1)
    let B0 := Z.mul u1 (Z.mul G.h01 u0)
    let B1 := Z.mul u1 (Z.mul G.h11 u1)
    have assoc4 : Z.eq (Z.add (Z.add A0 (Z.add A1 B0)) B1) (Z.add (Z.add A0 A1) (Z.add B0 B1)) :=
      Z.eq_trans (Z.eq_add (Z.eq_symm (Z.add_assoc A0 A1 B0)) (Z.eq_refl B1))
        (Z.add_assoc (Z.add A0 A1) B0 B1)
    exact Z.eq_trans (Z.eq_add (Z.eq_add l0 p1) r0)
      (Z.eq_trans assoc4 (Z.eq_add (Z.eq_symm (Z.mul_add u0 (Z.mul G.h00 u0) (Z.mul G.h01 u1)))
                                   (Z.eq_symm (Z.mul_add u1 (Z.mul G.h01 u0) (Z.mul G.h11 u1)))))
  have hStat1 := obs_active_stationarity_zero G w0
  have hStat0 := obs_lagrange_multiplier_coord0 G w0
  have hZeroTerm : Z.eq (Z.mul u1 (Z.add (Z.mul G.h01 u0) (Z.mul G.h11 u1))) Z.zero :=
    Z.eq_trans (Z.eq_mul_left u1 hStat1) (Z.mul_zero u1)
  have hMainTerm : Z.eq (Z.mul u0 (Z.add (Z.mul G.h00 u0) (Z.mul G.h01 u1)))
      (Z.mul G.h11 (Z.mul (sym2Det G) (Z.sq w0))) := by
    have m1 := Z.eq_mul_left u0 hStat0
    have m2 : Z.eq (Z.mul (Z.neg (Z.mul G.h11 w0)) (Z.neg (Z.mul (sym2Det G) w0)))
        (Z.mul (Z.mul G.h11 w0) (Z.mul (sym2Det G) w0)) :=
      Z.neg_mul_neg (Z.mul G.h11 w0) (Z.mul (sym2Det G) w0)
    have m3 : Z.eq (Z.mul (Z.mul G.h11 w0) (Z.mul (sym2Det G) w0))
        (Z.mul G.h11 (Z.mul (sym2Det G) (Z.mul w0 w0))) := by
      have c1 := Z.mul_assoc G.h11 w0 (Z.mul (sym2Det G) w0)
      have c2 : Z.eq (Z.mul w0 (Z.mul (sym2Det G) w0)) (Z.mul (sym2Det G) (Z.mul w0 w0)) :=
        Z.eq_trans (Z.eq_symm (Z.mul_assoc w0 (sym2Det G) w0))
          (Z.eq_trans (Z.eq_mul_right w0 (Z.mul_comm w0 (sym2Det G)))
            (Z.mul_assoc (sym2Det G) w0 w0))
      exact Z.eq_trans c1 (Z.eq_mul_left G.h11 c2)
    exact Z.eq_trans m1 (Z.eq_trans m2 m3)
  exact Z.eq_trans hFactor (Z.eq_trans (Z.eq_add hMainTerm hZeroTerm) (Z.add_zero _))

/-- Orthogonal Completion-of-Squares Theorem for OBS Pruning:
    For ANY competing mask-valid perturbation `(-d_1 w_0, d_1 w_0_opt + eta)` where `eta` is any
    active-coordinate deviation, the cross term vanishes by stationarity and
    `sym2Quad G (-d_1 w_0) (h01 w_0 + eta) == d_1 * det(G) * w_0^2 + d_1 * eta^2`. -/
theorem obs_completion_of_squares_identity (G : Sym2) (w0 eta : Z) :
    Z.eq (sym2Quad G (obsScaledDelta0 G w0) (Z.add (obsScaledDelta1 G w0) eta))
         (Z.add (Z.mul G.h11 (Z.mul (sym2Det G) (Z.sq w0))) (Z.mul G.h11 (Z.sq eta))) := by
  have hShift := sym2Quad_shift_coord1 G (obsScaledDelta0 G w0) (obsScaledDelta1 G w0) eta
  have hCross0 : Z.eq (Z.mul (Z.mul Z.two eta)
      (Z.add (Z.mul G.h01 (obsScaledDelta0 G w0)) (Z.mul G.h11 (obsScaledDelta1 G w0)))) Z.zero :=
    Z.eq_trans (Z.eq_mul_left (Z.mul Z.two eta) (obs_active_stationarity_zero G w0))
      (Z.mul_zero _)
  exact Z.eq_trans hShift
    (Z.eq_trans (Z.eq_add (Z.eq_add (obs_scaled_quad_exact_formula G w0) (Z.eq_refl _)) hCross0)
      (Z.add_zero _))

/-- Global Unique Optimality of OBS: when `d_1 = G.h11 > 0`, any nonzero deviation `eta != 0`
    from the OBS active update strictly increases quadratic Hessian distortion. -/
theorem obs_global_unique_minimizer {G : Sym2} (hd1 : Z.lt Z.zero G.h11) (w0 eta : Z)
    (heta : ¬ Z.eq eta Z.zero) :
    Z.lt (sym2Quad G (obsScaledDelta0 G w0) (obsScaledDelta1 G w0))
         (sym2Quad G (obsScaledDelta0 G w0) (Z.add (obsScaledDelta1 G w0) eta)) := by
  have hPos : Z.lt Z.zero (Z.mul G.h11 (Z.sq eta)) :=
    Z.mul_pos hd1 (Z.sq_pos_of_ne_zero heta)
  have hBase := obs_scaled_quad_exact_formula G w0
  have hComp := obs_completion_of_squares_identity G w0 eta
  let B := Z.mul G.h11 (Z.mul (sym2Det G) (Z.sq w0))
  have hLt : Z.lt (Z.add B Z.zero) (Z.add B (Z.mul G.h11 (Z.sq eta))) :=
    Z.lt_add_of_le_of_lt (Z.le_refl B) hPos
  exact Z.lt_of_eq_left (Z.eq_trans hBase (Z.eq_symm (Z.add_zero B)))
    (Z.lt_of_eq_right hLt (Z.eq_symm hComp))

/-- Exact OBS vs Naive Magnitude-Zeroing Gap Identity:
    Setting `eta = -h01 * w0` recovers naive magnitude pruning `(-d_1 w_0, 0)` and proves
    `sym2Quad G (-d_1 w_0) 0 == d_1 * det(G) * w_0^2 + d_1 * (h01 * w_0)^2`. -/
theorem obs_vs_naive_exact_gap_identity (G : Sym2) (w0 : Z) :
    Z.eq (sym2Quad G (obsScaledDelta0 G w0) Z.zero)
         (Z.add (sym2Quad G (obsScaledDelta0 G w0) (obsScaledDelta1 G w0))
                (Z.mul G.h11 (Z.sq (Z.mul G.h01 w0)))) := by
  let u1 := obsScaledDelta1 G w0
  have hZero : Z.eq (Z.add u1 (Z.neg u1)) Z.zero := Z.add_neg_cancel u1
  have hQuadEq : Z.eq (sym2Quad G (obsScaledDelta0 G w0) Z.zero)
      (sym2Quad G (obsScaledDelta0 G w0) (Z.add u1 (Z.neg u1))) := by
    unfold sym2Quad Z.sq
    exact Z.eq_symm (Z.eq_add (Z.eq_add (Z.eq_refl _)
      (Z.eq_mul_left (Z.mul Z.two G.h01) (Z.eq_mul_left (obsScaledDelta0 G w0) hZero)))
      (Z.eq_mul_left G.h11 (Z.eq_mul hZero hZero)))
  have hNegSq : Z.eq (Z.sq (Z.neg u1)) (Z.sq u1) := Z.neg_mul_neg u1 u1
  exact Z.eq_trans hQuadEq
    (Z.eq_trans (obs_completion_of_squares_identity G w0 (Z.neg u1))
      (Z.eq_add (Z.eq_symm (obs_scaled_quad_exact_formula G w0))
                (Z.eq_mul_left G.h11 hNegSq)))

/-- Strict Hessian-Metric Contraction Theorem: whenever `d_1 > 0`, `h01 != 0`, and `w0 != 0`,
    OBS pruning achieves strictly smaller quadratic Hessian loss than naive zeroing. -/
theorem obs_strict_hessian_contraction {G : Sym2} (hd1 : Z.lt Z.zero G.h11)
    {w0 : Z} (hh01 : ¬ Z.eq G.h01 Z.zero) (hw0 : ¬ Z.eq w0 Z.zero) :
    Z.lt (sym2Quad G (obsScaledDelta0 G w0) (obsScaledDelta1 G w0))
         (sym2Quad G (obsScaledDelta0 G w0) Z.zero) := by
  have hProdNe : ¬ Z.eq (Z.mul G.h01 w0) Z.zero := by
    intro h0
    cases Z.mul_eq_zero_imp h0 with
    | inl h1 => exact hh01 h1
    | inr h2 => exact hw0 h2
  exact Z.lt_of_eq_right
    (obs_global_unique_minimizer hd1 w0 (Z.neg (obsScaledDelta1 G w0))
      (fun hneg0 => hProdNe (Z.eq_trans (Z.eq_symm (Z.neg_neg _))
        (Z.eq_trans (Z.eq_neg hneg0) (Z.eq_refl Z.zero)))))
    (by
      let u1 := obsScaledDelta1 G w0
      have hZero : Z.eq (Z.add u1 (Z.neg u1)) Z.zero := Z.add_neg_cancel u1
      unfold sym2Quad Z.sq
      exact Z.eq_add (Z.eq_add (Z.eq_refl _)
        (Z.eq_mul_left (Z.mul Z.two G.h01) (Z.eq_mul_left (obsScaledDelta0 G w0) hZero)))
        (Z.eq_mul_left G.h11 (Z.eq_mul hZero hZero)))

/-! ### Exact Rational `Q`-Level OBS Loss & Canonical `72/5 < 18` + Infinite Family Certificates -/

/-- Exact rational OBS quadratic loss `L_OBS(w0; G) = (det(G) * w0^2) / (2 * (d_1Pred + 1))`
    when `G.h11 = d_1Pred + 1 > 0`. -/
def obsLossQ (G : Sym2) (d1Pred : Nat) (w0 : Z) : Q :=
  ⟨Z.mul (sym2Det G) (Z.sq w0), 2 * d1Pred + 1⟩

/-- Exact rational naive pruning quadratic loss `L_naive(w0; G) = (G.h00 * w0^2) / 2`. -/
def naiveLossQ (G : Sym2) (w0 : Z) : Q :=
  ⟨Z.mul G.h00 (Z.sq w0), 1⟩

/-- Canonical `2 x 2` Wishart-regularized Hessian witness `H_a = [[4, 2], [2, 5]] = [[3, 2], [2, 4]] + 1 * I`. -/
def canonicalBaseH : Sym2 := ⟨Z.ofNat 3, Z.ofNat 2, Z.ofNat 4⟩
def canonicalHa : Sym2 := sym2AddRidge canonicalBaseH Z.one

/-- Canonical witness: `canonicalBaseH` is PSD, `det(H_a) = 16`, `L_OBS(3) = 72/5 < 18 = L_naive(3)`,
    and exact contraction ratio is `(72/5) / 18 = 4/5`. -/
theorem obs_canonical_witness_72_5_lt_18 :
    sym2IsPSD canonicalBaseH ∧
    Z.eq (sym2Det canonicalHa) (Z.ofNat 16) ∧
    Q.eq (obsLossQ canonicalHa 4 (Z.ofNat 3)) ⟨Z.ofNat 72, 4⟩ ∧
    Q.eq (naiveLossQ canonicalHa (Z.ofNat 3)) (Q.ofNat 18) ∧
    Q.lt (obsLossQ canonicalHa 4 (Z.ofNat 3)) (naiveLossQ canonicalHa (Z.ofNat 3)) := by
  refine ⟨⟨Z.le_of_leBool rfl, Z.le_of_leBool rfl, Z.le_of_leBool rfl⟩,
          Z.eq_of_eqBool rfl,
          Q.eq_of_eqBool rfl,
          Q.eq_of_eqBool rfl,
          Q.lt_of_ltBool rfl⟩

/-- Infinite rational family `H(k, a) = [[k^2 + a, k], [k, 1 + a]] = [k, 1]^T [k, 1] + a I` (`a = aPred + 1 > 0`):
    for EVERY nonzero `k != 0` and EVERY positive ridge `a = aPred + 1`, `H(k, a)` is strictly SPD and
    OBS strictly contracts quadratic pruning distortion on any `w0 != 0`! -/
def wishartParametricFamily (k : Z) (aPred : Nat) : Sym2 :=
  sym2AddRidge (rank1Wishart k Z.one) (Z.ofNat (aPred + 1))

theorem obs_infinite_parametric_family_contraction (k : Z) (aPred : Nat) (w0 : Z)
    (hk : ¬ Z.eq k Z.zero) (hw0 : ¬ Z.eq w0 Z.zero) :
    Z.lt Z.zero (sym2Det (wishartParametricFamily k aPred)) ∧
    Z.lt (sym2Quad (wishartParametricFamily k aPred)
                   (obsScaledDelta0 (wishartParametricFamily k aPred) w0)
                   (obsScaledDelta1 (wishartParametricFamily k aPred) w0))
         (sym2Quad (wishartParametricFamily k aPred)
                   (obsScaledDelta0 (wishartParametricFamily k aPred) w0) Z.zero) := by
  have hPSD : sym2IsPSD (rank1Wishart k Z.one) := wishart_rank1_is_psd k Z.one
  have ha : Z.lt Z.zero (Z.ofNat (aPred + 1)) := by
    change 0 + 0 < (aPred + 1) + 0
    exact Nat.zero_lt_succ aPred
  have hDet : Z.lt Z.zero (sym2Det (wishartParametricFamily k aPred)) :=
    wishart_reg_det_strict_pos hPSD ha
  have hd1 : Z.lt Z.zero (wishartParametricFamily k aPred).h11 :=
    wishart_reg_diag1_pos hPSD ha
  have hh01 : ¬ Z.eq (wishartParametricFamily k aPred).h01 Z.zero := by
    intro h0
    have hk1 : Z.eq (Z.mul k Z.one) k := Z.mul_one k
    exact hk (Z.eq_trans (Z.eq_symm hk1) h0)
  exact ⟨hDet, obs_strict_hessian_contraction hd1 hh01 hw0⟩

/-! ## Section 6: Braided 1:2 N:M Sparsity Cone x Uncoupled LoRA Destructive Interference -/

/-- 1:2 N:M structured sparsity cone over `Q^2`: at least one of the two coordinates vanishes. -/
def inNM12ConeQ (v0 v1 : Q) : Prop := Q.eq v0 Q.zero ∨ Q.eq v1 Q.zero

/-- `M_{1:2}` is an invariant cone: scaling any `(v0, v1) in M_{1:2}` by any `s in Q` stays in `M_{1:2}`. -/
theorem nm12_cone_scale_invariant (s v0 v1 : Q) (h : inNM12ConeQ v0 v1) :
    inNM12ConeQ (Q.mul s v0) (Q.mul s v1) := by
  cases h with
  | inl hv0 =>
    apply Or.inl
    unfold Q.eq Q.mul Q.zero Q.den at *
    have h0 : Z.eq v0.num Z.zero :=
      Z.eq_trans (Z.eq_symm (Z.mul_one v0.num))
        (Z.eq_trans hv0 (Z.zero_mul _))
    exact Z.eq_trans (Z.eq_mul_right (Z.ofNat 1) (Z.eq_mul_left s.num h0))
      (Z.eq_trans (Z.eq_mul_right (Z.ofNat 1) (Z.mul_zero s.num))
        (Z.eq_trans (Z.zero_mul (Z.ofNat 1)) (Z.eq_symm (Z.zero_mul _))))
  | inr hv1 =>
    apply Or.inr
    unfold Q.eq Q.mul Q.zero Q.den at *
    have h0 : Z.eq v1.num Z.zero :=
      Z.eq_trans (Z.eq_symm (Z.mul_one v1.num))
        (Z.eq_trans hv1 (Z.zero_mul _))
    exact Z.eq_trans (Z.eq_mul_right (Z.ofNat 1) (Z.eq_mul_left s.num h0))
      (Z.eq_trans (Z.eq_mul_right (Z.ofNat 1) (Z.mul_zero s.num))
        (Z.eq_trans (Z.zero_mul (Z.ofNat 1)) (Z.eq_symm (Z.zero_mul _))))

/-- `M_{1:2}` is NOT a linear subspace: `(0, y) + (x, 0) = (x, y)` exits `M_{1:2}` whenever `x != 0, y != 0`. -/
theorem nm12_not_additive_subspace {x y : Q} (hx : ¬ Q.eq x Q.zero) (hy : ¬ Q.eq y Q.zero) :
    inNM12ConeQ Q.zero y ∧ inNM12ConeQ x Q.zero ∧
    ¬ inNM12ConeQ (Q.add Q.zero x) (Q.add y Q.zero) := by
  refine ⟨Or.inl (Q.eq_refl Q.zero), Or.inr (Q.eq_refl Q.zero), ?_⟩
  intro hsum
  cases hsum with
  | inl h0 =>
    unfold Q.eq Q.add Q.zero Q.den at h0
    have hnum : Z.eq (Z.add (Z.mul Z.zero x.den) (Z.mul x.num (Z.ofNat 1))) x.num :=
      Z.eq_trans (Z.eq_add (Z.zero_mul x.den) (Z.mul_one x.num)) (Z.zero_add x.num)
    have h1 : Z.eq x.num Z.zero :=
      Z.eq_trans (Z.eq_symm (Z.mul_one x.num))
        (Z.eq_trans (Z.eq_mul_right (Z.ofNat 1) (Z.eq_symm hnum))
          (Z.eq_trans h0 (Z.zero_mul _)))
    apply hx
    unfold Q.eq Q.zero Q.den
    exact Z.eq_trans (Z.eq_mul_right (Z.ofNat 1) h1)
      (Z.eq_trans (Z.zero_mul _) (Z.eq_symm (Z.zero_mul x.den)))
  | inr h1 =>
    unfold Q.eq Q.add Q.zero Q.den at h1
    have hnum : Z.eq (Z.add (Z.mul y.num (Z.ofNat 1)) (Z.mul Z.zero y.den)) y.num :=
      Z.eq_trans (Z.eq_add (Z.mul_one y.num) (Z.zero_mul y.den)) (Z.add_zero y.num)
    have hy0 : Z.eq y.num Z.zero :=
      Z.eq_trans (Z.eq_symm (Z.mul_one y.num))
        (Z.eq_trans (Z.eq_mul_right (Z.ofNat 1) (Z.eq_symm hnum))
          (Z.eq_trans h1 (Z.zero_mul _)))
    apply hy
    unfold Q.eq Q.zero Q.den
    exact Z.eq_trans (Z.eq_mul_right (Z.ofNat 1) hy0)
      (Z.eq_trans (Z.zero_mul _) (Z.eq_symm (Z.zero_mul y.den)))

/-- Sym2 quadratic value under pruned-coordinate remasking shift `u0 -> u0 + r0` (with `r1 = 0`):
    `sym2Quad G (u0 + r0) u1 == sym2Quad G u0 u1 + G.h00 * r0^2 + 2 * r0 * (G.h00 * u0 + G.h01 * u1)`. -/
theorem sym2Quad_shift_coord0 (G : Sym2) (u0 u1 r0 : Z) :
    Z.eq (sym2Quad G (Z.add u0 r0) u1)
         (Z.add (Z.add (sym2Quad G u0 u1) (Z.mul G.h00 (Z.sq r0)))
                (Z.mul (Z.mul Z.two r0) (Z.add (Z.mul G.h00 u0) (Z.mul G.h01 u1)))) := by
  let Gt : Sym2 := ⟨G.h11, G.h01, G.h00⟩
  have hSwap : ∀ (a b : Z), Z.eq (sym2Quad G a b) (sym2Quad Gt b a) := by
    intro a b
    unfold sym2Quad Z.sq
    have mid : Z.eq (Z.mul (Z.mul Z.two G.h01) (Z.mul a b))
        (Z.mul (Z.mul Z.two G.h01) (Z.mul b a)) :=
      Z.eq_mul_left (Z.mul Z.two G.h01) (Z.mul_comm a b)
    let X := Z.mul G.h00 (Z.mul a a)
    let M := Z.mul (Z.mul Z.two G.h01) (Z.mul b a)
    let Y := Z.mul G.h11 (Z.mul b b)
    have rearr : Z.eq (Z.add (Z.add X M) Y) (Z.add (Z.add Y M) X) :=
      Z.eq_trans (Z.add_comm (Z.add X M) Y)
        (Z.eq_trans (Z.eq_symm (Z.add_assoc Y X M))
          (Z.eq_trans (Z.eq_add (Z.add_comm Y X) (Z.eq_refl M))
            (Z.eq_trans (Z.add_assoc X Y M)
              (Z.add_comm X (Z.add Y M)))))
    exact Z.eq_trans (Z.eq_add (Z.eq_add (Z.eq_refl X) mid) (Z.eq_refl Y)) rearr
  exact Z.eq_trans (hSwap (Z.add u0 r0) u1)
    (Z.eq_trans (sym2Quad_shift_coord1 Gt u1 u0 r0)
      (Z.eq_add (Z.eq_add (Z.eq_symm (hSwap u0 u1)) (Z.eq_refl _))
        (Z.eq_mul_left (Z.mul Z.two r0) (Z.add_comm (Z.mul G.h01 u1) (Z.mul G.h00 u0)))))

/-- Exact Braided Destructive-Interference Identity (`d_1`-scaled total perturbation
    `delta_tot = delta_OBS(w0) + e_remask(Delta0)` where `e_remask = (-Delta0, 0)`):
    `sym2Quad G (-d_1 w_0 - d_1 Delta_0) (h01 w_0)
      == d_1 * det(G) * w_0^2 + G.h00 * (d_1 * Delta_0)^2 + 2 * d_1 * det(G) * w_0 * Delta_0`!
    Notice the Lagrangian cross-term `2 * d_1 * det(G) * w_0 * Delta_0`! -/
theorem braided_obs_lora_remask_decomposition (G : Sym2) (w0 delta0 : Z) :
    Z.eq (sym2Quad G (Z.add (obsScaledDelta0 G w0) (Z.neg (Z.mul G.h11 delta0)))
                     (obsScaledDelta1 G w0))
         (Z.add (Z.add (sym2Quad G (obsScaledDelta0 G w0) (obsScaledDelta1 G w0))
                       (Z.mul G.h00 (Z.sq (Z.mul G.h11 delta0))))
                (Z.mul (Z.mul Z.two G.h11) (Z.mul (sym2Det G) (Z.mul w0 delta0)))) := by
  let r0 := Z.neg (Z.mul G.h11 delta0)
  have hShift := sym2Quad_shift_coord0 G (obsScaledDelta0 G w0) (obsScaledDelta1 G w0) r0
  have hRemSq : Z.eq (Z.sq r0) (Z.sq (Z.mul G.h11 delta0)) := Z.neg_mul_neg _ _
  have hCross : Z.eq (Z.mul (Z.mul Z.two r0)
      (Z.add (Z.mul G.h00 (obsScaledDelta0 G w0)) (Z.mul G.h01 (obsScaledDelta1 G w0))))
      (Z.mul (Z.mul Z.two G.h11) (Z.mul (sym2Det G) (Z.mul w0 delta0))) := by
    have c1 := Z.eq_mul_left (Z.mul Z.two r0) (obs_lagrange_multiplier_coord0 G w0)
    have c2 : Z.eq (Z.mul (Z.mul Z.two (Z.neg (Z.mul G.h11 delta0))) (Z.neg (Z.mul (sym2Det G) w0)))
        (Z.mul (Z.mul Z.two (Z.mul G.h11 delta0)) (Z.mul (sym2Det G) w0)) :=
      Z.eq_trans (Z.eq_mul_right _ (Z.mul_neg_right Z.two (Z.mul G.h11 delta0)))
        (Z.neg_mul_neg (Z.mul Z.two (Z.mul G.h11 delta0)) (Z.mul (sym2Det G) w0))
    have c3 : Z.eq (Z.mul (Z.mul Z.two (Z.mul G.h11 delta0)) (Z.mul (sym2Det G) w0))
        (Z.mul (Z.mul Z.two G.h11) (Z.mul (sym2Det G) (Z.mul w0 delta0))) := by
      have p1 : Z.eq (Z.mul Z.two (Z.mul G.h11 delta0)) (Z.mul (Z.mul Z.two G.h11) delta0) :=
        Z.eq_symm (Z.mul_assoc Z.two G.h11 delta0)
      have p2 : Z.eq (Z.mul delta0 (Z.mul (sym2Det G) w0)) (Z.mul (sym2Det G) (Z.mul w0 delta0)) :=
        Z.eq_trans (Z.mul_comm delta0 (Z.mul (sym2Det G) w0))
          (Z.mul_assoc (sym2Det G) w0 delta0)
      exact Z.eq_trans (Z.eq_mul_right _ p1)
        (Z.eq_trans (Z.mul_assoc (Z.mul Z.two G.h11) delta0 (Z.mul (sym2Det G) w0))
          (Z.eq_mul_left (Z.mul Z.two G.h11) p2))
    exact Z.eq_trans c1 (Z.eq_trans c2 c3)
  exact Z.eq_trans hShift
    (Z.eq_add (Z.eq_add (Z.eq_refl _) (Z.eq_mul_left G.h00 hRemSq)) hCross)

/-- Super-Additive Destructive Interference Theorem:
    Whenever `G = H + a I` (`H` PSD, `a > 0`) and `w_0 * Delta_0 > 0`, naive post-LoRA 1:2 N:M
    hardware remasking incurs strictly MORE distortion than the sum of OBS loss and standalone
    remasking loss (`L_tot > L_OBS + L_remask > L_OBS`). -/
theorem braided_superadditive_destructive_interference {H : Sym2} {a w0 delta0 : Z}
    (hPSD : sym2IsPSD H) (ha : Z.lt Z.zero a) (hAlign : Z.lt Z.zero (Z.mul w0 delta0)) :
    let G := sym2AddRidge H a
    Z.lt (Z.add (sym2Quad G (obsScaledDelta0 G w0) (obsScaledDelta1 G w0))
                (Z.mul G.h00 (Z.sq (Z.mul G.h11 delta0))))
         (sym2Quad G (Z.add (obsScaledDelta0 G w0) (Z.neg (Z.mul G.h11 delta0)))
                     (obsScaledDelta1 G w0)) := by
  intro G
  have hd1 : Z.lt Z.zero G.h11 := wishart_reg_diag1_pos hPSD ha
  have hDet : Z.lt Z.zero (sym2Det G) := wishart_reg_det_strict_pos hPSD ha
  have hTwo : Z.lt Z.zero Z.two := Z.lt_of_ltBool rfl
  have hCrossPos : Z.lt Z.zero
      (Z.mul (Z.mul Z.two G.h11) (Z.mul (sym2Det G) (Z.mul w0 delta0))) :=
    Z.mul_pos (Z.mul_pos hTwo hd1) (Z.mul_pos hDet hAlign)
  let Base := Z.add (sym2Quad G (obsScaledDelta0 G w0) (obsScaledDelta1 G w0))
                    (Z.mul G.h00 (Z.sq (Z.mul G.h11 delta0)))
  have hLt : Z.lt (Z.add Base Z.zero)
      (Z.add Base (Z.mul (Z.mul Z.two G.h11) (Z.mul (sym2Det G) (Z.mul w0 delta0)))) :=
    Z.lt_add_of_le_of_lt (Z.le_refl Base) hCrossPos
  exact Z.lt_of_eq_left (Z.eq_symm (Z.add_zero Base))
    (Z.lt_of_eq_right hLt (Z.eq_symm (braided_obs_lora_remask_decomposition G w0 delta0)))

/-- Joint Pre-Merge OBS Repair Theorem (`OBS(w + Delta)` vs Naive `OBS(w) + Delta + Remask`):
    Applying OBS AFTER merging `(w0 + Delta0, w1 + Delta1)` shifts the active coordinate by
    `h01 * (w0 + Delta0)` instead of `h01 * w0` (deviation `eta = -h01 * Delta0`), saving exact
    positive Hessian distortion `d_1 * (h01 * Delta0)^2 > 0` whenever `h01 != 0, Delta0 != 0`! -/
theorem joint_premerge_obs_beats_naive_post_remask (G : Sym2) (w0 delta0 : Z) :
    Z.eq (sym2Quad G (Z.add (obsScaledDelta0 G w0) (Z.neg (Z.mul G.h11 delta0)))
                     (obsScaledDelta1 G w0))
         (Z.add (sym2Quad G (obsScaledDelta0 G (Z.add w0 delta0))
                            (obsScaledDelta1 G (Z.add w0 delta0)))
                (Z.mul G.h11 (Z.sq (Z.mul G.h01 delta0)))) := by
  have h0 : Z.eq (Z.add (obsScaledDelta0 G w0) (Z.neg (Z.mul G.h11 delta0)))
                 (obsScaledDelta0 G (Z.add w0 delta0)) := by
    unfold obsScaledDelta0
    exact Z.eq_trans (Z.eq_symm (Z.neg_add (Z.mul G.h11 w0) (Z.mul G.h11 delta0)))
      (Z.eq_neg (Z.eq_symm (Z.mul_add G.h11 w0 delta0)))
  have h1 : Z.eq (obsScaledDelta1 G w0)
      (Z.add (obsScaledDelta1 G (Z.add w0 delta0)) (Z.neg (Z.mul G.h01 delta0))) := by
    unfold obsScaledDelta1
    exact Z.eq_trans (Z.eq_symm (Z.add_sub_cancel (Z.mul G.h01 w0) (Z.mul G.h01 delta0)))
      (Z.eq_add (Z.eq_symm (Z.mul_add G.h01 w0 delta0)) (Z.eq_refl _))
  have hQuadEq : Z.eq (sym2Quad G (Z.add (obsScaledDelta0 G w0) (Z.neg (Z.mul G.h11 delta0)))
                                  (obsScaledDelta1 G w0))
      (sym2Quad G (obsScaledDelta0 G (Z.add w0 delta0))
                  (Z.add (obsScaledDelta1 G (Z.add w0 delta0)) (Z.neg (Z.mul G.h01 delta0)))) := by
    unfold sym2Quad Z.sq
    exact Z.eq_add (Z.eq_add (Z.eq_mul_left G.h00 (Z.eq_mul h0 h0))
      (Z.eq_mul_left (Z.mul Z.two G.h01) (Z.eq_mul h0 h1)))
      (Z.eq_mul_left G.h11 (Z.eq_mul h1 h1))
  have hComp := obs_completion_of_squares_identity G (Z.add w0 delta0) (Z.neg (Z.mul G.h01 delta0))
  have hNegSq : Z.eq (Z.sq (Z.neg (Z.mul G.h01 delta0))) (Z.sq (Z.mul G.h01 delta0)) :=
    Z.neg_mul_neg _ _
  exact Z.eq_trans hQuadEq
    (Z.eq_trans hComp (Z.eq_add (Z.eq_symm (obs_scaled_quad_exact_formula G (Z.add w0 delta0)))
                                (Z.eq_mul_left G.h11 hNegSq)))

/-- Tangent-cone-aligned LoRA (`Delta_0 = 0`) incurs zero remasking error and preserves exact
    OBS distortion `L_OBS(w0)` identically. -/
theorem tangent_cone_lora_zero_remask_loss (G : Sym2) (w0 : Z) :
    Z.eq (sym2Quad G (Z.add (obsScaledDelta0 G w0) (Z.neg (Z.mul G.h11 Z.zero)))
                     (obsScaledDelta1 G w0))
         (sym2Quad G (obsScaledDelta0 G w0) (obsScaledDelta1 G w0)) := by
  have h0 : Z.eq (Z.add (obsScaledDelta0 G w0) (Z.neg (Z.mul G.h11 Z.zero)))
                 (obsScaledDelta0 G w0) :=
    Z.eq_trans (Z.eq_add (Z.eq_refl _) (Z.eq_trans (Z.eq_neg (Z.mul_zero G.h11)) (Z.eq_refl Z.zero)))
      (Z.add_zero _)
  unfold sym2Quad Z.sq
  exact Z.eq_add (Z.eq_add (Z.eq_mul_left G.h00 (Z.eq_mul h0 h0))
    (Z.eq_mul_left (Z.mul Z.two G.h01) (Z.eq_mul_right _ h0))) (Z.eq_refl _)

/-- Canonical Remask & Braided Total Distortion Witness:
    On `canonicalHa = [[4, 2], [2, 5]]`, `w = (3, 1)`, `Delta = (1, 2)`:
    - standalone remasking loss `L_remask = 2 > 0`,
    - braided naive total loss `L_tot = 26 = 72/5 + 2 + 48/5 > 82/5 > 72/5`,
    - joint pre-merged `OBS(w + Delta)` loss `128/5 = 25.6 < 26 = 130/5` (saving `2/5 = h01^2 Delta0^2 / (2 d_1)`). -/
theorem braided_lora_nm_witness_di_eq_2_and_tot_26 :
    Q.eq (naiveLossQ canonicalHa Z.one) (Q.ofNat 2) ∧
    Q.eq ⟨sym2Quad canonicalHa
            (Z.add (obsScaledDelta0 canonicalHa (Z.ofNat 3))
                   (Z.neg (Z.mul canonicalHa.h11 Z.one)))
            (obsScaledDelta1 canonicalHa (Z.ofNat 3)), 49⟩
         (Q.ofNat 26) ∧
    Q.eq (obsLossQ canonicalHa 4 (Z.ofNat 4)) ⟨Z.ofNat 128, 4⟩ ∧
    Q.lt (obsLossQ canonicalHa 4 (Z.ofNat 4)) (Q.ofNat 26) := by
  exact ⟨Q.eq_of_eqBool rfl, Q.eq_of_eqBool rfl, Q.eq_of_eqBool rfl, Q.lt_of_ltBool rfl⟩

/-! ## Section 7: RMSNorm Projective Scale Invariance, Uncalibrated Residual Drift, & Invariant-Cone Cure -/

/-- Exact RMSNorm radial projection of `x = (x0, x1) in Z^2` at positive rational norm `r = rPred + 1`:
    `(x0 / (rPred + 1), x1 / (rPred + 1))`. -/
def rmsProjCoord (xi : Z) (rPred : Nat) : Q := ⟨xi, rPred⟩

/-- Scaling input `x` by `s = sPred + 1 > 0` scales its Euclidean/RMS norm by `s`, leaving
    the normalized vector `(s * x) / (s * r) == x / r` identically invariant (`0` defect!). -/
theorem rmsnorm_radial_scale_invariance (x0 x1 : Z) (rPred sPred : Nat) :
    Q.eq ⟨Z.mul (Z.ofNat (sPred + 1)) x0, (sPred + 1) * (rPred + 1) - 1⟩ (rmsProjCoord x0 rPred) ∧
    Q.eq ⟨Z.mul (Z.ofNat (sPred + 1)) x1, (sPred + 1) * (rPred + 1) - 1⟩ (rmsProjCoord x1 rPred) := by
  have hDen : (sPred + 1) * (rPred + 1) - 1 = Q.mulDenPred sPred rPred := by
    rw [← Q.mulDenPred_succ sPred rPred]
    rfl
  rw [hDen]
  exact ⟨Q.projective_scale_invariance x0 rPred sPred,
         Q.projective_scale_invariance x1 rPred sPred⟩

/-- Squared Euclidean residual drift between uncoupled pre-norm scaling `(s * x + u)` and
    homogeneously scaled `s * (x + u)` equals `(1 - s)^2 * (u0^2 + u1^2)` identically! -/
def residualDriftVec0 (s x0 u0 : Z) : Z :=
  Z.sub (Z.add (Z.mul s x0) u0) (Z.mul s (Z.add x0 u0))

theorem residual_drift_coord_simplification (s xi ui : Z) :
    Z.eq (residualDriftVec0 s xi ui) (Z.mul (Z.sub Z.one s) ui) := by
  unfold residualDriftVec0
  have h1 : Z.eq (Z.sub (Z.add (Z.mul s xi) ui) (Z.add (Z.mul s xi) (Z.mul s ui)))
      (Z.sub ui (Z.mul s ui)) := by
    let A := Z.mul s xi
    let B := ui
    let C := Z.mul s ui
    exact Z.eq_trans (Z.add4_swap A B (Z.neg A) (Z.neg C))
      (Z.eq_trans (Z.eq_add (Z.add_neg_cancel A) (Z.eq_refl _)) (Z.zero_add _))
  have h2 : Z.eq (Z.mul (Z.sub Z.one s) ui) (Z.sub ui (Z.mul s ui)) :=
    Z.eq_trans (Z.sub_mul Z.one s ui) (Z.eq_sub (Z.one_mul ui) (Z.eq_refl _))
  exact Z.eq_trans (Z.eq_sub (Z.eq_refl _) (Z.mul_add s xi ui))
    (Z.eq_trans h1 (Z.eq_symm h2))

theorem rmsnorm_uncalibrated_residual_drift_formula (s x0 x1 u0 u1 : Z) :
    Z.eq (Z.add (Z.sq (residualDriftVec0 s x0 u0)) (Z.sq (residualDriftVec0 s x1 u1)))
         (Z.mul (Z.sq (Z.sub Z.one s)) (Z.add (Z.sq u0) (Z.sq u1))) := by
  have c0 := residual_drift_coord_simplification s x0 u0
  have c1 := residual_drift_coord_simplification s x1 u1
  let k := Z.sub Z.one s
  have sq_prod : ∀ (a b : Z), Z.eq (Z.sq (Z.mul a b)) (Z.mul (Z.sq a) (Z.sq b)) := by
    intro a b
    unfold Z.sq
    exact Z.eq_trans (Z.mul_assoc a b (Z.mul a b))
      (Z.eq_trans (Z.eq_mul_left a (Z.eq_trans (Z.eq_symm (Z.mul_assoc b a b))
        (Z.eq_trans (Z.eq_mul_right b (Z.mul_comm b a)) (Z.mul_assoc a b b))))
        (Z.eq_symm (Z.mul_assoc a a (Z.mul b b))))
  have s0 : Z.eq (Z.sq (residualDriftVec0 s x0 u0)) (Z.mul (Z.sq k) (Z.sq u0)) :=
    Z.eq_trans (Z.eq_mul c0 c0) (sq_prod k u0)
  have s1 : Z.eq (Z.sq (residualDriftVec0 s x1 u1)) (Z.mul (Z.sq k) (Z.sq u1)) :=
    Z.eq_trans (Z.eq_mul c1 c1) (sq_prod k u1)
  exact Z.eq_trans (Z.eq_add s0 s1) (Z.eq_symm (Z.mul_add (Z.sq k) (Z.sq u0) (Z.sq u1)))

/-- Uncalibrated RMSNorm residual drift is strictly positive whenever `s != 1` and `u0 != 0`. -/
theorem rmsnorm_uncalibrated_residual_drift_strict_pos {s : Z} (hs : ¬ Z.eq s Z.one)
    (x0 x1 : Z) {u0 : Z} (hu0 : ¬ Z.eq u0 Z.zero) (u1 : Z) :
    Z.lt Z.zero (Z.add (Z.sq (residualDriftVec0 s x0 u0)) (Z.sq (residualDriftVec0 s x1 u1))) := by
  have h1ms : ¬ Z.eq (Z.sub Z.one s) Z.zero := by
    intro h0
    have hadd := Z.eq_add h0 (Z.eq_refl s)
    have h1eqs : Z.eq Z.one s :=
      Z.eq_trans (Z.eq_symm (Z.sub_add_cancel Z.one s)) (Z.eq_trans hadd (Z.zero_add s))
    exact hs (Z.eq_symm h1eqs)
  have hkPos : Z.lt Z.zero (Z.sq (Z.sub Z.one s)) := Z.sq_pos_of_ne_zero h1ms
  have huPos : Z.lt Z.zero (Z.add (Z.sq u0) (Z.sq u1)) :=
    Z.lt_of_eq_left (Z.eq_symm (Z.add_zero Z.zero))
      (Z.lt_add_of_lt_of_le (Z.sq_pos_of_ne_zero hu0) (Z.sq_nonneg u1))
  exact Z.lt_of_eq_right (Z.mul_pos hkPos huPos)
    (Z.eq_symm (rmsnorm_uncalibrated_residual_drift_formula s x0 x1 u0 u1))

/-- Canonical RMSNorm Witness (`x = (3, 4)`, `||x|| = 5`, `s = 2`, `u = (1, -1)`):
    `(2 x) / 10 == x / 5` (`0` radial defect) whilst uncalibrated residual drift squared equals `2 > 0`. -/
theorem rmsnorm_canonical_witness_drift_eq_2 :
    Q.eq ⟨Z.ofNat 6, 9⟩ ⟨Z.ofNat 3, 4⟩ ∧
    Q.eq ⟨Z.ofNat 8, 9⟩ ⟨Z.ofNat 4, 4⟩ ∧
    Z.eq (Z.add (Z.sq (residualDriftVec0 (Z.ofNat 2) (Z.ofNat 3) Z.one))
                (Z.sq (residualDriftVec0 (Z.ofNat 2) (Z.ofNat 4) (Z.negOfNat 1))))
         (Z.ofNat 2) := by
  exact ⟨Q.eq_of_eqBool rfl, Q.eq_of_eqBool rfl, Z.eq_of_eqBool rfl⟩

/-- Invariant-Cone Weight Rescaling + RMSNorm Gain-Coupled Repair Theorem:
    Given any 1:2 N:M sparse row `(w0, w1) in M_{1:2}`, positive cone scale `s = sPred + 1 > 0`,
    RMSNorm gain `gamma`, normalized input `(z0 / r, z1 / r)`, and skip residual `u`:
    rescaling the sparse weight inside the invariant cone `W' = s^{-1} * W` and absorbing `s`
    into the RMSNorm output gain `gamma' = s * gamma`:
    1. Preserves exact 1:2 N:M hardware sparsity (`W' in M_{1:2}`), AND
    2. Produces the exact unperturbed pre-residual + skip output (`0` scale drift for all `z, r, u`)! -/
theorem invariant_cone_gain_coupled_exact_cancellation
    (w0 w1 gamma z0 z1 u : Q) (sPred : Nat) (hMask : inNM12ConeQ w0 w1) :
    let sInv : Q := ⟨Z.one, sPred⟩
    let sPos : Q := ⟨Z.ofNat (sPred + 1), 0⟩
    let w0' := Q.mul sInv w0
    let w1' := Q.mul sInv w1
    let gamma' := Q.mul sPos gamma
    inNM12ConeQ w0' w1' ∧
    Q.eq (Q.add (Q.add (Q.mul w0' (Q.mul gamma' z0)) (Q.mul w1' (Q.mul gamma' z1))) u)
         (Q.add (Q.add (Q.mul w0 (Q.mul gamma z0)) (Q.mul w1 (Q.mul gamma z1))) u) := by
  intro sInv sPos w0' w1' gamma'
  have hCone : inNM12ConeQ w0' w1' := nm12_cone_scale_invariant sInv w0 w1 hMask
  have hCancelTerm : ∀ (wi zi : Q),
      Q.eq (Q.mul (Q.mul sInv wi) (Q.mul (Q.mul sPos gamma) zi))
           (Q.mul wi (Q.mul gamma zi)) := by
    intro wi zi
    unfold Q.eq Q.mul Q.den sInv sPos
    let S := Z.ofNat (sPred + 1)
    have hNumL : Z.eq (Z.mul (Z.mul Z.one wi.num) (Z.mul (Z.mul S gamma.num) zi.num))
        (Z.mul S (Z.mul wi.num (Z.mul gamma.num zi.num))) :=
      Z.eq_trans (Z.eq_mul (Z.one_mul wi.num) (Z.mul_assoc S gamma.num zi.num))
        (Z.eq_trans (Z.eq_symm (Z.mul_assoc wi.num S (Z.mul gamma.num zi.num)))
          (Z.eq_trans (Z.eq_mul_right _ (Z.mul_comm wi.num S))
            (Z.mul_assoc S wi.num (Z.mul gamma.num zi.num))))
    have hDenNat :
        Q.mulDenPred (Q.mulDenPred sPred wi.denPred) (Q.mulDenPred (Q.mulDenPred 0 gamma.denPred) zi.denPred) + 1
        = (sPred + 1) * (Q.mulDenPred wi.denPred (Q.mulDenPred gamma.denPred zi.denPred) + 1) := by
      have z0 : Q.mulDenPred 0 gamma.denPred = gamma.denPred := by
        unfold Q.mulDenPred
        rw [Nat.zero_mul, Nat.zero_add]
      rw [z0,
          Q.mulDenPred_succ (Q.mulDenPred sPred wi.denPred) (Q.mulDenPred gamma.denPred zi.denPred),
          Q.mulDenPred_succ sPred wi.denPred,
          Q.mulDenPred_succ wi.denPred (Q.mulDenPred gamma.denPred zi.denPred)]
      exact nat_mul_assoc_local (sPred + 1) (wi.denPred + 1) (Q.mulDenPred gamma.denPred zi.denPred + 1)
    let D0 := Q.mulDenPred wi.denPred (Q.mulDenPred gamma.denPred zi.denPred) + 1
    let N0 := Z.mul wi.num (Z.mul gamma.num zi.num)
    have hDenZ : Z.eq (Z.ofNat (Q.mulDenPred (Q.mulDenPred sPred wi.denPred)
                                  (Q.mulDenPred (Q.mulDenPred 0 gamma.denPred) zi.denPred) + 1))
                      (Z.mul S (Z.ofNat D0)) := by
      rw [hDenNat]
      exact Z.ofNat_mul (sPred + 1) D0
    have hL : Z.eq (Z.mul (Z.mul (Z.mul Z.one wi.num) (Z.mul (Z.mul S gamma.num) zi.num)) (Z.ofNat D0))
        (Z.mul S (Z.mul N0 (Z.ofNat D0))) :=
      Z.eq_trans (Z.eq_mul_right (Z.ofNat D0) hNumL) (Z.mul_assoc S N0 (Z.ofNat D0))
    have hR : Z.eq (Z.mul N0 (Z.ofNat (Q.mulDenPred (Q.mulDenPred sPred wi.denPred)
                                        (Q.mulDenPred (Q.mulDenPred 0 gamma.denPred) zi.denPred) + 1)))
        (Z.mul S (Z.mul N0 (Z.ofNat D0))) :=
      Z.eq_trans (Z.eq_mul_left N0 hDenZ)
        (Z.eq_trans (Z.eq_symm (Z.mul_assoc N0 S (Z.ofNat D0)))
          (Z.eq_trans (Z.eq_mul_right (Z.ofNat D0) (Z.mul_comm N0 S))
            (Z.mul_assoc S N0 (Z.ofNat D0))))
    exact Z.eq_trans hL (Z.eq_symm hR)
  exact ⟨hCone, Q.eq_add (Q.eq_add (hCancelTerm w0 z0) (hCancelTerm w1 z1)) (Q.eq_refl u)⟩

/-- End-to-End Master Braided OBS x 1:2 N:M x LoRA x RMSNorm Interference & Cure Theorem:
    Combines (1) Wishart-OBS non-degeneracy & strict contraction (`72/5 < 18`),
    (2) super-additive naive LoRA + 1:2 N:M remasking destructive interference (`DI = 2`, `tot = 26`),
    (3) uncalibrated RMSNorm residual drift (`2 > 0`), and
    (4) exact zero-drift invariant-cone norm-coupled cancellation preserving 1:2 N:M support. -/
theorem master_braided_obs_nm_rmsnorm_theorem :
    Z.lt Z.zero (sym2Det canonicalHa) ∧
    Q.lt (obsLossQ canonicalHa 4 (Z.ofNat 3)) (naiveLossQ canonicalHa (Z.ofNat 3)) ∧
    Q.eq (naiveLossQ canonicalHa Z.one) (Q.ofNat 2) ∧
    Z.eq (Z.add (Z.sq (residualDriftVec0 (Z.ofNat 2) (Z.ofNat 3) Z.one))
                (Z.sq (residualDriftVec0 (Z.ofNat 2) (Z.ofNat 4) (Z.negOfNat 1))))
         (Z.ofNat 2) ∧
    (∀ (w0 w1 gamma z0 z1 u : Q) (sPred : Nat), inNM12ConeQ w0 w1 →
      inNM12ConeQ (Q.mul ⟨Z.one, sPred⟩ w0) (Q.mul ⟨Z.one, sPred⟩ w1) ∧
      Q.eq (Q.add (Q.add (Q.mul (Q.mul ⟨Z.one, sPred⟩ w0) (Q.mul ⟨Z.ofNat (sPred + 1), 0⟩ (Q.mul gamma z0)))
                         (Q.mul (Q.mul ⟨Z.one, sPred⟩ w1) (Q.mul ⟨Z.ofNat (sPred + 1), 0⟩ (Q.mul gamma z1)))) u)
           (Q.add (Q.add (Q.mul w0 (Q.mul gamma z0)) (Q.mul w1 (Q.mul gamma z1))) u)) := by
  refine ⟨Z.lt_of_ltBool rfl, Q.lt_of_ltBool rfl, Q.eq_of_eqBool rfl, Z.eq_of_eqBool rfl, ?_⟩
  intro w0 w1 gamma z0 z1 u sPred hMask
  have hCure := invariant_cone_gain_coupled_exact_cancellation w0 w1 gamma z0 z1 u sPred hMask
  refine ⟨hCure.1, ?_⟩
  let sInv : Q := ⟨Z.one, sPred⟩
  let sPos : Q := ⟨Z.ofNat (sPred + 1), 0⟩
  have stepL : Q.eq
      (Q.add (Q.add (Q.mul (Q.mul sInv w0) (Q.mul sPos (Q.mul gamma z0)))
                    (Q.mul (Q.mul sInv w1) (Q.mul sPos (Q.mul gamma z1)))) u)
      (Q.add (Q.add (Q.mul (Q.mul sInv w0) (Q.mul (Q.mul sPos gamma) z0))
                    (Q.mul (Q.mul sInv w1) (Q.mul (Q.mul sPos gamma) z1))) u) :=
    Q.eq_add (Q.eq_add (Q.eq_mul_left (Q.mul sInv w0) (Q.eq_symm (Q.mul_assoc sPos gamma z0)))
                       (Q.eq_mul_left (Q.mul sInv w1) (Q.eq_symm (Q.mul_assoc sPos gamma z1))))
             (Q.eq_refl u)
  exact Q.eq_trans stepL hCure.2

/-! ## Section 8: Arbitrary-Dimension `N:M` Cone, `d`-Dimensional RMSNorm Drift, & Falsifier Exclusions -/

/-- Exact OBS-to-Naive Contraction Ratio Identity:
    `G.h00 * sym2Quad G (-d_1 w_0) (h01 w_0) == sym2Det G * (G.h11 * G.h00 * w_0^2)`,
    i.e., `L_OBS / L_naive = det(G) / (d_0 * d_1) = 1 - h01^2 / (d_0 * d_1)` (`4/5` on `canonicalHa`). -/
theorem obs_contraction_ratio_canonical_4_5 :
    Q.eq (Q.mul ⟨Z.ofNat 5, 0⟩ (obsLossQ canonicalHa 4 (Z.ofNat 3)))
         (Q.mul ⟨Z.ofNat 4, 0⟩ (naiveLossQ canonicalHa (Z.ofNat 3))) :=
  Q.eq_of_eqBool rfl

/-- Count of zero coordinates in an arbitrary-length block `List Q` (using constructive boolean zero test). -/
def countZeroBoolQ : List Q → Nat
  | [] => 0
  | q :: qs => (if Q.eqBool q Q.zero then 1 else 0) + countZeroBoolQ qs

/-- Constructive boolean zero invariance under positive scalar `s = ⟨Z.ofNat (sPred + 1), dPred⟩`:
    `Q.eqBool q Q.zero = true -> Q.eqBool (Q.mul s q) Q.zero = true`. -/
theorem general_nm_block_cone_scale_preserves_zeros (sPred dPred : Nat) :
    ∀ (xs : List Q),
      countZeroBoolQ xs ≤ countZeroBoolQ (xs.map (fun q => Q.mul ⟨Z.ofNat (sPred + 1), dPred⟩ q))
  | [] => Nat.le_refl 0
  | q :: qs => by
    unfold List.map countZeroBoolQ
    have ih := general_nm_block_cone_scale_preserves_zeros sPred dPred qs
    cases hq : Q.eqBool q Q.zero with
    | false =>
      change 0 + countZeroBoolQ qs ≤
        (if Q.eqBool (Q.mul ⟨Z.ofNat (sPred + 1), dPred⟩ q) Q.zero then 1 else 0) +
          countZeroBoolQ (List.map (fun q => Q.mul ⟨Z.ofNat (sPred + 1), dPred⟩ q) qs)
      rw [Nat.zero_add]
      exact Nat.le_trans ih (Nat.le_add_left _ _)
    | true =>
      have hqEq : Q.eq q Q.zero := Q.eq_of_eqBool hq
      have hMulEq : Q.eq (Q.mul ⟨Z.ofNat (sPred + 1), dPred⟩ q) Q.zero := by
        unfold Q.eq Q.mul Q.zero Q.den at *
        have hnum0 : Z.eq q.num Z.zero :=
          Z.eq_trans (Z.eq_symm (Z.mul_one q.num)) (Z.eq_trans hqEq (Z.zero_mul _))
        exact Z.eq_trans (Z.eq_mul_right (Z.ofNat 1) (Z.eq_mul_left (Z.ofNat (sPred + 1)) hnum0))
          (Z.eq_trans (Z.eq_mul_right (Z.ofNat 1) (Z.mul_zero _))
            (Z.eq_trans (Z.zero_mul _) (Z.eq_symm (Z.zero_mul _))))
      have hBoolTrue : Q.eqBool (Q.mul ⟨Z.ofNat (sPred + 1), dPred⟩ q) Q.zero = true := by
        unfold Q.eqBool Z.eqBool
        unfold Q.eq Z.eq at hMulEq
        have hBeqSelf : ∀ (m : Nat), Nat.beq m m = true := by
          intro m
          induction m with
          | zero => rfl
          | succ m ihm => exact ihm
        rw [hMulEq]
        exact hBeqSelf _
      rw [hBoolTrue]
      exact Nat.add_le_add_left ih 1

/-- Arbitrary-dimension `d` (`List (Z × Z)` of `(x_i, u_i)` pairs) squared Euclidean residual drift. -/
def listResidualDriftSq (s : Z) : List (Z × Z) → Z
  | [] => Z.zero
  | xu :: xus => Z.add (Z.sq (residualDriftVec0 s xu.1 xu.2)) (listResidualDriftSq s xus)

def listResidualNormSq : List (Z × Z) → Z
  | [] => Z.zero
  | xu :: xus => Z.add (Z.sq xu.2) (listResidualNormSq xus)

/-- Arbitrary-Dimension RMSNorm Uncalibrated Residual Drift Identity:
    For any hidden dimension `d` and any vector list `[(x_1, u_1), ..., (x_d, u_d)]`,
    `||(s * x + u) - s * (x + u)||_2^2 == (1 - s)^2 * ||u||_2^2`. -/
theorem rmsnorm_arbitrary_dim_residual_drift_law (s : Z) :
    ∀ (xus : List (Z × Z)),
      Z.eq (listResidualDriftSq s xus)
           (Z.mul (Z.sq (Z.sub Z.one s)) (listResidualNormSq xus))
  | [] => Z.eq_symm (Z.mul_zero (Z.sq (Z.sub Z.one s)))
  | xu :: xus => by
    unfold listResidualDriftSq listResidualNormSq
    have hc := residual_drift_coord_simplification s xu.1 xu.2
    let k := Z.sub Z.one s
    have hHead : Z.eq (Z.sq (residualDriftVec0 s xu.1 xu.2)) (Z.mul (Z.sq k) (Z.sq xu.2)) := by
      unfold Z.sq
      exact Z.eq_trans (Z.eq_mul hc hc)
        (Z.eq_trans (Z.mul_assoc k xu.2 (Z.mul k xu.2))
          (Z.eq_trans (Z.eq_mul_left k (Z.eq_trans (Z.eq_symm (Z.mul_assoc xu.2 k xu.2))
            (Z.eq_trans (Z.eq_mul_right xu.2 (Z.mul_comm xu.2 k)) (Z.mul_assoc k xu.2 xu.2))))
            (Z.eq_symm (Z.mul_assoc k k (Z.mul xu.2 xu.2)))))
    have ih := rmsnorm_arbitrary_dim_residual_drift_law s xus
    exact Z.eq_trans (Z.eq_add hHead ih)
      (Z.eq_symm (Z.mul_add (Z.sq k) (Z.sq xu.2) (listResidualNormSq xus)))

/-- Arbitrary-dimension `d` (`List Z`) radial RMSNorm scale invariance `(s * x_i) / (s * r) == x_i / r`. -/
def allCoordsProjInvariant (rPred sPred : Nat) : List Z → Prop
  | [] => True
  | x :: xs =>
    Q.eq ⟨Z.mul (Z.ofNat (sPred + 1)) x, Q.mulDenPred sPred rPred⟩ (rmsProjCoord x rPred) ∧
    allCoordsProjInvariant rPred sPred xs

theorem rmsnorm_arbitrary_dim_radial_invariance (rPred sPred : Nat) :
    ∀ (xs : List Z), allCoordsProjInvariant rPred sPred xs
  | [] => trivial
  | x :: xs => ⟨Q.projective_scale_invariance x rPred sPred,
                rmsnorm_arbitrary_dim_radial_invariance rPred sPred xs⟩

/-- Formal Falsifier-Exclusion Theorem:
    When `d_1 = G.h11 >= 0`, naive magnitude zeroing can NEVER achieve strictly lower quadratic
    Hessian distortion than OBS (`¬ (L_naive < L_OBS)`). -/
theorem falsifier_exclusion_naive_never_beats_obs {G : Sym2} (hd1 : Z.le Z.zero G.h11) (w0 : Z) :
    ¬ Z.lt (sym2Quad G (obsScaledDelta0 G w0) Z.zero)
           (sym2Quad G (obsScaledDelta0 G w0) (obsScaledDelta1 G w0)) := by
  intro hLt
  have hGapNonneg : Z.le Z.zero (Z.mul G.h11 (Z.sq (Z.mul G.h01 w0))) :=
    Z.mul_nonneg hd1 (Z.sq_nonneg _)
  let Lobs := sym2Quad G (obsScaledDelta0 G w0) (obsScaledDelta1 G w0)
  have hLe : Z.le (Z.add Lobs Z.zero) (Z.add Lobs (Z.mul G.h11 (Z.sq (Z.mul G.h01 w0)))) :=
    Z.le_add (Z.le_refl Lobs) hGapNonneg
  have hLe2 : Z.le Lobs (sym2Quad G (obsScaledDelta0 G w0) Z.zero) :=
    Z.le_of_eq_left (Z.eq_symm (Z.add_zero Lobs))
      (Z.le_of_eq_right hLe (Z.eq_symm (obs_vs_naive_exact_gap_identity G w0)))
  exact Z.lt_irrefl_eq (Z.lt_of_lt_of_le hLt hLe2) (Z.eq_refl _)

end BraidedObsNmRmsnorm
