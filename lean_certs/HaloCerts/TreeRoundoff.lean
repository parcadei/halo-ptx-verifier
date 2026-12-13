module

public import HaloSpec
import Std

@[expose] public section

namespace HaloCerts.TreeRoundoff

/-- A perfect depth-d tree has 2^d leaves. Each leaf sees d adds on its
path to the root, versus up to 2^d - 1 in a linear fold. -/
theorem treeDepth_le_linear (d : Nat) : d ≤ 2 ^ d - 1 := by
  induction d with
  | zero => decide
  | succ d ih =>
    have hp : 0 < 2 ^ d := Nat.pow_pos (by decide)
    rw [Nat.pow_succ]
    omega

theorem bf16_rn_truncation_bound (x : Nat) :
    bf16RN x ≤ x + 2 ^ 15 ∧ x ≤ bf16RN x + 2 ^ 15 := by
  simp only [bf16RN]
  split <;> omega

theorem fp8_bit_budgets :
    1 + 4 + 3 = (8 : Nat) ∧ 1 + 5 + 2 = (8 : Nat) := by decide

theorem block_scale_product (a b : Dyadic) (scaleA scaleB : Int) :
    (a.scale scaleA).mul (b.scale scaleB) =
      (a.mul b).scale (scaleA + scaleB) := by
  simp only [Dyadic.mul, Dyadic.scale, Dyadic.mk.injEq, true_and]
  omega

/-- All integers use the same positive scale. This establishes exact
positivity, not normality after a flush-to-zero conversion. -/
theorem denom_pos_of_eps_pos (sum_sq eps : Int)
    (hs : 0 ≤ sum_sq) (he : 0 < eps) : 0 < sum_sq + eps := by omega

private theorem exactSum_le_mass {q d mass : Nat} {x xHat : Int}
    (tree : RoundedSum q d x xHat mass) : x.natAbs ≤ mass := by
  induction tree with
  | leaf => exact Nat.le_refl _
  | add _ _ _ ihL ihR =>
    exact Nat.le_trans (Int.natAbs_add_le ..) (Nat.add_le_add ihL ihR)

private theorem gamma_step (q d k e next mass : Nat)
    (hq : q = k + (d + 1)) (prevBound : (k + 1) * e ≤ d * mass)
    (nextBound : q * next ≤ (q + 1) * e + mass) :
    k * next ≤ (d + 1) * mass := by
  have hk : k ≤ q := by omega
  have hqPos : 0 < q := by omega
  have hfactor : k * (q + 1) ≤ q * (k + 1) := by
    rw [Nat.mul_add, Nat.mul_add, Nat.mul_one, Nat.mul_one, Nat.mul_comm k q]
    exact Nat.add_le_add_left hk _
  apply Nat.le_of_mul_le_mul_left _ hqPos
  calc
    q * (k * next) = k * (q * next) := by ac_rfl
    _ ≤ k * ((q + 1) * e + mass) := Nat.mul_le_mul_left k nextBound
    _ = (k * (q + 1)) * e + k * mass := by rw [Nat.mul_add, Nat.mul_assoc]
    _ ≤ (q * (k + 1)) * e + q * mass :=
      Nat.add_le_add (Nat.mul_le_mul_right e hfactor) (Nat.mul_le_mul_right mass hk)
    _ = q * ((k + 1) * e + mass) := by rw [Nat.mul_assoc, ← Nat.mul_add]
    _ ≤ q * (d * mass + mass) := Nat.mul_le_mul_left q (Nat.add_le_add_right prevBound mass)
    _ = q * ((d + 1) * mass) := by rw [Nat.add_mul, Nat.one_mul]

/-- Cross-multiplied Higham bound: for k = q - d > 0, the error is at
most (d/k) times the input mass. This is absolute even under cancellation. -/
theorem tree_gamma_bound {q d mass : Nat} {exactSum rounded : Int}
    (tree : RoundedSum q d exactSum rounded mass) (k : Nat) (hq : q = k + d) :
    k * (rounded - exactSum).natAbs ≤ d * mass := by
  induction tree generalizing k with
  | leaf => simp
  | @add d a b x y xHat yHat z left right rn ihL ihR =>
    let e := (xHat - x).natAbs + (yHat - y).natAbs
    have hprev : (k + 1) * e ≤ d * (a + b) := by
      have h : q = k + 1 + d := by omega
      simpa only [e, Nat.mul_add] using Nat.add_le_add (ihL (k + 1) h) (ihR (k + 1) h)
    have htotal : (z - (x + y)).natAbs ≤ (z - (xHat + yHat)).natAbs + e := by
      have h : z - (x + y) = (z - (xHat + yHat)) + (xHat - x + (yHat - y)) := by omega
      rw [h]
      exact Nat.le_trans (Int.natAbs_add_le ..)
        (Nat.add_le_add_left (Int.natAbs_add_le ..) _)
    have hroundInput : (xHat + yHat).natAbs ≤ a + b + e := by
      -- Exact partial sums are bounded by their input mass.
      suffices hm : x.natAbs ≤ a ∧ y.natAbs ≤ b by
        have h : xHat + yHat = (x + y) + (xHat - x + (yHat - y)) := by omega
        rw [h]
        exact Nat.le_trans (Int.natAbs_add_le ..)
          (Nat.add_le_add
            (Nat.le_trans (Int.natAbs_add_le ..) (Nat.add_le_add hm.1 hm.2))
            (Int.natAbs_add_le ..))
      exact ⟨exactSum_le_mass left, exactSum_le_mass right⟩
    apply gamma_step q d k e _ (a + b) hq hprev
    calc
      _ ≤ q * ((z - (xHat + yHat)).natAbs + e) := Nat.mul_le_mul_left q htotal
      _ ≤ q * e + (a + b + e) := by
        rw [Nat.mul_add, Nat.add_comm (q * (z - (xHat + yHat)).natAbs)]
        exact Nat.add_le_add_left (Nat.le_trans rn hroundInput) _
      _ = (q + 1) * e + (a + b) := by rw [Nat.add_mul, Nat.one_mul]; ac_rfl

end HaloCerts.TreeRoundoff

end
