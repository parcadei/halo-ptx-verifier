module

public import HaloSpec

namespace HaloCerts.SoftmaxBwdConservation

private theorem sumDot_scale_add (xs : List Int) (a : Int) (f g : Nat → Int) :
    sumDot xs (fun i => a * f i + g i) = a * sumDot xs f + sumDot xs g := by
  induction xs generalizing f g with
  | nil => simp [sumDot]
  | cons x xs ih =>
    simp only [sumDot, ih, Int.mul_add]
    rw [Int.mul_left_comm x a]
    ac_rfl

public theorem dot_dO_PV_eq_dot_P_dOVt (P dO : List Int) (V : Nat → Nat → Int) :
    sumDot dO (fun k => sumDot P (fun j => V j k)) =
      sumDot P (fun j => sumDot dO (fun k => V j k)) := by
  induction dO generalizing V with
  | nil =>
    change 0 = sumDot P (fun _ => 0)
    induction P with
    | nil => rfl
    | cons p ps ih => simp [sumDot, ← ih]
  | cons d ds ih =>
    simp only [sumDot, sumDot_scale_add, ih (fun j k => V j (k + 1))]

private theorem scoreGradSum_eq (P dP : List Int) (S D : Int) :
    scoreGradSum S D P dP = S * dot P dP - P.sum * D := by
  induction P generalizing dP with
  | nil => simp [scoreGradSum, dot]
  | cons p ps ih =>
    simp only [scoreGradSum, dot, List.sum_cons, ih, Int.mul_sub, Int.add_mul, Int.mul_add]
    rw [Int.mul_left_comm p S]
    omega

public theorem score_grad_perturbed_bias (P dP : List Int) (S Δ : Int) (hMass : P.sum = S) :
    scoreGradSum S (dot P dP + Δ) P dP = -(S * Δ) := by
  rw [scoreGradSum_eq, hMass, Int.mul_add]
  omega

public theorem score_grad_zero_sum_exact (P dP : List Int) (S : Int) (hMass : P.sum = S) :
    scoreGradSum S (dot P dP) P dP = 0 := by
  simpa using score_grad_perturbed_bias P dP S 0 hMass

private theorem dot_roundoff_bound (xs errors : List Int) (ε : Nat)
    (hErrors : ∀ e ∈ errors, e.natAbs ≤ ε) : (dot xs errors).natAbs ≤ l1Norm xs * ε := by
  induction xs generalizing errors with
  | nil => simp [dot, l1Norm]
  | cons x xs ih =>
    have hHead : (errors.headD 0).natAbs ≤ ε := by
      cases errors with
      | nil => simp
      | cons e es => exact hErrors e List.mem_cons_self
    have hTail := ih errors.tail (fun e he => hErrors e (List.mem_of_mem_tail he))
    calc
      (dot (x :: xs) errors).natAbs ≤
          (x * errors.headD 0).natAbs + (dot xs errors.tail).natAbs := Int.natAbs_add_le _ _
      _ ≤ x.natAbs * ε + l1Norm xs * ε :=
        Nat.add_le_add (Int.natAbs_mul .. ▸ Nat.mul_le_mul_left _ hHead) hTail
      _ = l1Norm (x :: xs) * ε := by simp [l1Norm, Nat.add_mul]

/-- The L1/L∞ error bound keeps the two independent rounding budgets separate. -/
public theorem softmax_bwd_discrepancy_bound (P dO δO δdP : List Int) (εO εdP : Nat)
    (hO : ∀ e ∈ δO, e.natAbs ≤ εO) (hdP : ∀ e ∈ δdP, e.natAbs ≤ εdP) :
    (dot dO δO - dot P δdP).natAbs ≤ l1Norm dO * εO + l1Norm P * εdP :=
  Nat.le_trans (Int.natAbs_sub_le _ _)
    (Nat.add_le_add (dot_roundoff_bound dO δO εO hO) (dot_roundoff_bound P δdP εdP hdP))

end HaloCerts.SoftmaxBwdConservation
