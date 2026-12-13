module

public import HaloSpec

/-!
# Zero-`native_decide` Kernel Dyadic Quadratic & Lyapunov Bound Proofs

Proves `checkForm_sound` and certifies the private Cholesky SOS witnesses via
`decide +kernel` over the immutable `HaloSpec` dyadic checker definitions.
-/

@[expose] public section

namespace HaloCerts.KernelDyadicBound

/-- Single `rfl` unfolding equation for raw-recursor `Form.add`. -/
theorem add_unfold (i j k l : Nat) (a b : DyadicInterval) (t s : Form) :
    (Form.cons i j a t).add (.cons k l b s) =
    Bool.rec (.cons k l b ((Form.cons i j a t).add s))
      (Bool.rec (.cons i j a (t.add (.cons k l b s)))
        (.cons i j (a.add b) (t.add s))
        (Bool.rec false (Nat.beq j l) (Nat.beq i k)))
      (Nat.ble (Form.key i j) (Form.key k l)) := rfl

private theorem coversInt_neg {a : DyadicInterval} {x : Int} (h : a.CoversInt x) :
    a.neg.CoversInt (-x) := by
  unfold DyadicInterval.CoversInt DyadicInterval.neg at *
  have heq : -x - ((a.negativePart : Int) - (a.positivePart : Int)) =
      -(x - ((a.positivePart : Int) - (a.negativePart : Int))) := by omega
  rw [heq, Int.natAbs_neg]
  exact h

private theorem coversInt_add {a b : DyadicInterval} {x y : Int}
    (ha : a.CoversInt x) (hb : b.CoversInt y) :
    (a.add b).CoversInt (x + y) := by
  unfold DyadicInterval.CoversInt DyadicInterval.add at *
  have heq : x + y - ((Nat.add a.positivePart b.positivePart : Int) -
      (Nat.add a.negativePart b.negativePart : Int)) =
      (x - ((a.positivePart : Int) - (a.negativePart : Int))) +
      (y - ((b.positivePart : Int) - (b.negativePart : Int))) := by
    simp only [Nat.add_eq, Int.natCast_add]
    omega
  rw [heq]
  exact Nat.le_trans (Int.natAbs_add_le _ _) (Nat.add_le_add ha hb)

private theorem coversInt_bound {a : DyadicInterval} {x : Int} (h : a.CoversInt x) :
    x.natAbs ≤ a.bound := by
  unfold DyadicInterval.CoversInt at h
  unfold DyadicInterval.bound
  have hmid : ((a.positivePart : Int) - (a.negativePart : Int)).natAbs =
      Nat.add (Nat.sub a.positivePart a.negativePart) (Nat.sub a.negativePart a.positivePart) := by
    simp only [Nat.add_eq, Nat.sub_eq]
    omega
  have hsplit : x = ((a.positivePart : Int) - (a.negativePart : Int)) +
      (x - ((a.positivePart : Int) - (a.negativePart : Int))) := by omega
  rw [hsplit]
  have htri := Int.natAbs_add_le ((a.positivePart : Int) - (a.negativePart : Int))
      (x - ((a.positivePart : Int) - (a.negativePart : Int)))
  rw [hmid] at htri
  exact Nat.le_trans htri (Nat.add_le_add_left h _)

private theorem natAbs_sub_le_add (p n : Nat) :
    ((p : Int) - (n : Int)).natAbs ≤ p + n := by
  omega

private theorem int_mul_self_nonneg (x : Int) : 0 ≤ x * x := by
  cases x with
  | ofNat n =>
    change 0 ≤ ((n * n : Nat) : Int)
    exact Int.natCast_nonneg (n * n)
  | negSucc n =>
    rw [Int.negSucc_mul_negSucc]
    exact Int.natCast_nonneg _

private theorem neg_natAbs_le (x : Int) : -(x.natAbs : Int) ≤ x := by
  omega

private theorem coversInt_mulRaw {a b : DyadicInterval} {x y z : Int}
    (ha : a.CoversInt x) (hb : b.CoversInt y)
    (hz : (denominator : Int) * z = x * y) :
    (a.mulRaw b).CoversInt z := by
  unfold DyadicInterval.CoversInt at ha hb
  unfold DyadicInterval.CoversInt DyadicInterval.mulRaw
  dsimp only
  let p := Nat.add (Nat.mul a.positivePart b.positivePart) (Nat.mul a.negativePart b.negativePart)
  let n := Nat.add (Nat.mul a.positivePart b.negativePart) (Nat.mul a.negativePart b.positivePart)
  let r := Nat.add (Nat.mul (Nat.add a.positivePart a.negativePart) b.radius)
    (Nat.mul a.radius (Nat.add (Nat.add b.positivePart b.negativePart) b.radius))
  let ma : Int := (a.positivePart : Int) - (a.negativePart : Int)
  let mb : Int := (b.positivePart : Int) - (b.negativePart : Int)
  let dx : Int := x - ma
  let dy : Int := y - mb
  change (z - ((Nat.div p denominator : Nat) - (Nat.div n denominator : Nat))).natAbs ≤
      Nat.add (Nat.div r denominator) 2
  have hp_sub_n : (p : Int) - (n : Int) = ma * mb := by
    have hp' : (p : Int) = (a.positivePart : Int) * (b.positivePart : Int) +
        (a.negativePart : Int) * (b.negativePart : Int) := by
      simp [p, Nat.add_eq, Nat.mul_eq]
    have hn' : (n : Int) = (a.positivePart : Int) * (b.negativePart : Int) +
        (a.negativePart : Int) * (b.positivePart : Int) := by
      simp [n, Nat.add_eq, Nat.mul_eq]
    rw [hp', hn']
    simp only [ma, mb, Int.mul_sub, Int.sub_mul]
    omega
  have hxy_err : x * y - ((p : Int) - (n : Int)) = ma * dy + dx * (mb + dy) := by
    have hx : x = ma + dx := by omega
    have hy : y = mb + dy := by omega
    rw [hp_sub_n, hx, hy]
    simp only [Int.add_mul, Int.mul_add]
    omega
  have hxy_abs : (x * y - ((p : Int) - (n : Int))).natAbs ≤ r := by
    rw [hxy_err]
    have h1 : (ma * dy).natAbs ≤ (a.positivePart + a.negativePart) * b.radius := by
      rw [Int.natAbs_mul]
      exact Nat.mul_le_mul (natAbs_sub_le_add a.positivePart a.negativePart) hb
    have hmbdy : (mb + dy).natAbs ≤ b.positivePart + b.negativePart + b.radius :=
      Nat.le_trans (Int.natAbs_add_le mb dy)
        (Nat.add_le_add (natAbs_sub_le_add b.positivePart b.negativePart) hb)
    have h2 : (dx * (mb + dy)).natAbs ≤ a.radius * (b.positivePart + b.negativePart + b.radius) := by
      rw [Int.natAbs_mul]
      exact Nat.mul_le_mul ha hmbdy
    have hsum := Nat.le_trans (Int.natAbs_add_le (ma * dy) (dx * (mb + dy))) (Nat.add_le_add h1 h2)
    simpa [r, Nat.add_eq, Nat.mul_eq] using hsum
  have hDpos : 0 < denominator := by decide
  have hdiv_err : (((p : Int) - (n : Int)) -
      (denominator : Int) * ((p / denominator : Nat) - (n / denominator : Nat))).natAbs < denominator := by
    have hp_div := Nat.div_add_mod p denominator
    have hn_div := Nat.div_add_mod n denominator
    have hp_mod := Nat.mod_lt p hDpos
    have hn_mod := Nat.mod_lt n hDpos
    have hdiff : ((p : Int) - (n : Int)) -
        (denominator : Int) * ((p / denominator : Nat) - (n / denominator : Nat)) =
        (p % denominator : Int) - (n % denominator : Int) := by
      rw [Int.mul_sub]
      omega
    rw [hdiff]
    omega
  have hscaled : (denominator : Int) * (z - ((p / denominator : Nat) - (n / denominator : Nat))) =
      (x * y - ((p : Int) - (n : Int))) +
      (((p : Int) - (n : Int)) -
        (denominator : Int) * ((p / denominator : Nat) - (n / denominator : Nat))) := by
    rw [Int.mul_sub, hz]
    omega
  have hprod_le : denominator * (z - ((p / denominator : Nat) - (n / denominator : Nat))).natAbs ≤
      r + (denominator - 1) := by
    have hlhs : ((denominator : Int) * (z - ((p / denominator : Nat) - (n / denominator : Nat)))).natAbs =
        denominator * (z - ((p / denominator : Nat) - (n / denominator : Nat))).natAbs := by
      rw [Int.natAbs_mul, Int.natAbs_natCast]
    rw [← hlhs, hscaled]
    exact Nat.le_trans (Int.natAbs_add_le _ _) (Nat.add_le_add hxy_abs (Nat.le_sub_one_of_lt hdiv_err))
  have hr_div := Nat.div_add_mod r denominator
  have hr_mod := Nat.mod_lt r hDpos
  have hbound : denominator * (z - ((p / denominator : Nat) - (n / denominator : Nat))).natAbs ≤
      denominator * (r / denominator + 2) := by
    rw [Nat.mul_add]
    omega
  exact Nat.le_of_mul_le_mul_left hbound hDpos

private theorem eval_neg {v : Nat → Int} {f : Form} {x : Int} (h : Eval v f x) :
    Eval v f.neg (-x) := by
  induction h with
  | nil => exact Eval.nil
  | @cons i j c t a s hc _ ih =>
    have heq : -(a * (v i * v j) + s) = (-a) * (v i * v j) + (-s) := by
      rw [Int.neg_add, Int.neg_mul]
    rw [heq]
    exact Eval.cons (coversInt_neg hc) ih

private theorem eval_add {v : Nat → Int} {f g : Form} {x y : Int}
    (hf : Eval v f x) (hg : Eval v g y) :
    Eval v (f.add g) (x + y) := by
  induction hf generalizing g y with
  | nil =>
    simpa [Form.add] using hg
  | @cons i j a t ca st ha _ iht =>
    induction hg with
    | nil =>
      change Eval v (Form.cons i j a t) ((ca * (v i * v j) + st) + 0)
      rw [Int.add_zero]
      exact Eval.cons ha ‹Eval v t st›
    | @cons k l b s cb ss hb hs ihs =>
      rw [add_unfold]
      cases hle : Nat.ble (Form.key i j) (Form.key k l)
      · dsimp only
        have heq : ca * (v i * v j) + st + (cb * (v k * v l) + ss) =
            cb * (v k * v l) + (ca * (v i * v j) + st + ss) := by omega
        rw [heq]
        exact Eval.cons hb ihs
      · dsimp only
        cases hik : Nat.beq i k
        · dsimp only
          have heq : ca * (v i * v j) + st + (cb * (v k * v l) + ss) =
              ca * (v i * v j) + (st + (cb * (v k * v l) + ss)) := by omega
          rw [heq]
          exact Eval.cons ha (iht (Eval.cons hb hs))
        · dsimp only
          cases hjl : Nat.beq j l
          · dsimp only
            have heq : ca * (v i * v j) + st + (cb * (v k * v l) + ss) =
                ca * (v i * v j) + (st + (cb * (v k * v l) + ss)) := by omega
            rw [heq]
            exact Eval.cons ha (iht (Eval.cons hb hs))
          · dsimp only
            have hik_eq : i = k := Nat.eq_of_beq_eq_true hik
            have hjl_eq : j = l := Nat.eq_of_beq_eq_true hjl
            subst hik_eq
            subst hjl_eq
            have heq : ca * (v i * v j) + st + (cb * (v i * v j) + ss) =
                (ca + cb) * (v i * v j) + (st + ss) := by
              rw [Int.add_mul]
              omega
            rw [heq]
            exact Eval.cons (coversInt_add ha hb) (iht hs)

private theorem eval_cross {v : Nat → Int} {i : Nat} {c : DyadicInterval} {t : Form} {k s : Int}
    (hc : c.CoversInt (k * (halfScale : Int))) (ht : LinearEval v t s) :
    Eval v (Form.cross i c t) (2 * k * v i * s) := by
  induction ht with
  | nil =>
    have hzero : 2 * k * v i * 0 = 0 := by omega
    rw [hzero]
    exact Eval.nil
  | @cons j _ d rest kj sr hd _ ih =>
    change Eval v (Bool.rec (.cons j i ((c.mulRaw d).add (c.mulRaw d)) (Form.cross i c rest))
      (.cons i j ((c.mulRaw d).add (c.mulRaw d)) (Form.cross i c rest)) (Nat.ble i j)) _
    have hmul_eq : (denominator : Int) * (k * kj) = (k * (halfScale : Int)) * (kj * (halfScale : Int)) := by
      have hds : (denominator : Int) = (halfScale : Int) * (halfScale : Int) := by decide
      rw [hds]
      ac_rfl
    have hcov_m : (c.mulRaw d).CoversInt (k * kj) := coversInt_mulRaw hc hd hmul_eq
    have hcov_2m : ((c.mulRaw d).add (c.mulRaw d)).CoversInt (k * kj + k * kj) :=
      coversInt_add hcov_m hcov_m
    have hval_ij : 2 * k * v i * (kj * v j + sr) =
        (k * kj + k * kj) * (v i * v j) + 2 * k * v i * sr := by
      rw [Int.mul_add, Int.add_mul]
      have hterm : 2 * k * v i * (kj * v j) = k * kj * (v i * v j) + k * kj * (v i * v j) := by
        have h2 : (2 : Int) * k = k + k := by omega
        rw [h2, Int.add_mul, Int.add_mul]
        have hre : k * v i * (kj * v j) = k * kj * (v i * v j) := by
          rw [Int.mul_assoc, Int.mul_left_comm (v i) kj (v j), ← Int.mul_assoc]
        rw [hre]
      rw [hterm]
    cases Nat.ble i j
    · dsimp only
      rw [hval_ij, Int.mul_comm (v i) (v j)]
      exact Eval.cons hcov_2m ih
    · dsimp only
      rw [hval_ij]
      exact Eval.cons hcov_2m ih

private theorem eval_sq {v : Nat → Int} {q : Form} {L : Int} (hq : LinearEval v q L) :
    Eval v q.sq (L * L) := by
  induction hq with
  | nil => exact Eval.nil
  | @cons i _ c t k s hc ht ih =>
    change Eval v ((Form.cons i i (c.mulRaw c) (Form.cross i c t)).add t.sq) _
    have hmul_eq : (denominator : Int) * (k * k) = (k * (halfScale : Int)) * (k * (halfScale : Int)) := by
      have hds : (denominator : Int) = (halfScale : Int) * (halfScale : Int) := by decide
      rw [hds]
      ac_rfl
    have hdiag : (c.mulRaw c).CoversInt (k * k) := coversInt_mulRaw hc hc hmul_eq
    have hhead : Eval v (Form.cons i i (c.mulRaw c) (Form.cross i c t))
        ((k * k) * (v i * v i) + 2 * k * v i * s) :=
      Eval.cons hdiag (eval_cross hc ht)
    have hsq_eq : (k * v i + s) * (k * v i + s) =
        ((k * k) * (v i * v i) + 2 * k * v i * s) + s * s := by
      rw [Int.add_mul, Int.mul_add, Int.mul_add]
      have h1 : k * v i * (k * v i) = k * k * (v i * v i) := by
        rw [Int.mul_assoc, Int.mul_left_comm (v i) k (v i), ← Int.mul_assoc]
      have h2 : s * (k * v i) = k * v i * s := Int.mul_comm s (k * v i)
      have h3 : k * v i * s + k * v i * s = 2 * k * v i * s := by
        have htwo : (2 : Int) * k = k + k := by omega
        rw [htwo, Int.add_mul, Int.add_mul]
      rw [h1, h2]
      omega
    rw [hsq_eq]
    exact eval_add hhead ih

private theorem aligned_exists_linearEval (v : Nat → Int) (q : Form) (h : q.isAligned = true) :
    ∃ L : Int, LinearEval v q L := by
  induction q with
  | nil => exact ⟨0, LinearEval.nil⟩
  | cons i j c t ih =>
    change Bool.rec false t.isAligned c.isFactorAligned = true at h
    cases hc : c.isFactorAligned
    · rw [hc] at h; cases h
    · rw [hc] at h
      obtain ⟨s, hs⟩ := ih h
      unfold DyadicInterval.isFactorAligned at hc
      cases hp : Nat.beq (Nat.mod c.positivePart halfScale) 0
      · rw [hp] at hc; cases hc
      · rw [hp] at hc
        dsimp only at hc
        have hp0 : c.positivePart % halfScale = 0 := Nat.eq_of_beq_eq_true hp
        have hn0 : c.negativePart % halfScale = 0 := Nat.eq_of_beq_eq_true hc
        let k : Int := (c.positivePart / halfScale : Nat) - (c.negativePart / halfScale : Nat)
        have hcov : c.CoversInt (k * (halfScale : Int)) := by
          unfold DyadicInterval.CoversInt
          have hp_eq : (c.positivePart / halfScale) * halfScale = c.positivePart := by
            have := Nat.div_add_mod c.positivePart halfScale
            rw [hp0, Nat.add_zero, Nat.mul_comm] at this
            exact this
          have hn_eq : (c.negativePart / halfScale) * halfScale = c.negativePart := by
            have := Nat.div_add_mod c.negativePart halfScale
            rw [hn0, Nat.add_zero, Nat.mul_comm] at this
            exact this
          have hk_eq : k * (halfScale : Int) = (c.positivePart : Int) - (c.negativePart : Int) := by
            simp only [k, Int.sub_mul]
            have hpc : ((c.positivePart / halfScale : Nat) : Int) * (halfScale : Int) = (c.positivePart : Int) := by
              exact_mod_cast hp_eq
            have hnc : ((c.negativePart / halfScale : Nat) : Int) * (halfScale : Int) = (c.negativePart : Int) := by
              exact_mod_cast hn_eq
            rw [hpc, hnc]
          rw [hk_eq, Int.sub_self]
          exact Nat.zero_le _
        exact ⟨k * v i + s, LinearEval.cons hcov hs⟩

private theorem eval_residual_exists {v : Nat → Int} {p : Form} {val : Int}
    (hp : Eval v p val) (witness : List Form) (halign : allAligned witness = true) :
    ∃ sos : Int, 0 ≤ sos ∧ Eval v (residual p witness) (val - sos) := by
  induction witness with
  | nil =>
    exact ⟨0, Int.le_refl 0, by simpa [residual] using hp⟩
  | cons q rest ih =>
    change Bool.rec false (allAligned rest) q.isAligned = true at halign
    cases hq : q.isAligned
    · rw [hq] at halign; cases halign
    · rw [hq] at halign
      obtain ⟨sos, hsos, hres⟩ := ih halign
      obtain ⟨L, hL⟩ := aligned_exists_linearEval v q hq
      have hsq : Eval v q.sq.neg (-(L * L)) := eval_neg (eval_sq hL)
      have hLL : 0 ≤ L * L := int_mul_self_nonneg L
      have hcomb := eval_add hsq hres
      have heq : -(L * L) + (val - sos) = val - (L * L + sos) := by omega
      rw [heq] at hcomb
      exact ⟨L * L + sos, by omega, hcomb⟩

private theorem eval_bound {v : Nat → Int} {E : Nat} (hE : ∀ i : Nat, (v i * v i).natAbs ≤ E)
    {f : Form} {x : Int} (hf : Eval v f x) :
    x.natAbs ≤ f.bound * E := by
  induction hf with
  | nil =>
    simp [Form.bound]
  | @cons i j c t a s hc _ ih =>
    change (a * (v i * v j) + s).natAbs ≤ Nat.add c.bound t.bound * E
    have hvij : (v i * v j).natAbs ≤ E := by
      have hi : (v i).natAbs * (v i).natAbs ≤ E := by simpa [Int.natAbs_mul] using hE i
      have hj : (v j).natAbs * (v j).natAbs ≤ E := by simpa [Int.natAbs_mul] using hE j
      rw [Int.natAbs_mul]
      cases Nat.le_total (v i).natAbs (v j).natAbs with
      | inl hle => exact Nat.le_trans (Nat.mul_le_mul_right _ hle) hj
      | inr hle => exact Nat.le_trans (Nat.mul_le_mul_left _ hle) hi
    have hterm : (a * (v i * v j)).natAbs ≤ c.bound * E := by
      rw [Int.natAbs_mul]
      exact Nat.mul_le_mul (coversInt_bound hc) hvij
    have hsum := Nat.le_trans (Int.natAbs_add_le _ _) (Nat.add_le_add hterm ih)
    simpa [Nat.add_eq, Nat.add_mul] using hsum

/-- Main kernel soundness bridge: any `checkForm slackScale p witness = true`
certificate proves a universal quadratic lower bound for every integer vector `v`. -/
theorem checkForm_sound (slackScale : Nat) (p : Form) (witness : List Form)
    (v : Nat → Int) (E : Nat) (val : Int)
    (hcheck : checkForm slackScale p witness = true)
    (heval : Eval v p val)
    (hbound : ∀ i : Nat, (v i * v i).natAbs ≤ E) :
    -(denominator : Int) * (E : Int) ≤ (slackScale : Int) * val := by
  unfold checkForm at hcheck
  cases halign : allAligned witness
  · rw [halign] at hcheck; cases hcheck
  · rw [halign] at hcheck
    dsimp only at hcheck
    have hble : slackScale * (residual p witness).bound ≤ denominator := by
      have h := Nat.le_of_ble_eq_true hcheck
      simpa [Nat.mul_eq] using h
    obtain ⟨sos, hsos, hres⟩ := eval_residual_exists heval witness halign
    have hres_abs : (val - sos).natAbs ≤ (residual p witness).bound * E :=
      eval_bound hbound hres
    have hval_ge : -((residual p witness).bound * E : Int) ≤ val := by
      have h1 : -((val - sos).natAbs : Int) ≤ val - sos := neg_natAbs_le (val - sos)
      have h2 : ((val - sos).natAbs : Int) ≤ ((residual p witness).bound * E : Nat) := by
        exact_mod_cast hres_abs
      simp only [Int.natCast_mul] at h2
      omega
    have hmul_val : -((slackScale : Int) * ((residual p witness).bound * (E : Int))) ≤
        (slackScale : Int) * val := by
      have h := Int.mul_le_mul_of_nonneg_left hval_ge (Int.natCast_nonneg slackScale)
      simpa [Int.mul_neg] using h
    have hble_int : (slackScale : Int) * ((residual p witness).bound : Int) ≤ (denominator : Int) := by
      exact_mod_cast hble
    have hble_E : (slackScale : Int) * ((residual p witness).bound : Int) * (E : Int) ≤
        (denominator : Int) * (E : Int) :=
      Int.mul_le_mul_of_nonneg_right hble_int (Int.natCast_nonneg E)
    have hassoc : (slackScale : Int) * ((residual p witness).bound * (E : Int)) =
        (slackScale : Int) * ((residual p witness).bound : Int) * (E : Int) :=
      (Int.mul_assoc _ _ _).symm
    rw [hassoc] at hmul_val
    rw [Int.neg_mul]
    omega

end HaloCerts.KernelDyadicBound

end

-- ============================================================================
-- Private Cholesky SOS witnesses (hidden behind the `module` firewall!)
-- Checked purely in Lean's kernel via `decide +kernel` (zero `native_decide`).
-- ============================================================================

namespace HaloCerts.KernelDyadicBound

private def mkFactor (k : Int) : DyadicInterval :=
  ⟨k.toNat * halfScale, (-k).toNat * halfScale, 0⟩

private def encodeRow : List (Nat × Int) → Form
  | [] => .nil
  | (i, k) :: rest => .cons i 0 (mkFactor k) (encodeRow rest)

private def psd3Witness : List Form :=
  [ encodeRow [(0, 1024), (1, -512), (2, 256)],
    encodeRow [(1, 1024), (2, -384)],
    encodeRow [(2, 914)] ]

private def lyap4Witness : List Form :=
  [ encodeRow [(0, 627), (1, -209)],
    encodeRow [(1, 533), (2, -246)],
    encodeRow [(2, 517), (3, -254)],
    encodeRow [(3, 513)] ]

private theorem psd3_kernel_check : checkForm 16 psd3ShiftedForm psd3Witness = true := by
  decide +kernel

private theorem lyap4_kernel_check : checkForm 16 lyap4ShiftedForm lyap4Witness = true := by
  decide +kernel

private def restrict3 (v : Nat → Int) : Nat → Int
  | 0 => v 0
  | 1 => v 1
  | 2 => v 2
  | _ => 0

private def restrict4 (v : Nat → Int) : Nat → Int
  | 0 => v 0
  | 1 => v 1
  | 2 => v 2
  | 3 => v 3
  | _ => 0

private theorem sumSq3_nonneg (v : Nat → Int) : 0 ≤ sumSq3 v := by
  unfold sumSq3
  have h0 := int_mul_self_nonneg (v 0)
  have h1 := int_mul_self_nonneg (v 1)
  have h2 := int_mul_self_nonneg (v 2)
  omega

private theorem sumSq4_nonneg (v : Nat → Int) : 0 ≤ sumSq4 v := by
  unfold sumSq4
  have h0 := int_mul_self_nonneg (v 0)
  have h1 := int_mul_self_nonneg (v 1)
  have h2 := int_mul_self_nonneg (v 2)
  have h3 := int_mul_self_nonneg (v 3)
  omega

private theorem restrict3_bound (v : Nat → Int) (i : Nat) :
    (restrict3 v i * restrict3 v i).natAbs ≤ (sumSq3 v).natAbs := by
  have h0 := int_mul_self_nonneg (v 0)
  have h1 := int_mul_self_nonneg (v 1)
  have h2 := int_mul_self_nonneg (v 2)
  match i with
  | 0 => simp only [restrict3, sumSq3]; omega
  | 1 => simp only [restrict3, sumSq3]; omega
  | 2 => simp only [restrict3, sumSq3]; omega
  | _ + 3 => simp [restrict3]

private theorem restrict4_bound (v : Nat → Int) (i : Nat) :
    (restrict4 v i * restrict4 v i).natAbs ≤ (sumSq4 v).natAbs := by
  have h0 := int_mul_self_nonneg (v 0)
  have h1 := int_mul_self_nonneg (v 1)
  have h2 := int_mul_self_nonneg (v 2)
  have h3 := int_mul_self_nonneg (v 3)
  match i with
  | 0 => simp only [restrict4, sumSq4]; omega
  | 1 => simp only [restrict4, sumSq4]; omega
  | 2 => simp only [restrict4, sumSq4]; omega
  | 3 => simp only [restrict4, sumSq4]; omega
  | _ + 4 => simp [restrict4]

private theorem coversInt_exact (p n : Nat) :
    (DyadicInterval.mk p n 0).CoversInt ((p : Int) - (n : Int)) := by
  unfold DyadicInterval.CoversInt
  rw [Int.sub_self]
  exact Nat.le_refl 0

private theorem psd3_eval (v : Nat → Int) :
    Eval (restrict3 v) psd3ShiftedForm (262144 * (psd3Quad v - sumSq3 v)) := by
  have heq : 262144 * (psd3Quad v - sumSq3 v) =
      ((1048576 : Int) - 0) * (restrict3 v 0 * restrict3 v 0) +
      (((0 : Int) - 1048576) * (restrict3 v 0 * restrict3 v 1) +
      (((524288 : Int) - 0) * (restrict3 v 0 * restrict3 v 2) +
      (((1310720 : Int) - 0) * (restrict3 v 1 * restrict3 v 1) +
      (((0 : Int) - 1048576) * (restrict3 v 1 * restrict3 v 2) +
      (((1048576 : Int) - 0) * (restrict3 v 2 * restrict3 v 2) + 0))))) := by
    simp only [restrict3, psd3Quad, sumSq3]
    omega
  rw [heq]
  exact Eval.cons (coversInt_exact 1048576 0)
    (Eval.cons (coversInt_exact 0 1048576)
    (Eval.cons (coversInt_exact 524288 0)
    (Eval.cons (coversInt_exact 1310720 0)
    (Eval.cons (coversInt_exact 0 1048576)
    (Eval.cons (coversInt_exact 1048576 0) Eval.nil)))))

private theorem lyap4_eval (v : Nat → Int) :
    Eval (restrict4 v) lyap4ShiftedForm (65536 * (10 * sumSq4 v - sumSq4 (lyapStep4 v))) := by
  have hstep : 10 * sumSq4 v - sumSq4 (lyapStep4 v) =
      6 * (v 0 * v 0) - 4 * (v 0 * v 1) + 5 * (v 1 * v 1) -
      4 * (v 1 * v 2) + 5 * (v 2 * v 2) - 4 * (v 2 * v 3) + 5 * (v 3 * v 3) := by
    simp only [sumSq4, lyapStep4]
    have h0 : (2 * v 0 + v 1) * (2 * v 0 + v 1) =
        4 * (v 0 * v 0) + 4 * (v 0 * v 1) + v 1 * v 1 := by
      rw [Int.add_mul, Int.mul_add, Int.mul_add]
      have ha : 2 * v 0 * (2 * v 0) = 4 * (v 0 * v 0) := by
        rw [Int.mul_assoc, Int.mul_left_comm (v 0) 2 (v 0), ← Int.mul_assoc]; omega
      have hb : 2 * v 0 * v 1 = 2 * (v 0 * v 1) := Int.mul_assoc 2 (v 0) (v 1)
      have hc : v 1 * (2 * v 0) = 2 * (v 0 * v 1) := by
        rw [Int.mul_comm (v 1), Int.mul_assoc]
      rw [ha, hb, hc]; omega
    have h1 : (2 * v 1 + v 2) * (2 * v 1 + v 2) =
        4 * (v 1 * v 1) + 4 * (v 1 * v 2) + v 2 * v 2 := by
      rw [Int.add_mul, Int.mul_add, Int.mul_add]
      have ha : 2 * v 1 * (2 * v 1) = 4 * (v 1 * v 1) := by
        rw [Int.mul_assoc, Int.mul_left_comm (v 1) 2 (v 1), ← Int.mul_assoc]; omega
      have hb : 2 * v 1 * v 2 = 2 * (v 1 * v 2) := Int.mul_assoc 2 (v 1) (v 2)
      have hc : v 2 * (2 * v 1) = 2 * (v 1 * v 2) := by
        rw [Int.mul_comm (v 2), Int.mul_assoc]
      rw [ha, hb, hc]; omega
    have h2 : (2 * v 2 + v 3) * (2 * v 2 + v 3) =
        4 * (v 2 * v 2) + 4 * (v 2 * v 3) + v 3 * v 3 := by
      rw [Int.add_mul, Int.mul_add, Int.mul_add]
      have ha : 2 * v 2 * (2 * v 2) = 4 * (v 2 * v 2) := by
        rw [Int.mul_assoc, Int.mul_left_comm (v 2) 2 (v 2), ← Int.mul_assoc]; omega
      have hb : 2 * v 2 * v 3 = 2 * (v 2 * v 3) := Int.mul_assoc 2 (v 2) (v 3)
      have hc : v 3 * (2 * v 2) = 2 * (v 2 * v 3) := by
        rw [Int.mul_comm (v 3), Int.mul_assoc]
      rw [ha, hb, hc]; omega
    have h3 : (2 * v 3) * (2 * v 3) = 4 * (v 3 * v 3) := by
      rw [Int.mul_assoc, Int.mul_left_comm (v 3) 2 (v 3), ← Int.mul_assoc]; omega
    rw [h0, h1, h2, h3]
    omega
  have heq : 65536 * (10 * sumSq4 v - sumSq4 (lyapStep4 v)) =
      ((393216 : Int) - 0) * (restrict4 v 0 * restrict4 v 0) +
      (((0 : Int) - 262144) * (restrict4 v 0 * restrict4 v 1) +
      (((327680 : Int) - 0) * (restrict4 v 1 * restrict4 v 1) +
      (((0 : Int) - 262144) * (restrict4 v 1 * restrict4 v 2) +
      (((327680 : Int) - 0) * (restrict4 v 2 * restrict4 v 2) +
      (((0 : Int) - 262144) * (restrict4 v 2 * restrict4 v 3) +
      (((327680 : Int) - 0) * (restrict4 v 3 * restrict4 v 3) + 0)))))) := by
    rw [hstep]
    simp only [restrict4]
    omega
  rw [heq]
  exact Eval.cons (coversInt_exact 393216 0)
    (Eval.cons (coversInt_exact 0 262144)
    (Eval.cons (coversInt_exact 327680 0)
    (Eval.cons (coversInt_exact 0 262144)
    (Eval.cons (coversInt_exact 327680 0)
    (Eval.cons (coversInt_exact 0 262144)
    (Eval.cons (coversInt_exact 327680 0) Eval.nil))))))

public theorem psd3_certified : ∃ w, checkForm 16 psd3ShiftedForm w = true :=
  ⟨psd3Witness, psd3_kernel_check⟩

public theorem lyapunov4_certified : ∃ w, checkForm 16 lyap4ShiftedForm w = true :=
  ⟨lyap4Witness, lyap4_kernel_check⟩

public theorem psd3_coercive (v : Nat → Int) :
    3 * sumSq3 v ≤ 4 * psd3Quad v := by
  have h := checkForm_sound 16 psd3ShiftedForm psd3Witness (restrict3 v) (sumSq3 v).natAbs
    (262144 * (psd3Quad v - sumSq3 v)) psd3_kernel_check (psd3_eval v) (restrict3_bound v)
  have hnn := sumSq3_nonneg v
  have hnat : ((sumSq3 v).natAbs : Int) = sumSq3 v := Int.natAbs_of_nonneg hnn
  rw [hnat] at h
  change -(1048576 : Int) * sumSq3 v ≤ 16 * (262144 * (psd3Quad v - sumSq3 v)) at h
  omega

public theorem lyapunov4_contraction (v : Nat → Int) :
    sumSq4 (lyapStep4 v) ≤ 11 * sumSq4 v := by
  have h := checkForm_sound 16 lyap4ShiftedForm lyap4Witness (restrict4 v) (sumSq4 v).natAbs
    (65536 * (10 * sumSq4 v - sumSq4 (lyapStep4 v))) lyap4_kernel_check (lyap4_eval v)
    (restrict4_bound v)
  have hnn := sumSq4_nonneg v
  have hnat : ((sumSq4 v).natAbs : Int) = sumSq4 v := Int.natAbs_of_nonneg hnn
  rw [hnat] at h
  change -(1048576 : Int) * sumSq4 v ≤ 16 * (65536 * (10 * sumSq4 v - sumSq4 (lyapStep4 v))) at h
  omega

end HaloCerts.KernelDyadicBound
