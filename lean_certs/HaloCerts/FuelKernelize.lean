module

public import HaloSpec

/-!
# NativeTrust Fuel-Indexed Well-Founded Kernelization Proofs (`HaloCerts.FuelKernelize`)

Proves the NativeTrust (`arXiv:2611.00373v1`, Sections 3 & 3.4) fuel-congruence
theorems, interval-bisection soundness, and pure-kernel `decide +kernel`
certificates over the immutable `HaloSpec` definitions.
-/

@[expose] public section

namespace HaloCerts.FuelKernelize

universe u v

/-- NativeTrust Lemma 2 (pointwise): for every fuel `n` and input `x`,
`fixFuelAux hwf F n x = WellFounded.fix hwf F x`. -/
theorem fixFuelAux_eq {α : Sort u} {r : α → α → Prop} {C : α → Sort v}
    (hwf : WellFounded r) (F : ∀ x, (∀ y, r y x → C y) → C x)
    (n : Nat) (x : α) :
    fixFuelAux hwf F n x = WellFounded.fix hwf F x := by
  induction n generalizing x with
  | zero => rfl
  | succ k ih =>
    change F x (fun y _ => fixFuelAux hwf F k y) = WellFounded.fix hwf F x
    rw [WellFounded.fix_eq]
    congr 1
    funext y _
    exact ih y

/-- NativeTrust Lemma 2 (functional identity): `@WellFounded.fix = @fixFuel`. -/
theorem fix_eq_fixFuel {α : Sort u} {r : α → α → Prop} {C : α → Sort v}
    (hwf : WellFounded r) (F : ∀ x, (∀ y, r y x → C y) → C x) :
    @WellFounded.fix α C r hwf F = @fixFuel α r C hwf F := by
  funext x
  exact (fixFuelAux_eq hwf F defaultFuel x).symm

/-- NativeTrust Lemma 1 + Lemma 2 congruence bridge: `wfMergeSort = fuelMergeSort`. -/
theorem wfMergeSort_eq_fuel : wfMergeSort = fuelMergeSort :=
  fix_eq_fixFuel lenLt_wf mergeSortF

/-- NativeTrust Lemma 1 + Lemma 2 congruence bridge: `wfIntervalAllPos p = fuelIntervalAllPos p`. -/
theorem wfIntervalAllPos_eq_fuel (p : QuadPoly) :
    wfIntervalAllPos p = fuelIntervalAllPos p :=
  fix_eq_fixFuel boxLt_wf (intervalPosF p)

private theorem int_mul_le_mul_of_nonneg_left {a b c : Int} (h : b ≤ c) (ha : 0 ≤ a) :
    a * b ≤ a * c :=
  Int.mul_le_mul_of_nonneg_left h ha

private theorem int_mul_le_mul_of_nonpos_left {a b c : Int} (h : b ≤ c) (ha : a ≤ 0) :
    a * c ≤ a * b := by
  have hneg : 0 ≤ -a := by omega
  have h1 := Int.mul_le_mul_of_nonneg_left h hneg
  simp only [Int.neg_mul] at h1
  omega

private theorem linMin_le (coeff lo hi x : Int) (hlo : lo ≤ x) (hhi : x ≤ hi) :
    linMin coeff lo hi ≤ coeff * x := by
  unfold linMin
  by_cases hc : 0 ≤ coeff
  · have h1 := int_mul_le_mul_of_nonneg_left hlo hc
    exact Int.le_trans (Int.min_le_left _ _) h1
  · have hc' : coeff ≤ 0 := by omega
    have h1 := int_mul_le_mul_of_nonpos_left hhi hc'
    exact Int.le_trans (Int.min_le_right _ _) h1

private theorem int_sq_nonneg (x : Int) : 0 ≤ x * x := by
  cases x with
  | ofNat n =>
    change 0 ≤ ((n * n : Nat) : Int)
    exact Int.natCast_nonneg _
  | negSucc n =>
    rw [Int.negSucc_mul_negSucc]
    exact Int.natCast_nonneg _

private theorem sqMin_le (lo hi x : Int) (hlo : lo ≤ x) (hhi : x ≤ hi) :
    sqMin lo hi ≤ x * x := by
  unfold sqMin
  split
  · rename_i h0
    have h1 := Int.mul_le_mul_of_nonneg_left hlo h0
    have h2 := Int.mul_le_mul_of_nonneg_right hlo (by omega : 0 ≤ x)
    exact Int.le_trans h1 h2
  · split
    · rename_i h1
      have hx : x ≤ 0 := by omega
      have ha := int_mul_le_mul_of_nonpos_left hhi h1
      have hb : x * hi ≤ x * x := int_mul_le_mul_of_nonpos_left hhi hx
      have hc : hi * x = x * hi := Int.mul_comm hi x
      omega
    · exact int_sq_nonneg x

private theorem sq_le_sqMax (lo hi x : Int) (hlo : lo ≤ x) (hhi : x ≤ hi) :
    x * x ≤ sqMax lo hi := by
  unfold sqMax
  by_cases hx : 0 ≤ x
  · have h1 := Int.mul_le_mul_of_nonneg_left hhi hx
    have h2 := Int.mul_le_mul_of_nonneg_right hhi (by omega : 0 ≤ hi)
    exact Int.le_trans (Int.le_trans h1 h2) (Int.le_max_right _ _)
  · have hx' : x ≤ 0 := by omega
    have hlo' : lo ≤ 0 := by omega
    have h1 : x * x ≤ x * lo := int_mul_le_mul_of_nonpos_left hlo hx'
    have h2 : lo * x ≤ lo * lo := int_mul_le_mul_of_nonpos_left hlo hlo'
    have hc : x * lo = lo * x := Int.mul_comm x lo
    exact Int.le_trans (by omega : x * x ≤ lo * lo) (Int.le_max_left _ _)

private theorem boxLower_le_eval (p : QuadPoly) (box : IntBox) (x : Int)
    (hlo : box.lo ≤ x) (hhi : x ≤ box.hi) :
    p.boxLower box ≤ p.eval x := by
  unfold QuadPoly.boxLower QuadPoly.eval
  have hlin := linMin_le p.b box.lo box.hi x hlo hhi
  split
  · rename_i ha
    have hsq := int_mul_le_mul_of_nonneg_left (sqMin_le box.lo box.hi x hlo hhi) ha
    omega
  · rename_i ha
    have ha' : p.a ≤ 0 := by omega
    have hsq := int_mul_le_mul_of_nonpos_left (sq_le_sqMax box.lo box.hi x hlo hhi) ha'
    omega

/-- Universal soundness of `wfIntervalAllPos`. -/
theorem wfIntervalAllPos_sound (p : QuadPoly) (box : IntBox)
    (hcert : wfIntervalAllPos p box = true) :
    ∀ x : Int, box.lo ≤ x → x ≤ box.hi → 0 < p.eval x := by
  induction box using boxLt_wf.induction with
  | h box ih =>
    unfold wfIntervalAllPos at hcert
    rw [WellFounded.fix_eq] at hcert
    unfold intervalPosF at hcert
    split at hcert
    · rename_i hgt
      intro x hlo hhi
      have hle := boxLower_le_eval p box x hlo hhi
      omega
    · split at hcert
      · rename_i hlt
        simp only [Bool.and_eq_true] at hcert
        obtain ⟨hL, hR⟩ := hcert
        intro x hlo hhi
        by_cases hx : x ≤ boxMid box.lo box.hi
        · exact ih ⟨box.lo, boxMid box.lo box.hi⟩ (boxLeft_lt box.lo box.hi hlt) hL x hlo hx
        · have hRlo : (⟨boxMid box.lo box.hi + 1, box.hi⟩ : IntBox).lo ≤ x := by
            dsimp only; omega
          exact ih ⟨boxMid box.lo box.hi + 1, box.hi⟩ (boxRight_lt box.lo box.hi hlt) hR x hRlo hhi
      · rename_i hnotlt
        intro x hlo hhi
        have hxeq : x = box.lo := by omega
        subst hxeq
        exact of_decide_eq_true hcert

end HaloCerts.FuelKernelize

end

namespace HaloCerts.FuelKernelize

private theorem fuelMergeSort_benchmark32_check :
    fuelMergeSort benchmarkList32 = List.range 32 := by
  decide +kernel

private theorem fuelMergeSort_benchmark32_sorted_check :
    isSortedNat (fuelMergeSort benchmarkList32) = true := by
  decide +kernel

private theorem fuelInterval_shiftedQuad_check :
    fuelIntervalAllPos shiftedQuadPoly ⟨0, 16⟩ = true := by
  decide +kernel

public theorem wfMergeSort_benchmark32_certified :
    wfMergeSort benchmarkList32 = List.range 32 := by
  rw [wfMergeSort_eq_fuel]
  exact fuelMergeSort_benchmark32_check

public theorem wfMergeSort_benchmark32_sorted :
    isSortedNat (wfMergeSort benchmarkList32) = true := by
  rw [wfMergeSort_eq_fuel]
  exact fuelMergeSort_benchmark32_sorted_check

public theorem shiftedQuad_interval_certified :
    wfIntervalAllPos shiftedQuadPoly ⟨0, 16⟩ = true := by
  rw [wfIntervalAllPos_eq_fuel]
  exact fuelInterval_shiftedQuad_check

public theorem shiftedQuad_pos_on_0_16 (x : Int) (hlo : 0 ≤ x) (hhi : x ≤ 16) :
    0 < shiftedQuadPoly.eval x :=
  wfIntervalAllPos_sound shiftedQuadPoly ⟨0, 16⟩ shiftedQuad_interval_certified x hlo hhi

end HaloCerts.FuelKernelize
