module

public import HaloSpec
import HaloCerts.GroupedGemmBounds

@[expose] public section

namespace HaloCerts.APrioriGates

theorem transpose_rowMajor_is_colMajor (t : TensorLayout2D) (h : isRowMajor t = true) :
    isColMajor t.transpose = true :=
  h

theorem sm90_tn_validator_sound (matB : TensorLayout2D) (baseBytes : Nat)
    (h : isSm90CublasLtTNValid matB baseBytes = true) :
    matB.stride0 = 1 ∧ matB.rows ≤ matB.stride1 ∧
      baseBytes % 16 = 0 ∧ matB.stride1 * matB.elemBits % 128 = 0 := by
  simp only [isSm90CublasLtTNValid, Bool.and_eq_true] at h
  have hLayout := h.1.1.1
  simpa [isColMajor, is16BAligned, and_assoc] using hLayout

theorem rowMajor_matB_rejected (k n elemBits baseBytes : Nat) (hk : 1 < k) :
    isSm90CublasLtTNValid (contiguousRows k n elemBits) baseBytes = false := by
  simp [isSm90CublasLtTNValid, isColMajor, contiguousRows, show ¬ k ≤ 1 by omega]

-- A refill changes values, not the scratch descriptor or the address supplied by its allocator.
theorem reusable_transpose_scratch_preserves_tn (scratch : TensorLayout2D) (baseBytes : Nat)
    (hRow : isRowMajor scratch = true)
    (hAlign : is16BAligned baseBytes scratch.stride0 scratch.elemBits = true)
    (hRows : 0 < scratch.rows) (hCols : 0 < scratch.cols)
    (hBits : 0 < scratch.elemBits) :
    isSm90CublasLtTNValid scratch.transpose baseBytes = true ∧
      ∀ row col : Nat, scratch.transpose.offset col row = scratch.offset row col := by
  refine ⟨?_, fun row col => Nat.add_comm _ _⟩
  unfold isSm90CublasLtTNValid
  rw [transpose_rowMajor_is_colMajor scratch hRow]
  simp [TensorLayout2D.transpose, hAlign, hRows, hCols, hBits]

theorem dual_fp8_exceeds_single_copy (b : VramBudget) (h : 0 < b.paramCount) :
    b.dualFp8.totalBytes = b.singleCopy128x128.totalBytes + 3 * b.paramCount ∧
      b.singleCopy128x128.totalBytes < b.dualFp8.totalBytes := by
  simp only [VramBudget.dualFp8, VramBudget.singleCopy128x128, VramBudget.totalBytes,
    Nat.mul_add, Nat.zero_add]
  omega

theorem h200_dual_fp8_oom_single_copy_fits :
    metaH200Budget.hbmCapBytes < metaH200Budget.dualFp8.totalBytes ∧
      metaH200Budget.singleCopy128x128.totalBytes ≤ metaH200Budget.hbmCapBytes := by
  decide +kernel

-- This is the first win among the three sampled M values, not a claim about unsampled M.
theorem blockwise_bwd_transpose_crossover :
    (metaH200BlockwiseBackwardUs.filterMap fun (m, bf16, fp8) =>
      if fp8 < bf16 then some m else none) = [8192, 16384] ∧
    (metaH200BlockwiseBackwardUs.filterMap fun (m, bf16, fp8) =>
      if bf16 < fp8 then some m else none) = [4096] ∧
    (metaH200BlockwiseBackwardUs.all fun (m, _, _) =>
      hasPackedColMajorStrides (blockwiseScaleA m 14336) m) = true ∧
    hasPackedColMajorStrides (blockwiseScaleB 4096 14336) (4096 / 128) = true := by
  decide +kernel

-- Normalize step times to 100 * rate. Compare against LoRA at the same local
-- acceleration and against its measured step throughput (11,326 → 11,392 tok/s).
theorem inkling_moe_fp8_amdahl_lift :
    let rate := inklingGroupedFp8SpeedupHundredths
    let moeTime := CostRefinement.amdahlTime (45 * rate) 55 100
    let denseTime := CostRefinement.amdahlTime (85 * rate) 15 100
    0 < moeTime ∧
    115 * moeTime < 100 * denseTime ∧
    115 * moeTime * 11_392 < 100 * (100 * rate) * 11_326 := by
  decide +kernel

theorem gemma_n704_cta_wave_certificate :
    (List.map (fun tileN => ceilDiv 704 tileN * tileN - 704) [64, 128, 256]) = [0, 64, 64] ∧
    ctaTiles2D 640 704 128 128 64 = 1920 ∧
    512 ≤ (704 : Nat) ∧
    CostRefinement.waveActiveSMs (ceilDiv 640 128 * 64) (ceilDiv 704 128) 132 = 132 ∧
    waveTail (ctaTiles2D 640 704 128 128 64) 132 = 72 ∧
    waveSlots (ctaTiles2D 640 704 128 128 64) 132 = 1980 ∧
    132 - waveTail (ctaTiles2D 640 704 128 128 64) 132 = 60 ∧
    4 * ctaTiles2D 640 704 128 128 64 ≥ 3 * waveSlots (ctaTiles2D 640 704 128 128 64) 132 := by
  decide +kernel

-- If the N extent is the packed expert-row extent, the padded tail needs a clamp.
theorem gemma_n704_unclamped_packed_tail_overwrites :
    ∃ x r : Nat, x * 128 < 704 ∧ 704 ≤ (x + 1) * 128 ∧
      r < 128 ∧ 704 ≤ x * 128 + r ∧ x * 128 + r < 2 * 704 :=
  GroupedGemmBounds.unclamped_2d_tma_overwrites_next_expert 704 128
    (by decide +kernel) (by decide +kernel) (by decide +kernel)

private theorem reduced_objective_maximal (items : List Projection)
    (take other : Projection → Bool) (savings cost : Projection → Int) (num den : Int)
    (sign : ∀ p, p ∈ items →
      if take p then num * cost p ≤ den * savings p else den * savings p ≤ num * cost p) :
    den * projectionTotal savings other items - num * projectionTotal cost other items ≤
      den * projectionTotal savings take items - num * projectionTotal cost take items := by
  induction items with
  | nil => simp [projectionTotal]
  | cons p ps ih =>
    have hp := sign p List.mem_cons_self
    have hRest := ih (fun q hq => sign q (List.mem_cons_of_mem p hq))
    cases ht : take p <;> cases ho : other p <;>
      simp only [projectionTotal, ht, ho, Bool.false_eq_true, ↓reduceIte, Int.mul_add,
        Int.zero_add] at hp ⊢ <;> omega

theorem kkt_partition_optimal (items : List Projection) (take other : Projection → Bool)
    (savings cost : Projection → Int) (num den : Int)
    (hCheck : verifyKktPartition items take savings cost num den = true)
    (hBudget : projectionTotal cost other items ≤ projectionTotal cost take items) :
    projectionTotal savings other items ≤ projectionTotal savings take items := by
  simp only [verifyKktPartition, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true] at hCheck
  obtain ⟨⟨hNum, hDen⟩, hSigns⟩ := hCheck
  have hReduced := reduced_objective_maximal items take other savings cost num den (fun p hp => by
    have h := hSigns p hp
    cases ht : take p <;> simpa [ht] using h)
  have hCost := Int.mul_le_mul_of_nonneg_left hBudget hNum
  apply Int.le_of_mul_le_mul_left _ hDen
  omega

theorem gpt_oss_kkt_split_witness :
    verifyKktPartition gptOssProjections gptOssAsymmetric gptOssFlops gptOssModelCost 1 2 = true ∧
    projectionTotal gptOssModelCost gptOssAsymmetric gptOssProjections = 52 ∧
    projectionTotal gptOssFlops (fun _ => true) gptOssProjections = 72 ∧
    projectionTotal gptOssFlops gptOssAsymmetric gptOssProjections = 52 ∧
    projectionTotal gptOssFlops (gptOssSymmetric 4 19) gptOssProjections = 48 ∧
    projectionTotal gptOssFlops (gptOssSymmetric 5 18) gptOssProjections = 42 := by
  decide +kernel

theorem gpt_oss_asymmetric_split_optimal (other : Projection → Bool)
    (hBudget : projectionTotal gptOssModelCost other gptOssProjections ≤ 52) :
    projectionTotal gptOssFlops other gptOssProjections ≤ 52 := by
  obtain ⟨hCheck, hCost, _, hFlops, _, _⟩ := gpt_oss_kkt_split_witness
  rw [← hFlops]
  exact kkt_partition_optimal _ _ _ _ _ 1 2 hCheck (hCost ▸ hBudget)

/-- Filling at least `k` waves gives utilization at least `k / (k + 1)`. -/
theorem wave_quantization_lower_bound (tiles sms k : Nat)
    (hSms : 0 < sms) (hWaves : k * sms ≤ tiles) :
    k * waveSlots tiles sms ≤ (k + 1) * tiles := by
  have hSlots : waveSlots tiles sms < tiles + sms := by
    unfold waveSlots ceilDiv
    exact Nat.lt_of_le_of_lt (Nat.div_mul_le_self _ _) (by omega)
  calc
    k * waveSlots tiles sms ≤ k * (tiles + sms) := Nat.mul_le_mul_left k (Nat.le_of_lt hSlots)
    _ = k * tiles + k * sms := Nat.mul_add ..
    _ ≤ k * tiles + tiles := Nat.add_le_add_left hWaves _
    _ = (k + 1) * tiles := by simp [Nat.add_mul]

/-- At the same local speedup, moving more of the step onto the fast path saves time. -/
theorem amdahl_strict_dominance (r α₁ α₂ : Nat)
    (hFast : 100 < r) (hFrac : α₂ < α₁) (hLe : α₁ ≤ 100) :
    CostRefinement.amdahlTime ((100 - α₁) * r) α₁ 100 <
      CostRefinement.amdahlTime ((100 - α₂) * r) α₂ 100 := by
  let gap := α₁ - α₂
  have hFixed : (100 - α₂) * r = (100 - α₁) * r + gap * r := by
    rw [← Nat.add_mul]
    congr 1
    dsimp [gap]
    omega
  have hActive : α₁ * 100 = α₂ * 100 + gap * 100 := by
    rw [← Nat.add_mul]
    congr 1
    dsimp [gap]
    omega
  have hGain : gap * 100 < gap * r := Nat.mul_lt_mul_of_pos_left hFast (by dsimp [gap]; omega)
  unfold CostRefinement.amdahlTime
  omega

/-- The stride identity also holds for empty extents. -/
theorem packed_col_major_stride_valid (m k : Nat) :
    hasPackedColMajorStrides (blockwiseScaleA m k) m = true := by
  simp [hasPackedColMajorStrides, isColMajor, blockwiseScaleA, contiguousRows,
    TensorLayout2D.transpose]

private theorem threshold_reduced_objective_maximal {α : Type} (items : List α)
    (take other : α → Bool) (savings cost : α → Int) (num den : Int)
    (sign : ∀ p ∈ items,
      if take p then num * cost p ≤ den * savings p else den * savings p ≤ num * cost p) :
    den * selectionTotal savings other items - num * selectionTotal cost other items ≤
      den * selectionTotal savings take items - num * selectionTotal cost take items := by
  induction items with
  | nil => simp [selectionTotal]
  | cons p ps ih =>
    have hp := sign p List.mem_cons_self
    have hRest := ih (fun q hq => sign q (List.mem_cons_of_mem p hq))
    simp only [selectionTotal, List.map_cons, List.sum_cons] at hRest ⊢
    cases ht : take p <;> cases other p <;>
      simp only [ht, Bool.false_eq_true, ↓reduceIte] at hp <;>
      simp only [Bool.false_eq_true, ↓reduceIte, Int.mul_add, Int.zero_add] <;>
      omega

theorem kkt_threshold_selection_optimal {α : Type} (items : List α) (take other : α → Bool)
    (savings cost : α → Int) (num den : Int)
    (hCheck : verifyThresholdSelection items take savings cost num den = true)
    (hBudget : selectionTotal cost other items ≤ selectionTotal cost take items) :
    selectionTotal savings other items ≤ selectionTotal savings take items := by
  simp only [verifyThresholdSelection, Bool.and_eq_true, decide_eq_true_eq, List.all_eq_true]
    at hCheck
  obtain ⟨⟨hNum, hDen⟩, hSigns⟩ := hCheck
  have hReduced := threshold_reduced_objective_maximal items take other savings cost num den
    (fun p hp => by
      have h := hSigns p hp
      cases ht : take p <;> simpa [ht] using h)
  have hCost := Int.mul_le_mul_of_nonneg_left hBudget hNum
  apply Int.le_of_mul_le_mul_left _ hDen
  omega

end HaloCerts.APrioriGates
