module

public import HaloSpec
import Std

/-
Copyright 2026 Halo PTX Verifier Contributors.
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
-/

@[expose] public section

namespace HaloCerts.CostRefinement

theorem CostVec.seq_zero_left (a : CostVec) : CostVec.seq CostVec.zero a = a := by
  cases a
  simp [CostVec.seq, CostVec.zero]

theorem CostVec.seq_zero_right (a : CostVec) : CostVec.seq a CostVec.zero = a := by
  cases a
  simp [CostVec.seq, CostVec.zero]

theorem CostVec.seq_assoc (a b c : CostVec) :
    CostVec.seq (CostVec.seq a b) c = CostVec.seq a (CostVec.seq b c) := by
  cases a; cases b; cases c
  simp [CostVec.seq, Nat.add_assoc, Nat.max_assoc]

theorem CostVec.par_comm (a b : CostVec) : CostVec.par a b = CostVec.par b a := by
  cases a; cases b
  simp [CostVec.par, Nat.max_comm]

theorem CostVec.par_assoc (a b c : CostVec) :
    CostVec.par (CostVec.par a b) c = CostVec.par a (CostVec.par b c) := by
  cases a; cases b; cases c
  simp [CostVec.par, Nat.max_assoc]

theorem CostVec.par_idem (a : CostVec) : CostVec.par a a = a := by
  cases a
  simp [CostVec.par]

theorem CostVec.par_zero_left (a : CostVec) : CostVec.par CostVec.zero a = a := by
  cases a
  simp [CostVec.par, CostVec.zero]

theorem CostVec.seq_par_distrib_left (a b c : CostVec) :
    CostVec.seq a (CostVec.par b c) = CostVec.par (CostVec.seq a b) (CostVec.seq a c) := by
  cases a; cases b; cases c
  simp only [CostVec.seq, CostVec.par, CostVec.mk.injEq]
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> omega

theorem CostVec.scale_zero (c : CostVec) : CostVec.scale 0 c = CostVec.zero := by
  cases c
  simp [CostVec.scale, CostVec.zero]

theorem CostM.seq_pure_left_val {c : CostVec} {α β : Type} (a : α) (f : α → CostM c β) :
    (CostM.seq (CostM.pure a) f).val = (f a).val := rfl

theorem CostM.seq_pure_right_val {c : CostVec} {α : Type} (m : CostM c α) :
    (CostM.seq m CostM.pure).val = m.val := rfl

theorem pipeTime_mono (hw : HwProfile) {a b : CostVec} (h : CostLe a b) :
    pipeTime hw a ≤ pipeTime hw b := by
  rcases h with ⟨hHbm, hWgmma, hFfma, hL2, _, _, _⟩
  have h1 : (a.hbmBytes + a.l2MissBytes) / hw.hbmBps ≤
      (b.hbmBytes + b.l2MissBytes) / hw.hbmBps :=
    Nat.div_le_div_right (Nat.add_le_add hHbm hL2)
  have h2 : a.wgmmaOps / hw.wgmmaOpsPerSec ≤ b.wgmmaOps / hw.wgmmaOpsPerSec :=
    Nat.div_le_div_right hWgmma
  have h3 : a.ffmaOps / hw.ffmaOpsPerSec ≤ b.ffmaOps / hw.ffmaOpsPerSec :=
    Nat.div_le_div_right hFfma
  unfold pipeTime
  omega

theorem evalTime_mono (hw : HwProfile) {a b : CostVec} (h : CostLe a b) :
    evalTime hw a ≤ evalTime hw b := by
  have hPipe := pipeTime_mono hw h
  have hSync : a.hostSyncs * hw.hostSyncCost ≤ b.hostSyncs * hw.hostSyncCost :=
    Nat.mul_le_mul_right hw.hostSyncCost h.2.2.2.2.1
  exact Nat.add_le_add hPipe hSync

theorem evalTime_par_le_seq (hw : HwProfile) (a b : CostVec) :
    evalTime hw (CostVec.par a b) ≤ evalTime hw (CostVec.seq a b) := by
  apply evalTime_mono hw
  refine ⟨?_, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> simp [CostVec.par, CostVec.seq] <;> omega

theorem costRefines_refl (hw : HwProfile) (c : CostVec) :
    CostRefines hw c c :=
  ⟨Nat.le_refl _, Nat.le_refl _, id⟩

theorem costRefines_trans {hw : HwProfile} {a b c : CostVec}
    (hab : CostRefines hw a b) (hbc : CostRefines hw b c) :
    CostRefines hw a c :=
  ⟨Nat.le_trans hab.1 hbc.1,
   Nat.le_trans hab.2.1 hbc.2.1,
   fun hc => hab.2.2 (hbc.2.2 hc)⟩

theorem no_free_hbm_lunch (hw : HwProfile) (cand base : CostVec)
    (hFfmaDom : evalTime hw base < cand.ffmaOps / hw.ffmaOpsPerSec) :
    ¬ CostRefines hw cand base := by
  intro hRef
  have hFfmaLe : cand.ffmaOps / hw.ffmaOpsPerSec ≤ evalTime hw cand := by
    unfold evalTime pipeTime
    omega
  have hTimeLe := hRef.1
  omega

theorem no_free_hbm_lunch_exists (hw : HwProfile)
    (hHbmPos : 0 < hw.hbmBps) (hFfmaPos : 0 < hw.ffmaOpsPerSec) :
    ∃ cand base : CostVec, cand.hbmBytes < base.hbmBytes ∧ ¬ CostRefines hw cand base := by
  let base : CostVec := { CostVec.zero with hbmBytes := hw.hbmBps }
  let cand : CostVec := { CostVec.zero with ffmaOps := 2 * hw.ffmaOpsPerSec }
  refine ⟨cand, base, ?_, ?_⟩
  · simpa [cand, base, CostVec.zero] using hHbmPos
  · apply no_free_hbm_lunch hw cand base
    have hBaseTime : evalTime hw base = 1 := by
      simp [evalTime, pipeTime, base, CostVec.zero, Nat.div_self hHbmPos]
    have hCandFfma : cand.ffmaOps / hw.ffmaOpsPerSec = 2 := by
      simp only [cand]
      rw [Nat.mul_div_cancel 2 hFfmaPos]
    omega

private theorem div_strict_slowdown {work a b : Nat}
    (ha : 0 < a) (hab : a < b) (hWork : a * b ≤ work) :
    work / b < work / a := by
  have hb : 0 < b := Nat.lt_trans ha hab
  have hq : a ≤ work / b := by
    rw [Nat.le_div_iff_mul_le hb]
    exact hWork
  have h1 : (work / b + 1) * a ≤ work / b * b := by
    have hDiff : 1 ≤ b - a := by omega
    have hStep : a ≤ (work / b) * (b - a) := by
      calc a = a * 1 := (Nat.mul_one a).symm
        _ ≤ (work / b) * (b - a) := Nat.mul_le_mul hq hDiff
    have hSplit : (work / b) * b = (work / b) * a + (work / b) * (b - a) := by
      rw [← Nat.mul_add, Nat.add_sub_cancel' (Nat.le_of_lt hab)]
    rw [Nat.add_mul, Nat.one_mul, hSplit]
    exact Nat.add_le_add_left hStep ((work / b) * a)
  have h2 : (work / b) * b ≤ work := by
    rw [Nat.mul_comm]
    exact Nat.mul_div_le work b
  have h3 : (work / b + 1) * a ≤ work := Nat.le_trans h1 h2
  have h4 : work / b + 1 ≤ work / a := (Nat.le_div_iff_mul_le ha).mpr h3
  omega

theorem sm90_wgmma_eligible (hw : HwProfile) (base cand : CostVec)
    (work : Nat)
    (hFfmaPos : 0 < hw.ffmaOpsPerSec)
    (hPipeSlowdown : hw.ffmaOpsPerSec < hw.wgmmaOpsPerSec)
    (hWorkLarge : hw.ffmaOpsPerSec * hw.wgmmaOpsPerSec ≤ work)
    (hBaseWgmma : base.wgmmaOps = work)
    (hBaseFfma : base.ffmaOps = 0)
    (hCandFfma : cand.ffmaOps = work)
    (hSyncLe : base.hostSyncs ≤ cand.hostSyncs)
    (hSlowdownExceedsHbm :
      (base.hbmBytes + base.l2MissBytes) / hw.hbmBps < work / hw.ffmaOpsPerSec) :
    ¬ CostRefines hw cand base := by
  have hWgmmaLtFfma : work / hw.wgmmaOpsPerSec < work / hw.ffmaOpsPerSec :=
    div_strict_slowdown hFfmaPos hPipeSlowdown hWorkLarge
  intro hRef
  have hBasePipe : pipeTime hw base < work / hw.ffmaOpsPerSec := by
    unfold pipeTime
    simp only [hBaseWgmma, hBaseFfma, Nat.zero_div, Nat.max_zero]
    exact Nat.max_lt.mpr ⟨hSlowdownExceedsHbm, hWgmmaLtFfma⟩
  have hCandPipe : work / hw.ffmaOpsPerSec ≤ pipeTime hw cand := by
    unfold pipeTime
    rw [hCandFfma]
    omega
  have hSyncCost : base.hostSyncs * hw.hostSyncCost ≤ cand.hostSyncs * hw.hostSyncCost :=
    Nat.mul_le_mul_right hw.hostSyncCost hSyncLe
  have hTimeLt : evalTime hw base < evalTime hw cand := by
    unfold evalTime
    omega
  have hTimeLe := hRef.1
  omega

theorem inner_dominates_outer (hw : HwProfile) (base cand : CostVec)
    (candWorkingSet innerStreamBytes : Nat)
    (hOverflow : hw.l2CapBytes < candWorkingSet)
    (hCandMiss : cand.l2MissBytes = l2CapacityMiss hw.l2CapBytes candWorkingSet innerStreamBytes)
    (hHbmBpsPos : 0 < hw.hbmBps)
    (hInnerExceedsOuter :
      base.hbmBytes + base.l2MissBytes + hw.hbmBps ≤ cand.hbmBytes + innerStreamBytes)
    (hBaseMemBound : pipeTime hw base = (base.hbmBytes + base.l2MissBytes) / hw.hbmBps)
    (hSyncLe : base.hostSyncs ≤ cand.hostSyncs) :
    ¬ CostRefines hw cand base := by
  have hMissEq : cand.l2MissBytes = innerStreamBytes := by
    rw [hCandMiss]
    unfold l2CapacityMiss
    have hNotLe : ¬ candWorkingSet ≤ hw.l2CapBytes := Nat.not_le_of_gt hOverflow
    simp [hNotLe]
  have hDivSucc :
      (base.hbmBytes + base.l2MissBytes) / hw.hbmBps + 1 ≤
      (cand.hbmBytes + cand.l2MissBytes) / hw.hbmBps := by
    rw [hMissEq]
    calc (base.hbmBytes + base.l2MissBytes) / hw.hbmBps + 1
        = (base.hbmBytes + base.l2MissBytes + hw.hbmBps) / hw.hbmBps := by
            rw [Nat.add_div_right _ hHbmBpsPos]
      _ ≤ (cand.hbmBytes + innerStreamBytes) / hw.hbmBps :=
            Nat.div_le_div_right hInnerExceedsOuter
  intro hRef
  have hCandPipe : (cand.hbmBytes + cand.l2MissBytes) / hw.hbmBps ≤ pipeTime hw cand := by
    unfold pipeTime
    omega
  have hSyncCost : base.hostSyncs * hw.hostSyncCost ≤ cand.hostSyncs * hw.hostSyncCost :=
    Nat.mul_le_mul_right hw.hostSyncCost hSyncLe
  have hTimeLt : evalTime hw base < evalTime hw cand := by
    unfold evalTime
    rw [hBaseMemBound]
    omega
  have hTimeLe := hRef.1
  omega

theorem amdahl_zero_reachability (fixedTime baseBranchTime candBranchTime : Nat) :
    amdahlTime fixedTime 0 candBranchTime = amdahlTime fixedTime 0 baseBranchTime := by
  simp [amdahlTime]

theorem amdahl_zero_reachability_costVec (hw : HwProfile)
    (fixed baseBranch candBranch : CostVec) :
    evalTime hw (CostVec.seq fixed (CostVec.scale 0 candBranch)) =
      evalTime hw (CostVec.seq fixed (CostVec.scale 0 baseBranch)) := by
  rw [CostVec.scale_zero, CostVec.scale_zero]

theorem homogeneous_planCost_eq_counts (spec : LayerSpec) (tiers : List LayerTier) :
    planCost (tiers.map (fun t => (spec, t))) =
      countTier .offload tiers * spec.offloadCost +
      countTier .recompute tiers * spec.recomputeCost := by
  induction tiers with
  | nil =>
    simp [planCost, countTier]
  | cons t ts ih =>
    cases t <;> simp [planCost, tierCost, countTier, ih, Nat.add_mul] <;> omega

theorem homogeneous_laminar_dp_eq_greedy (spec : LayerSpec)
    (dpPlan greedyPlan : List LayerTier)
    (hOffload : countTier .offload dpPlan = countTier .offload greedyPlan)
    (hRecompute : countTier .recompute dpPlan = countTier .recompute greedyPlan) :
    planCost (dpPlan.map (fun t => (spec, t))) =
      planCost (greedyPlan.map (fun t => (spec, t))) := by
  rw [homogeneous_planCost_eq_counts, homogeneous_planCost_eq_counts, hOffload, hRecompute]

theorem pareto_dominates_refines (hw : HwProfile) (cand base : CostVec)
    (hDom : CostLe cand base) :
    CostRefines hw cand base := by
  refine ⟨evalTime_mono hw hDom, hDom.2.2.2.2.2.2, ?_⟩
  intro hBaseReg
  exact Nat.le_trans hDom.2.2.2.2.2.1 hBaseReg

theorem strict_pareto_dominates_refines (hw : HwProfile) (cand base : CostVec)
    (hDom : CostLe cand base)
    (hStrict : pipeTime hw cand < pipeTime hw base ∨
               (cand.hostSyncs < base.hostSyncs ∧ 0 < hw.hostSyncCost)) :
    CostRefines hw cand base ∧ evalTime hw cand < evalTime hw base := by
  refine ⟨pareto_dominates_refines hw cand base hDom, ?_⟩
  have hPipeLe : pipeTime hw cand ≤ pipeTime hw base := pipeTime_mono hw hDom
  have hSyncLe : cand.hostSyncs * hw.hostSyncCost ≤ base.hostSyncs * hw.hostSyncCost :=
    Nat.mul_le_mul_right hw.hostSyncCost hDom.2.2.2.2.1
  unfold evalTime
  rcases hStrict with hPipeLt | ⟨hSyncLt, hSyncCostPos⟩
  · omega
  · have hSyncCostLt : cand.hostSyncs * hw.hostSyncCost < base.hostSyncs * hw.hostSyncCost :=
      Nat.mul_lt_mul_of_pos_right hSyncLt hSyncCostPos
    omega

theorem fp8HwProfile_slow_eq (hw : HwProfile) :
    fp8HwProfile hw false = hw := by
  cases hw
  rfl

theorem fp8_unfused_cast_no_free_lunch (hw : HwProfile) (bf16Base fp8Cand : CostVec)
    (extraHbmBytes : Nat)
    (hHbmPos : 0 < hw.hbmBps)
    (hExtraHbm : hw.hbmBps ≤ extraHbmBytes)
    (hCandHbm : fp8Cand.hbmBytes = bf16Base.hbmBytes + extraHbmBytes)
    (hL2Le : bf16Base.l2MissBytes ≤ fp8Cand.l2MissBytes)
    (hSyncLe : bf16Base.hostSyncs ≤ fp8Cand.hostSyncs)
    (hBaseMemBound :
      pipeTime hw bf16Base = (bf16Base.hbmBytes + bf16Base.l2MissBytes) / hw.hbmBps) :
    ¬ CostRefines (fp8HwProfile hw false) fp8Cand bf16Base ∧
    evalTime hw bf16Base < evalTime (fp8HwProfile hw false) fp8Cand := by
  rw [fp8HwProfile_slow_eq]
  have hBytesGe :
      bf16Base.hbmBytes + bf16Base.l2MissBytes + hw.hbmBps ≤
        fp8Cand.hbmBytes + fp8Cand.l2MissBytes := by
    rw [hCandHbm]
    omega
  have hDivSucc :
      (bf16Base.hbmBytes + bf16Base.l2MissBytes) / hw.hbmBps + 1 ≤
        (fp8Cand.hbmBytes + fp8Cand.l2MissBytes) / hw.hbmBps := by
    calc (bf16Base.hbmBytes + bf16Base.l2MissBytes) / hw.hbmBps + 1
        = (bf16Base.hbmBytes + bf16Base.l2MissBytes + hw.hbmBps) / hw.hbmBps := by
            rw [Nat.add_div_right _ hHbmPos]
      _ ≤ (fp8Cand.hbmBytes + fp8Cand.l2MissBytes) / hw.hbmBps :=
            Nat.div_le_div_right hBytesGe
  have hCandPipe : (fp8Cand.hbmBytes + fp8Cand.l2MissBytes) / hw.hbmBps ≤ pipeTime hw fp8Cand := by
    unfold pipeTime
    omega
  have hSyncCost : bf16Base.hostSyncs * hw.hostSyncCost ≤ fp8Cand.hostSyncs * hw.hostSyncCost :=
    Nat.mul_le_mul_right hw.hostSyncCost hSyncLe
  have hTimeLt : evalTime hw bf16Base < evalTime hw fp8Cand := by
    unfold evalTime
    rw [hBaseMemBound]
    omega
  refine ⟨?_, hTimeLt⟩
  intro hRef
  have hTimeLe := hRef.1
  omega

theorem fp8_unfused_cast_seq_dominated (hw : HwProfile)
    (bf16Base fp8Gemm castCost : CostVec)
    (hHbmPos : 0 < hw.hbmBps)
    (hCastHbm : hw.hbmBps ≤ castCost.hbmBytes)
    (hGemmGe : evalTime hw bf16Base ≤ evalTime (fp8HwProfile hw false) fp8Gemm) :
    evalTime hw bf16Base < evalTime (fp8HwProfile hw false) fp8Gemm + evalTime hw castCost := by
  have hCastPos : 0 < evalTime hw castCost := by
    have hDivPos : 1 ≤ (castCost.hbmBytes + castCost.l2MissBytes) / hw.hbmBps := by
      rw [Nat.le_div_iff_mul_le hHbmPos]
      omega
    unfold evalTime pipeTime
    omega
  omega

theorem wave_occupancy_underfill_penalty
    (mTilesCand nTilesCand mTilesBase nTilesBase smCount smOpsPerSec : Nat)
    (hUnderfill : mTilesCand * nTilesCand < smCount)
    (hBaseMoreTiles : mTilesCand * nTilesCand < mTilesBase * nTilesBase)
    (hSmOpsPos : 0 < smOpsPerSec) :
    waveActiveSMs mTilesCand nTilesCand smCount <
      waveActiveSMs mTilesBase nTilesBase smCount ∧
    waveActiveSMs mTilesCand nTilesCand smCount * smOpsPerSec <
      waveActiveSMs mTilesBase nTilesBase smCount * smOpsPerSec := by
  have hUtil :
      waveActiveSMs mTilesCand nTilesCand smCount <
        waveActiveSMs mTilesBase nTilesBase smCount := by
    unfold waveActiveSMs
    omega
  exact ⟨hUtil, Nat.mul_lt_mul_of_pos_right hUtil hSmOpsPos⟩

end HaloCerts.CostRefinement

end
