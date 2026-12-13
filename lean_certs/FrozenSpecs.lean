module

public import HaloSpec

/-!
# Immutable Specification Freeze (`FrozenSpecs`)

Proof-independent specification freeze: imports ONLY `HaloSpec` (never the
proof library `HaloCerts`). Canonical `Prop` definitions freezing exact theorem
statements for the Halo certificate suite (all 7 core tracks plus `TreeRoundoff`,
`PipelineCompose`, `TapedAutograd`, `CostRefinement`, `KernelDyadicBound`, and
`FuelKernelize`).

No `sorry` declarations appear here: `Audit.lean` verifies compile-time
definitional type equality (`example : FrozenSpecs.<name> := @HaloCerts.<mod>.<name>`)
so any silent weakening or statement drift hard-fails elaboration.
-/

@[expose] public section

namespace FrozenSpecs

-- Track 1: BF16Archive
def unpack_pack_exact_spec : Prop :=
  ∀ (sign : BitVec 1) (exp : BitVec 8) (mantissa : BitVec 7),
    HaloCerts.BF16Archive.unpack (HaloCerts.BF16Archive.pack sign exp mantissa) =
      (sign, exp, mantissa)

def pack_unpack_exact_spec : Prop :=
  ∀ (bits : BitVec 16),
    let (sign, exp, mantissa) := HaloCerts.BF16Archive.unpack bits
    HaloCerts.BF16Archive.pack sign exp mantissa = bits

-- Track 2: GroupedGemmBounds
def clamped_3d_tile_in_bounds_spec : Prop :=
  ∀ (g M blockM x r : Nat), x * blockM + r < M →
    g * M + (x * blockM + r) < (g + 1) * M

def unclamped_2d_tma_overwrites_next_expert_spec : Prop :=
  ∀ (M blockM : Nat), M % blockM ≠ 0 → 0 < M → 0 < blockM →
    ∃ x r : Nat, x * blockM < M ∧ M ≤ (x + 1) * blockM ∧
      r < blockM ∧ M ≤ x * blockM + r ∧ x * blockM + r < 2 * M

-- Track 3: OnlineSoftmaxGuard
def unguarded_masked_subtraction_is_nan_spec : Prop :=
  HaloCerts.OnlineSoftmaxGuard.subtract none none = .nan

def guarded_delta_ne_nan_spec : Prop :=
  ∀ (old next : Option Int), HaloCerts.OnlineSoftmaxGuard.guardedDelta old next ≠ .nan

def guarded_run_invariant_spec : Prop :=
  ∀ (old : Option Int) (blocks : List (Option Int)),
    (HaloCerts.OnlineSoftmaxGuard.run old blocks).1 =
        blocks.foldl HaloCerts.OnlineSoftmaxGuard.extendedMax old ∧
      .nan ∉ (HaloCerts.OnlineSoftmaxGuard.run old blocks).2

-- Track 4: EPConsensus
def max_neg_consensus_iff_all_equal_spec : Prop :=
  ∀ (vs : List Int),
    (HaloCerts.EPConsensus.reducePair vs).1 + (HaloCerts.EPConsensus.reducePair vs).2 = 0 ↔
      ∀ x ∈ vs, ∀ y ∈ vs, x = y

-- Track 5: RelativeAttnBounds
def causal_window_exact_spec : Prop :=
  ∀ {seqLen : Nat} (plan : HaloCerts.RelativeAttnBounds.WindowPlan seqLen)
    (q : Fin seqLen) (k : Nat),
    k ∈ HaloCerts.RelativeAttnBounds.windowKeys plan q ↔
      plan.docStart q ≤ k ∧ k ≤ q.val

def accessed_key_in_bounds_spec : Prop :=
  ∀ {seqLen : Nat} (plan : HaloCerts.RelativeAttnBounds.WindowPlan seqLen)
    (q : Fin seqLen) (k : Nat),
    k ∈ HaloCerts.RelativeAttnBounds.windowKeys plan q →
      0 ≤ k ∧ plan.docStart q ≤ k ∧ k ≤ q.val ∧ q.val < seqLen

def stale_version_invalidates_spec : Prop :=
  ∀ {seqLen : Nat} (cached : HaloCerts.RelativeAttnBounds.CachedPlan seqLen)
    (currentVersion : Nat),
    cached.version ≠ currentVersion →
      HaloCerts.RelativeAttnBounds.lookup cached currentVersion = none

-- Track 6: TokenChunkEquiv
def encode_chunks_equiv_spec.{u, v} : Prop :=
  ∀ {Doc : Type u} {Token : Type v} (encode : Doc → List Token) (chunks : List (List Doc)),
    (chunks.map (HaloCerts.TokenChunkEquiv.encodeDocuments encode)).flatten =
      HaloCerts.TokenChunkEquiv.encodeDocuments encode chunks.flatten

-- Track 7: PtxMbarSync
def no_sync_reachable_deadlock_spec : Prop :=
  ∃ s, HaloCerts.PtxMbarSync.Reachable false 0 s ∧ s.tile = 0 ∧
    HaloCerts.PtxMbarSync.consumerTile s = 1 ∧
    HaloCerts.PtxMbarSync.barPhase s = HaloCerts.PtxMbarSync.phase 1 ∧
    s.passed HaloCerts.PtxMbarSync.elected = true ∧
    (∀ lane : HaloCerts.PtxMbarSync.Lane, lane ≠ HaloCerts.PtxMbarSync.elected →
      s.passed lane = false) ∧
    HaloCerts.PtxMbarSync.deadlocked false s

def syncwarp_deadlock_free_spec : Prop :=
  ∀ (w : Nat) (s : HaloCerts.PtxMbarSync.State),
    HaloCerts.PtxMbarSync.Reachable true w s →
      ∃ t, HaloCerts.PtxMbarSync.Step true s t

-- Extension: TreeRoundoff
def treeDepth_le_linear_spec : Prop :=
  ∀ (d : Nat), d ≤ 2 ^ d - 1

def bf16_rn_truncation_bound_spec : Prop :=
  ∀ (x : Nat),
    HaloCerts.TreeRoundoff.bf16RN x ≤ x + 2 ^ 15 ∧
    x ≤ HaloCerts.TreeRoundoff.bf16RN x + 2 ^ 15

def tree_gamma_bound_spec : Prop :=
  ∀ {q d mass : Nat} {exactSum rounded : Int},
    HaloCerts.TreeRoundoff.RoundedSum q d exactSum rounded mass →
    ∀ (k : Nat), q = k + d →
      k * (rounded - exactSum).natAbs ≤ d * mass

-- Extension: PipelineCompose
def frame_preserved_across_kernel_spec : Prop :=
  ∀ (write : HaloCerts.PipelineCompose.Span) (before after : HaloCerts.PipelineCompose.Memory),
    HaloCerts.PipelineCompose.WritesOnly write before after →
    ∀ (addr : Nat), ¬ write.contains addr →
      after addr = before addr

def cross_stream_needs_event_spec : Prop :=
  ∀ {commands : Nat → HaloCerts.PipelineCompose.Command} {a b : Nat},
    HaloCerts.PipelineCompose.StreamEventOrdered commands a b →
    (commands a).stream ≠ (commands b).stream →
    ∃ record wait src dst generation, a ≤ record ∧ record < wait ∧ wait ≤ b ∧
      src ≠ dst ∧ commands record = .recordEvent src generation ∧
      commands wait = .waitEvent dst generation

def composed_pipeline_sound_spec : Prop :=
  ∀ {commands : Nat → HaloCerts.PipelineCompose.Command} {producer consumer : Nat}
    {live : HaloCerts.PipelineCompose.Span}
    {produced atConsumer : HaloCerts.PipelineCompose.Memory}
    (schedule : HaloCerts.PipelineCompose.Schedule commands),
    HaloCerts.PipelineCompose.StreamEventOrdered commands producer consumer →
    HaloCerts.PipelineCompose.FramedSteps live produced atConsumer →
    ∀ (ready : HaloCerts.PipelineCompose.Memory → Prop),
      ready produced →
      (∀ m n : HaloCerts.PipelineCompose.Memory,
        (∀ addr, live.contains addr → m addr = n addr) → ready m → ready n) →
      schedule.finish producer < schedule.start consumer ∧
        (∀ addr, live.contains addr → atConsumer addr = produced addr) ∧ ready atConsumer

def lipschitz_error_compose_spec : Prop :=
  ∀ (gHat fyHat fy : Int) (L e_prod e_cons : Nat),
    (fyHat - fy).natAbs ≤ L * e_prod →
    (gHat - fyHat).natAbs ≤ e_cons →
    (gHat - fy).natAbs ≤ e_cons + L * e_prod

-- Extension: TapedAutograd
def tape_pop_many_push_many_spec : Prop :=
  ∀ (t : HaloCerts.TapedAutograd.Tape) (xs : List HaloCerts.TapedAutograd.Slot),
    HaloCerts.TapedAutograd.tapePopMany (HaloCerts.TapedAutograd.tapePushMany t xs) xs.length =
      some (xs.reverse, t)

def glue_balanced_spec : Prop :=
  ∀ (a b : HaloCerts.TapedAutograd.TapedBlock),
    HaloCerts.TapedAutograd.BalancedBlock a →
    HaloCerts.TapedAutograd.BalancedBlock b →
    HaloCerts.TapedAutograd.BalancedBlock (HaloCerts.TapedAutograd.glue a b)

def drop_recompute_congruent_spec : Prop :=
  ∀ (t : HaloCerts.TapedAutograd.Tape) (saved : HaloCerts.TapedAutograd.Slot)
    (thunk : HaloCerts.TapedAutograd.RecomputeThunk)
    (refEnv : Nat → Nat) (env : Nat → Option Nat) (expected : Nat),
    HaloCerts.TapedAutograd.ThunkFaithful thunk refEnv expected →
    HaloCerts.TapedAutograd.DepsOnTape thunk.deps t →
    (∀ s ∈ t, env s.uid = some (refEnv s.uid)) →
    let recomputeMarker : HaloCerts.TapedAutograd.Slot :=
      { uid := saved.uid, bytes := 0, tier := .recompute }
    (HaloCerts.TapedAutograd.tapePop (HaloCerts.TapedAutograd.tapePush t saved)).map Prod.snd =
      (HaloCerts.TapedAutograd.tapePop (HaloCerts.TapedAutograd.tapePush t recomputeMarker)).map Prod.snd ∧
    thunk.recompute env = some expected

-- Extension: CostRefinement
def no_free_hbm_lunch_spec : Prop :=
  ∀ (hw : HaloCerts.CostRefinement.HwProfile) (cand base : HaloCerts.CostRefinement.CostVec),
    HaloCerts.CostRefinement.evalTime hw base < cand.ffmaOps / hw.ffmaOpsPerSec →
    ¬ HaloCerts.CostRefinement.CostRefines hw cand base

def sm90_wgmma_eligible_spec : Prop :=
  ∀ (hw : HaloCerts.CostRefinement.HwProfile) (base cand : HaloCerts.CostRefinement.CostVec)
    (work : Nat),
    0 < hw.ffmaOpsPerSec →
    hw.ffmaOpsPerSec < hw.wgmmaOpsPerSec →
    hw.ffmaOpsPerSec * hw.wgmmaOpsPerSec ≤ work →
    base.wgmmaOps = work →
    base.ffmaOps = 0 →
    cand.ffmaOps = work →
    base.hostSyncs ≤ cand.hostSyncs →
    (base.hbmBytes + base.l2MissBytes) / hw.hbmBps < work / hw.ffmaOpsPerSec →
    ¬ HaloCerts.CostRefinement.CostRefines hw cand base

def strict_pareto_dominates_refines_spec : Prop :=
  ∀ (hw : HaloCerts.CostRefinement.HwProfile) (cand base : HaloCerts.CostRefinement.CostVec),
    HaloCerts.CostRefinement.CostLe cand base →
    (HaloCerts.CostRefinement.pipeTime hw cand < HaloCerts.CostRefinement.pipeTime hw base ∨
      (cand.hostSyncs < base.hostSyncs ∧ 0 < hw.hostSyncCost)) →
    HaloCerts.CostRefinement.CostRefines hw cand base ∧
      HaloCerts.CostRefinement.evalTime hw cand < HaloCerts.CostRefinement.evalTime hw base

-- Extension: KernelDyadicBound
def checkForm_sound_spec : Prop :=
  ∀ (slackScale : Nat) (p : HaloCerts.KernelDyadicBound.Form)
    (witness : List HaloCerts.KernelDyadicBound.Form)
    (v : Nat → Int) (E : Nat) (val : Int),
    HaloCerts.KernelDyadicBound.checkForm slackScale p witness = true →
    HaloCerts.KernelDyadicBound.Eval v p val →
    (∀ i : Nat, (v i * v i).natAbs ≤ E) →
    -(HaloCerts.KernelDyadicBound.denominator : Int) * (E : Int) ≤ (slackScale : Int) * val

def psd3_certified_spec : Prop :=
  ∃ w, HaloCerts.KernelDyadicBound.checkForm 16 HaloCerts.KernelDyadicBound.psd3ShiftedForm w = true

def lyapunov4_certified_spec : Prop :=
  ∃ w, HaloCerts.KernelDyadicBound.checkForm 16 HaloCerts.KernelDyadicBound.lyap4ShiftedForm w = true

def psd3_coercive_spec : Prop :=
  ∀ (v : Nat → Int),
    3 * HaloCerts.KernelDyadicBound.sumSq3 v ≤ 4 * HaloCerts.KernelDyadicBound.psd3Quad v

def lyapunov4_contraction_spec : Prop :=
  ∀ (v : Nat → Int),
    HaloCerts.KernelDyadicBound.sumSq4 (HaloCerts.KernelDyadicBound.lyapStep4 v) ≤
      11 * HaloCerts.KernelDyadicBound.sumSq4 v

-- Extension: FuelKernelize (NativeTrust arXiv:2611.00373v1)
def fixFuelAux_eq_spec.{u, v} : Prop :=
  ∀ {α : Sort u} {r : α → α → Prop} {C : α → Sort v}
    (hwf : WellFounded r) (F : ∀ x, (∀ y, r y x → C y) → C x)
    (n : Nat) (x : α),
    HaloCerts.FuelKernelize.fixFuelAux hwf F n x = WellFounded.fix hwf F x

def fix_eq_fixFuel_spec.{u, v} : Prop :=
  ∀ {α : Sort u} {r : α → α → Prop} {C : α → Sort v}
    (hwf : WellFounded r) (F : ∀ x, (∀ y, r y x → C y) → C x),
    @WellFounded.fix α C r hwf F = @HaloCerts.FuelKernelize.fixFuel α r C hwf F

def wfMergeSort_eq_fuel_spec : Prop :=
  HaloCerts.FuelKernelize.wfMergeSort = HaloCerts.FuelKernelize.fuelMergeSort

def wfIntervalAllPos_eq_fuel_spec : Prop :=
  ∀ (p : HaloCerts.FuelKernelize.QuadPoly),
    HaloCerts.FuelKernelize.wfIntervalAllPos p = HaloCerts.FuelKernelize.fuelIntervalAllPos p

def wfIntervalAllPos_sound_spec : Prop :=
  ∀ (p : HaloCerts.FuelKernelize.QuadPoly) (box : HaloCerts.FuelKernelize.IntBox),
    HaloCerts.FuelKernelize.wfIntervalAllPos p box = true →
    ∀ x : Int, box.lo ≤ x → x ≤ box.hi → 0 < p.eval x

def wfMergeSort_benchmark32_certified_spec : Prop :=
  HaloCerts.FuelKernelize.wfMergeSort HaloCerts.FuelKernelize.benchmarkList32 = List.range 32

def wfMergeSort_benchmark32_sorted_spec : Prop :=
  HaloCerts.FuelKernelize.isSortedNat
    (HaloCerts.FuelKernelize.wfMergeSort HaloCerts.FuelKernelize.benchmarkList32) = true

def shiftedQuad_interval_certified_spec : Prop :=
  HaloCerts.FuelKernelize.wfIntervalAllPos HaloCerts.FuelKernelize.shiftedQuadPoly ⟨0, 16⟩ = true

def shiftedQuad_pos_on_0_16_spec : Prop :=
  ∀ (x : Int), 0 ≤ x → x ≤ 16 → 0 < HaloCerts.FuelKernelize.shiftedQuadPoly.eval x

open HaloCerts.CostRefinement in
def wave_occupancy_underfill_penalty_spec : Prop :=
  ∀ (mTilesCand nTilesCand mTilesBase nTilesBase smCount smOpsPerSec : Nat),
    mTilesCand * nTilesCand < smCount →
    mTilesCand * nTilesCand < mTilesBase * nTilesBase →
    0 < smOpsPerSec →
    waveActiveSMs mTilesCand nTilesCand smCount <
        waveActiveSMs mTilesBase nTilesBase smCount ∧
    waveActiveSMs mTilesCand nTilesCand smCount * smOpsPerSec <
        waveActiveSMs mTilesBase nTilesBase smCount * smOpsPerSec

open HaloCerts.CostRefinement in
def fp8_unfused_cast_no_free_lunch_spec : Prop :=
  ∀ (hw : HwProfile) (bf16Base fp8Cand : CostVec) (extraHbmBytes : Nat),
    0 < hw.hbmBps →
    hw.hbmBps ≤ extraHbmBytes →
    fp8Cand.hbmBytes = bf16Base.hbmBytes + extraHbmBytes →
    bf16Base.l2MissBytes ≤ fp8Cand.l2MissBytes →
    bf16Base.hostSyncs ≤ fp8Cand.hostSyncs →
    pipeTime hw bf16Base = (bf16Base.hbmBytes + bf16Base.l2MissBytes) / hw.hbmBps →
    ¬ CostRefines (fp8HwProfile hw false) fp8Cand bf16Base ∧
    evalTime hw bf16Base < evalTime (fp8HwProfile hw false) fp8Cand

open HaloCerts.APrioriGates in
def transpose_rowMajor_is_colMajor_spec : Prop :=
  ∀ (t : TensorLayout2D),
    isRowMajor t = true →
    isColMajor t.transpose = true

open HaloCerts.APrioriGates in
def sm90_tn_validator_sound_spec : Prop :=
  ∀ (matB : TensorLayout2D) (baseBytes : Nat),
    isSm90CublasLtTNValid matB baseBytes = true →
    matB.stride0 = 1 ∧ matB.rows ≤ matB.stride1 ∧
      baseBytes % 16 = 0 ∧ matB.stride1 * matB.elemBits % 128 = 0

open HaloCerts.APrioriGates in
def rowMajor_matB_rejected_spec : Prop :=
  ∀ (k n elemBits baseBytes : Nat),
    1 < k →
    isSm90CublasLtTNValid (contiguousRows k n elemBits) baseBytes = false

open HaloCerts.APrioriGates in
def reusable_transpose_scratch_preserves_tn_spec : Prop :=
  ∀ (scratch : TensorLayout2D) (baseBytes : Nat),
    isRowMajor scratch = true →
    is16BAligned baseBytes scratch.stride0 scratch.elemBits = true →
    0 < scratch.rows →
    0 < scratch.cols →
    0 < scratch.elemBits →
    isSm90CublasLtTNValid scratch.transpose baseBytes = true ∧
      ∀ row col : Nat, scratch.transpose.offset col row = scratch.offset row col

open HaloCerts.APrioriGates in
def dual_fp8_exceeds_single_copy_spec : Prop :=
  ∀ (b : VramBudget),
    0 < b.paramCount →
    b.dualFp8.totalBytes = b.singleCopy128x128.totalBytes + 3 * b.paramCount ∧
      b.singleCopy128x128.totalBytes < b.dualFp8.totalBytes

open HaloCerts.APrioriGates in
def h200_dual_fp8_oom_single_copy_fits_spec : Prop :=
    metaH200Budget.hbmCapBytes < metaH200Budget.dualFp8.totalBytes ∧
    metaH200Budget.singleCopy128x128.totalBytes ≤ metaH200Budget.hbmCapBytes

open HaloCerts.APrioriGates in
def blockwise_bwd_transpose_crossover_spec : Prop :=
  (metaH200BlockwiseBackwardUs.filterMap fun (m, bf16, fp8) =>
    if fp8 < bf16 then some m else none) = [8192, 16384] ∧
  (metaH200BlockwiseBackwardUs.filterMap fun (m, bf16, fp8) =>
    if bf16 < fp8 then some m else none) = [4096] ∧
  (metaH200BlockwiseBackwardUs.all fun (m, _, _) =>
    hasPackedColMajorStrides (blockwiseScaleA m 14336) m) = true ∧
  hasPackedColMajorStrides (blockwiseScaleB 4096 14336) (4096 / 128) = true

open HaloCerts.APrioriGates in
def inkling_moe_fp8_amdahl_lift_spec : Prop :=
  let rate := inklingGroupedFp8SpeedupHundredths
  let moeTime := HaloCerts.CostRefinement.amdahlTime (45 * rate) 55 100
  let denseTime := HaloCerts.CostRefinement.amdahlTime (85 * rate) 15 100
  0 < moeTime ∧
  115 * moeTime < 100 * denseTime ∧
  115 * moeTime * 11_392 < 100 * (100 * rate) * 11_326

open HaloCerts.APrioriGates in
def gemma_n704_cta_wave_certificate_spec : Prop :=
    (List.map (fun tileN => ceilDiv 704 tileN * tileN - 704) [64, 128, 256]) = [0, 64, 64] ∧
    ctaTiles2D 640 704 128 128 64 = 1920 ∧
    512 ≤ (704 : Nat) ∧
    HaloCerts.CostRefinement.waveActiveSMs (ceilDiv 640 128 * 64) (ceilDiv 704 128) 132 = 132 ∧
    waveTail (ctaTiles2D 640 704 128 128 64) 132 = 72 ∧
    waveSlots (ctaTiles2D 640 704 128 128 64) 132 = 1980 ∧
    132 - waveTail (ctaTiles2D 640 704 128 128 64) 132 = 60 ∧
    4 * ctaTiles2D 640 704 128 128 64 ≥ 3 * waveSlots (ctaTiles2D 640 704 128 128 64) 132

open HaloCerts.APrioriGates in
def gemma_n704_unclamped_packed_tail_overwrites_spec : Prop :=
    ∃ x r : Nat, x * 128 < 704 ∧ 704 ≤ (x + 1) * 128 ∧
    r < 128 ∧ 704 ≤ x * 128 + r ∧ x * 128 + r < 2 * 704

open HaloCerts.APrioriGates in
def kkt_partition_optimal_spec : Prop :=
  ∀ (items : List Projection) (take other : Projection → Bool)
    (savings cost : Projection → Int) (num den : Int),
    verifyKktPartition items take savings cost num den = true →
    projectionTotal cost other items ≤ projectionTotal cost take items →
    projectionTotal savings other items ≤ projectionTotal savings take items

open HaloCerts.APrioriGates in
def gpt_oss_kkt_split_witness_spec : Prop :=
    verifyKktPartition gptOssProjections gptOssAsymmetric gptOssFlops gptOssModelCost 1 2 = true ∧
    projectionTotal gptOssModelCost gptOssAsymmetric gptOssProjections = 52 ∧
    projectionTotal gptOssFlops (fun _ => true) gptOssProjections = 72 ∧
    projectionTotal gptOssFlops gptOssAsymmetric gptOssProjections = 52 ∧
    projectionTotal gptOssFlops (gptOssSymmetric 4 19) gptOssProjections = 48 ∧
    projectionTotal gptOssFlops (gptOssSymmetric 5 18) gptOssProjections = 42

open HaloCerts.APrioriGates in
def gpt_oss_asymmetric_split_optimal_spec : Prop :=
  ∀ (other : Projection → Bool),
    projectionTotal gptOssModelCost other gptOssProjections ≤ 52 →
    projectionTotal gptOssFlops other gptOssProjections ≤ 52

open HaloCerts.SoftmaxBwdConservation in
def dot_dO_PV_eq_dot_P_dOVt_spec : Prop :=
  ∀ (P dO : List Int) (V : Nat → Nat → Int),
    sumDot dO (fun k => sumDot P (fun j => V j k)) =
      sumDot P (fun j => sumDot dO (fun k => V j k))

open HaloCerts.SoftmaxBwdConservation in
def score_grad_zero_sum_exact_spec : Prop :=
  ∀ (P dP : List Int) (S : Int), P.sum = S →
    scoreGradSum S (dot P dP) P dP = 0

open HaloCerts.SoftmaxBwdConservation in
def score_grad_perturbed_bias_spec : Prop :=
  ∀ (P dP : List Int) (S Δ : Int), P.sum = S →
    scoreGradSum S (dot P dP + Δ) P dP = -(S * Δ)

open HaloCerts.SoftmaxBwdConservation in
def softmax_bwd_discrepancy_bound_spec : Prop :=
  ∀ (P dO δO δdP : List Int) (εO εdP : Nat),
    (∀ e ∈ δO, e.natAbs ≤ εO) → (∀ e ∈ δdP, e.natAbs ≤ εdP) →
    (dot dO δO - dot P δdP).natAbs ≤ l1Norm dO * εO + l1Norm P * εdP

open HaloCerts.SwizzleBijection in
def xor_swizzle_involutive_spec : Prop :=
  ∀ {w : Nat} (mask row col : BitVec w), swizzle mask row (swizzle mask row col) = col

open HaloCerts.SwizzleBijection in
def xor_swizzle_injective_spec : Prop :=
  ∀ {w : Nat} (mask row c₁ c₂ : BitVec w),
    swizzle mask row c₁ = swizzle mask row c₂ → c₁ = c₂

open HaloCerts.SwizzleBijection in
def xor_swizzle_surjective_spec : Prop :=
  ∀ {w : Nat} (mask row : BitVec w) (y : BitVec w), ∃ x, swizzle mask row x = y

open HaloCerts.SwizzleBijection in
def swizzle_bank_conflict_free_spec : Prop :=
  ∀ {w : Nat} (mask r₁ r₂ col : BitVec w),
    (r₁ &&& mask) ≠ (r₂ &&& mask) → swizzle mask r₁ col ≠ swizzle mask r₂ col

open HaloCerts.APrioriGates in
def wave_quantization_lower_bound_spec : Prop :=
  ∀ (tiles sms k : Nat), 0 < sms → k * sms ≤ tiles →
    k * waveSlots tiles sms ≤ (k + 1) * tiles

open HaloCerts.CostRefinement in
def amdahl_strict_dominance_spec : Prop :=
  ∀ (r α₁ α₂ : Nat), 100 < r → α₂ < α₁ → α₁ ≤ 100 →
    amdahlTime ((100 - α₁) * r) α₁ 100 < amdahlTime ((100 - α₂) * r) α₂ 100

open HaloCerts.APrioriGates in
def packed_col_major_stride_valid_spec : Prop :=
  ∀ (m k : Nat), hasPackedColMajorStrides (blockwiseScaleA m k) m = true

open HaloCerts.APrioriGates in
def kkt_threshold_selection_optimal_spec : Prop :=
  ∀ {α : Type} (items : List α) (take other : α → Bool)
    (savings cost : α → Int) (num den : Int),
    verifyThresholdSelection items take savings cost num den = true →
    selectionTotal cost other items ≤ selectionTotal cost take items →
    selectionTotal savings other items ≤ selectionTotal savings take items

open HaloCerts.RoutingDescent in
def routing_descent_iff_spec : Prop :=
  ∀ {α β : Type} (q : α → β) (F : α → α),
    (∃ G : β → β, ∀ x : α, q (F x) = G (q x)) ↔
      (∀ x y : α, kerEq q x y → kerEq q (F x) (F y))

open HaloCerts.RoutingDescent in
def fma_contraction_diverges_witness_spec : Prop :=
  ropeFmaContracted trunc4 3 1 (-3) 1 ≠ ropeSplitRounded trunc4 3 1 (-3) 1

open HaloCerts.RoutingDescent in
def zero_ulp_composition_preserves_routing_spec : Prop :=
  ∀ {α β : Type} (q : α → β) (F G : α → α),
    (∀ x, F x = x) → (∀ x, G x = x) → ∀ x : α, q (G (F x)) = q x

end FrozenSpecs

end
