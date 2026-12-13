import HaloCerts
import Lean

set_option autoImplicit false

macro "@[blueprint]" decl:command : command => pure decl

namespace CertificateBlueprint

-- The parser reads dependencies from comments. The aliases themselves are Lean proofs.

@[blueprint]
theorem unpack_pack_exact : type_of% (@HaloCerts.BF16Archive.unpack_pack_exact) :=
  @HaloCerts.BF16Archive.unpack_pack_exact /- sorry_using [] -/

@[blueprint]
theorem pack_unpack_exact : type_of% (@HaloCerts.BF16Archive.pack_unpack_exact) :=
  @HaloCerts.BF16Archive.pack_unpack_exact /- sorry_using [] -/

@[blueprint]
theorem rank_le_max : type_of% (@HaloCerts.EPConsensus.rank_le_max) :=
  @HaloCerts.EPConsensus.rank_le_max /- sorry_using [] -/

@[blueprint]
theorem max_of_equal_ranks : type_of% (@HaloCerts.EPConsensus.max_of_equal_ranks) :=
  @HaloCerts.EPConsensus.max_of_equal_ranks /- sorry_using [] -/

@[blueprint]
theorem max_neg_consensus_iff_all_equal : type_of% (@HaloCerts.EPConsensus.max_neg_consensus_iff_all_equal) :=
  @HaloCerts.EPConsensus.max_neg_consensus_iff_all_equal /- sorry_using [rank_le_max, max_of_equal_ranks] -/

@[blueprint]
theorem clamped_3d_tile_in_bounds : type_of% (@HaloCerts.GroupedGemmBounds.clamped_3d_tile_in_bounds) :=
  @HaloCerts.GroupedGemmBounds.clamped_3d_tile_in_bounds /- sorry_using [] -/

@[blueprint]
theorem unclamped_2d_tma_overwrites_next_expert : type_of% (@HaloCerts.GroupedGemmBounds.unclamped_2d_tma_overwrites_next_expert) :=
  @HaloCerts.GroupedGemmBounds.unclamped_2d_tma_overwrites_next_expert /- sorry_using [] -/

@[blueprint]
theorem unguarded_masked_subtraction_is_nan : type_of% (@HaloCerts.OnlineSoftmaxGuard.unguarded_masked_subtraction_is_nan) :=
  @HaloCerts.OnlineSoftmaxGuard.unguarded_masked_subtraction_is_nan /- sorry_using [] -/

@[blueprint]
theorem guarded_delta_ne_nan : type_of% (@HaloCerts.OnlineSoftmaxGuard.guarded_delta_ne_nan) :=
  @HaloCerts.OnlineSoftmaxGuard.guarded_delta_ne_nan /- sorry_using [] -/

@[blueprint]
theorem guarded_run_invariant : type_of% (@HaloCerts.OnlineSoftmaxGuard.guarded_run_invariant) :=
  @HaloCerts.OnlineSoftmaxGuard.guarded_run_invariant /- sorry_using [guarded_delta_ne_nan] -/

@[blueprint]
theorem flipped_phase_mismatch : type_of% (@HaloCerts.PtxMbarSync.flipped_phase_mismatch) :=
  @HaloCerts.PtxMbarSync.flipped_phase_mismatch /- sorry_using [] -/

@[blueprint]
theorem no_sync_reachable_deadlock : type_of% (@HaloCerts.PtxMbarSync.no_sync_reachable_deadlock) :=
  @HaloCerts.PtxMbarSync.no_sync_reachable_deadlock /- sorry_using [flipped_phase_mismatch] -/

@[blueprint]
theorem syncwarp_load_requires_all : type_of% (@HaloCerts.PtxMbarSync.syncwarp_load_requires_all) :=
  @HaloCerts.PtxMbarSync.syncwarp_load_requires_all /- sorry_using [] -/

@[blueprint]
theorem syncwarp_phase_invariant : type_of% (@HaloCerts.PtxMbarSync.syncwarp_phase_invariant) :=
  @HaloCerts.PtxMbarSync.syncwarp_phase_invariant /- sorry_using [syncwarp_load_requires_all] -/

@[blueprint]
theorem syncwarp_deadlock_free : type_of% (@HaloCerts.PtxMbarSync.syncwarp_deadlock_free) :=
  @HaloCerts.PtxMbarSync.syncwarp_deadlock_free /- sorry_using [syncwarp_phase_invariant] -/

@[blueprint]
theorem causal_window_exact : type_of% (@HaloCerts.RelativeAttnBounds.causal_window_exact) :=
  @HaloCerts.RelativeAttnBounds.causal_window_exact /- sorry_using [] -/

@[blueprint]
theorem accessed_key_in_bounds : type_of% (@HaloCerts.RelativeAttnBounds.accessed_key_in_bounds) :=
  @HaloCerts.RelativeAttnBounds.accessed_key_in_bounds /- sorry_using [causal_window_exact] -/

@[blueprint]
theorem stale_version_invalidates : type_of% (@HaloCerts.RelativeAttnBounds.stale_version_invalidates) :=
  @HaloCerts.RelativeAttnBounds.stale_version_invalidates /- sorry_using [] -/

@[blueprint]
theorem encode_append : type_of% (@HaloCerts.TokenChunkEquiv.encode_append) :=
  @HaloCerts.TokenChunkEquiv.encode_append /- sorry_using [] -/

@[blueprint]
theorem encode_chunks_equiv : type_of% (@HaloCerts.TokenChunkEquiv.encode_chunks_equiv) :=
  @HaloCerts.TokenChunkEquiv.encode_chunks_equiv /- sorry_using [encode_append] -/

@[blueprint]
theorem certificate_suite :
    (type_of% (@unpack_pack_exact)) ∧
    (type_of% (@pack_unpack_exact)) ∧
    (type_of% (@max_neg_consensus_iff_all_equal)) ∧
    (type_of% (@clamped_3d_tile_in_bounds)) ∧
    (type_of% (@unclamped_2d_tma_overwrites_next_expert)) ∧
    (type_of% (@unguarded_masked_subtraction_is_nan)) ∧
    (type_of% (@guarded_run_invariant)) ∧
    (type_of% (@no_sync_reachable_deadlock)) ∧
    (type_of% (@syncwarp_deadlock_free)) ∧
    (type_of% (@accessed_key_in_bounds)) ∧
    (type_of% (@stale_version_invalidates)) ∧
    (type_of% (@encode_chunks_equiv)) :=
  ⟨@unpack_pack_exact,
   @pack_unpack_exact,
   @max_neg_consensus_iff_all_equal,
   @clamped_3d_tile_in_bounds,
   @unclamped_2d_tma_overwrites_next_expert,
   @unguarded_masked_subtraction_is_nan,
   @guarded_run_invariant,
   @no_sync_reachable_deadlock,
   @syncwarp_deadlock_free,
   @accessed_key_in_bounds,
   @stale_version_invalidates,
   @encode_chunks_equiv⟩ /- sorry_using [unpack_pack_exact, pack_unpack_exact, max_neg_consensus_iff_all_equal, clamped_3d_tile_in_bounds, unclamped_2d_tma_overwrites_next_expert, unguarded_masked_subtraction_is_nan, guarded_run_invariant, no_sync_reachable_deadlock, syncwarp_deadlock_free, accessed_key_in_bounds, stale_version_invalidates, encode_chunks_equiv] -/

end CertificateBlueprint

-- Keep the legacy seven-track metadata intact. The runner checks this
-- extension by elaborating this file and audits its imported proofs.
theorem extended_certificate_suite :
    (type_of% (@CertificateBlueprint.certificate_suite)) ∧
    (type_of% (@HaloCerts.TreeRoundoff.treeDepth_le_linear)) ∧
    (type_of% (@HaloCerts.TreeRoundoff.bf16_rn_truncation_bound)) ∧
    (type_of% (@HaloCerts.TreeRoundoff.fp8_bit_budgets)) ∧
    (type_of% (@HaloCerts.TreeRoundoff.block_scale_product)) ∧
    (type_of% (@HaloCerts.TreeRoundoff.denom_pos_of_eps_pos)) ∧
    (type_of% (@HaloCerts.TreeRoundoff.tree_gamma_bound)) ∧
    (type_of% (@HaloCerts.PipelineCompose.frame_preserved_across_kernel)) ∧
    (type_of% (@HaloCerts.PipelineCompose.launch_dag_forward)) ∧
    (type_of% (@HaloCerts.PipelineCompose.cross_stream_needs_event)) ∧
    (type_of% (@HaloCerts.PipelineCompose.composed_pipeline_sound)) ∧
    (type_of% (@HaloCerts.PipelineCompose.lipschitz_error_compose)) ∧
    (type_of% (@HaloCerts.KernelDyadicBound.checkForm_sound)) ∧
    (type_of% (@HaloCerts.KernelDyadicBound.psd3_certified)) ∧
    (type_of% (@HaloCerts.KernelDyadicBound.lyapunov4_certified)) ∧
    (type_of% (@HaloCerts.KernelDyadicBound.psd3_coercive)) ∧
    (type_of% (@HaloCerts.KernelDyadicBound.lyapunov4_contraction)) ∧
    (type_of% (@HaloCerts.FuelKernelize.wfMergeSort_eq_fuel)) ∧
    (type_of% (@HaloCerts.FuelKernelize.wfIntervalAllPos_eq_fuel)) ∧
    (type_of% (@HaloCerts.FuelKernelize.wfIntervalAllPos_sound)) ∧
    (type_of% (@HaloCerts.FuelKernelize.wfMergeSort_benchmark32_certified)) ∧
    (type_of% (@HaloCerts.FuelKernelize.wfMergeSort_benchmark32_sorted)) ∧
    (type_of% (@HaloCerts.FuelKernelize.shiftedQuad_interval_certified)) ∧
    (type_of% (@HaloCerts.FuelKernelize.shiftedQuad_pos_on_0_16)) :=
  ⟨@CertificateBlueprint.certificate_suite,
   @HaloCerts.TreeRoundoff.treeDepth_le_linear,
   @HaloCerts.TreeRoundoff.bf16_rn_truncation_bound,
   @HaloCerts.TreeRoundoff.fp8_bit_budgets,
   @HaloCerts.TreeRoundoff.block_scale_product,
   @HaloCerts.TreeRoundoff.denom_pos_of_eps_pos,
   @HaloCerts.TreeRoundoff.tree_gamma_bound,
   @HaloCerts.PipelineCompose.frame_preserved_across_kernel,
   @HaloCerts.PipelineCompose.launch_dag_forward,
   @HaloCerts.PipelineCompose.cross_stream_needs_event,
   @HaloCerts.PipelineCompose.composed_pipeline_sound,
   @HaloCerts.PipelineCompose.lipschitz_error_compose,
   @HaloCerts.KernelDyadicBound.checkForm_sound,
   @HaloCerts.KernelDyadicBound.psd3_certified,
   @HaloCerts.KernelDyadicBound.lyapunov4_certified,
   @HaloCerts.KernelDyadicBound.psd3_coercive,
   @HaloCerts.KernelDyadicBound.lyapunov4_contraction,
   @HaloCerts.FuelKernelize.wfMergeSort_eq_fuel,
   @HaloCerts.FuelKernelize.wfIntervalAllPos_eq_fuel,
   @HaloCerts.FuelKernelize.wfIntervalAllPos_sound,
   @HaloCerts.FuelKernelize.wfMergeSort_benchmark32_certified,
   @HaloCerts.FuelKernelize.wfMergeSort_benchmark32_sorted,
   @HaloCerts.FuelKernelize.shiftedQuad_interval_certified,
   @HaloCerts.FuelKernelize.shiftedQuad_pos_on_0_16⟩
