import HaloCerts
import FrozenSpecs
import Lean

-- 1. Compile-time definitional type equality against immutable FrozenSpecs.
-- Any silent statement drift or weakening fails elaboration immediately.
example : FrozenSpecs.unpack_pack_exact_spec :=
  @HaloCerts.BF16Archive.unpack_pack_exact
example : FrozenSpecs.pack_unpack_exact_spec :=
  @HaloCerts.BF16Archive.pack_unpack_exact
example : FrozenSpecs.clamped_3d_tile_in_bounds_spec :=
  @HaloCerts.GroupedGemmBounds.clamped_3d_tile_in_bounds
example : FrozenSpecs.unclamped_2d_tma_overwrites_next_expert_spec :=
  @HaloCerts.GroupedGemmBounds.unclamped_2d_tma_overwrites_next_expert
example : FrozenSpecs.unguarded_masked_subtraction_is_nan_spec :=
  @HaloCerts.OnlineSoftmaxGuard.unguarded_masked_subtraction_is_nan
example : FrozenSpecs.guarded_delta_ne_nan_spec :=
  @HaloCerts.OnlineSoftmaxGuard.guarded_delta_ne_nan
example : FrozenSpecs.guarded_run_invariant_spec :=
  @HaloCerts.OnlineSoftmaxGuard.guarded_run_invariant
example : FrozenSpecs.max_neg_consensus_iff_all_equal_spec :=
  @HaloCerts.EPConsensus.max_neg_consensus_iff_all_equal
example : FrozenSpecs.causal_window_exact_spec :=
  @HaloCerts.RelativeAttnBounds.causal_window_exact
example : FrozenSpecs.accessed_key_in_bounds_spec :=
  @HaloCerts.RelativeAttnBounds.accessed_key_in_bounds
example : FrozenSpecs.stale_version_invalidates_spec :=
  @HaloCerts.RelativeAttnBounds.stale_version_invalidates
section
universe u v
example : FrozenSpecs.encode_chunks_equiv_spec.{u, v} :=
  @HaloCerts.TokenChunkEquiv.encode_chunks_equiv.{u, v}
end
example : FrozenSpecs.no_sync_reachable_deadlock_spec :=
  @HaloCerts.PtxMbarSync.no_sync_reachable_deadlock
example : FrozenSpecs.syncwarp_deadlock_free_spec :=
  @HaloCerts.PtxMbarSync.syncwarp_deadlock_free
example : FrozenSpecs.treeDepth_le_linear_spec :=
  @HaloCerts.TreeRoundoff.treeDepth_le_linear
example : FrozenSpecs.bf16_rn_truncation_bound_spec :=
  @HaloCerts.TreeRoundoff.bf16_rn_truncation_bound
example : FrozenSpecs.tree_gamma_bound_spec :=
  @HaloCerts.TreeRoundoff.tree_gamma_bound
example : FrozenSpecs.frame_preserved_across_kernel_spec :=
  @HaloCerts.PipelineCompose.frame_preserved_across_kernel
example : FrozenSpecs.cross_stream_needs_event_spec :=
  @HaloCerts.PipelineCompose.cross_stream_needs_event
example : FrozenSpecs.composed_pipeline_sound_spec :=
  @HaloCerts.PipelineCompose.composed_pipeline_sound
example : FrozenSpecs.lipschitz_error_compose_spec :=
  @HaloCerts.PipelineCompose.lipschitz_error_compose
example : FrozenSpecs.tape_pop_many_push_many_spec :=
  @HaloCerts.TapedAutograd.tape_pop_many_push_many
example : FrozenSpecs.glue_balanced_spec :=
  @HaloCerts.TapedAutograd.glue_balanced
example : FrozenSpecs.drop_recompute_congruent_spec :=
  @HaloCerts.TapedAutograd.drop_recompute_congruent
example : FrozenSpecs.no_free_hbm_lunch_spec :=
  @HaloCerts.CostRefinement.no_free_hbm_lunch
example : FrozenSpecs.sm90_wgmma_eligible_spec :=
  @HaloCerts.CostRefinement.sm90_wgmma_eligible
example : FrozenSpecs.strict_pareto_dominates_refines_spec :=
  @HaloCerts.CostRefinement.strict_pareto_dominates_refines
example : FrozenSpecs.checkForm_sound_spec :=
  @HaloCerts.KernelDyadicBound.checkForm_sound
example : FrozenSpecs.psd3_certified_spec :=
  @HaloCerts.KernelDyadicBound.psd3_certified
example : FrozenSpecs.lyapunov4_certified_spec :=
  @HaloCerts.KernelDyadicBound.lyapunov4_certified
example : FrozenSpecs.psd3_coercive_spec :=
  @HaloCerts.KernelDyadicBound.psd3_coercive
example : FrozenSpecs.lyapunov4_contraction_spec :=
  @HaloCerts.KernelDyadicBound.lyapunov4_contraction
section
universe u v
example : FrozenSpecs.fixFuelAux_eq_spec.{u, v} :=
  @HaloCerts.FuelKernelize.fixFuelAux_eq.{u, v}
example : FrozenSpecs.fix_eq_fixFuel_spec.{u, v} :=
  @HaloCerts.FuelKernelize.fix_eq_fixFuel.{u, v}
end
example : FrozenSpecs.wfMergeSort_eq_fuel_spec :=
  @HaloCerts.FuelKernelize.wfMergeSort_eq_fuel
example : FrozenSpecs.wfIntervalAllPos_eq_fuel_spec :=
  @HaloCerts.FuelKernelize.wfIntervalAllPos_eq_fuel
example : FrozenSpecs.wfIntervalAllPos_sound_spec :=
  @HaloCerts.FuelKernelize.wfIntervalAllPos_sound
example : FrozenSpecs.wfMergeSort_benchmark32_certified_spec :=
  @HaloCerts.FuelKernelize.wfMergeSort_benchmark32_certified
example : FrozenSpecs.wfMergeSort_benchmark32_sorted_spec :=
  @HaloCerts.FuelKernelize.wfMergeSort_benchmark32_sorted
example : FrozenSpecs.shiftedQuad_interval_certified_spec :=
  @HaloCerts.FuelKernelize.shiftedQuad_interval_certified
example : FrozenSpecs.shiftedQuad_pos_on_0_16_spec :=
  @HaloCerts.FuelKernelize.shiftedQuad_pos_on_0_16

example : FrozenSpecs.wave_occupancy_underfill_penalty_spec :=
  @HaloCerts.CostRefinement.wave_occupancy_underfill_penalty
example : FrozenSpecs.fp8_unfused_cast_no_free_lunch_spec :=
  @HaloCerts.CostRefinement.fp8_unfused_cast_no_free_lunch
example : FrozenSpecs.transpose_rowMajor_is_colMajor_spec :=
  @HaloCerts.APrioriGates.transpose_rowMajor_is_colMajor
example : FrozenSpecs.sm90_tn_validator_sound_spec :=
  @HaloCerts.APrioriGates.sm90_tn_validator_sound
example : FrozenSpecs.rowMajor_matB_rejected_spec :=
  @HaloCerts.APrioriGates.rowMajor_matB_rejected
example : FrozenSpecs.reusable_transpose_scratch_preserves_tn_spec :=
  @HaloCerts.APrioriGates.reusable_transpose_scratch_preserves_tn
example : FrozenSpecs.dual_fp8_exceeds_single_copy_spec :=
  @HaloCerts.APrioriGates.dual_fp8_exceeds_single_copy
example : FrozenSpecs.h200_dual_fp8_oom_single_copy_fits_spec :=
  @HaloCerts.APrioriGates.h200_dual_fp8_oom_single_copy_fits
example : FrozenSpecs.blockwise_bwd_transpose_crossover_spec :=
  @HaloCerts.APrioriGates.blockwise_bwd_transpose_crossover
example : FrozenSpecs.inkling_moe_fp8_amdahl_lift_spec :=
  @HaloCerts.APrioriGates.inkling_moe_fp8_amdahl_lift
example : FrozenSpecs.gemma_n704_cta_wave_certificate_spec :=
  @HaloCerts.APrioriGates.gemma_n704_cta_wave_certificate
example : FrozenSpecs.gemma_n704_unclamped_packed_tail_overwrites_spec :=
  @HaloCerts.APrioriGates.gemma_n704_unclamped_packed_tail_overwrites
example : FrozenSpecs.kkt_partition_optimal_spec :=
  @HaloCerts.APrioriGates.kkt_partition_optimal
example : FrozenSpecs.gpt_oss_kkt_split_witness_spec :=
  @HaloCerts.APrioriGates.gpt_oss_kkt_split_witness
example : FrozenSpecs.gpt_oss_asymmetric_split_optimal_spec :=
  @HaloCerts.APrioriGates.gpt_oss_asymmetric_split_optimal

example : FrozenSpecs.dot_dO_PV_eq_dot_P_dOVt_spec :=
  @HaloCerts.SoftmaxBwdConservation.dot_dO_PV_eq_dot_P_dOVt
example : FrozenSpecs.score_grad_zero_sum_exact_spec :=
  @HaloCerts.SoftmaxBwdConservation.score_grad_zero_sum_exact
example : FrozenSpecs.score_grad_perturbed_bias_spec :=
  @HaloCerts.SoftmaxBwdConservation.score_grad_perturbed_bias
example : FrozenSpecs.softmax_bwd_discrepancy_bound_spec :=
  @HaloCerts.SoftmaxBwdConservation.softmax_bwd_discrepancy_bound
example : FrozenSpecs.xor_swizzle_involutive_spec :=
  @HaloCerts.SwizzleBijection.xor_swizzle_involutive
example : FrozenSpecs.xor_swizzle_injective_spec :=
  @HaloCerts.SwizzleBijection.xor_swizzle_injective
example : FrozenSpecs.xor_swizzle_surjective_spec :=
  @HaloCerts.SwizzleBijection.xor_swizzle_surjective
example : FrozenSpecs.swizzle_bank_conflict_free_spec :=
  @HaloCerts.SwizzleBijection.swizzle_bank_conflict_free
example : FrozenSpecs.wave_quantization_lower_bound_spec :=
  @HaloCerts.APrioriGates.wave_quantization_lower_bound
example : FrozenSpecs.amdahl_strict_dominance_spec :=
  @HaloCerts.APrioriGates.amdahl_strict_dominance
example : FrozenSpecs.packed_col_major_stride_valid_spec :=
  @HaloCerts.APrioriGates.packed_col_major_stride_valid
example : FrozenSpecs.kkt_threshold_selection_optimal_spec :=
  @HaloCerts.APrioriGates.kkt_threshold_selection_optimal

example : FrozenSpecs.routing_descent_iff_spec :=
  @HaloCerts.RoutingDescent.routing_descent_iff

example : FrozenSpecs.fma_contraction_diverges_witness_spec :=
  @HaloCerts.RoutingDescent.fma_contraction_diverges_witness

example : FrozenSpecs.zero_ulp_composition_preserves_routing_spec :=
  @HaloCerts.RoutingDescent.zero_ulp_composition_preserves_routing

-- 2. Exhaustive `#print axioms` audit + programmatic `Lean.collectAxioms` gate
-- rejecting any custom axiom, `sorryAx`, `Lean.ofReduceBool`, or `Lean.trustCompiler`.
-- Keep `Lean` unopened so `#print axioms` preserves canonical `Lean.*` axiom names.
open Lean.Elab.Command in
run_cmd do
  let env ← Lean.getEnv
  let isSuiteModule (name : Lean.Name) : Bool :=
    (env.getModuleIdxFor? name).any fun idx =>
      let mod := env.header.moduleNames[idx]!
      (`HaloCerts).isPrefixOf mod || (`HaloSpec).isPrefixOf mod
  let allowed : Lean.NameSet :=
    [``propext, ``Classical.choice, ``Quot.sound].foldl (·.insert ·) {}
  let mut violations : Array String := #[]
  for (name, info) in env.constants.toList do
    if isSuiteModule name then
      match info with
      | .thmInfo _ =>
        if !Lean.isPrivateName name then
          elabCommand (← `(#print axioms $(Lean.mkIdent name)))
          let axioms ← Lean.collectAxioms name
          let bad := axioms.filter fun ax => !allowed.contains ax
          if !bad.isEmpty then
            violations := violations.push s!"{name}: {bad.toList}"
      | .axiomInfo _ => throwError "Certificate module declares a custom axiom: {name}"
      | _ => pure ()
  if !violations.isEmpty then
    throwError "Disallowed axioms detected: {violations.toList}"
