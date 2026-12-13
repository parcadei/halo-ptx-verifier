# Lean certificates

- Toolchain: `leanprover/lean4:v4.34.0`
- Lake build: **passed**
- Spec freeze (`FrozenSpecs.lean`): **passed**
- Axiom audit: **passed**
- Blueprint: **passed**

## SHA-256

| Lean file | SHA-256 |
| --- | --- |
| `AntiVacuity.lean` | `50c29f70bee1472ac9c7d4bc2543e85148012162174c09e0dbda070e34c4f45b` |
| `Audit.lean` | `3531a0faaa420908485354edc1df2e5606f1f04dc5da27915ecda2c5cab343d6` |
| `FrozenSpecs.lean` | `9c1a2a1f17485bf88793d07ba94d41e6f157b6f2dfecb4c887308462e4293430` |
| `HaloCerts/APrioriGates.lean` | `f5076b249b86b9442c84d1228dcd4bc53493bc64c79d63918468fed54c556adf` |
| `HaloCerts/BF16Archive.lean` | `cc22c21ec8591411db5704aa80b6f4de11db454a5a43a1ae59434377c2786748` |
| `HaloCerts/CostRefinement.lean` | `071509af503314f66e7f73b1d119005f084c94d2b8fc698d7078bf7e55bb85da` |
| `HaloCerts/EPConsensus.lean` | `81f6edc63a69340ee4a832d5212ed1b14308fe1cab760d4291c24ef0d98cdc25` |
| `HaloCerts/FuelKernelize.lean` | `35d5566418027d20b8551f516c32485560822d306ee81537897acbe72228a556` |
| `HaloCerts/GroupedGemmBounds.lean` | `714f823433ad83d78b0201d322e6b63228eeaefd6e5db2e3f8aac16f09d11b98` |
| `HaloCerts/KernelDyadicBound.lean` | `a7d40e3c488d368106804e70de31dd1ff9a382daa9b4262b9c4e6cc1485cc41e` |
| `HaloCerts/OnlineSoftmaxGuard.lean` | `379780a7cd6e1db9ad2966bda2b55ad17b64c8fc213bbafa2067f183c39812e3` |
| `HaloCerts/PipelineCompose.lean` | `e03b0f8202af1adc68e2e8490fe91fcac1c859fd46f9de1b82ee2d6215daa2da` |
| `HaloCerts/PtxMbarSync.lean` | `54f399f2564345723385005dfab13e276af2daed5bec6aa6f019a14dc56db92d` |
| `HaloCerts/RelativeAttnBounds.lean` | `ea0dc4a30686ca13bbacfec0e4ef12e487838d626f16e3ac72b19ff7627eba03` |
| `HaloCerts/RoutingDescent.lean` | `356fec6dc73689f08a013a74c73f974107b8b2c455f9769427fb36b55fb05a98` |
| `HaloCerts/SoftmaxBwdConservation.lean` | `4278d3c4b146c7e43fbe3bb7b5e372acd4be03cdac9b6032f64aa61d5f76a0b8` |
| `HaloCerts/SwizzleBijection.lean` | `3b7b0501ba9868bdd860dce22e32c15ebc744f8d5f0eef23c6fc6565e85ad616` |
| `HaloCerts/TapedAutograd.lean` | `b769180adccf8c8ae5288bbf7e24c443caf516589ba337bce43b75f7e4457ae8` |
| `HaloCerts/TokenChunkEquiv.lean` | `d734208a5644b293da161230b2ff235e697f75468487b4561f7b998b8f1b0b5a` |
| `HaloCerts/TreeRoundoff.lean` | `ee0f4dbeddb05aeb565824e087f758b31b6f46fad3d3490d5926a5f575355dd3` |
| `HaloCerts.lean` | `65761ffb795fea6a6fa0c671a40a637b4ef0f99553174ab18c2a0647979b0f2d` |
| `HaloSpec.lean` | `85098b738d474851a25a5a16913a05da683bc145296e901aae685d251592991c` |
| `blueprint.lean` | `5fb881383a2c06648256745757f5591b004228cbee4be06a279052c3c16cdb12` |

## Theorems and axiom audit

'Kernel' permits only the standard Lean logical axioms (`propext`, `Classical.choice`, `Quot.sound`). Compiler-trusted axioms (`Lean.ofReduceBool`, `Lean.trustCompiler`) and custom/sorry axioms are rejected.

| Theorem | Role | Proof kind | Axioms |
| --- | --- | --- | --- |
| `HaloCerts.APrioriGates.Projection.mk.inj` | Additional declaration | kernel | None |
| `HaloCerts.APrioriGates.Projection.mk.injEq` | Additional declaration | kernel | `propext` |
| `HaloCerts.APrioriGates.Projection.mk.sizeOf_spec` | Additional declaration | kernel | None |
| `HaloCerts.APrioriGates.TensorLayout2D.mk.inj` | Additional declaration | kernel | None |
| `HaloCerts.APrioriGates.TensorLayout2D.mk.injEq` | Additional declaration | kernel | `propext` |
| `HaloCerts.APrioriGates.TensorLayout2D.mk.sizeOf_spec` | Additional declaration | kernel | None |
| `HaloCerts.APrioriGates.TensorLayout2D.transpose.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.APrioriGates.VramBudget.dualFp8.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.APrioriGates.VramBudget.mk.inj` | Additional declaration | kernel | None |
| `HaloCerts.APrioriGates.VramBudget.mk.injEq` | Additional declaration | kernel | `propext` |
| `HaloCerts.APrioriGates.VramBudget.mk.sizeOf_spec` | Additional declaration | kernel | None |
| `HaloCerts.APrioriGates.VramBudget.singleCopy128x128.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.APrioriGates.VramBudget.totalBytes.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.APrioriGates.amdahl_strict_dominance` | Additional declaration | kernel | `Quot.sound`, `propext` |
| `HaloCerts.APrioriGates.blockwiseScaleA.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.APrioriGates.blockwise_bwd_transpose_crossover` | Additional declaration | kernel | None |
| `HaloCerts.APrioriGates.contiguousRows.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.APrioriGates.dual_fp8_exceeds_single_copy` | Additional declaration | kernel | `Classical.choice`, `Quot.sound`, `propext` |
| `HaloCerts.APrioriGates.gemma_n704_cta_wave_certificate` | Additional declaration | kernel | None |
| `HaloCerts.APrioriGates.gemma_n704_unclamped_packed_tail_overwrites` | Additional declaration | kernel | `Quot.sound`, `propext` |
| `HaloCerts.APrioriGates.gpt_oss_asymmetric_split_optimal` | Additional declaration | kernel | `Quot.sound`, `propext` |
| `HaloCerts.APrioriGates.gpt_oss_kkt_split_witness` | Additional declaration | kernel | None |
| `HaloCerts.APrioriGates.h200_dual_fp8_oom_single_copy_fits` | Additional declaration | kernel | None |
| `HaloCerts.APrioriGates.hasPackedColMajorStrides.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.APrioriGates.inkling_moe_fp8_amdahl_lift` | Additional declaration | kernel | None |
| `HaloCerts.APrioriGates.is16BAligned.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.APrioriGates.isColMajor.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.APrioriGates.isSm90CublasLtTNValid.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.APrioriGates.kkt_partition_optimal` | Additional declaration | kernel | `Quot.sound`, `propext` |
| `HaloCerts.APrioriGates.kkt_threshold_selection_optimal` | Additional declaration | kernel | `Quot.sound`, `propext` |
| `HaloCerts.APrioriGates.packed_col_major_stride_valid` | Additional declaration | kernel | `Classical.choice`, `Quot.sound`, `propext` |
| `HaloCerts.APrioriGates.projectionTotal.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.APrioriGates.projectionTotal.eq_2` | Additional declaration | kernel | None |
| `HaloCerts.APrioriGates.projectionTotal.eq_def` | Additional declaration | kernel | None |
| `HaloCerts.APrioriGates.reusable_transpose_scratch_preserves_tn` | Additional declaration | kernel | `propext` |
| `HaloCerts.APrioriGates.rowMajor_matB_rejected` | Additional declaration | kernel | `Quot.sound`, `propext` |
| `HaloCerts.APrioriGates.selectionTotal.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.APrioriGates.sm90_tn_validator_sound` | Additional declaration | kernel | `Quot.sound`, `propext` |
| `HaloCerts.APrioriGates.transpose_rowMajor_is_colMajor` | Additional declaration | kernel | None |
| `HaloCerts.APrioriGates.verifyKktPartition.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.APrioriGates.verifyThresholdSelection.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.APrioriGates.wave_quantization_lower_bound` | Additional declaration | kernel | `Quot.sound`, `propext` |
| `HaloCerts.BF16Archive.pack.eq_1` | Additional declaration | kernel | `Quot.sound`, `propext` |
| `HaloCerts.BF16Archive.pack_unpack_exact` | Certificate | kernel | `Quot.sound`, `propext` |
| `HaloCerts.BF16Archive.unpack.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.BF16Archive.unpack_pack_exact` | Certificate | kernel | `Quot.sound`, `propext` |
| `HaloCerts.CostRefinement.CostM.mk.inj` | Additional declaration | kernel | None |
| `HaloCerts.CostRefinement.CostM.mk.injEq` | Additional declaration | kernel | `propext` |
| `HaloCerts.CostRefinement.CostM.mk.sizeOf_spec` | Additional declaration | kernel | None |
| `HaloCerts.CostRefinement.CostM.seq_pure_left_val` | Additional declaration | kernel | None |
| `HaloCerts.CostRefinement.CostM.seq_pure_right_val` | Additional declaration | kernel | None |
| `HaloCerts.CostRefinement.CostVec.mk.inj` | Additional declaration | kernel | None |
| `HaloCerts.CostRefinement.CostVec.mk.injEq` | Additional declaration | kernel | `propext` |
| `HaloCerts.CostRefinement.CostVec.mk.sizeOf_spec` | Additional declaration | kernel | None |
| `HaloCerts.CostRefinement.CostVec.par.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.CostRefinement.CostVec.par_assoc` | Additional declaration | kernel | `propext` |
| `HaloCerts.CostRefinement.CostVec.par_comm` | Additional declaration | kernel | `propext` |
| `HaloCerts.CostRefinement.CostVec.par_idem` | Additional declaration | kernel | `Quot.sound`, `propext` |
| `HaloCerts.CostRefinement.CostVec.par_zero_left` | Additional declaration | kernel | `propext` |
| `HaloCerts.CostRefinement.CostVec.scale.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.CostRefinement.CostVec.scale_zero` | Additional declaration | kernel | `propext` |
| `HaloCerts.CostRefinement.CostVec.seq.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.CostRefinement.CostVec.seq_assoc` | Additional declaration | kernel | `propext` |
| `HaloCerts.CostRefinement.CostVec.seq_par_distrib_left` | Additional declaration | kernel | `Quot.sound`, `propext` |
| `HaloCerts.CostRefinement.CostVec.seq_zero_left` | Additional declaration | kernel | `propext` |
| `HaloCerts.CostRefinement.CostVec.seq_zero_right` | Additional declaration | kernel | `propext` |
| `HaloCerts.CostRefinement.CostVec.zero.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.CostRefinement.HwProfile.mk.inj` | Additional declaration | kernel | None |
| `HaloCerts.CostRefinement.HwProfile.mk.injEq` | Additional declaration | kernel | `propext` |
| `HaloCerts.CostRefinement.HwProfile.mk.sizeOf_spec` | Additional declaration | kernel | None |
| `HaloCerts.CostRefinement.LayerSpec.mk.inj` | Additional declaration | kernel | None |
| `HaloCerts.CostRefinement.LayerSpec.mk.injEq` | Additional declaration | kernel | `propext` |
| `HaloCerts.CostRefinement.LayerSpec.mk.sizeOf_spec` | Additional declaration | kernel | None |
| `HaloCerts.CostRefinement.LayerTier.keep.sizeOf_spec` | Additional declaration | kernel | None |
| `HaloCerts.CostRefinement.LayerTier.ofNat_ctorIdx` | Additional declaration | kernel | None |
| `HaloCerts.CostRefinement.LayerTier.offload.sizeOf_spec` | Additional declaration | kernel | None |
| `HaloCerts.CostRefinement.LayerTier.recompute.sizeOf_spec` | Additional declaration | kernel | None |
| `HaloCerts.CostRefinement.amdahlTime.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.CostRefinement.amdahl_zero_reachability` | Additional declaration | kernel | `propext` |
| `HaloCerts.CostRefinement.amdahl_zero_reachability_costVec` | Additional declaration | kernel | `propext` |
| `HaloCerts.CostRefinement.costRefines_refl` | Additional declaration | kernel | None |
| `HaloCerts.CostRefinement.costRefines_trans` | Additional declaration | kernel | None |
| `HaloCerts.CostRefinement.countTier.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.CostRefinement.countTier.eq_2` | Additional declaration | kernel | None |
| `HaloCerts.CostRefinement.countTier.eq_def` | Additional declaration | kernel | None |
| `HaloCerts.CostRefinement.evalTime.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.CostRefinement.evalTime_mono` | Additional declaration | kernel | `Quot.sound`, `propext` |
| `HaloCerts.CostRefinement.evalTime_par_le_seq` | Additional declaration | kernel | `Quot.sound`, `propext` |
| `HaloCerts.CostRefinement.fp8HwProfile_slow_eq` | Additional declaration | kernel | None |
| `HaloCerts.CostRefinement.fp8_unfused_cast_no_free_lunch` | Additional declaration | kernel | `Quot.sound`, `propext` |
| `HaloCerts.CostRefinement.fp8_unfused_cast_seq_dominated` | Additional declaration | kernel | `Quot.sound`, `propext` |
| `HaloCerts.CostRefinement.homogeneous_laminar_dp_eq_greedy` | Additional declaration | kernel | `Quot.sound`, `propext` |
| `HaloCerts.CostRefinement.homogeneous_planCost_eq_counts` | Additional declaration | kernel | `Quot.sound`, `propext` |
| `HaloCerts.CostRefinement.inner_dominates_outer` | Additional declaration | kernel | `Quot.sound`, `propext` |
| `HaloCerts.CostRefinement.instDecidableEqCostM.decEq._proof_1` | Additional declaration | kernel | None |
| `HaloCerts.CostRefinement.instDecidableEqCostM.decEq._proof_3` | Additional declaration | kernel | None |
| `HaloCerts.CostRefinement.instDecidableEqCostVec.decEq._proof_1` | Additional declaration | kernel | None |
| `HaloCerts.CostRefinement.instDecidableEqCostVec.decEq._proof_3` | Additional declaration | kernel | None |
| `HaloCerts.CostRefinement.instDecidableEqCostVec.decEq._proof_4` | Additional declaration | kernel | None |
| `HaloCerts.CostRefinement.instDecidableEqCostVec.decEq._proof_5` | Additional declaration | kernel | None |
| `HaloCerts.CostRefinement.instDecidableEqCostVec.decEq._proof_6` | Additional declaration | kernel | None |
| `HaloCerts.CostRefinement.instDecidableEqCostVec.decEq._proof_7` | Additional declaration | kernel | None |
| `HaloCerts.CostRefinement.instDecidableEqCostVec.decEq._proof_8` | Additional declaration | kernel | None |
| `HaloCerts.CostRefinement.instDecidableEqCostVec.decEq._proof_9` | Additional declaration | kernel | None |
| `HaloCerts.CostRefinement.instDecidableEqHwProfile.decEq._proof_1` | Additional declaration | kernel | None |
| `HaloCerts.CostRefinement.instDecidableEqHwProfile.decEq._proof_3` | Additional declaration | kernel | None |
| `HaloCerts.CostRefinement.instDecidableEqHwProfile.decEq._proof_4` | Additional declaration | kernel | None |
| `HaloCerts.CostRefinement.instDecidableEqHwProfile.decEq._proof_5` | Additional declaration | kernel | None |
| `HaloCerts.CostRefinement.instDecidableEqHwProfile.decEq._proof_6` | Additional declaration | kernel | None |
| `HaloCerts.CostRefinement.instDecidableEqHwProfile.decEq._proof_7` | Additional declaration | kernel | None |
| `HaloCerts.CostRefinement.instDecidableEqHwProfile.decEq._proof_8` | Additional declaration | kernel | None |
| `HaloCerts.CostRefinement.instDecidableEqLayerSpec.decEq._proof_1` | Additional declaration | kernel | None |
| `HaloCerts.CostRefinement.instDecidableEqLayerSpec.decEq._proof_3` | Additional declaration | kernel | None |
| `HaloCerts.CostRefinement.instDecidableEqLayerSpec.decEq._proof_4` | Additional declaration | kernel | None |
| `HaloCerts.CostRefinement.instDecidableEqLayerSpec.decEq._proof_5` | Additional declaration | kernel | None |
| `HaloCerts.CostRefinement.instDecidableEqLayerTier._proof_1` | Additional declaration | kernel | None |
| `HaloCerts.CostRefinement.instDecidableEqLayerTier._proof_2` | Additional declaration | kernel | None |
| `HaloCerts.CostRefinement.no_free_hbm_lunch` | Additional declaration | kernel | `Quot.sound`, `propext` |
| `HaloCerts.CostRefinement.no_free_hbm_lunch_exists` | Additional declaration | kernel | `Quot.sound`, `propext` |
| `HaloCerts.CostRefinement.pareto_dominates_refines` | Additional declaration | kernel | `Quot.sound`, `propext` |
| `HaloCerts.CostRefinement.pipeTime.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.CostRefinement.pipeTime_mono` | Additional declaration | kernel | `Quot.sound`, `propext` |
| `HaloCerts.CostRefinement.planCost.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.CostRefinement.planCost.eq_2` | Additional declaration | kernel | None |
| `HaloCerts.CostRefinement.planCost.eq_def` | Additional declaration | kernel | None |
| `HaloCerts.CostRefinement.sm90_wgmma_eligible` | Additional declaration | kernel | `Quot.sound`, `propext` |
| `HaloCerts.CostRefinement.strict_pareto_dominates_refines` | Additional declaration | kernel | `Quot.sound`, `propext` |
| `HaloCerts.CostRefinement.tierCost.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.CostRefinement.tierCost.eq_2` | Additional declaration | kernel | None |
| `HaloCerts.CostRefinement.tierCost.eq_3` | Additional declaration | kernel | None |
| `HaloCerts.CostRefinement.wave_occupancy_underfill_penalty` | Additional declaration | kernel | `Quot.sound`, `propext` |
| `HaloCerts.EPConsensus.maxRanks.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.EPConsensus.max_neg_consensus_iff_all_equal` | Certificate | kernel | `Quot.sound`, `propext` |
| `HaloCerts.EPConsensus.max_of_equal_ranks` | Certificate | kernel | `propext` |
| `HaloCerts.EPConsensus.rank_le_max` | Certificate | kernel | `propext` |
| `HaloCerts.EPConsensus.reducePair.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.EPConsensus.reducePair.eq_2` | Additional declaration | kernel | None |
| `HaloCerts.FuelKernelize.IntBox.mk.inj` | Additional declaration | kernel | None |
| `HaloCerts.FuelKernelize.IntBox.mk.injEq` | Additional declaration | kernel | `propext` |
| `HaloCerts.FuelKernelize.IntBox.mk.sizeOf_spec` | Additional declaration | kernel | None |
| `HaloCerts.FuelKernelize.QuadPoly.mk.inj` | Additional declaration | kernel | None |
| `HaloCerts.FuelKernelize.QuadPoly.mk.injEq` | Additional declaration | kernel | `propext` |
| `HaloCerts.FuelKernelize.QuadPoly.mk.sizeOf_spec` | Additional declaration | kernel | None |
| `HaloCerts.FuelKernelize.boxLeft_lt` | Additional declaration | kernel | `Quot.sound`, `propext` |
| `HaloCerts.FuelKernelize.boxLt_wf` | Additional declaration | kernel | None |
| `HaloCerts.FuelKernelize.boxRight_lt` | Additional declaration | kernel | `Quot.sound`, `propext` |
| `HaloCerts.FuelKernelize.fixFuelAux_eq` | Additional declaration | kernel | `Quot.sound` |
| `HaloCerts.FuelKernelize.fix_eq_fixFuel` | Additional declaration | kernel | `Quot.sound` |
| `HaloCerts.FuelKernelize.intervalPosF._proof_1` | Additional declaration | kernel | `Quot.sound`, `propext` |
| `HaloCerts.FuelKernelize.intervalPosF._proof_2` | Additional declaration | kernel | `Quot.sound`, `propext` |
| `HaloCerts.FuelKernelize.lenLt_wf` | Additional declaration | kernel | None |
| `HaloCerts.FuelKernelize.shiftedQuad_interval_certified` | Additional declaration | kernel | `Quot.sound`, `propext` |
| `HaloCerts.FuelKernelize.shiftedQuad_pos_on_0_16` | Additional declaration | kernel | `Quot.sound`, `propext` |
| `HaloCerts.FuelKernelize.splitAlt.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.FuelKernelize.splitAlt.eq_2` | Additional declaration | kernel | None |
| `HaloCerts.FuelKernelize.splitAlt.eq_3` | Additional declaration | kernel | None |
| `HaloCerts.FuelKernelize.splitAlt.eq_def` | Additional declaration | kernel | None |
| `HaloCerts.FuelKernelize.splitAlt_fst_lt` | Additional declaration | kernel | `Quot.sound`, `propext` |
| `HaloCerts.FuelKernelize.splitAlt_snd_lt` | Additional declaration | kernel | `Quot.sound`, `propext` |
| `HaloCerts.FuelKernelize.wfIntervalAllPos_eq_fuel` | Additional declaration | kernel | `Quot.sound`, `propext` |
| `HaloCerts.FuelKernelize.wfIntervalAllPos_sound` | Additional declaration | kernel | `Quot.sound`, `propext` |
| `HaloCerts.FuelKernelize.wfMergeSort_benchmark32_certified` | Additional declaration | kernel | `Quot.sound`, `propext` |
| `HaloCerts.FuelKernelize.wfMergeSort_benchmark32_sorted` | Additional declaration | kernel | `Quot.sound`, `propext` |
| `HaloCerts.FuelKernelize.wfMergeSort_eq_fuel` | Additional declaration | kernel | `Quot.sound`, `propext` |
| `HaloCerts.GroupedGemmBounds.clamped_3d_tile_in_bounds` | Certificate | kernel | `Quot.sound`, `propext` |
| `HaloCerts.GroupedGemmBounds.unclamped_2d_tma_overwrites_next_expert` | Certificate | kernel | `Quot.sound`, `propext` |
| `HaloCerts.KernelDyadicBound.DyadicInterval.mk.inj` | Additional declaration | kernel | None |
| `HaloCerts.KernelDyadicBound.DyadicInterval.mk.injEq` | Additional declaration | kernel | `propext` |
| `HaloCerts.KernelDyadicBound.DyadicInterval.mk.sizeOf_spec` | Additional declaration | kernel | None |
| `HaloCerts.KernelDyadicBound.Eval.brecOn` | Additional declaration | kernel | None |
| `HaloCerts.KernelDyadicBound.Form.add.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.KernelDyadicBound.Form.bound.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.KernelDyadicBound.Form.brecOn.eq` | Additional declaration | kernel | None |
| `HaloCerts.KernelDyadicBound.Form.cons.inj` | Additional declaration | kernel | None |
| `HaloCerts.KernelDyadicBound.Form.cons.injEq` | Additional declaration | kernel | `propext` |
| `HaloCerts.KernelDyadicBound.Form.cons.sizeOf_spec` | Additional declaration | kernel | None |
| `HaloCerts.KernelDyadicBound.Form.nil.sizeOf_spec` | Additional declaration | kernel | None |
| `HaloCerts.KernelDyadicBound.LinearEval.brecOn` | Additional declaration | kernel | None |
| `HaloCerts.KernelDyadicBound.add_unfold` | Additional declaration | kernel | None |
| `HaloCerts.KernelDyadicBound.checkForm_sound` | Additional declaration | kernel | `Quot.sound`, `propext` |
| `HaloCerts.KernelDyadicBound.lyapStep4.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.KernelDyadicBound.lyapStep4.eq_2` | Additional declaration | kernel | None |
| `HaloCerts.KernelDyadicBound.lyapStep4.eq_3` | Additional declaration | kernel | None |
| `HaloCerts.KernelDyadicBound.lyapStep4.eq_4` | Additional declaration | kernel | None |
| `HaloCerts.KernelDyadicBound.lyapStep4.eq_5` | Additional declaration | kernel | None |
| `HaloCerts.KernelDyadicBound.lyapunov4_certified` | Additional declaration | kernel | None |
| `HaloCerts.KernelDyadicBound.lyapunov4_contraction` | Additional declaration | kernel | `Quot.sound`, `propext` |
| `HaloCerts.KernelDyadicBound.psd3Quad.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.KernelDyadicBound.psd3_certified` | Additional declaration | kernel | None |
| `HaloCerts.KernelDyadicBound.psd3_coercive` | Additional declaration | kernel | `Quot.sound`, `propext` |
| `HaloCerts.KernelDyadicBound.residual.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.KernelDyadicBound.sumSq3.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.KernelDyadicBound.sumSq4.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.OnlineSoftmaxGuard.Delta.finite.inj` | Additional declaration | kernel | None |
| `HaloCerts.OnlineSoftmaxGuard.Delta.finite.injEq` | Additional declaration | kernel | `propext` |
| `HaloCerts.OnlineSoftmaxGuard.Delta.finite.sizeOf_spec` | Additional declaration | kernel | None |
| `HaloCerts.OnlineSoftmaxGuard.Delta.nan.sizeOf_spec` | Additional declaration | kernel | None |
| `HaloCerts.OnlineSoftmaxGuard.Delta.negInf.sizeOf_spec` | Additional declaration | kernel | None |
| `HaloCerts.OnlineSoftmaxGuard.Delta.posInf.sizeOf_spec` | Additional declaration | kernel | None |
| `HaloCerts.OnlineSoftmaxGuard.guardedDelta.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.OnlineSoftmaxGuard.guarded_delta_ne_nan` | Certificate | kernel | `propext` |
| `HaloCerts.OnlineSoftmaxGuard.guarded_run_invariant` | Certificate | kernel | `propext` |
| `HaloCerts.OnlineSoftmaxGuard.instDecidableEqDelta.decEq._proof_1` | Additional declaration | kernel | None |
| `HaloCerts.OnlineSoftmaxGuard.instDecidableEqDelta.decEq._proof_10` | Additional declaration | kernel | None |
| `HaloCerts.OnlineSoftmaxGuard.instDecidableEqDelta.decEq._proof_11` | Additional declaration | kernel | None |
| `HaloCerts.OnlineSoftmaxGuard.instDecidableEqDelta.decEq._proof_12` | Additional declaration | kernel | None |
| `HaloCerts.OnlineSoftmaxGuard.instDecidableEqDelta.decEq._proof_13` | Additional declaration | kernel | None |
| `HaloCerts.OnlineSoftmaxGuard.instDecidableEqDelta.decEq._proof_14` | Additional declaration | kernel | None |
| `HaloCerts.OnlineSoftmaxGuard.instDecidableEqDelta.decEq._proof_15` | Additional declaration | kernel | None |
| `HaloCerts.OnlineSoftmaxGuard.instDecidableEqDelta.decEq._proof_3` | Additional declaration | kernel | None |
| `HaloCerts.OnlineSoftmaxGuard.instDecidableEqDelta.decEq._proof_4` | Additional declaration | kernel | None |
| `HaloCerts.OnlineSoftmaxGuard.instDecidableEqDelta.decEq._proof_5` | Additional declaration | kernel | None |
| `HaloCerts.OnlineSoftmaxGuard.instDecidableEqDelta.decEq._proof_6` | Additional declaration | kernel | None |
| `HaloCerts.OnlineSoftmaxGuard.instDecidableEqDelta.decEq._proof_7` | Additional declaration | kernel | None |
| `HaloCerts.OnlineSoftmaxGuard.instDecidableEqDelta.decEq._proof_8` | Additional declaration | kernel | None |
| `HaloCerts.OnlineSoftmaxGuard.instDecidableEqDelta.decEq._proof_9` | Additional declaration | kernel | None |
| `HaloCerts.OnlineSoftmaxGuard.run.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.OnlineSoftmaxGuard.run.eq_2` | Additional declaration | kernel | None |
| `HaloCerts.OnlineSoftmaxGuard.run.eq_def` | Additional declaration | kernel | None |
| `HaloCerts.OnlineSoftmaxGuard.subtract.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.OnlineSoftmaxGuard.subtract.eq_2` | Additional declaration | kernel | None |
| `HaloCerts.OnlineSoftmaxGuard.subtract.eq_3` | Additional declaration | kernel | None |
| `HaloCerts.OnlineSoftmaxGuard.subtract.eq_4` | Additional declaration | kernel | None |
| `HaloCerts.OnlineSoftmaxGuard.unguarded_masked_subtraction_is_nan` | Certificate | kernel | None |
| `HaloCerts.PipelineCompose.Command.kernel.inj` | Additional declaration | kernel | None |
| `HaloCerts.PipelineCompose.Command.kernel.injEq` | Additional declaration | kernel | `propext` |
| `HaloCerts.PipelineCompose.Command.kernel.sizeOf_spec` | Additional declaration | kernel | None |
| `HaloCerts.PipelineCompose.Command.recordEvent.inj` | Additional declaration | kernel | None |
| `HaloCerts.PipelineCompose.Command.recordEvent.injEq` | Additional declaration | kernel | `propext` |
| `HaloCerts.PipelineCompose.Command.recordEvent.sizeOf_spec` | Additional declaration | kernel | None |
| `HaloCerts.PipelineCompose.Command.waitEvent.inj` | Additional declaration | kernel | None |
| `HaloCerts.PipelineCompose.Command.waitEvent.injEq` | Additional declaration | kernel | `propext` |
| `HaloCerts.PipelineCompose.Command.waitEvent.sizeOf_spec` | Additional declaration | kernel | None |
| `HaloCerts.PipelineCompose.FramedSteps.brecOn` | Additional declaration | kernel | None |
| `HaloCerts.PipelineCompose.Schedule.duration` | Additional declaration | kernel | None |
| `HaloCerts.PipelineCompose.Schedule.event` | Additional declaration | kernel | None |
| `HaloCerts.PipelineCompose.Schedule.fifo` | Additional declaration | kernel | None |
| `HaloCerts.PipelineCompose.Schedule.mk.inj` | Additional declaration | kernel | None |
| `HaloCerts.PipelineCompose.Schedule.mk.injEq` | Additional declaration | kernel | `propext` |
| `HaloCerts.PipelineCompose.Schedule.mk.sizeOf_spec` | Additional declaration | kernel | None |
| `HaloCerts.PipelineCompose.Span.mk.inj` | Additional declaration | kernel | None |
| `HaloCerts.PipelineCompose.Span.mk.injEq` | Additional declaration | kernel | `propext` |
| `HaloCerts.PipelineCompose.Span.mk.sizeOf_spec` | Additional declaration | kernel | None |
| `HaloCerts.PipelineCompose.StreamEventOrdered.brecOn` | Additional declaration | kernel | None |
| `HaloCerts.PipelineCompose.composed_pipeline_sound` | Additional declaration | kernel | None |
| `HaloCerts.PipelineCompose.cross_stream_needs_event` | Additional declaration | kernel | None |
| `HaloCerts.PipelineCompose.frame_preserved_across_kernel` | Additional declaration | kernel | None |
| `HaloCerts.PipelineCompose.framed_steps_preserve` | Additional declaration | kernel | None |
| `HaloCerts.PipelineCompose.launch_dag_forward` | Additional declaration | kernel | None |
| `HaloCerts.PipelineCompose.lipschitz_error_compose` | Additional declaration | kernel | `Quot.sound`, `propext` |
| `HaloCerts.PipelineCompose.schedule_respects_order` | Additional declaration | kernel | None |
| `HaloCerts.PtxMbarSync.Reachable.brecOn` | Additional declaration | kernel | `propext` |
| `HaloCerts.PtxMbarSync.Stage.flipped.sizeOf_spec` | Additional declaration | kernel | None |
| `HaloCerts.PtxMbarSync.Stage.loaded.sizeOf_spec` | Additional declaration | kernel | None |
| `HaloCerts.PtxMbarSync.Stage.ofNat_ctorIdx` | Additional declaration | kernel | None |
| `HaloCerts.PtxMbarSync.Stage.waiting.sizeOf_spec` | Additional declaration | kernel | None |
| `HaloCerts.PtxMbarSync.State.mk.inj` | Additional declaration | kernel | None |
| `HaloCerts.PtxMbarSync.State.mk.injEq` | Additional declaration | kernel | `propext` |
| `HaloCerts.PtxMbarSync.State.mk.sizeOf_spec` | Additional declaration | kernel | None |
| `HaloCerts.PtxMbarSync.allPassed.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.PtxMbarSync.barPhase.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.PtxMbarSync.consumerTile.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.PtxMbarSync.elected._proof_1` | Additional declaration | kernel | `propext` |
| `HaloCerts.PtxMbarSync.flipped_phase_mismatch` | Certificate | kernel | `propext` |
| `HaloCerts.PtxMbarSync.instDecidableEqStage._proof_1` | Additional declaration | kernel | None |
| `HaloCerts.PtxMbarSync.instDecidableEqStage._proof_2` | Additional declaration | kernel | None |
| `HaloCerts.PtxMbarSync.no_sync_reachable_deadlock` | Certificate | kernel | `Quot.sound`, `propext` |
| `HaloCerts.PtxMbarSync.passWait.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.PtxMbarSync.phase.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.PtxMbarSync.phase.eq_2` | Additional declaration | kernel | None |
| `HaloCerts.PtxMbarSync.phase.eq_def` | Additional declaration | kernel | None |
| `HaloCerts.PtxMbarSync.start.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.PtxMbarSync.syncwarp_deadlock_free` | Certificate | kernel | `Classical.choice`, `Quot.sound`, `propext` |
| `HaloCerts.PtxMbarSync.syncwarp_load_requires_all` | Certificate | kernel | `Quot.sound`, `propext` |
| `HaloCerts.PtxMbarSync.syncwarp_phase_invariant` | Certificate | kernel | `Quot.sound`, `propext` |
| `HaloCerts.RelativeAttnBounds.CachedPlan.mk.inj` | Additional declaration | kernel | None |
| `HaloCerts.RelativeAttnBounds.CachedPlan.mk.injEq` | Additional declaration | kernel | `propext` |
| `HaloCerts.RelativeAttnBounds.CachedPlan.mk.sizeOf_spec` | Additional declaration | kernel | None |
| `HaloCerts.RelativeAttnBounds.WindowPlan.mk.inj` | Additional declaration | kernel | None |
| `HaloCerts.RelativeAttnBounds.WindowPlan.mk.injEq` | Additional declaration | kernel | `propext` |
| `HaloCerts.RelativeAttnBounds.WindowPlan.mk.sizeOf_spec` | Additional declaration | kernel | None |
| `HaloCerts.RelativeAttnBounds.WindowPlan.monotone` | Additional declaration | kernel | None |
| `HaloCerts.RelativeAttnBounds.WindowPlan.start_le_query` | Additional declaration | kernel | None |
| `HaloCerts.RelativeAttnBounds.accessed_key_in_bounds` | Certificate | kernel | `Classical.choice`, `Quot.sound`, `propext` |
| `HaloCerts.RelativeAttnBounds.causal_window_exact` | Certificate | kernel | `Classical.choice`, `Quot.sound`, `propext` |
| `HaloCerts.RelativeAttnBounds.lookup.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.RelativeAttnBounds.stale_version_invalidates` | Certificate | kernel | `propext` |
| `HaloCerts.RelativeAttnBounds.windowKeys.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.RoutingDescent.exact_product_round_preserves_rope` | Additional declaration | kernel | None |
| `HaloCerts.RoutingDescent.fma_contraction_diverges_witness` | Additional declaration | kernel | None |
| `HaloCerts.RoutingDescent.kerEq.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.RoutingDescent.routing_descent_iff` | Additional declaration | kernel | `Classical.choice`, `Quot.sound`, `propext` |
| `HaloCerts.RoutingDescent.zero_ulp_composition_preserves_routing` | Additional declaration | kernel | None |
| `HaloCerts.SoftmaxBwdConservation.dot.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.SoftmaxBwdConservation.dot.eq_2` | Additional declaration | kernel | None |
| `HaloCerts.SoftmaxBwdConservation.dot.eq_def` | Additional declaration | kernel | None |
| `HaloCerts.SoftmaxBwdConservation.dot_dO_PV_eq_dot_P_dOVt` | Additional declaration | kernel | `Quot.sound`, `propext` |
| `HaloCerts.SoftmaxBwdConservation.l1Norm.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.SoftmaxBwdConservation.scoreGradSum.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.SoftmaxBwdConservation.scoreGradSum.eq_2` | Additional declaration | kernel | None |
| `HaloCerts.SoftmaxBwdConservation.scoreGradSum.eq_def` | Additional declaration | kernel | None |
| `HaloCerts.SoftmaxBwdConservation.score_grad_perturbed_bias` | Additional declaration | kernel | `Quot.sound`, `propext` |
| `HaloCerts.SoftmaxBwdConservation.score_grad_zero_sum_exact` | Additional declaration | kernel | `Quot.sound`, `propext` |
| `HaloCerts.SoftmaxBwdConservation.softmax_bwd_discrepancy_bound` | Additional declaration | kernel | `Quot.sound`, `propext` |
| `HaloCerts.SoftmaxBwdConservation.sumDot.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.SoftmaxBwdConservation.sumDot.eq_2` | Additional declaration | kernel | None |
| `HaloCerts.SoftmaxBwdConservation.sumDot.eq_def` | Additional declaration | kernel | None |
| `HaloCerts.SwizzleBijection.swizzle.eq_1` | Additional declaration | kernel | `Quot.sound`, `propext` |
| `HaloCerts.SwizzleBijection.swizzle_bank_conflict_free` | Additional declaration | kernel | `Quot.sound`, `propext` |
| `HaloCerts.SwizzleBijection.xor_swizzle_injective` | Additional declaration | kernel | `Quot.sound`, `propext` |
| `HaloCerts.SwizzleBijection.xor_swizzle_involutive` | Additional declaration | kernel | `Quot.sound`, `propext` |
| `HaloCerts.SwizzleBijection.xor_swizzle_surjective` | Additional declaration | kernel | `Quot.sound`, `propext` |
| `HaloCerts.TapedAutograd.BalancedBlock.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.TapedAutograd.Chain.forward.sizeOf_spec` | Additional declaration | kernel | None |
| `HaloCerts.TapedAutograd.Chain.ofNat_ctorIdx` | Additional declaration | kernel | None |
| `HaloCerts.TapedAutograd.Chain.param.sizeOf_spec` | Additional declaration | kernel | None |
| `HaloCerts.TapedAutograd.Chain.rank.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.TapedAutograd.Chain.rank.eq_2` | Additional declaration | kernel | None |
| `HaloCerts.TapedAutograd.Chain.rank.eq_3` | Additional declaration | kernel | None |
| `HaloCerts.TapedAutograd.Chain.reverse.sizeOf_spec` | Additional declaration | kernel | None |
| `HaloCerts.TapedAutograd.RecomputeThunk.mk.inj` | Additional declaration | kernel | None |
| `HaloCerts.TapedAutograd.RecomputeThunk.mk.injEq` | Additional declaration | kernel | `propext` |
| `HaloCerts.TapedAutograd.RecomputeThunk.mk.sizeOf_spec` | Additional declaration | kernel | None |
| `HaloCerts.TapedAutograd.ShardLease.mk.inj` | Additional declaration | kernel | None |
| `HaloCerts.TapedAutograd.ShardLease.mk.injEq` | Additional declaration | kernel | `propext` |
| `HaloCerts.TapedAutograd.ShardLease.mk.sizeOf_spec` | Additional declaration | kernel | None |
| `HaloCerts.TapedAutograd.Slot.mk.inj` | Additional declaration | kernel | None |
| `HaloCerts.TapedAutograd.Slot.mk.injEq` | Additional declaration | kernel | `propext` |
| `HaloCerts.TapedAutograd.Slot.mk.sizeOf_spec` | Additional declaration | kernel | None |
| `HaloCerts.TapedAutograd.StorageTier.hostOffload.sizeOf_spec` | Additional declaration | kernel | None |
| `HaloCerts.TapedAutograd.StorageTier.ofNat_ctorIdx` | Additional declaration | kernel | None |
| `HaloCerts.TapedAutograd.StorageTier.recompute.sizeOf_spec` | Additional declaration | kernel | None |
| `HaloCerts.TapedAutograd.StorageTier.vram.sizeOf_spec` | Additional declaration | kernel | None |
| `HaloCerts.TapedAutograd.TapedBlock.depth.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.TapedAutograd.TapedBlock.execBackward.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.TapedAutograd.TapedBlock.execForward.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.TapedAutograd.TapedBlock.mk.inj` | Additional declaration | kernel | None |
| `HaloCerts.TapedAutograd.TapedBlock.mk.injEq` | Additional declaration | kernel | `propext` |
| `HaloCerts.TapedAutograd.TapedBlock.mk.sizeOf_spec` | Additional declaration | kernel | None |
| `HaloCerts.TapedAutograd.chainLe.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.TapedAutograd.chainLe_forward_reverse` | Additional declaration | kernel | `propext` |
| `HaloCerts.TapedAutograd.chainLe_param_forward` | Additional declaration | kernel | `propext` |
| `HaloCerts.TapedAutograd.chainLe_refl` | Additional declaration | kernel | None |
| `HaloCerts.TapedAutograd.chainLe_trans` | Additional declaration | kernel | None |
| `HaloCerts.TapedAutograd.drop_recompute_congruent` | Additional declaration | kernel | None |
| `HaloCerts.TapedAutograd.excess_pop_is_unbalanced` | Additional declaration | kernel | `propext` |
| `HaloCerts.TapedAutograd.glue.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.TapedAutograd.glue_assoc` | Additional declaration | kernel | `propext` |
| `HaloCerts.TapedAutograd.glue_backward_restores_tape` | Additional declaration | kernel | `propext` |
| `HaloCerts.TapedAutograd.glue_balanced` | Additional declaration | kernel | `propext` |
| `HaloCerts.TapedAutograd.glue_depth` | Additional declaration | kernel | `propext` |
| `HaloCerts.TapedAutograd.glue_forward` | Additional declaration | kernel | `propext` |
| `HaloCerts.TapedAutograd.glue_grabs_safe` | Additional declaration | kernel | `propext` |
| `HaloCerts.TapedAutograd.grab_disjoint_from_freed` | Additional declaration | kernel | None |
| `HaloCerts.TapedAutograd.grab_preserved_across_disjoint_free` | Additional declaration | kernel | None |
| `HaloCerts.TapedAutograd.instDecidableEqChain._proof_1` | Additional declaration | kernel | None |
| `HaloCerts.TapedAutograd.instDecidableEqChain._proof_2` | Additional declaration | kernel | None |
| `HaloCerts.TapedAutograd.instDecidableEqShardLease.decEq._proof_1` | Additional declaration | kernel | None |
| `HaloCerts.TapedAutograd.instDecidableEqShardLease.decEq._proof_3` | Additional declaration | kernel | None |
| `HaloCerts.TapedAutograd.instDecidableEqShardLease.decEq._proof_4` | Additional declaration | kernel | None |
| `HaloCerts.TapedAutograd.instDecidableEqShardLease.decEq._proof_5` | Additional declaration | kernel | None |
| `HaloCerts.TapedAutograd.instDecidableEqSlot.decEq._proof_1` | Additional declaration | kernel | None |
| `HaloCerts.TapedAutograd.instDecidableEqSlot.decEq._proof_3` | Additional declaration | kernel | None |
| `HaloCerts.TapedAutograd.instDecidableEqSlot.decEq._proof_4` | Additional declaration | kernel | None |
| `HaloCerts.TapedAutograd.instDecidableEqSlot.decEq._proof_5` | Additional declaration | kernel | None |
| `HaloCerts.TapedAutograd.instDecidableEqStorageTier._proof_1` | Additional declaration | kernel | None |
| `HaloCerts.TapedAutograd.instDecidableEqStorageTier._proof_2` | Additional declaration | kernel | None |
| `HaloCerts.TapedAutograd.instDecidableEqTapedBlock.decEq._proof_1` | Additional declaration | kernel | None |
| `HaloCerts.TapedAutograd.instDecidableEqTapedBlock.decEq._proof_3` | Additional declaration | kernel | None |
| `HaloCerts.TapedAutograd.instDecidableEqTapedBlock.decEq._proof_4` | Additional declaration | kernel | None |
| `HaloCerts.TapedAutograd.instDecidableEqTapedBlock.decEq._proof_5` | Additional declaration | kernel | None |
| `HaloCerts.TapedAutograd.leaked_slot_is_unbalanced` | Additional declaration | kernel | `propext` |
| `HaloCerts.TapedAutograd.not_chainLe_reverse_forward` | Additional declaration | kernel | `propext` |
| `HaloCerts.TapedAutograd.recompute_fails_when_dep_evicted` | Additional declaration | kernel | `propext` |
| `HaloCerts.TapedAutograd.tapePop.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.TapedAutograd.tapePop.eq_2` | Additional declaration | kernel | None |
| `HaloCerts.TapedAutograd.tapePopMany.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.TapedAutograd.tapePopManyAux.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.TapedAutograd.tapePopManyAux.eq_2` | Additional declaration | kernel | None |
| `HaloCerts.TapedAutograd.tapePopManyAux.eq_def` | Additional declaration | kernel | None |
| `HaloCerts.TapedAutograd.tapePush.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.TapedAutograd.tapePushMany.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.TapedAutograd.tapePushMany.eq_2` | Additional declaration | kernel | None |
| `HaloCerts.TapedAutograd.tapePushMany.eq_def` | Additional declaration | kernel | None |
| `HaloCerts.TapedAutograd.tapePushMany_append` | Additional declaration | kernel | `propext` |
| `HaloCerts.TapedAutograd.tapePushMany_eq_reverse_append` | Additional declaration | kernel | `propext` |
| `HaloCerts.TapedAutograd.tape_pop_many_push_many` | Additional declaration | kernel | `propext` |
| `HaloCerts.TapedAutograd.tape_pop_push` | Additional declaration | kernel | None |
| `HaloCerts.TapedAutograd.taped_block_balanced` | Additional declaration | kernel | `propext` |
| `HaloCerts.TokenChunkEquiv.encode_append` | Certificate | kernel | `propext` |
| `HaloCerts.TokenChunkEquiv.encode_chunks_equiv` | Certificate | kernel | `propext` |
| `HaloCerts.TreeRoundoff.Dyadic.mk.inj` | Additional declaration | kernel | None |
| `HaloCerts.TreeRoundoff.Dyadic.mk.injEq` | Additional declaration | kernel | `propext` |
| `HaloCerts.TreeRoundoff.Dyadic.mk.sizeOf_spec` | Additional declaration | kernel | None |
| `HaloCerts.TreeRoundoff.Dyadic.mul.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.TreeRoundoff.Dyadic.scale.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.TreeRoundoff.RoundedSum.brecOn` | Additional declaration | kernel | None |
| `HaloCerts.TreeRoundoff.bf16RN.eq_1` | Additional declaration | kernel | None |
| `HaloCerts.TreeRoundoff.bf16_rn_truncation_bound` | Additional declaration | kernel | `Classical.choice`, `Quot.sound`, `propext` |
| `HaloCerts.TreeRoundoff.block_scale_product` | Additional declaration | kernel | `Quot.sound`, `propext` |
| `HaloCerts.TreeRoundoff.denom_pos_of_eps_pos` | Additional declaration | kernel | `Quot.sound`, `propext` |
| `HaloCerts.TreeRoundoff.fp8_bit_budgets` | Additional declaration | kernel | None |
| `HaloCerts.TreeRoundoff.treeDepth_le_linear` | Additional declaration | kernel | `Quot.sound`, `propext` |
| `HaloCerts.TreeRoundoff.tree_gamma_bound` | Additional declaration | kernel | `Quot.sound`, `propext` |
