# Copyright 2026 Halo PTX Verifier Contributors.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0

"""Tests for Grab-Drop-Glue Lean 4 certificate and Z3 taped dataflow checker."""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path

import pytest

from halo_verifier.taped_flow import (
    GIB,
    MIB,
    SM90_DEFAULT_REG_CAP,
    ParameterGrab,
    PhaseBudget,
    PoolWrite,
    RankAdmission,
    TapeBlockSpec,
    TapedSchedule,
    TapeSlot,
    audit_lean_taped_autograd,
    check_taped_schedule,
    deforest_immediate_pops,
    gemma4_tiled_tapesac_schedule,
    glue_deforestation_benchmark,
    gpt_oss_aligned_expert_schedule,
    laminar_dp_32k_benchmark,
    meta_raw_offload_schedule,
    mutant_lifo_slot_overwrite_schedule,
    mutant_phase_peak_oom_32k_schedule,
    mutant_premature_free_grab_schedule,
    mutant_split_rank_refusal_schedule,
    optimize_laminar_tape,
    plan_setup_epoch,
    render_audit_markdown,
    run_taped_audit,
    setup_epoch_8rank_benchmark,
    verify_taped_schedule,
)

ROOT = Path(__file__).resolve().parents[1]


def test_lean_taped_autograd_zero_sorry_zero_custom_axioms():
    receipt = audit_lean_taped_autograd(ROOT)
    assert receipt["module"] == "HaloCerts.TapedAutograd"
    assert receipt["sorry_count"] == 0
    assert receipt["custom_axiom_count"] == 0
    assert receipt["disallowed"] == {}

    expected_theorems = {
        "HaloCerts.TapedAutograd.grab_disjoint_from_freed",
        "HaloCerts.TapedAutograd.grab_preserved_across_disjoint_free",
        "HaloCerts.TapedAutograd.tape_pop_push",
        "HaloCerts.TapedAutograd.tape_pop_many_push_many",
        "HaloCerts.TapedAutograd.taped_block_balanced",
        "HaloCerts.TapedAutograd.glue_depth",
        "HaloCerts.TapedAutograd.glue_forward",
        "HaloCerts.TapedAutograd.glue_backward_restores_tape",
        "HaloCerts.TapedAutograd.glue_balanced",
        "HaloCerts.TapedAutograd.glue_assoc",
        "HaloCerts.TapedAutograd.drop_recompute_congruent",
        "HaloCerts.TapedAutograd.recompute_fails_when_dep_evicted",
    }
    assert expected_theorems <= set(receipt["theorems"].keys())


@pytest.mark.parametrize(
    "factory",
    [
        gemma4_tiled_tapesac_schedule,
        meta_raw_offload_schedule,
        gpt_oss_aligned_expert_schedule,
    ],
)
def test_safe_schedules_prove_unsat(factory):
    result = check_taped_schedule(factory())
    assert result.verdict == "UNSAT"
    assert result.safe is True
    assert result.violations == ()
    assert result.tape_depth == 3


def test_mutant_premature_free_grab_caught():
    result = check_taped_schedule(mutant_premature_free_grab_schedule())
    assert result.verdict == "SAT"
    assert result.safe is False
    (violation,) = result.violations
    assert violation.code == "premature_free_grab"
    assert violation.witness["shard_id"] == "ep_expert_lane0"
    assert violation.witness["free_step"] < violation.witness["bwd_use_step"]


def test_mutant_lifo_slot_overwrite_caught():
    result = check_taped_schedule(mutant_lifo_slot_overwrite_schedule())
    assert result.verdict == "SAT"
    assert result.safe is False
    (violation,) = result.violations
    assert violation.code == "lifo_slot_overwrite"
    w = violation.witness
    assert w["pool_slot_id"] == 0
    assert w["fwd_push_step"] < w["write_step"] < w["bwd_pop_step"]


def test_mutant_phase_peak_oom_32k_caught():
    result = check_taped_schedule(mutant_phase_peak_oom_32k_schedule())
    assert result.verdict == "SAT"
    assert result.safe is False
    (violation,) = result.violations
    assert violation.code == "phase_peak_oom"
    w = violation.witness
    assert w["seq_len"] == 32768
    assert w["micro_batch"] == 1
    assert w["live_vram_bytes"] > w["max_vram_bytes"]


def test_mutant_split_rank_refusal_caught():
    result = check_taped_schedule(mutant_split_rank_refusal_schedule())
    assert result.verdict == "SAT"
    assert result.safe is False
    (violation,) = result.violations
    assert violation.code == "split_rank_refusal"
    w = violation.witness
    assert w["admit_rank"] == 0
    assert w["refuse_rank"] == 1
    assert w["refuse_free_vram_bytes"] < w["required_vram_bytes"]


def test_lifo_inversion_and_evicted_recompute_dep_caught():
    schedule = TapedSchedule(
        name="mutant_lifo_and_recompute",
        description="Inverted LIFO pop order and recompute slot whose dependency was popped early.",
        grabs=(),
        slots=(
            TapeSlot(
                "outer_q",
                pool_slot_id=0,
                storage="vram",
                fwd_push_step=1,
                bwd_pop_step=5,
                bytes=32 * MIB,
            ),
            TapeSlot(
                "inner_recomp",
                pool_slot_id=1,
                storage="recompute",
                fwd_push_step=2,
                bwd_pop_step=7,
                bytes=0,
                recompute_deps=("outer_q",),
            ),
        ),
        pool_writes=(),
        budget=PhaseBudget("edge", 4096, 1, 1 * GIB, 1 * GIB),
        ranks=(RankAdmission(0, 2 * GIB, 2 * GIB, 1 * GIB, 1 * GIB, True),),
    )
    result = check_taped_schedule(schedule)
    assert result.verdict == "SAT"
    codes = {v.code for v in result.violations}
    assert {"lifo_order_inversion", "recompute_dep_not_live"} <= codes


def test_audit_reports_exist_and_are_deterministic():
    json_path = ROOT / "reports" / "taped_autograd_audit.json"
    md_path = ROOT / "reports" / "taped_autograd_audit.md"
    assert json_path.exists()
    assert md_path.exists()

    saved = json.loads(json_path.read_text(encoding="utf-8"))
    fresh = run_taped_audit(ROOT)
    assert saved == fresh
    assert saved["summary"] == {
        "total_schedules": 7,
        "safe_unsat_count": 3,
        "mutants_caught_sat_count": 4,
    }
    assert md_path.read_text(encoding="utf-8") == render_audit_markdown(saved)
    assert saved["optimizer"]["laminar_dp"]["certified_unsat"] is True
    assert saved["optimizer"]["glue_deforestation"]["certified_unsat"] is True
    assert saved["optimizer"]["setup_epoch_consensus"]["certified_unsat"] is True


def _brute_force_laminar_min_cost(
    blocks: tuple[TapeBlockSpec, ...],
    max_vram_bytes: int,
    max_host_bytes: int,
    grabs: tuple[ParameterGrab, ...] = (),
) -> float | None:
    """Exhaustive 3^|V| oracle over all {keep_vram, offload_host, recompute} assignments."""
    actions = ("keep_vram", "offload_host", "recompute")
    max_step = max(
        [0] + [b.bwd_pop_step for b in blocks] + [g.free_step for g in grabs]
    )
    by_uid = {b.uid: b for b in blocks}

    best_cost: float | None = None
    for choice in itertools.product(actions, repeat=len(blocks)):
        # Check recompute dependency liveness.
        dep_ok = True
        for b, act in zip(blocks, choice):
            if act == "recompute":
                for dep_uid in b.recompute_deps:
                    dep = by_uid.get(dep_uid)
                    if (
                        dep is None
                        or dep.fwd_push_step > b.fwd_push_step
                        or dep.bwd_pop_step < b.bwd_pop_step
                    ):
                        dep_ok = False
                        break
            if not dep_ok:
                break
        if not dep_ok:
            continue

        # Check peak VRAM and Host across all steps.
        feasible = True
        for t in range(max_step + 1):
            vram = sum(g.bytes for g in grabs if g.grab_step <= t < g.free_step)
            host = 0
            for b, act in zip(blocks, choice):
                if b.fwd_push_step <= t < b.bwd_pop_step:
                    if act == "keep_vram":
                        vram += b.vram_bytes
                    elif act == "offload_host":
                        host += b.host_bytes
            if vram > max_vram_bytes or host > max_host_bytes:
                feasible = False
                break
        if not feasible:
            continue

        cost = sum(
            b.vram_ms
            if act == "keep_vram"
            else b.offload_ms
            if act == "offload_host"
            else b.recompute_ms
            for b, act in zip(blocks, choice)
        )
        if best_cost is None or cost < best_cost:
            best_cost = cost

    return best_cost


@pytest.mark.parametrize(
    ("max_vram_mib", "max_host_mib"),
    [
        (512, 0),
        (512, 256),
        (768, 256),
        (768, 512),
        (1024, 512),
        (1536, 1024),
    ],
)
def test_laminar_dp_matches_brute_force_oracle_on_branching_tree(
    max_vram_mib: int, max_host_mib: int
):
    """Exact DP must match 3^|V| brute-force optimum on a branching laminar tree with grabs."""
    grabs = (
        ParameterGrab(
            "fsdp_w0", grab_step=0, bwd_use_step=13, free_step=14, bytes=256 * MIB
        ),
        ParameterGrab(
            "fsdp_w1", grab_step=2, bwd_use_step=11, free_step=12, bytes=128 * MIB
        ),
    )
    blocks = (
        TapeBlockSpec("root_a", 0, 1, 12, 320 * MIB, 320 * MIB, 5.2, 2.1),
        TapeBlockSpec(
            "left_b",
            1,
            2,
            6,
            256 * MIB,
            256 * MIB,
            3.0,
            1.8,
            recompute_deps=("root_a",),
        ),
        TapeBlockSpec(
            "left_leaf",
            2,
            3,
            5,
            192 * MIB,
            192 * MIB,
            0.9,
            1.4,
            recompute_deps=("root_a",),
        ),
        TapeBlockSpec("right_c", 3, 7, 11, 288 * MIB, 288 * MIB, 2.7, 1.2),
        TapeBlockSpec("right_leaf1", 4, 8, 9, 160 * MIB, 160 * MIB, 1.1, 0.6),
        TapeBlockSpec("right_leaf2", 5, 9, 10, 224 * MIB, 224 * MIB, 0.7, 1.3),
    )
    max_vram = max_vram_mib * MIB
    max_host = max_host_mib * MIB

    oracle_cost = _brute_force_laminar_min_cost(blocks, max_vram, max_host, grabs)
    dp_res = optimize_laminar_tape(
        blocks=blocks,
        max_vram_bytes=max_vram,
        max_host_bytes=max_host,
        grabs=grabs,
        verify=True,
    )

    assert oracle_cost is not None
    assert dp_res.feasible is True
    assert dp_res.total_overhead_ms == pytest.approx(oracle_cost, abs=1e-9)
    assert dp_res.certified_unsat is True
    assert dp_res.verification is not None
    assert dp_res.verification.verdict == "UNSAT"
    assert dp_res.verification.violations == ()
    assert dp_res.peak_vram_bytes == dp_res.verification.peak_vram_bytes
    assert dp_res.peak_host_bytes == dp_res.verification.peak_host_pinned_bytes
    assert dp_res.peak_vram_bytes <= max_vram
    assert dp_res.peak_host_bytes <= max_host


def test_laminar_dp_32k_benchmark_and_infeasible_and_non_laminar():
    bench = laminar_dp_32k_benchmark()
    assert bench.feasible is True
    assert bench.certified_unsat is True
    assert bench.verification is not None
    assert bench.verification.verdict == "UNSAT"
    assert bench.peak_vram_bytes <= 20 * GIB
    assert bench.peak_host_bytes <= 6 * GIB
    # Verify verify_taped_schedule alias produces identical UNSAT result.
    assert bench.schedule is not None
    assert verify_taped_schedule(bench.schedule).verdict == "UNSAT"

    # Infeasible when fixed grab exceeds max_vram_bytes.
    infeasible = optimize_laminar_tape(
        blocks=(TapeBlockSpec("b0", 0, 1, 4, 64 * MIB, 64 * MIB, 1.0, 1.0),),
        max_vram_bytes=128 * MIB,
        max_host_bytes=128 * MIB,
        grabs=(ParameterGrab("huge_w", 0, 4, 5, 512 * MIB),),
    )
    assert infeasible.feasible is False
    assert infeasible.certified_unsat is False
    assert math.isinf(infeasible.total_overhead_ms)

    # Non-laminar crossing intervals must raise ValueError.
    with pytest.raises(ValueError, match="Non-laminar"):
        optimize_laminar_tape(
            blocks=(
                TapeBlockSpec("x", 0, 1, 5, 64 * MIB, 64 * MIB, 1.0, 1.0),
                TapeBlockSpec("y", 1, 2, 7, 64 * MIB, 64 * MIB, 1.0, 1.0),
            ),
            max_vram_bytes=1 * GIB,
            max_host_bytes=1 * GIB,
        )


def test_glue_deforestation_hbm_savings_and_sm90_register_cap():
    res = glue_deforestation_benchmark()
    assert res.certified_unsat is True
    assert res.verification is not None
    assert res.verification.verdict == "UNSAT"
    assert res.fused_slots == ("imm_rmsnorm_scale", "imm_swiglu_gate")
    assert res.rejected_slots == {
        "outer_qkv": "not_immediate_push_pop",
        "imm_heavy_mma_tile": "exceeds_sm90_register_cap",
    }
    # 64 MiB + 128 MiB = 192 MiB tape storage eliminated; 384 MiB HBM round-trip eliminated.
    assert res.slot_bytes_eliminated == 192 * MIB
    assert res.hbm_bytes_eliminated == 384 * MIB
    assert len(res.deforested_schedule.slots) == 2

    # Multi-consumer slot (explicit consumer_counts > 1 or referenced by recompute_deps) must not fuse.
    mc_schedule = TapedSchedule(
        name="multi_consumer_check",
        description="Immediate slot with 2 consumers cannot be deforested.",
        grabs=(),
        slots=(
            TapeSlot(
                "imm_shared",
                pool_slot_id=0,
                storage="vram",
                fwd_push_step=1,
                bwd_pop_step=2,
                bytes=64 * MIB,
            ),
            TapeSlot(
                "imm_single",
                pool_slot_id=1,
                storage="vram",
                fwd_push_step=3,
                bwd_pop_step=4,
                bytes=32 * MIB,
            ),
        ),
        pool_writes=(PoolWrite("reuse_after_pop", pool_slot_id=1, write_step=5),),
        budget=PhaseBudget("mc", 4096, 1, 1 * GIB, 1 * GIB),
        ranks=(RankAdmission(0, 2 * GIB, 2 * GIB, 1 * GIB, 1 * GIB, True),),
    )
    mc_res = deforest_immediate_pops(
        mc_schedule,
        reg_pressure_by_uid={"imm_shared": 16, "imm_single": 16},
        base_regs_per_thread=64,
        max_regs_per_thread=SM90_DEFAULT_REG_CAP,
        consumer_counts={"imm_shared": 2, "imm_single": 1},
    )
    assert mc_res.fused_slots == ("imm_single",)
    assert mc_res.rejected_slots["imm_shared"] == "multi_consumer"
    assert mc_res.hbm_bytes_eliminated == 64 * MIB
    assert mc_res.certified_unsat is True


def test_setup_epoch_consensus_multi_rank_and_unanimous_refusal():
    plan = setup_epoch_8rank_benchmark()
    assert plan.rank_count == 8
    assert plan.consensus_vram_bytes == 16 * GIB
    assert plan.consensus_host_bytes == 4 * GIB
    assert plan.setup_boundary_syncs == 1
    assert plan.host_syncs_per_step == 0
    assert plan.admitted is True
    assert plan.split_rank_verdict == "UNSAT"
    assert plan.certified_unsat is True
    assert plan.verification is not None
    assert plan.verification.verdict == "UNSAT"
    assert all(r.admitted_fast_path for r in plan.ranks)
    assert all(r.required_vram_bytes <= plan.consensus_vram_bytes for r in plan.ranks)
    assert all(r.required_host_bytes <= plan.consensus_host_bytes for r in plan.ranks)

    # When one rank has insufficient headroom for fixed grabs, all ranks unanimously refuse (still UNSAT split-rank).
    refused = plan_setup_epoch(
        epoch_name="epoch_tight_refusal",
        blocks=(TapeBlockSpec("b0", 0, 1, 4, 1 * GIB, 1 * GIB, 1.0, 1.0),),
        rank_headrooms=(
            (16 * GIB, 8 * GIB),
            (16 * GIB, 8 * GIB),
            (2 * GIB, 8 * GIB),  # Below fixed 4 GiB grab
        ),
        grabs=(ParameterGrab("fsdp_fixed", 0, 4, 5, 4 * GIB),),
    )
    assert refused.admitted is False
    assert refused.host_syncs_per_step == 0
    assert refused.split_rank_verdict == "UNSAT"
    assert refused.certified_unsat is True
    assert all(not r.admitted_fast_path for r in refused.ranks)
