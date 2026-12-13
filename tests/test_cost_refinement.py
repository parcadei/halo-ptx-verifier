# SPDX-License-Identifier: Apache-2.0
"""Tests for Z3 Cost-Observer CEGAR, 4 Pre-GPU Cost-Refinement Gates, and PTX Calibrator."""

from __future__ import annotations

import json
from dataclasses import replace
from hashlib import sha256
from pathlib import Path

import pytest

from halo_verifier.cost_refinement import (
    H200_SXM,
    CandidateSpec,
    CriticalPathProfile,
    CtaGrid,
    L2Profile,
    PipeProfile,
    RegimeProfile,
    build_cost_refinement_report,
    build_retrospective_10case_specs,
    calibrate_ptx_directory,
    calibrate_ptx_profile,
    critical_path_pareto_gate,
    evaluate_pre_gpu_gates,
    l2_reuse_distance_gate,
    pipe_and_register_gate,
    regime_reachability_gate,
    render_cost_refinement_markdown,
    run_cost_observer_cegar,
    run_h200_fp8_probe_backtest,
    run_retrospective_10case_audit,
    write_cost_refinement_reports,
)

_ROOT = Path(__file__).resolve().parents[1]
_PTX_SM90_DIR = _ROOT / "reports" / "ptx_dumps" / "sm90"
_MIB = 1024 * 1024
_GIB = 1024 * 1024 * 1024


@pytest.fixture(scope="module")
def cegar_result() -> dict:
    return run_cost_observer_cegar()


@pytest.fixture(scope="module")
def retrospective_audit() -> dict:
    return run_retrospective_10case_audit(H200_SXM)


# ---------------------------------------------------------------------------
# 1. Hardware Profile
# ---------------------------------------------------------------------------


def test_h200_sxm_documented_specs():
    assert H200_SXM.name == "H200_SXM"
    assert H200_SXM.bf16_wgmma_tflops == 989.0
    assert H200_SXM.fp32_cuda_tflops == 67.0
    assert H200_SXM.hbm_bw_gbps == 4800.0
    assert H200_SXM.l2_cap_bytes == 50 * _MIB
    assert H200_SXM.reg_cap_per_thread == 128
    assert H200_SXM.hbm_cap_bytes == 141 * _GIB
    assert 14.7 < H200_SXM.pipe_demotion_ratio < 14.8


# ---------------------------------------------------------------------------
# 2. Real SM90 PTX Calibration + ptxas -v Parsing
# ---------------------------------------------------------------------------


def test_calibrate_real_sm90_ptx_directory():
    rows = calibrate_ptx_directory(_PTX_SM90_DIR)
    assert len(rows) == 8
    by_file = {row["file"]: row for row in rows}

    # Verify real instruction extraction on concrete SM90 dumps
    softmax = by_file["track01__masked_softmax_backward.ptx"]
    assert softmax["target_arch"] == "sm_90a"
    assert softmax["wgmma_ops"] == 0
    assert softmax["ldg_ops"] == 14
    assert softmax["local_spills"] == 0
    assert softmax["scalar_b16_io"] == 8
    assert softmax["regs_per_thread"] is None
    assert softmax["regs_source"] == "uncalibrated_ptx_only"
    assert softmax["virtual_regs_total"] > 0

    ce = by_file["track02__softcap_cross_entropy.ptx"]
    assert ce["target_arch"] == "sm_90a"
    assert ce["ffma_ops"] > 50
    assert ce["ldg_ops"] == 18
    assert ce["scalar_b16_io"] == 33
    assert ce["local_spills"] == 0

    hist = by_file["track06__moe_route_histogram.ptx"]
    assert hist["scalar_b16_io"] == 0
    assert hist["ldg_ops"] == 8


def test_calibrate_ptx_with_wgmma_spills_and_ptxas_log():
    ptx_text = """
    .version 8.7
    .target sm_90a
    .visible .entry demo_kernel() {
        .reg .b32 %r<40>;
        // commented-out wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 should be ignored
        wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%r0}, %rd0, %rd1, 1, 1, 1, 0, 0;
        fma.rn.f32 %r1, %r2, %r3, %r4;
        ld.global.v4.b16 {%rs0, %rs1, %rs2, %rs3}, [%rd2];
        ld.global.b16 %rs4, [%rd3];
        st.local.u32 [%rd4], %r1;
        ld.local.u32 %r5, [%rd4];
        ret;
    }
    """
    ptxas_log = (
        "ptxas info    : Compiling entry function 'demo_kernel' for 'sm_90a'\n"
        "ptxas info    : Used 144 registers, 64 bytes spill stores, 32 bytes spill loads, "
        "32768 bytes smem\n"
    )
    cal = calibrate_ptx_profile(ptx_text, ptxas_log=ptxas_log)
    assert cal.kernel_name == "demo_kernel"
    assert cal.target_arch == "sm_90a"
    assert cal.wgmma_ops == 1
    assert cal.ffma_ops == 1
    assert cal.ldg_ops == 2
    assert cal.local_spills == 2
    assert cal.scalar_b16_io == 1  # vectorized .v4.b16 excluded
    assert cal.regs_per_thread == 144
    assert cal.regs_source == "ptxas"
    assert cal.spill_bytes == 96
    assert cal.smem_bytes == 32768


# ---------------------------------------------------------------------------
# 3. Retrospective 10-Case H200 Benchmark (10/10 = 100% Precision & Recall)
# ---------------------------------------------------------------------------


def test_retrospective_10case_achieves_100pct_precision_and_recall(retrospective_audit):
    summary = retrospective_audit["summary"]
    assert summary["total"] == 10
    assert summary["correct"] == 10
    assert summary["true_positives"] == 5
    assert summary["true_negatives"] == 5
    assert summary["false_positives"] == 0
    assert summary["false_negatives"] == 0
    assert summary["precision"] == 1.0
    assert summary["recall"] == 1.0
    assert summary["accuracy"] == 1.0
    assert summary["gpu_cost_usd"] == 0.0

    cases = {row["case_id"]: row for row in retrospective_audit["cases"]}

    # Neg #1: blocked by Gate 1 (pipe demotion + spill + >128 regs cliff)
    neg1 = cases["neg1_toeplitz_onchip"]
    assert neg1["verdict"] == "REJECT"
    assert neg1["matched"] is True
    assert "pipe_and_register_gate" in neg1["failed_gates"]
    assert neg1["gates"]["pipe_and_register_gate"]["metrics"]["wgmma_to_ffma"] is True
    assert "wgmma_to_ffma" in neg1["gates"]["pipe_and_register_gate"]["reason"]
    assert neg1["gates"]["l2_reuse_distance_gate"]["passed"] is True
    assert neg1["gates"]["regime_reachability_gate"]["passed"] is True

    # Neg #2: blocked by Gate 2 (inner-loop L2 working set > 50 MiB)
    neg2 = cases["neg2_dkv_reorder_grid"]
    assert neg2["verdict"] == "REJECT"
    assert neg2["matched"] is True
    assert "l2_reuse_distance_gate" in neg2["failed_gates"]
    assert (
        neg2["gates"]["l2_reuse_distance_gate"]["metrics"]["candidate_inner_ws_mib"]
        == 128.0
    )
    assert neg2["gates"]["pipe_and_register_gate"]["passed"] is True
    assert neg2["gates"]["regime_reachability_gate"]["passed"] is True

    # Neg #3: blocked by Gate 3 (101.83 GiB < 141 GiB => alpha=0, plus homogeneous variance=0)
    neg3 = cases["neg3_laminar_dp_tier2"]
    assert neg3["verdict"] == "REJECT"
    assert neg3["matched"] is True
    assert "regime_reachability_gate" in neg3["failed_gates"]
    g3_metrics = neg3["gates"]["regime_reachability_gate"]["metrics"]
    assert g3_metrics["tier_unreachable"] is True
    assert g3_metrics["homogeneous_collapse"] is True
    assert g3_metrics["effective_alpha"] == 0.0

    # Neg #4: blocked by Gate 1 (FP8 use_fast_accum=False + standalone cast HBM)
    neg4 = cases["neg4_fp8_unfused_slow_accum"]
    assert neg4["verdict"] == "REJECT"
    assert neg4["matched"] is True
    assert "pipe_and_register_gate" in neg4["failed_gates"]
    assert (
        neg4["gates"]["pipe_and_register_gate"]["metrics"]["fp8_slow_unfused"] is True
    )
    assert (
        "fp8 slow-accum + unfused cast"
        in neg4["gates"]["pipe_and_register_gate"]["reason"]
    )

    # E05 fills SM waves but can't amortize the persistent EVT prologue.
    neg5 = cases["neg5_quack_evt_t4096"]
    assert neg5["verdict"] == "REJECT"
    assert neg5["matched"] is True
    assert "gate_b" in neg5["failed_gates"]
    gate_b = neg5["gates"]["gate_b"]
    assert gate_b["metrics"]["cta_tiles_2d"] == 1632
    assert "64 M-tiles" in gate_b["reason"]
    assert "occupancy" not in gate_b["reason"]

    # Pos #1..Pos #5: admitted with zero failed gates
    for pos_id in (
        "pos1_causal_target_seal",
        "pos2_opt_gpt_oss",
        "pos3_quack_evt_t24576",
        "pos4_fp8_fused_fast_accum",
        "pos5_fp8_frozen_lora_inkling",
    ):
        pos = cases[pos_id]
        assert pos["verdict"] == "ADMIT"
        assert pos["matched"] is True
        assert pos["failed_gates"] == []
        assert all(gate["passed"] for gate in pos["gates"].values())

    # Verify specific metrics for the 2 newly absorbed FP8 positives
    pos4 = cases["pos4_fp8_fused_fast_accum"]
    assert (
        pos4["gates"]["pipe_and_register_gate"]["metrics"]["fp8_slow_unfused"] is False
    )
    assert pos4["gates"]["pipe_and_register_gate"]["metrics"]["wave_underfill"] is False
    assert (
        pos4["gates"]["critical_path_pareto_gate"]["metrics"][
            "active_hot_path_gain_pct"
        ]
        == 13.8
    )
    assert (
        pos4["gates"]["critical_path_pareto_gate"]["metrics"]["vram_delta_gib"] == -33.5
    )

    pos5 = cases["pos5_fp8_frozen_lora_inkling"]
    assert (
        pos5["gates"]["pipe_and_register_gate"]["metrics"]["fp8_slow_unfused"] is False
    )
    assert (
        pos5["gates"]["regime_reachability_gate"]["metrics"]["effective_alpha"] == 0.15
    )
    assert (
        pos5["gates"]["critical_path_pareto_gate"]["metrics"][
            "active_hot_path_gain_pct"
        ]
        == 0.6
    )


# ---------------------------------------------------------------------------
# 4. Individual Gate Edge Cases
# ---------------------------------------------------------------------------


def test_gate2_allows_4k_in_l2_and_rejects_8k_l2_overflow():
    base_4k = L2Profile(
        inner_loop_bytes_per_head=2 * _MIB,
        outer_loop_bytes_per_tile=32 * 1024,
        concurrent_heads_in_wave=1,
        concurrent_tiles_in_wave=16,
    )
    cand_4k = L2Profile(
        inner_loop_bytes_per_head=2 * _MIB,
        outer_loop_bytes_per_tile=32 * 1024,
        concurrent_heads_in_wave=16,  # 32 MiB <= 50 MiB L2
        concurrent_tiles_in_wave=1,
    )
    assert l2_reuse_distance_gate(base_4k, cand_4k, H200_SXM).passed is True

    cand_8k = L2Profile(
        inner_loop_bytes_per_head=4 * _MIB,
        outer_loop_bytes_per_tile=32 * 1024,
        concurrent_heads_in_wave=16,  # 64 MiB > 50 MiB L2
        concurrent_tiles_in_wave=1,
    )
    res = l2_reuse_distance_gate(base_4k, cand_8k, H200_SXM)
    assert res.passed is False
    assert "exceeds 50.0 MiB" in res.reason


def test_gate3_admits_reachable_heterogeneous_stack():
    active_hetero = RegimeProfile(
        live_peak_vram_bytes=152 * _GIB,
        target_tier_trigger_vram_bytes=H200_SXM.hbm_cap_bytes,
        alpha_active=0.35,
        requires_heterogeneity=True,
        layer_cost_variance=0.18,
    )
    assert regime_reachability_gate(active_hetero, H200_SXM).passed is True


def test_gate1_catches_isolated_occupancy_cliff_and_gate4_rejects_noop():
    base = PipeProfile(True, 64, 0, 96, 0, 256 * _MIB)
    cliff = PipeProfile(True, 64, 0, 144, 0, 256 * _MIB)
    res1 = pipe_and_register_gate(base, cliff, H200_SXM)
    assert res1.passed is False
    assert "occupancy cliff" in res1.reason

    noop = CandidateSpec(
        case_id="noop",
        name="noop_rewrite",
        description="Zero improvement on any active axis",
        baseline_pipe=base,
        candidate_pipe=base,
        baseline_l2=L2Profile(2 * _MIB, 32 * 1024, 1, 8),
        candidate_l2=L2Profile(2 * _MIB, 32 * 1024, 1, 8),
        regime=RegimeProfile(64 * _GIB, 0, 1.0),
        baseline_critical=CriticalPathProfile(0, 500.0, 0.0),
        candidate_critical=CriticalPathProfile(0, 500.0, 0.0),
    )
    assert critical_path_pareto_gate(noop, H200_SXM).passed is False
    assert evaluate_pre_gpu_gates(noop, H200_SXM)["verdict"] == "REJECT"


def test_gate_b_round_3_backtest():
    original = build_retrospective_10case_specs()
    # Keep Gates 1-4 neutral for the new cases so each rejection tests Gate B itself.
    template = original[7]
    grid_cases = [
        (
            "N01",
            "opt-meta BF16",
            CtaGrid(4096, 6656, 128, 128),
            117.0,
            0,
            1664,
            "ADMIT",
        ),
        (
            "N02",
            "opt-meta FP8 dual weight",
            CtaGrid(4096, 6656, 128, 128),
            117.0,
            26.5,
            1664,
            "REJECT",
        ),
        (
            "N03",
            "opt-meta FP8 weight drop",
            CtaGrid(4096, 6656, 128, 128),
            117.0,
            -24.7,
            1664,
            "ADMIT",
        ),
        (
            "N04",
            "opt-meta FP8 k/v",
            CtaGrid(4096, 256, 128, 128),
            117.0,
            -24.7,
            64,
            "REJECT",
        ),
        (
            "N05",
            "opt-hf FP8 MLP",
            CtaGrid(8192, 9728, 128, 128),
            48.7,
            0,
            4864,
            "ADMIT",
        ),
        (
            "N06",
            "opt-hf FP8 QKV/O",
            CtaGrid(8192, 2560, 128, 128),
            48.7,
            0,
            1280,
            "ADMIT",
        ),
        (
            "N07",
            "opt-gpt-oss FP8 MoE",
            CtaGrid(1536, 2880, 128, 128, experts=32),
            90.7,
            0,
            8832,
            "ADMIT",
        ),
        # R3 gives geometry, not Gemma VRAM. Use the budget boundary to isolate geometry.
        (
            "N08",
            "opt-gemma FP8 MoE",
            CtaGrid(640, 704, 128, 128, experts=64),
            126,
            0,
            1920,
            "ADMIT",
        ),
        # Wave-4 live H200 silicon probes evaluated through physical Gate B geometry + TapeSAC VRAM cap:
        (
            "N09",
            "opt-meta single-copy 128x128 FP8 (M=8192)",
            CtaGrid(8192, 4096, 128, 128),
            117.0,
            -20.5,
            2048,
            "ADMIT",
        ),
        (
            "N10",
            "opt-inkling E=128 grouped FP8 MoE (16K)",
            CtaGrid(128, 1536, 128, 128, experts=128),
            110.0,
            5.0,
            1536,
            "ADMIT",
        ),
        (
            "N11",
            "opt-nemotron E=16 EP8 grouped FP8 MoE (16K)",
            CtaGrid(1024, 1856, 128, 128, experts=16),
            95.0,
            2.0,
            1920,
            "ADMIT",
        ),
    ]
    outcomes = {
        f"E{i:02}": evaluate_pre_gpu_gates(spec)
        for i, spec in enumerate(original, start=1)
    }
    for case_id, name, grid, base_gib, delta_gib, tiles, expected in grid_cases:
        spec = replace(
            template,
            case_id=case_id,
            name=name,
            candidate_pipe=replace(template.candidate_pipe, cta_grid=grid),
            regime=replace(template.regime, live_peak_vram_bytes=int(base_gib * _GIB)),
            candidate_critical=replace(
                template.candidate_critical, vram_delta_bytes=int(delta_gib * _GIB)
            ),
            expected_verdict=expected,
        )
        outcomes[case_id] = evaluate_pre_gpu_gates(spec)
        gate = outcomes[case_id]["gates"]["gate_b"]
        assert gate["metrics"]["cta_tiles_2d"] == tiles, case_id
        assert gate["passed"] == (expected == "ADMIT"), case_id

    assert len(outcomes) == 21
    assert [key for key, row in outcomes.items() if not row["matched"]] == []
    predicted_admits = {
        key for key, row in outcomes.items() if row["verdict"] == "ADMIT"
    }
    expected_admits = {
        key for key, row in outcomes.items() if row["expected_verdict"] == "ADMIT"
    }
    true_positives = len(predicted_admits & expected_admits)
    assert len(predicted_admits) == 14
    assert true_positives / len(predicted_admits) == 1.0  # Precision
    assert true_positives / len(expected_admits) == 1.0  # Recall
    assert outcomes["E08"]["gates"]["gate_b"]["metrics"]["cta_tiles_2d"] == 9792
    assert outcomes["N08"]["gates"]["gate_b"]["metrics"]["wave_occupancy_pct"] == 96.97
    assert "TapeSAC budget" in outcomes["N02"]["gates"]["gate_b"]["reason"]
    assert "width N below 512" in outcomes["N04"]["gates"]["gate_b"]["reason"]

    # Separately validate the post-hoc live H200 silicon probe replay (distinct from pre-GPU Gate B).
    live_probes = run_h200_fp8_probe_backtest()
    assert set(live_probes) == {"N09", "N10", "N11"}
    for row in live_probes.values():
        gate = row["gates"]["live_h200_probe"]
        assert gate["passed"] is True
        assert gate["metrics"]["evidence"] == "live_h200"
    assert live_probes["N09"]["gates"]["live_h200_probe"]["metrics"]["bf16_to_fp8"] == {
        "net M=4096 (µs)": (1204, 1081),
        "net M=8192 (µs)": (2688, 1992),
        "net M=16384 (µs)": (5507, 3648),
    }
    assert live_probes["N10"]["gates"]["live_h200_probe"]["metrics"]["bf16_to_fp8"][
        "M=16384 (µs)"
    ] == (264, 154)
    assert live_probes["N11"]["gates"]["live_h200_probe"]["metrics"]["bf16_to_fp8"][
        "fc2 16K ratio"
    ] == (133, 100)


@pytest.mark.parametrize(
    "grid, passed, reason",
    [
        (CtaGrid(33, 512, 1, 128), True, "PASS"),
        (CtaGrid(33, 511, 1, 128), False, "width N"),
        (CtaGrid(66, 512, 1, 256), True, "PASS"),
        (CtaGrid(67, 512, 1, 256), False, "occupancy below 75%"),
        (CtaGrid(8192, 9728, 128, 192, pingpong_evt=True), True, "PASS"),
    ],
)
def test_gate_b_geometry_boundaries(grid, passed, reason):
    template = build_retrospective_10case_specs()[7]
    spec = replace(
        template, candidate_pipe=replace(template.candidate_pipe, cta_grid=grid)
    )
    gate_b = evaluate_pre_gpu_gates(spec)["gates"]["gate_b"]
    assert gate_b["passed"] is passed
    assert reason in gate_b["reason"]


# ---------------------------------------------------------------------------
# 5. Z3 Cost-Observer CEGAR (All 4 SAT -> UNSAT Proofs)
# ---------------------------------------------------------------------------


def test_cegar_solver_limits_enforced(cegar_result):
    assert cegar_result["solver"] == {"memory_max_size": 512, "timeout": 2000}
    assert set(cegar_result["cases"]) == {
        "hbm_observer_vs_pipe_demotion",
        "cta_bijection_observer_vs_l2_thrash",
        "synthetic_dp_observer_vs_regime_reachability",
        "fp8_tflops_observer_vs_cast_and_fast_accum",
    }


def test_cegar_hbm_observer_aliases_wgmma_and_ffma_then_proves_unsat(cegar_result):
    case = cegar_result["cases"]["hbm_observer_vs_pipe_demotion"]
    alias = case["alias"]
    assert alias["status"] == "sat"
    assert (
        alias["x"]["hbm_bytes"]
        == alias["y"]["hbm_bytes"]
        == alias["observation"]["hbm_bytes"]
    )
    assert alias["x"]["pipe_class"] == 1 and alias["x"]["spill_bytes"] == 0
    assert alias["x"]["policy"] == "accept"
    assert alias["y"]["pipe_class"] == 0 and alias["y"]["policy"] == "reject"

    assert case["refinement_checks"] == [
        {"name": "pipe_class_only", "cost": 1, "status": "sat"},
        {"name": "pipe_class_and_spill_bytes", "cost": 2, "status": "unsat"},
    ]
    assert case["probe"]["name"] == "pipe_class_and_spill_bytes"
    assert case["probe"]["cost"] == 2
    assert case["post_refinement"] == {"status": "unsat", "witness": None}


def test_cegar_cta_bijection_aliases_l2_thrash_then_proves_unsat(cegar_result):
    case = cegar_result["cases"]["cta_bijection_observer_vs_l2_thrash"]
    alias = case["alias"]
    assert alias["status"] == "sat"
    assert alias["x"]["total_ctas"] == alias["y"]["total_ctas"]
    assert alias["x"]["outer_kv_mib"] == alias["y"]["outer_kv_mib"]
    assert alias["x"]["l2_working_set_mib"] <= 50 and alias["x"]["policy"] == "accept"
    assert alias["y"]["l2_working_set_mib"] > 50 and alias["y"]["policy"] == "reject"

    assert case["refinement_checks"] == [
        {"name": "inner_qdo_size_only", "cost": 1, "status": "sat"},
        {"name": "l2_working_set_and_cap", "cost": 2, "status": "unsat"},
    ]
    assert case["post_refinement"] == {"status": "unsat", "witness": None}


def test_cegar_dp_observer_aliases_dead_tier_then_proves_unsat(cegar_result):
    case = cegar_result["cases"]["synthetic_dp_observer_vs_regime_reachability"]
    alias = case["alias"]
    assert alias["status"] == "sat"
    assert alias["x"]["synthetic_dp_gain_pct"] == alias["y"]["synthetic_dp_gain_pct"]
    assert alias["x"]["live_vram_gib"] >= 141 and alias["x"]["layer_variance_bps"] > 0
    assert alias["x"]["policy"] == "accept"
    assert alias["y"]["policy"] == "reject"
    assert alias["y"]["live_vram_gib"] < 141 or alias["y"]["layer_variance_bps"] == 0

    assert case["refinement_checks"] == [
        {"name": "tier_reachability_only", "cost": 1, "status": "sat"},
        {"name": "regime_reachability_and_variance", "cost": 2, "status": "unsat"},
    ]
    assert case["post_refinement"] == {"status": "unsat", "witness": None}


def test_cegar_fp8_tflops_observer_aliases_slow_unfused_then_proves_unsat(cegar_result):
    case = cegar_result["cases"]["fp8_tflops_observer_vs_cast_and_fast_accum"]
    alias = case["alias"]
    assert alias["status"] == "sat"
    assert alias["x"]["peak_fp8_tflops"] == alias["y"]["peak_fp8_tflops"]
    assert alias["x"]["use_fast_accum"] == 1 and alias["x"]["extra_cast_hbm_mib"] == 0
    assert alias["x"]["policy"] == "accept"
    assert alias["y"]["use_fast_accum"] == 0 and alias["y"]["extra_cast_hbm_mib"] == 128
    assert alias["y"]["policy"] == "reject"

    assert case["refinement_checks"] == [
        {"name": "fast_accum_only", "cost": 1, "status": "sat"},
        {"name": "fast_accum_and_cast_bytes", "cost": 2, "status": "unsat"},
    ]
    assert case["probe"]["name"] == "fast_accum_and_cast_bytes"
    assert case["probe"]["cost"] == 2
    assert case["post_refinement"] == {"status": "unsat", "witness": None}


# ---------------------------------------------------------------------------
# 6. Deterministic Report Generation & Clean-Room Hygiene
# ---------------------------------------------------------------------------


def test_deterministic_json_and_markdown_reports(tmp_path):
    r1 = build_cost_refinement_report(_PTX_SM90_DIR, H200_SXM)
    r2 = build_cost_refinement_report(_PTX_SM90_DIR, H200_SXM)

    j1 = json.dumps(r1, indent=2, sort_keys=True)
    j2 = json.dumps(r2, indent=2, sort_keys=True)
    assert (
        sha256(j1.encode("utf-8")).hexdigest() == sha256(j2.encode("utf-8")).hexdigest()
    )

    m1 = render_cost_refinement_markdown(r1)
    m2 = render_cost_refinement_markdown(r2)
    assert m1 == m2
    assert "| Gate B |" in m1
    assert "128-row pingpong EVT needs at least 64 M-tiles" in m1

    json_out = tmp_path / "audit.json"
    md_out = tmp_path / "audit.md"
    write_cost_refinement_reports(
        ptx_dir=_PTX_SM90_DIR,
        json_path=json_out,
        md_path=md_out,
        hw=H200_SXM,
    )
    assert json_out.exists() and md_out.exists()
    home_prefix = str(Path.home())
    assert home_prefix not in json_out.read_text(encoding="utf-8")
    assert home_prefix not in md_out.read_text(encoding="utf-8")


def test_blackwell_b200_and_b300_silicon_profiles():
    from halo_verifier.cost_refinement import (
        B200_SXM,
        B300_SXM,
        SILICON_PROFILES,
        get_hw_profile,
    )

    assert get_hw_profile("b200") is B200_SXM
    assert get_hw_profile("B300_SXM") is B300_SXM
    assert get_hw_profile("H200") is H200_SXM
    assert set(SILICON_PROFILES) >= {"H200", "B200", "B300"}

    # Pipe demotion ratio on Blackwell (2250 / 75 = 30.0x) is ~2x harsher than H200 (989 / 67 = 14.76x).
    assert B200_SXM.pipe_demotion_ratio == pytest.approx(30.0)
    assert B300_SXM.pipe_demotion_ratio == pytest.approx(30.0)
    assert B200_SXM.hbm_cap_bytes == 180 * _GIB
    assert B300_SXM.hbm_cap_bytes == 288 * _GIB
    assert B200_SXM.sm_count == 148
    assert B300_SXM.sm_count == 160

    # Roofline on B200/B300 is strictly faster than H200 for the same HBM + WGMMA workload.
    h200_us = H200_SXM.floor_time_us(hbm_bytes=48 * _MIB, wgmma_ops=1000, ffma_ops=0)
    b200_us = B200_SXM.floor_time_us(hbm_bytes=48 * _MIB, wgmma_ops=1000, ffma_ops=0)
    assert b200_us < h200_us

    with pytest.raises(ValueError, match="Unknown hardware profile"):
        get_hw_profile("UNKNOWN_GPU")
