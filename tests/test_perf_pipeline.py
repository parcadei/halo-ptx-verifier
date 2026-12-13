# SPDX-License-Identifier: Apache-2.0
"""Golden corpus, scoped mathematical checks and command-level replay."""

import json
import subprocess
import sys
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

import pytest
import z3

from halo_verifier.perf_compare import (
    compare,
    cusum,
    fingerprint,
    replay_timeline,
    residual,
    rotate,
    self_test,
)
from halo_verifier.perf_egraph import (
    EGraph,
    Facts,
    Node,
    VectorPlan,
    capsule,
    corpus_findings,
    divide_proof,
    prove_vector,
    replay_capsule,
    search_slice,
)
from halo_verifier.perf_inventory import inventory, metric, scan_sites
from halo_verifier.perf_model import (
    affine_cases,
    arithmetic_intensity,
    bank_rounds,
    coalescing,
    lane_accesses,
    little_law,
    occupancy,
    predict,
    scoreboard,
    time_floor,
)

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
SM90 = REPORTS / "ptx_dumps" / "sm90"
LIFTS = REPORTS / "proofcore_24row_inventory.json"


@pytest.fixture(scope="module")
def corpus():
    return inventory(SM90, lifted=json.loads(LIFTS.read_text()))


def test_sm90_golden_inventory(corpus):
    rows = corpus["rows"]
    expected = [
        ("88948d923169", 0, 8, 14, 8, 0),
        ("f23f55236fdb", 17, 16, 18, 22, 0),
        ("c8f040042048", 32, 8, 40, 8, 0),
        ("378a158cc0f0", 40, 32, 40, 33, 2),
        ("0a3732852c13", 32, 32, 48, 32, 0),
        ("b04251d651ce", 24, 16, 24, 17, 2),
        ("300ea3564a77", 16, 16, 16, 16, 0),
        ("b6686db4f587", 0, 0, 8, 1, 0),
    ]
    keys = (
        "scalar_b16_loads",
        "scalar_b16_stores",
        "global_loads",
        "global_stores",
        "div_full_f32",
    )
    assert [
        (row["sha256"][:12], *(row["counts"]["value"][k] for k in keys)) for row in rows
    ] == expected
    assert all(
        sha256((SM90 / row["file"]).read_bytes()).hexdigest() == row["sha256"]
        for row in rows
    )
    totals = corpus["totals"]["value"]
    assert [totals[key] for key in keys] == [161, 128, 208, 137, 4]
    assert (
        totals["vector_global_stores"]
        == totals["vector_global_loads"]
        == totals["div_rn_f32"]
        == totals["tensor_sites"]
        == 0
    )
    assert totals["shared_atomics"] == 2
    assert all(row["launch"]["runtime"]["tag"] == "unknown" for row in rows)
    assert corpus["coverage_gaps"] == [
        {"track": "Mistral", "tag": "unknown", "reason": "no PTX dump"}
    ]


def test_full_corpus_digests_and_determinism():
    archived = json.loads(LIFTS.read_text())
    result = inventory(SM90.parent, lifted=archived)
    assert len(result["rows"]) == 24
    assert {x["sha256"] for x in result["rows"]} == {x["sha256"] for x in archived}
    assert result == inventory(SM90.parent, lifted=list(reversed(archived)))


def test_raw_and_lift_have_separate_provenance(corpus):
    row = corpus["rows"][3]
    raw = [item for item in rotate(row) if item["axis"] == "raw_vs_lift"]
    assert [
        (r["reported_original_sites"], r["reported_frontend_sites"]) for r in raw
    ] == [(387, 515)]
    assert raw[0]["provenance"] is None and raw[0]["tag"] == "unknown"
    assert raw[0]["lexical_gap"]["value"] == {
        "createpolicy.fractional.L2::evict_first.b64": 64,
        "ld.global.L1::evict_first.L2::cache_hint.b16": 32,
        "st.global.L1::evict_first.L2::cache_hint.b16": 32,
    }
    fn = scan_sites(".entry k() { mov.u32 %a, 1; ret; }")["functions"][0]
    fn["lift"] = {
        "reported_original_sites": 2,
        "frontend_sites": 3,
        "lift_ok": True,
        "provenance": [0, 0, 1],
    }
    assert rotate({"functions": [fn]})[0]["provenance"] == {
        "matched_original_sites": 2,
        "mapped_copies": 1,
        "unmapped_original_sites": [],
    }


def test_opaque_vector_and_directive_inventory(tmp_path):
    path = tmp_path / "track01__test.ptx"
    path.write_text("""
.version 8.7
.target sm_90
.file 1 "probe.ptx"
.entry probe()
.maxntid 128, 2, 1
{
.loc 1 6 4
@%p bra taken;
ld.global.cg.v4.b16 {%a, %b, %c, %d}, [%src+8];
new_pipe.future.f32 %out, %a; div.rn.f32 %d, %a, %b;
taken: ret;
}
""")
    raw = path.read_bytes()
    contract = {
        path.name: {
            "ptx_sha256": sha256(raw).hexdigest(),
            "launch": {"block": [64, 1, 1]},
            "receipt": "launch-1",
        }
    }
    (row,) = inventory(tmp_path, contract)["rows"]
    assert row["launch"]["maxntid"] == [128, 2, 1]
    assert row["launch"]["runtime"]["tag"] == "measured"
    assert row["counts"]["value"]["div_rn_f32"] == 1
    assert row["counts"]["value"]["vector_global_loads"] == 1
    (fn,) = row["functions"]
    branch, vector, opaque, _, _ = fn["sites"]
    assert branch["opcode"] == "bra" and fn["edges"][:2] == [
        {"from": 0, "to": 4, "kind": "branch", "guard": "@%p"},
        {"from": 0, "to": 1, "kind": "fallthrough", "guard": "@!%p"},
    ]
    assert (vector["element_bits"], vector["width_bits"], vector["address"]) == (
        16,
        64,
        "[%src+8]",
    )
    assert opaque["opcode"] == "new_pipe.future.f32" and opaque["opaque"]
    assert opaque["source"] == {
        "file_id": 1,
        "file": "probe.ptx",
        "line": 6,
        "column": 4,
    }
    assert rotate(row)[0]["sites"][0]["opcode"] == opaque["opcode"]
    contract[path.name]["ptx_sha256"] = "stale"
    assert (
        inventory(tmp_path, contract)["rows"][0]["launch"]["runtime"]["tag"]
        == "unknown"
    )


def test_parse_failure_is_not_zero_work(tmp_path):
    (tmp_path / "bad.ptx").write_text(".entry k() { mov.u32 %a, 1; # broken\n")
    (row,) = inventory(tmp_path)["rows"]
    assert row["counts"]["tag"] == "unknown"
    assert row["failures"] and any(s["opaque"] for s in row["functions"][0]["sites"])


@pytest.mark.parametrize(
    ("base", "extent", "first", "distinct", "requested"),
    [
        (0, 32, 0, 64, 64),
        (2, 32, 0, 64, 96),
        (0, 49, 32, 34, 64),
        (2, 47, 32, 30, 32),
    ],
)
def test_coalescing_golden(base, extent, first, distinct, requested):
    result = coalescing([lane_accesses(base, 2, 2, extent, first=first)])
    assert result["tag"] == "exact_under"
    assert [result["value"][k] for k in ("distinct_bytes", "request_bytes")] == [
        distinct,
        requested,
    ]
    assert result["value"]["efficiency"] == distinct / requested


def test_coalescing_directions_broadcast_overlap_and_domains():
    result = coalescing([[(31, 2), (32, 2), (31, 2)], [(31, 2)]])["value"]
    assert result == {
        "lane_bytes": 8,
        "distinct_bytes": 5,
        "reuse_bytes": 3,
        "sectors": 4,
        "request_bytes": 128,
        "efficiency": 5 / 128,
    }
    assert coalescing([[]])["zero_denominator"]
    finite = affine_cases([0, 2], 2, 2, [31, 32])
    assert finite["tag"] == "bounded"
    assert finite["intervals"]["request_bytes"] == [64, 96]
    assert affine_cases([0, 2], 2, 2, [31, 32], budget=1)["tag"] == "unknown"
    with pytest.raises(ValueError):
        coalescing([[(2**64 - 1, 2)]])


def test_bank_occupancy_little_law_and_floor():
    assert bank_rounds([(0, 4)] * 32)["value"]["rounds"] == 1
    assert bank_rounds([(0, 4), (128, 4), (256, 4)])["value"]["rounds"] == 3
    assert (
        bank_rounds([(0, 4)] * 8, operation="atomic")["value"]["max_atomic_contention"]
        == 8
    )
    assert bank_rounds([(0, 2)], operation="atomic")["tag"] == "unknown"
    assert occupancy(128, 64)["value"]["ctas"] == 8
    cliff = occupancy(128, 65)
    assert cliff["value"]["ctas"] == 7 and cliff["value"]["registers_per_cta"] == 9216
    assert occupancy(
        128,
        64,
        shared_bytes=1025,
        shared_per_sm=4000,
        shared_quantum=256,
        barrier_cta_limit=2,
    )["value"]["limiting"] == ["barrier"]
    outstanding = little_law(
        0.25,
        200,
        resident_warps=32,
        independent_requests=2,
        sectors_per_request=1,
        queue_limit=32,
    )
    assert outstanding["value"] == {
        "required_sectors": 50,
        "supply_sectors": 32,
        "rate_ceiling": 0.16,
        "underfill": True,
    }
    assert (
        time_floor(
            {"lsu": 30, "tensor": 60}, {"lsu": 2, "tensor": 10}, 8, certified=True
        )["value"]
        == 15
    )
    assert time_floor({}, {}, 8)["value"] == 8
    assert time_floor({"miss": 12}, {}, 5)["tag"] == "unknown"


def test_arithmetic_intensity_and_hbm_distinct():
    groups = [lane_accesses(2, 2, 2, 32)]
    work = [
        {"kind": "fma", "dtype": "f32", "active_lanes": 32, "useful_lanes": 31},
        {"kind": "divide", "dtype": "f32", "groups": 2, "active_lanes": 16},
        {"kind": "address", "dtype": "s64", "groups": 4},
        {
            "kind": "tensor",
            "dtype": "bf16",
            "active_lanes": 32,
            "tile": [16, 8, 16],
            "useful_flops": 2048,
            "sparse": True,
        },
    ]
    result = arithmetic_intensity(
        work, groups, hbm={"bytes": 128, "receipt": "counter-1"}
    )
    assert result["flops"]["value"] == {"dense_equivalent": 4192, "useful": 2142}
    assert result["issue_vector"]["value"] == {
        "fma:f32": 1,
        "divide:f32": 2,
        "address:s64": 4,
        "tensor:bf16": 1,
    }
    assert result["tensor_executed_flops"]["tag"] == "unknown"
    assert result["flops_per_logical_bytes"]["value"] == 4192 / 64
    assert result["flops_per_modeled_request_bytes"]["value"] == 4192 / 96
    assert result["flops_per_hbm_byte"]["value"] == 4192 / 128
    assert arithmetic_intensity([], [])["flops_per_logical_bytes"]["tag"] == "unknown"


def test_scoreboard_tracks_queue_dependencies_and_tails():
    programs = [
        [
            {"id": "x", "pipe": "ld", "latency": 3, "queue": "sector"},
            {"id": "u", "pipe": "alu", "latency": 1, "deps": ["x", "y"]},
        ],
        [{"id": "y", "pipe": "ld", "latency": 2, "queue": "sector"}],
    ]
    pipes, queues = {"ld": 2, "alu": 2}, {"sector": 1}
    result = scoreboard(programs, pipes, queues, schedulers=2)
    assert result["tag"] == "estimated" and result["value"] == 6
    assert (
        result["warp_cycle_counts"]["queue"]
        and result["warp_cycle_counts"]["dependency"]
    )
    assert result["warp_cycle_counts"]["drained_warp"]
    assert scoreboard(programs, pipes, queues, max_cycles=2)["tag"] == "unknown"
    assert (
        scoreboard(
            [[{"id": "x", "pipe": "alu", "latency": 1, "deps": ["x"]}]], pipes, queues
        )["reason"]
        == "dependency cycle or unsatisfied barrier"
    )


def _identity(digest="ptx"):
    return {
        "ptx_sha256": digest,
        "cubin_sha256": "cubin",
        "shape_sha256": "shape",
        "dtype": "bf16",
        "toolchain": "tools",
        "device": "device",
        "phase": "forward",
        "track": "pilot",
        "clock_policy": "fixed",
        "scope": "one SM",
    }


def test_predictions_mark_missing_and_check_profile_identity(corpus):
    static = predict(corpus)
    assert all(
        r["duration"]["tag"] == r["floor"]["tag"] == "unknown" for r in static["rows"]
    )
    digest = corpus["rows"][0]["sha256"]
    identity = _identity(digest)
    run = {
        "identity": identity,
        "calibration": "profile",
        "scope": "one SM",
        "demand": {"fp": 3},
        "min_dep_latency": 2,
        "demand_lower_bound": True,
        "programs": [[{"id": "op", "pipe": "fp", "latency": 3}]],
        "occupancy": {"threads": 128, "registers": 65},
        "operations": [{"kind": "fma", "dtype": "f32", "active_lanes": 32}],
        "memory_groups": [
            {"affine": {"base": 2, "stride": 2, "extent": 32, "width": 2}}
        ],
    }
    profile = dict(
        identity,
        receipt="calibration-1",
        capacity={"fp": 1},
        capacity_upper_bound=True,
        issue_limits={"fp": 1},
        queue_limits={},
    )
    row = predict(corpus, {digest: run}, {"profile": profile})["rows"][0]
    assert (
        row["floor"]["true_floor"]
        and row["floor"]["value"] == row["duration"]["value"] == 3
    )
    assert row["arithmetic"]["coalescing"]["value"]["request_bytes"] == 96
    assert row["occupancy"]["value"]["ctas"] == 7
    assert (
        predict(corpus, {digest: run}, {"profile": dict(profile, device="other")})[
            "rows"
        ][0]["floor"]["tag"]
        == "unknown"
    )


def test_residual_sign_comparability_and_two_sided_cusum():
    identity = _identity()
    prediction = {
        "ptx_sha256": "ptx",
        "identity": identity,
        "floor": time_floor({"lsu": 10}, {"lsu": 1}, 5, certified=True),
        "duration": metric("estimated", 20, units="cycles", interval=[18, 24]),
        "counters": {
            "long": {
                "value": 10,
                "units": "cycles",
                "channel": "pc",
                "denominator": "eligible",
            }
        },
    }
    measured = {
        "identity": identity,
        "receipt": "duration",
        "duration": 9,
        "units": "cycles",
    }
    result = residual(prediction, measured)
    assert result["floor_gap"]["value"] == -1
    assert result["model_residual"]["value"] == pytest.approx(-0.798507696)
    assert result["findings"] == [
        "faster_than_floor_model_scope_or_counter_error",
        "outside_duration_interval",
    ]
    assert residual(prediction, dict(measured, uncertainty=2))["findings"] == [
        "outside_duration_interval"
    ]
    other = dict(measured, identity=dict(identity, cubin_sha256="different"))
    assert residual(prediction, other)["model_residual"]["tag"] == "unknown"
    assert (
        residual(prediction, dict(measured, units="ns"))["floor_gap"]["tag"]
        == "unknown"
    )
    same = dict(measured, duration=20, reference=True)
    count = dict(prediction["counters"]["long"], receipt="counter-2", value=13)
    results = compare(
        {"rows": [prediction]},
        counters=[
            same,
            same,
            dict(measured, counters={"long": count}),
            measured,
            other,
        ],
    )
    assert results["level_shifts"][0]["alerts"]["value"][0]["direction"] == "down"
    assert results["residuals"][2]["counter_residuals"]["long"]["value"] == 3
    assert results["residuals"][3]["counter_residuals"]["long"]["tag"] == "unknown"
    assert cusum([0.3, 0.3, None, -0.3, -0.3], [0, 0])["value"] == [
        {"index": 1, "direction": "up"},
        {"index": 4, "direction": "down"},
    ]


def test_rank_replay_critical_path_switch_and_missing_ranks():
    events = [
        {"id": "a", "rank": 0, "stream": "compute", "start": 0, "end": 2},
        {
            "id": "b",
            "rank": 1,
            "stream": "compute",
            "start": 5,
            "end": 7,
            "depends": ["a"],
            "ready_at": 2,
            "ready_gap": 3,
        },
        {"id": "c", "rank": 0, "stream": "comm", "start": 0, "end": 6},
    ]
    result = replay_timeline(events, [0, 1])["value"]
    assert result["makespan"] == 7
    assert result["gaps"][0] == {
        "event": "b",
        "rank": 1,
        "counterfactual": 6,
        "exposed": 1,
        "interval": [1, 1],
    }
    assert result["rank_spans"][0] == {"busy_union": 6, "self_time": 8, "elapsed": 6}
    assert replay_timeline(events, [0, 1, 2])["tag"] == "unknown"
    uncertain = replay_timeline(events, [0, 1], clock_uncertainty=0.2)
    assert (
        uncertain["tag"] == "bounded"
        and uncertain["value"]["gaps"][0]["interval"][0] == 0
    )
    cyclic = [dict(events[0], depends=["b"]), *events[1:]]
    assert (
        replay_timeline(cyclic, [0, 1])["reason"]
        == "launch graph has a dependency cycle"
    )


def test_sealed_detector_controls_and_structural_identity():
    result = self_test()
    assert result["recall"]["value"] == 1
    assert result["false_alert_rate"]["value"] == 0
    assert [item["seal"] for item in result["cases"]] == [
        "dc19e3fd4c48d4fb3f65f5464e2ac79240d714525fbbb98d45347bf3f6b6e7c1",
        "67749b0f7ad357370d32d2321866d117c2509eaaf081cb4d8adc6beeb3e907e7",
        "6f93c54c01794a043b6a81fcacf63dde527221d62df233b8bc6abf77fdbbb8c0",
        "02a9eac0cfd00d008f45a23924d8600ccc24af49d91c05ebcf6a8fe31f59016c",
        "8f0a037a4a22938014fc6f237fe76662434012f582d99794f9e2db2886567fc5",
        "fb74c661576beb99f196dd766ac7d1f9045407b68748b2b2f22a4b0ef6ed555e",
    ]
    assert all(case["pass"] for case in result["cases"])
    reference = ".entry k() { mov.u32 %x, %tid.x; add.u32 %y, %x, %x; }"
    mutant = reference.replace("%x, %x", "%x, %z")

    def fp(source):
        return fingerprint(scan_sites(source)["functions"][0])

    assert fp(reference) != fp(mutant)
    assert fp(reference) != fp(reference.replace("%tid.x", "%ctaid.x"))


@pytest.mark.parametrize("width", [2, 4])
def test_vector_unsat_interior_misalignment_and_odd_tail(width):
    result = prove_vector(VectorPlan(width))
    assert z3.get_param("memory_max_size") == "512"
    assert result["tag"] == "exact_under" and result["value"] == "unsat"
    assert all(arm["status"] == "sat" for arm in result["arms"].values())
    assert all(check["status"] == "unsat" for check in result["checks"].values())


@pytest.mark.parametrize(
    ("plan", "obligation"),
    [
        (VectorPlan(4, lane_order=(1, 0, 2, 3)), "byte_lane_and_writer_correspondence"),
        (VectorPlan(4, alignment=2), "alignment"),
        (VectorPlan(4, mask="le"), "mask_and_default"),
        (VectorPlan(4, mask="unmasked"), "bounds_and_no_wrap"),
        (VectorPlan(4, stride=3), "one_writer"),
    ],
)
def test_vector_mutant_sat_has_witness(plan, obligation):
    result = prove_vector(plan)
    assert result["value"] == "sat"
    assert result["checks"][obligation]["counterexample"]


def test_exact_and_approximate_classes_remain_separate():
    graph = EGraph()
    value = graph.add(Node("input", "f32", data="x"), Facts(Fraction(1), Fraction(100)))
    constant = graph.add(Node("constant", "f32", data="1024"))
    rn = graph.add(Node("div.rn.f32", "f32", (value, constant)))
    full = graph.add(Node("div.full.f32", "f32", (value, constant)))
    graph.saturate(tolerance="0.001")
    (edge,) = graph.refinements
    assert (
        graph.find(edge["from"])
        == graph.find(full)
        != graph.find(edge["to"])
        == graph.find(rn)
    )
    assert edge["proof"]["tag"] == "bounded"
    assert graph.extract(full)[0][1].find(b"div.full.f32") >= 0
    fact = Facts(Fraction(1), Fraction(100))
    assert divide_proof("div.rn.f32", fact, 3, tolerance="0.001")["tag"] == "bounded"
    assert divide_proof("div.full.f32", fact, 1024, tolerance=0)["tag"] == "unknown"
    assert divide_proof("div.full.f32", Facts(), 1024)["tag"] == "unknown"
    assert (
        divide_proof("div.rn.f32", Facts(Fraction(0), Fraction(1)), 1024)["tag"]
        == "unknown"
    )


def test_conversion_and_bounded_pareto():
    guarded = search_slice({"kind": "conversion", "range": [0, 0]})
    assert guarded["baseline"]["expression"]["op"] == "cvt"
    assert guarded["exact_candidates"][0]["expression"]["op"] == "input"
    assert guarded["exact_explanations"][0]["proof"]["solver"]["status"] == "unsat"
    assert not search_slice({"kind": "conversion"})["exact_explanations"]
    vector = {"kind": "vectorize", "effect": "disjoint_pointwise_bf16_map"}
    assert search_slice(vector, budget=0)["budget"]["attempted"] == 0
    limited = search_slice(vector, budget=1, top_k=1)
    assert limited["budget"]["exhausted"] and len(limited["exact_candidates"]) == 1
    assert len(search_slice(vector)["exact_candidates"]) == 3


def test_real_capsules_bind_sites_and_replay(corpus):
    findings = list(corpus_findings(corpus))
    assert len(findings) == 5
    assert sum(item["kind"] == "vectorize" for item in findings) == 1
    for finding in findings:
        with (SM90 / finding["file"]).open("rb") as source:
            ptx = source.read()
        receipt = capsule(finding, ptx)
        assert replay_capsule(json.loads(json.dumps(receipt)), ptx)
        assert receipt["solver"] == {"memory_mb": 512, "timeout_ms": 2000}
        assert receipt["promotion"]["tag"] == "unknown"
        with pytest.raises(ValueError, match="digest mismatch"):
            replay_capsule(receipt, ptx + b" ")
        assert not replay_capsule(dict(receipt, promotion={"tag": "measured"}), ptx)
        if finding["kind"] == "divide":
            assert not receipt["result"]["bounded_refinements"]
            with pytest.raises(ValueError, match="divide constant"):
                capsule(dict(finding, divisor="512"), ptx)


def test_cli_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONPATH", str(ROOT / "src"))

    def cli(command, *args, output):
        return subprocess.run(
            [
                sys.executable,
                "-m",
                "halo_verifier.perf",
                command,
                *map(str, args),
                "--out",
                str(output),
            ],
            cwd=tmp_path,
            text=True,
            capture_output=True,
            check=False,
        )

    raw, predicted, searched, compared, markdown = (
        tmp_path / name
        for name in (
            "inventory.json",
            "prediction.json",
            "search.json",
            "audit.json",
            "audit.md",
        )
    )
    results = [
        cli("inventory", "--ptx-dir", SM90, "--lift", LIFTS, output=raw),
        cli("predict", "--inventory", raw, output=predicted),
        cli("search", "--ptx-dir", SM90, output=searched),
        cli(
            "compare",
            "--predictions",
            predicted,
            "--inventory",
            raw,
            "--search-results",
            searched,
            "--self-test",
            output=compared,
        ),
        cli(
            "compare",
            "--predictions",
            predicted,
            "--inventory",
            raw,
            "--search-results",
            searched,
            "--self-test",
            output=markdown,
        ),
    ]
    assert all(
        out.returncode == 0 and not out.stdout and not out.stderr for out in results
    ), results
    assert {p.name for p in tmp_path.iterdir()} == {
        p.name for p in (raw, predicted, searched, compared, markdown)
    }
    audit = json.loads(compared.read_text())
    assert audit["self_test"]["recall"]["value"] == 1
    assert len(audit["search"]["capsules"]) == 5
    assert "Mistral" in markdown.read_text() and "**161 / 128**" in markdown.read_text()
    original = raw.read_bytes()
    failed = cli("predict", "--inventory", raw, output=raw)
    assert failed.returncode == 2 and raw.read_bytes() == original
