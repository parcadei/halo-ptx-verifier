# SPDX-License-Identifier: Apache-2.0

import json
import os
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import pytest
import z3

from halo_verifier.observer_cegar import _Probe, _refine, _State, run_showcase
from halo_verifier.perf_compare import replay_timeline

_ROOT = Path(__file__).resolve().parents[1]
_GRADIENT = "equal_norm_different_update"
_SCHEDULE = "equal_top30_different_critical_path"
_STORES = "equal_first_store_broken_second_store"


@pytest.fixture(scope="module")
def showcase():
    return run_showcase()


def test_equal_norm_alias_flips_the_expert_slot(showcase):
    case = showcase["cases"][_GRADIENT]
    alias, probe = case["alias"], case["probe"]
    assert alias["status"] == "sat"
    for side, decision, expert_sign in (("x", "accept", 1), ("y", "reject", -1)):
        row = alias[side]
        d, e, expert = row["d"], row["e"], row["expert_bucket"]
        assert 1 <= abs(d) <= 4 and 1 <= abs(e) <= 4 and expert in (0, 1)
        assert d * d + e * e == alias["observation"]["l2_squared"]
        assert (d, e)[1 - expert] > 0 and expert_sign * (d, e)[expert] > 0
        assert row["policy"] == decision
        assert probe[side] == {
            "expert_bucket": expert,
            "d_direction": 1 if d > 0 else -1,
            "e_direction": 1 if e > 0 else -1,
        }


def test_equal_top30_alias_exposes_or_absorbs_five_ms(showcase):
    case = showcase["cases"][_SCHEDULE]
    alias, probe = case["alias"], case["probe"]
    assert alias["status"] == "sat"
    for side, decision, exposure in (("x", "critical", 5), ("y", "slack", 0)):
        row = alias[side]
        p1, p2, c = row["p1_ms"], row["p2_ms"], row["consumer_ms"]
        makespan = max(p1, p2) + c
        assert {p1, p2} <= {5, 10, 15, 20} and 1 <= c <= 20
        assert alias["observation"] == {
            "total_self_ms": p1 + p2 + c,
            "makespan_ms": makespan,
        }
        assert row["policy"] == decision
        assert max(p1 + 5, p2) + c - makespan == exposure
        assert probe[side] == {"makespan_shift_ms": exposure}


def test_equal_first_store_alias_writes_past_the_odd_tail(showcase):
    case = showcase["cases"][_STORES]
    alias, probe = case["alias"], case["probe"]
    x, y = alias["x"], alias["y"]
    assert alias["status"] == "sat"
    extent = x["extent_bytes"]
    assert extent == y["extent_bytes"] and 3 <= extent <= 15 and extent % 2 == 1
    assert 0 <= x["addr0"] < x["addr1"] < extent == y["addr1"]
    assert (x["policy"], y["policy"]) == ("accept", "reject")
    for side in ("x", "y"):
        row = alias[side]
        assert all(0 <= row[key] <= 255 for key in ("val0", "val1"))
        assert alias["observation"] == {"addr0": row["addr0"], "val0": row["val0"]}
        assert probe[side] == {
            "start_byte": row["addr0"],
            "end_byte_exclusive": row["addr1"] + 1,
            "extent_bytes": extent,
        }


@pytest.mark.parametrize(
    ("name", "cheaper", "selected"),
    [
        (_GRADIENT, "owner_only", "owned_bucket_directions"),
        (_SCHEDULE, "consumer_duration", "causal_delay_p1_5ms"),
        (_STORES, "second_store_value", "whole_footprint_bounds"),
    ],
)
def test_each_probe_is_cheapest_with_an_unsat_refinement(
    showcase, name, cheaper, selected
):
    case = showcase["cases"][name]
    assert showcase["solver"] == {"memory_max_size": 512, "timeout": 2000}
    assert case["refinement_checks"] == [
        {"name": cheaper, "cost": 1, "status": "sat"},
        {"name": selected, "cost": 2, "status": "unsat"},
    ]
    assert [item["cost"] for item in case["catalog"]] == [1, 2, 3]
    assert (case["probe"]["name"], case["probe"]["cost"]) == (selected, 2)
    assert case["probe"]["x"] != case["probe"]["y"]
    assert case["post_refinement"] == {"status": "unsat", "witness": None}


@pytest.mark.parametrize("order", [("z_trace", "a_trace"), ("a_trace", "z_trace")])
def test_selection_breaks_cost_ties_by_name(order):
    def state(side):
        value = z3.Int(f"{side}_value")
        fields = {"value": value}
        return _State(
            fields,
            (value >= 0, value <= 1),
            {},
            value == 1,
            {name: _Probe(1, fields) for name in order},
        )

    result = _refine(state, ("accept", "reject"))
    assert result["probe"]["name"] == "a_trace"
    assert result["post_refinement"]["status"] == "unsat"


def test_no_probe_can_claim_separation_when_an_alias_remains():
    def state(side):
        value = z3.Int(f"{side}_value")
        return _State(
            {"value": value},
            (value >= 0, value < 4),
            {},
            value < 2,
            {
                "parity": _Probe(1, {"parity": value % 2}),
            },
        )

    with pytest.raises(ValueError, match="no catalog probe separates"):
        _refine(state, ("accept", "reject"))


@pytest.mark.parametrize("directory_output", [True, False])
def test_demo_cli_replays_real_receipt_and_controls(
    tmp_path, showcase, directory_output
):
    stem = tmp_path / ("overall_demo_audit" if directory_output else "custom_demo")
    out = tmp_path if directory_output else stem.with_suffix(".json")
    result = subprocess.run(
        [sys.executable, "-m", "halo_verifier.demo", "--out", str(out)],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(_ROOT / "src")},
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    panel = json.loads(stem.with_suffix(".json").read_text())["cases"]
    markdown = stem.with_suffix(".md").read_text()
    assert [line.split()[0] for line in result.stdout.splitlines()] == [
        "ACCEPT",
        "REJECT",
        "UNKNOWN",
        "OBSERVER_CEGAR",
    ]
    assert set(panel) == {"ACCEPT", "REJECT", "UNKNOWN", "OBSERVER_CEGAR"}
    assert all(f"**{verdict}**" in markdown for verdict in panel)

    accepted = panel["ACCEPT"]
    ptx = _ROOT / "reports/ptx_dumps/sm90/track06__fused_relu2.ptx"
    assert _ROOT / accepted["ptx"] == ptx
    assert accepted["ptx_sha256"] == sha256(ptx.read_bytes()).hexdigest()
    assert accepted["vector_widths"] == [2, 4]
    archived = json.loads((_ROOT / "reports/perf_continuous_audit.json").read_text())
    assert accepted["receipt"] in archived["search"]["capsules"]
    assert accepted["receipt"]["promotion"]["tag"] == "unknown"

    rejected = panel["REJECT"]
    digest = rejected["digest_tamper"]
    assert digest["reason"] == "baseline PTX digest mismatch"
    assert digest["claimed_sha256"] != digest["actual_sha256"] == accepted["ptx_sha256"]
    assert (
        digest["recomputed_capsule_root_sha256"] != accepted["receipt"]["root_sha256"]
    )
    owner, tail = (rejected[key] for key in ("wrong_ownership", "broken_tail_mask"))
    assert owner["status"] == tail["status"] == "sat"
    assert (
        owner["counterexample"]["read_index"] != owner["counterexample"]["write_index"]
    )
    assert tail["counterexample"]["write_index"] == tail["counterexample"]["extent"]

    unknown = panel["UNKNOWN"]
    assert unknown["missing_ranks"] == [1] and unknown["decision"] == "refuse_promotion"
    assert unknown["replay"] == {
        "tag": "unknown",
        "reason": "rank coverage incomplete",
        "value": None,
    }
    assert unknown["comparison"] is None
    receipt = unknown["raw"]
    events = receipt["events"] + [
        {"id": "rank1", "rank": 1, "stream": 0, "start": 0, "end": 2}
    ]
    complete = replay_timeline(events, receipt["expected_ranks"])
    assert (
        complete["tag"] == "exact_under"
        and complete["value"]["gaps"][0]["exposed"] == 3
    )

    replayed = panel["OBSERVER_CEGAR"]["cases"]
    assert replayed.keys() == showcase["cases"].keys()
    for name, case in replayed.items():
        assert case["alias"]["status"] == "sat"
        assert case["post_refinement"] == {"status": "unsat", "witness": None}
        assert case["probe"]["name"] == showcase["cases"][name]["probe"]["name"]
