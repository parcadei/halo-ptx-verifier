import json
import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path

import pytest

from halo_verifier.fp_and_pipeline import (
    ByteSpan,
    Handoff,
    Launch,
    RecordEvent,
    WaitEvent,
    check_pipeline,
    compare_roundoff,
)

LIVE = ByteSpan(16, 32)
PRODUCER = Launch("produce", "p", (LIVE,))
CONSUMER = Launch("consume", "c")
HANDOFF = (Handoff("produce", "consume", LIVE),)


def test_exact_gamma_and_undefined_ratio():
    row = compare_roundoff(128, 7)
    assert row["gamma_tree"] == "7/16777209"
    assert row["gamma_linear"] == "127/16777089"
    assert Fraction(row["linear_over_tree"]) == Fraction(
        127 * (2**24 - 7), 7 * (2**24 - 127)
    )

    assert compare_roundoff(1, 0)["gamma_tree"] == "0"
    assert compare_roundoff(1, 0)["linear_over_tree"] is None
    row = compare_roundoff(9, 4, Fraction(1, 8))
    assert row["gamma_tree"] == "1"
    assert row["gamma_linear"] is row["linear_over_tree"] is None
    with pytest.raises(ValueError, match="depth"):
        compare_roundoff(128, 6)


@pytest.mark.parametrize(
    "events",
    [
        (),
        (WaitEvent("c", "ready"), RecordEvent("p", "ready")),
        (RecordEvent("p", "ready"), WaitEvent("c", "different")),
        (
            RecordEvent("p", "ready"),
            RecordEvent("other", "ready"),
            WaitEvent("c", "ready"),
        ),
    ],
)
def test_cross_stream_requires_wait_on_the_correct_record(events):
    (issue,) = check_pipeline((PRODUCER, *events, CONSUMER), HANDOFF)
    assert issue.code == "unordered_producer"
    model = issue.witness
    assert model["consumer_start"] < model["read_at"] < model["consumer_finish"]
    assert model["producer_start"] < model["produced_at"] < model["producer_finish"]
    assert model["read_at"] < model["produced_at"]


def test_transitive_event_order_and_record_reuse_after_wait():
    commands = (
        PRODUCER,
        RecordEvent("p", "ready"),
        WaitEvent("bridge", "ready"),
        RecordEvent("bridge", "forward"),
        WaitEvent("c", "forward"),
        RecordEvent("other", "ready"),
        CONSUMER,
    )
    assert check_pipeline(commands, HANDOFF) == []


def test_workspace_overlap_matters_only_during_handoff_lifetime():
    consumer = Launch("consume", "p")
    clobber = Launch("workspace", "p", (ByteSpan(24, 40),))
    adjacent = Launch("adjacent_workspace", "p", (ByteSpan(32, 48),))
    assert check_pipeline((clobber, PRODUCER, adjacent, consumer), HANDOFF) == []
    assert check_pipeline((PRODUCER, consumer, clobber), HANDOFF) == []
    (issue,) = check_pipeline((PRODUCER, adjacent, clobber, consumer), HANDOFF)
    assert (issue.code, issue.writer) == ("workspace_clobber", "workspace")
    assert 24 <= issue.witness["byte"] < 32
    assert (
        issue.witness["produced_at"]
        < issue.witness["write_at"]
        < issue.witness["read_at"]
    )

    concurrent = Launch(clobber.name, "other", clobber.writes)
    (issue,) = check_pipeline((PRODUCER, consumer, concurrent), HANDOFF)
    assert issue.code == "workspace_clobber"


def test_handoff_must_be_initialized_even_if_ordered():
    consumer = Launch("consume", "p")
    left, right = ByteSpan(16, 23), ByteSpan(24, 32)
    producer = Launch("produce", "p", (left, right))
    (issue,) = check_pipeline((producer, consumer), HANDOFF)
    assert issue.code == "uninitialized_handoff"
    assert issue.witness == {"byte": 23}
    producer = Launch("produce", "p", (ByteSpan(16, 24), right))
    assert check_pipeline((producer, consumer), HANDOFF) == []


def test_report_cli(tmp_path):
    src = Path(__file__).resolve().parents[1] / "src"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "halo_verifier.fp_and_pipeline",
            "--out-dir",
            str(tmp_path),
        ],
        env={**os.environ, "PYTHONPATH": str(src)},
        check=True,
    )
    report = json.loads((tmp_path / "fp_pipeline_audit.json").read_text())
    markdown = (tmp_path / "fp_pipeline_audit.md").read_text()
    assert report["roundoff"]["fused_relu2"]["cast_bound_fp32_significand_ulp"] == 32768
    rms = report["roundoff"]["fused_add_rmsnorm"]
    assert rms["linear_over_tree"] in markdown
    assert rms["lane_local_roundings"] == 8
    assert Fraction(rms["lane_local_gamma"]) == Fraction(8, 2**24 - 8)
    pipelines = report["pipelines"]
    assert pipelines["same_stream"] == pipelines["cross_stream_event"] == []
    assert pipelines["cross_stream_no_event"][0]["code"] == "unordered_producer"
    assert pipelines["aliased_workspace"][0]["code"] == "workspace_clobber"
    assert all(case in markdown for case in pipelines)
