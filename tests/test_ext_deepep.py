from dataclasses import replace

import pytest

from halo_verifier.deepep_checker import (
    ABSENT,
    CHECKS,
    EARLY_REUSE,
    MISSING_SIGNAL,
    ROOT,
    SPLIT_REFUSAL,
    TOKEN_MISMATCH,
    Batch,
    Transfer,
    audit_lean,
    check_trace,
    example_trace,
)


def test_missing_signal_allows_stale_read_after_local_flush():
    trace, rules = example_trace(MISSING_SIGNAL)
    model = check_trace(trace, *rules)[MISSING_SIGNAL]
    assert model is not None
    assert 0 <= model["g0_local_flush"] < model["g0_read"] < model["g0_publish"]
    assert model["g0_signal"] == model["g0_acquire"] == ABSENT


def test_early_reuse_overwrites_before_the_previous_reader():
    trace, rules = example_trace(EARLY_REUSE)
    model = check_trace(trace, *rules)[EARLY_REUSE]
    assert model is not None
    assert (
        0
        <= model["g1_reserve"]
        < model["g1_publish"]
        < model["g0_read"]
        < model["g0_retire"]
    )


def test_split_brain_from_local_capacity_check():
    trace, rules = example_trace(SPLIT_REFUSAL)
    model = check_trace(trace, *rules)[SPLIT_REFUSAL]
    assert model is not None
    assert model["r0_capacity_ok"] == 1
    assert model["r1_capacity_ok"] == 0
    assert 0 <= model["r0_vote"] < model["r0_enter"]
    assert model["r1_enter"] == ABSENT


def test_inverse_handle_duplicate_detected_even_when_valid_counts_match():
    trace, rules = example_trace(TOKEN_MISMATCH)
    model = check_trace(trace, *rules)[TOKEN_MISMATCH]
    assert model is not None
    assert model["g0_combine"] >= 0
    assert {model["g0_received_0"], model["g0_received_1"]} == {0, 1}
    assert model["g0_received_2"] == ABSENT
    assert (
        model["g0_recombined_0"] == model["g0_recombined_1"] == model["g0_received_0"]
    )


@pytest.mark.parametrize(
    "refuse", [False, True], ids=["dispatch", "coordinated-refusal"]
)
def test_fixed_schedules_are_unsat_for_all_violations(refuse):
    trace, rules = example_trace(refuse=refuse)
    assert check_trace(trace, *rules) == dict.fromkeys(CHECKS)


def test_a_signal_before_its_matching_publish_is_not_enough():
    trace, _ = example_trace()
    trace = replace(
        trace,
        capacity_ok=(1, 1),
        vote=(0, 0),
        enter=(1, 1),
        transfers=(Transfer(2, 6, ABSENT, 3, 4, 5, 7, 8), Transfer(*([ABSENT] * 8))),
        batches=(Batch((), (), ()), Batch((), (), ())),
    )
    results = check_trace(trace)
    assert results[MISSING_SIGNAL] is not None
    assert results[TOKEN_MISMATCH] is None


def test_infeasible_schedules_do_not_pass_vacuously():
    trace, rules = example_trace()
    with pytest.raises(ValueError, match="infeasible"):
        check_trace(trace, *rules, False)


def test_deepep_lean_build_and_axioms():
    audit = audit_lean(ROOT / "deepep_lean")
    assert audit["toolchain"] == "leanprover/lean4:v4.34.0"
    assert audit["sorry_ax"] == audit["custom_axioms"] == 0
    assert audit["axioms_by_theorem"].keys() >= {
        "coordinated_refusal_no_hang",
        "no_read_before_publish",
        "no_overwrite_before_retire",
        "token_conservation",
        "local_flush_insufficient",
    }
    assert audit["axioms_by_theorem"]["local_flush_insufficient"] == []
