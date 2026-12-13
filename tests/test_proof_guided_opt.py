"""Exercise the capped solver and the real Modal CPU PTX artifacts."""

import json

import pytest

from halo_verifier.proof_guided_opt import (
    KERNELS,
    REPORTS,
    TARGETS,
    audit_pair,
    certify_tiles,
    prove_rmsnorm_alignment,
    prove_write_equivalence,
)


@pytest.mark.parametrize("target", TARGETS.values())
@pytest.mark.parametrize("kernel", KERNELS)
def test_compiled_ptx_vectorization_and_safety(target, kernel):
    pair = audit_pair(target, kernel)
    before, after = pair["before"]["metrics"], pair["after"]["metrics"]

    assert (before["wide_loads"], before["wide_stores"]) == (0, 0)
    assert 0 < before["scalar_loads"] and after["scalar_loads"] < before["scalar_loads"]
    assert (
        0 < before["scalar_stores"] and after["scalar_stores"] < before["scalar_stores"]
    )
    assert after["wide_loads"] > 0 and after["wide_stores"] > 0
    for direction, wide_key in (("ld", "wide_loads"), ("st", "wide_stores")):
        assert after[wide_key] == sum(
            count
            for op, count in after["global_opcodes"].items()
            if op.startswith(f"{direction}.") and op.endswith(".v4.b32")
        )
    assert pair["instructions_saved"] > 0
    assert pair["new_findings"] == []
    assert not [
        finding
        for finding in pair["after"]["findings"]
        if finding["severity"].startswith(("P0", "P1"))
    ]

    if kernel == "fused_add_rmsnorm":
        assert (before["scalar_loads"], before["scalar_stores"]) == (40, 32)
        # Triton lowers the unchanged source's division to div.full, not div.rn.
        assert (before["div_rn"], before["div_full"]) == (0, 2)
        assert (after["div_rn"], after["div_full"]) == (0, 0)
    else:
        assert (before["scalar_loads"], before["scalar_stores"]) == (16, 16)

    report = json.loads((REPORTS / "proof_guided_opt_report.json").read_text())
    assert report["passed"]
    assert report["compilation"]["modal"] == {"gpu": None, "cpu": 4, "timeout": 180}
    recorded = next(
        row
        for row in report["pairs"]
        if (row["target"], row["kernel"]) == (target, kernel)
    )
    assert pair == recorded


@pytest.mark.parametrize("length", (None, 1, 7, 15, 1024, 1025, 1031))
def test_fast_and_tail_partition_is_equivalent(length):
    proof = prove_write_equivalence(1024, n_elements=length)
    assert proof["status"] == "unsat"
    assert proof["witness"] is None


@pytest.mark.parametrize("length", (1, 7, 15, 1031))
def test_broken_tail_mask_has_concrete_oob_witness(length):
    proof = prove_write_equivalence(1024, n_elements=length, broken_tail_mask=True)
    assert proof["status"] == "sat"
    model = proof["witness"]
    assert model["n_elements"] == length
    assert model["output_base"] % 16 == 0
    assert length <= model["element"] < model["vector_end"] + 8
    assert model["byte"] >= 2 * length
    assert model["byte"] // 2 == model["element"]


def test_rmsnorm_full_rows_are_aligned_and_exact():
    assert prove_rmsnorm_alignment() == {"status": "unsat", "witness": None}


@pytest.mark.parametrize("target", TARGETS.values())
@pytest.mark.parametrize("kernel", KERNELS)
def test_autotune_gate_certifies_vector_tile_and_rejects_overflow(target, kernel):
    receipt = certify_tiles(target, kernel)
    assert receipt["architecture"] == target
    assert any(
        entry["applicable"]
        and entry["config"]["BLOCK_N"] == 1024
        and entry["status"] == "unsat"
        for entry in receipt["certified_configs"]
    )
    assert any(
        entry["status"] == "sat" and "SMEM_OVERFLOW" in entry["violations"]
        for entry in receipt["rejected_configs"]
    )
