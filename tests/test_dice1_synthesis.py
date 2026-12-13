from fractions import Fraction
from textwrap import dedent

import pytest

from halo_verifier.autotune_gate import filter_autotune_configs
from halo_verifier.cegis_synth import cegis_repair_triton_source, check_relational_equiv
from halo_verifier.triton_checker import check_triton

OFFSET = dedent("""\
    @triton.jit
    def copy(src, dst, stride):
        row = tl.program_id(0)
        offset = stride * row  # widen before this multiplication
        tl.store(dst + row, tl.load(src + offset))
    """)

MASKED = dedent("""\
    @triton.jit
    def reduce(src, n):
        lanes = tl.arange(0, 32)
        values = tl.load(
            src + lanes,
            mask=lanes < n,  # tail
        )
        lanes_to_reduce = values
        return tl.sum(lanes_to_reduce, axis=0)
    """)

SOFTMAX = dedent("""\
    @triton.jit
    def update(dst, block_max, BLOCKS: tl.constexpr):
        m_i = -float("inf")
        for block in range(BLOCKS):
            m_new = tl.maximum(m_i, block_max)
            alpha = tl.exp2((m_i - m_new) * 1.442695)
            m_i = m_new
            tl.store(dst + block, alpha)
    """)


def test_relu2_relation_and_mutant():
    valid = check_relational_equiv("fused_relu2")
    assert valid["certified"]
    assert valid["exact"]["status"] == "unsat"
    for bound in valid["fp_bounds"].values():
        assert bound["status"] == "unsat"
        assert Fraction(bound["gamma"]) == Fraction(1, 2**24 - 1)

    mutant = check_relational_equiv("fused_relu2", "missing_clamp")
    assert not mutant["certified"]
    assert mutant["exact"]["status"] == "sat"
    x = Fraction(mutant["exact"]["counterexample"]["x"])
    assert max(0, x) ** 2 != x**2


@pytest.mark.parametrize("width", [1, 3, 8])
def test_rmsnorm_relation_and_mutant(width):
    valid = check_relational_equiv("fused_add_rmsnorm", width=width)
    assert valid["certified"]
    assert valid["exact"]["status"] == "unsat"
    for side, depth in (("reference", width - 1), ("fused", (width - 1).bit_length())):
        bound = valid["fp_bounds"][side]
        assert bound["status"] == "unsat"
        assert bound["inverse_root_interval"]["status"] == "unsat"
        assert Fraction(bound["reduction_bound"]["gamma"]) == Fraction(
            depth, 2**24 - depth
        )

    mutant = check_relational_equiv("fused_add_rmsnorm", "wrong_scale", width=width)
    assert not mutant["certified"]
    assert mutant["exact"]["status"] == "sat"
    inputs = mutant["exact"]["counterexample"]
    merged = [
        Fraction(inputs[f"x_{i}"]) + Fraction(inputs[f"r_{i}"]) for i in range(width)
    ]
    denominator_squared = (
        Fraction(inputs["eps"]) + sum(value**2 for value in merged) / width
    )
    assert Fraction(inputs["eps"]) > 0
    # Squared outputs differ, so the positive-root division cannot make them equal.
    assert any(
        value**2 / denominator_squared != (2 * value) ** 2 / denominator_squared
        for value in merged
    )


def test_fp_bound_outside_gamma_domain_is_not_certified():
    result = check_relational_equiv("fused_add_rmsnorm", unit_roundoff=Fraction(1, 4))
    assert result["exact"]["status"] == "unsat"
    assert not result["certified"]
    assert result["fp_bounds"]["fused"]["status"] == "unknown"


@pytest.mark.parametrize(
    "source, code, inserted",
    [
        (OFFSET, "TRITON_INT32_OFFSET_OVERFLOW", "stride * row.to(tl.int64)"),
        (MASKED, "TRITON_MASKED_LOAD_MISSING_OTHER", "other=0.0"),
        (
            MASKED.replace("tl.sum", "tl.max"),
            "TRITON_MASKED_LOAD_MISSING_OTHER",
            'other=-float("inf")',
        ),
        (
            MASKED.replace("mask=lanes < n,", "lanes < n, None,"),
            "TRITON_MASKED_LOAD_MISSING_OTHER",
            "lanes < n, 0.0,",
        ),
        (SOFTMAX, "TRITON_ONLINE_SOFTMAX_NAN", 'tl.where(m_i == -float("inf"), 0.0,'),
        (
            SOFTMAX.replace(
                "alpha = tl.exp2((m_i - m_new) * 1.442695)",
                "diff = m_i - m_new\n        alpha = tl.exp(diff)",
            ),
            "TRITON_ONLINE_SOFTMAX_NAN",
            'tl.where(m_i != -float("inf"), diff, -float("inf"))',
        ),
    ],
)
def test_cegis_repairs_and_reaudits(source, code, inserted):
    original = [
        finding for report in check_triton(source) for finding in report.findings
    ]
    assert [finding.code for finding in original] == [code]

    result = cegis_repair_triton_source(source)
    repaired = result["repaired_source"]
    assert inserted in repaired
    assert all(not report.findings for report in check_triton(repaired))
    assert result["diff"].startswith("--- original.py\n+++ repaired.py\n")
    assert len(result["iterations"]) == 2
    first, last = result["iterations"]
    assert first["applied"] == [code]
    example = first["findings"][0]["counterexample"]
    if code == "TRITON_INT32_OFFSET_OVERFLOW":
        assert example["row"] * example["stride"] == example["offset"] >= 2**31
    if code == "TRITON_ONLINE_SOFTMAX_NAN":
        assert example["difference"] == "NaN"
        assert 'tl.where(m_i != -float("inf"),' in repaired
    assert last["findings"] == []
    assert result["verification"]["status"] == "unsat"
    obligation = result["verification"]["obligations"][code]
    assert obligation["status"] == "unsat"
    if code == "TRITON_MASKED_LOAD_MISSING_OTHER":
        assert example["mask"] == 0 and example["first"] != example["second"]
    assert cegis_repair_triton_source(repaired)["diff"] == ""


@pytest.mark.parametrize(
    "output",
    [
        "tl.sum(lanes_to_reduce, axis=0), tl.max(lanes_to_reduce, axis=0)",
        "tl.sum(lanes_to_reduce + tl.max(lanes_to_reduce, axis=0), axis=0)",
    ],
)
def test_cegis_declines_conflicting_reduction_identities(output):
    source = MASKED.replace(
        "return tl.sum(lanes_to_reduce, axis=0)",
        f"return {output}",
    )
    result = cegis_repair_triton_source(source)
    assert result["verification"]["status"] == "sat"
    assert result["diff"] == ""


def test_no_vacuous_cegis_receipt_and_respects_iteration_limit():
    assert cegis_repair_triton_source("x = 1")["verification"]["status"] == "unknown"
    limited = cegis_repair_triton_source(OFFSET, max_iterations=0)
    assert limited["verification"]["status"] == "sat"
    assert limited["repaired_source"] == OFFSET
    with pytest.raises(ValueError):
        cegis_repair_triton_source(OFFSET, max_iterations=6)


@pytest.mark.parametrize(
    "target, architecture",
    [("H200", "sm_90a"), ("B200", "sm_100a"), ("B300", "sm_103a")],
)
def test_autotune_gate_replays_exact_violations(target, architecture):
    configs = [
        (64, 64, 32, 3, 4, 2),
        (64, 64, 32, 57, 8, 1),  # exactly 228 KiB
        (64, 64, 128, 8, 4, 2),
        (64, 62, 30, 2, 4, 2),
        (256, 256, 16, 1, 4, 2),
        (64, 64, 32, 1, 0, 2),
    ]
    bounds = {"M": (33, 4096), "N": 73, "K": (16, 512)}
    result = filter_autotune_configs(configs, bounds, target=target)
    assert result["architecture"] == architecture
    assert result["smem_limit_bytes"] == 228 * 1024
    assert [
        tuple(row["config"].values()) for row in result["certified_configs"]
    ] == configs[:2]
    assert all(row["status"] == "unsat" for row in result["certified_configs"])

    smem, alignment, registers, warps = result["rejected_configs"]
    assert smem["violations"] == ["SMEM_OVERFLOW"]
    assert smem["witness"]["smem_bytes"] == 262144 > result["smem_limit_bytes"]
    assert alignment["violations"] == [
        "TMA_K_UNALIGNED",
        "TMA_N_UNALIGNED",
        "BLOCK_N_NOT_POWER_OF_TWO_OR_BELOW_16",
        "BLOCK_K_NOT_POWER_OF_TWO_OR_BELOW_16",
    ]
    assert alignment["witness"]["tma_k_remainder"] == 12
    assert alignment["witness"]["tma_n_remainder"] == 12
    assert registers["violations"] == ["REGISTER_PRESSURE"]
    assert registers["witness"]["register_bytes_per_thread"] == 2048
    assert registers["witness"]["register_limit_bytes_per_thread"] == 1020
    assert warps["violations"] == ["UNSUPPORTED_NUM_WARPS"]
    for row, config in zip(result["rejected_configs"], configs[2:]):
        assert row["status"] == "sat"
        witness = row["witness"]
        assert tuple(witness[field] for field in row["config"]) == config
        assert (
            33 <= witness["M"] <= 4096
            and witness["N"] == 73
            and 16 <= witness["K"] <= 512
        )
