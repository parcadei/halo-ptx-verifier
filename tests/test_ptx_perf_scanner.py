import json
from pathlib import Path

import pytest

from halo_verifier.ptx_perf_scanner import scan_text


def _scan(body):
    (row,) = scan_text(
        ".version 8.7\n.target sm_90a\n.address_size 64\n"
        ".visible .entry probe(.param .u64 arg)\n.reqntid 128\n{\n" + body + "\n}"
    )
    return (
        row["metrics"],
        {hit["rule"]: hit for hit in row["findings"]},
        row["anomalies"],
    )


def test_loop_spills_and_div_sfu_only_on_cyclic_blocks():
    metrics, findings, _ = _scan("""
    .reg .b64 %rd<3>;
    .reg .f32 %f<5>;
    .reg .pred %p<2>;
    st.local.f32 [%rd0], %f0;
    bra HEAD;
DETOUR:
    ld.local.f32 %f1, [%rd0];
    bra EXIT;
HEAD:
    @%p0 bra DETOUR;
    ld.local.f32 %f2, [%rd0];
    div.rn.f32 %f3, %f2, %f0;
    div.approx.ftz.f32 %f3, %f2, %f0;
    div.full.f32 %f3, %f2, %f0;
    rcp.approx.f32 %f3, %f2;
    rsqrt.approx.f32 %f3, %f2;
    ex2.approx.f32 %f3, %f2;
    st.local.f32 [%rd0], %f3;
    @!%p1 bra.uni HEAD;
EXIT:
    div.rn.f32 %f4, %f1, %f0;
    ret;
""")
    assert metrics["back_edges"] == 1
    assert metrics["basic_blocks"] == 5
    assert metrics["local_loads"] == metrics["local_stores"] == 2
    assert metrics["loop_local_loads"] == metrics["loop_local_stores"] == 1
    assert metrics["loop_div_sfu"] == 6
    assert metrics["outside_loop_div_rn_f32"] == 1
    assert findings["LOCAL_MEM_SPILL"]["severity"] == "P0_CRITICAL"
    assert findings["HOT_LOOP_DIV_SFU"]["severity"] == "P1_HIGH"


def test_backward_jump_without_cycle_does_not_mark_loop():
    metrics, findings, _ = _scan("""
    bra BODY;
DONE:
    ret;
BODY:
    ld.local.b32 %r0, [%rd0];
    div.rn.f32 %f0, %f1, %f2;
    bra DONE;
""")
    assert metrics["back_edges"] == 0
    assert metrics["loop_local_loads"] == 0
    assert metrics["outside_loop_div_rn_f32"] == 1
    assert findings["LOCAL_MEM_SPILL"]["severity"] == "P1_HIGH"
    assert findings["HOT_LOOP_DIV_SFU"]["severity"] == "P2_REVIEW"


@pytest.mark.parametrize(
    ("vector_load", "v2", "v4", "wide"),
    [
        ("", 0, 0, 0),
        ("ld.global.v2.b32 {%r0, %r1}, [%rd0];", 1, 0, 0),
        ("ld.global.v2.b64 {%rd1, %rd2}, [%rd0];", 1, 0, 1),
        ("ld.global.v4.b32 {%r0, %r1, %r2, %r3}, [%rd0];", 0, 1, 1),
    ],
)
def test_scalar_bf16_io_requires_128_bit_vector_width(vector_load, v2, v4, wide):
    metrics, findings, _ = _scan(
        """
    @%p0 ld.global.L1::evict_first.b16 %h1, [%rd0];
    st.global.b16 [%rd1], %h1;
    """
        + vector_load
        + " ret;"
    )
    assert (
        metrics["scalar_16bit_global_loads"]
        == metrics["scalar_16bit_global_stores"]
        == 1
    )
    assert metrics["vector_v2_global_io"] == v2
    assert metrics["vector_v4_global_io"] == v4
    assert metrics["vector_128bit_global_io"] == wide
    assert ("SCALAR_BF16_IO" in findings) == (wide == 0)


def test_clean_vectorized_kernel_has_no_findings():
    metrics, findings, anomalies = _scan("""
    .reg .b64 %rd<3>;
    .reg .b32 %r<4>;
    .loc 1 3 0
L_start: ld.param.b64 %rd0, [arg]; // unused.fake;
    cvta.to.global.u64 %rd1, %rd0;
    ld.global.v4.b32 {%r0, %r1, %r2, %r3}, [%rd1];
    /* { st.local.b32 [%rd0], %r0; } */
    st.global.v4.b32 [%rd1], {%r0, %r1, %r2, %r3}; ret;
""")
    assert metrics["instructions"] == 5
    assert metrics["virtual_registers"] == 7
    assert metrics["vector_128bit_global_io"] == 2
    assert not findings
    assert not anomalies


def test_conversion_pairs_use_the_actual_register_definition():
    metrics, findings, _ = _scan("""
    cvt.f32.bf16 %f0, %h0;
    cvt.rn.bf16.f32 %h1, %f0;
    cvt.f32.bf16 %f1, %h1;
    mov.b16 %h1, %h2;
    cvt.f32.bf16 %f2, %h1;
    @%p0 cvt.rn.bf16.f32 %h3, %f3;
    @!%p0 cvt.f32.bf16 %f4, %h3;
    ret;
""")
    assert metrics["cvt"] == 6
    assert metrics["cvt_share"] == 0.75
    assert metrics["bf16_widen_narrow"] == metrics["bf16_narrow_widen"] == 1
    assert findings["REDUNDANT_BF16_CVT"]["lines"] == [9, 10]


@pytest.mark.parametrize(
    ("registers", "barriers", "flagged"),
    [
        (511, 4, False),
        (512, 4, True),
        (16, 5, True),
    ],
)
def test_barriers_and_virtual_register_thresholds(registers, barriers, flagged):
    metrics, findings, _ = _scan(
        f".reg .b32 %r<{registers}>, %single;\n"
        + "bar.sync 0;\n" * barriers
        + "mbarrier.init.shared.b64 [%rd0], 128; ret;"
    )
    assert metrics["virtual_registers"] == registers + 1
    assert metrics["bar_sync"] == barriers
    assert metrics["mbarrier"] == 1
    assert ("BARRIER_AND_REG_PRESSURE" in findings) == flagged


def test_discovers_unknown_families_modifiers_and_structural_anomalies():
    _, findings, anomalies = _scan("""
L0: add.future.s32 %r0, %r1, %r2;
    future_op.b32 %r0, %r1;
    atom.global.add.u32 %r0, [%rd0], 1;
    tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%rd0];
    wgmma.fence.sync.aligned;
    cp.async.bulk.commit_group;
    st.bulk.weak.shared::cta [%r0], 128;
    shfl.sync.bfly.b32 %r0, %r1, 16, 31, -1;
L0: bra missing;
""")
    tokens = {row["token"]: row["reason"] for row in anomalies}
    assert tokens == {
        "L0": "duplicate label",
        "add.future.s32": "unmodeled modifiers: future",
        "atom.global.add.u32": "unmodeled modifiers: global",
        "cp.async.bulk.commit_group": "unmodeled opcode family",
        "future_op.b32": "unknown opcode",
        "missing": "missing branch target",
        "shfl.sync.bfly.b32": "unmodeled opcode family",
        "st.bulk.weak.shared::cta": "unmodeled opcode family",
        "tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64": "unmodeled opcode family",
        "wgmma.fence.sync.aligned": "unmodeled opcode family",
    }
    assert findings["UNKNOWN_OPCODE_DISCOVERY"]["lines"] == list(range(8, 17))


def test_nested_scope_and_indexed_branch_loop_stay_inside_their_function():
    helper, entry = scan_text("""
.extern .func external(.param .b32 x);
.func (.param .b32 result) helper() {
    { .reg .u32 %r0; mov.u32 %r0, 0; }
    ret;
}
.entry probe() {
targets: .branchtargets AGAIN, DONE;
AGAIN: rcp.approx.f32 %f0, %f1;
    brx.idx %r0, targets;
DONE: ret;
}
""")
    assert helper["kernel"] == "helper"
    assert helper["metrics"]["virtual_registers"] == 1
    assert helper["metrics"]["back_edges"] == 0
    assert entry["kernel"] == "probe"
    assert entry["metrics"]["back_edges"] == 1
    assert entry["metrics"]["loop_div_sfu"] == 1
    assert not entry["anomalies"]


def test_module_without_function_and_unclosed_body_are_visible():
    (module,) = scan_text(".version 8.7\n.target sm_90\n.entry external();")
    (unclosed,) = scan_text(".entry probe() { ret;")
    assert module["anomalies"][0]["reason"] == "no function body found"
    assert unclosed["anomalies"][0]["reason"] == "unclosed function body"


def test_leaderboard_agrees_with_every_emitted_sm90_ptx_file():
    reports = Path(__file__).resolve().parents[1] / "reports"
    report = json.loads(
        (reports / "ptx_perf_leaderboard.json").read_text(encoding="utf-8")
    )
    base = sorted(reports.glob("ptx_dumps/sm90/*.ptx"))
    hot = sorted(reports.glob("ptx_dumps_hot/sm90/*.ptx"))
    assert len(base) == 8
    assert 6 <= len(hot) <= 10
    assert report["files"] == [
        path.relative_to(reports).as_posix() for path in base + hot
    ]

    expected = []
    for path in base + hot:
        source = path.read_text(encoding="utf-8")
        assert ".target sm_90" in source
        expected.extend(
            {"path": path.relative_to(reports).as_posix(), **row}
            for row in scan_text(source)
        )
    expected.sort(key=lambda row: (-row["impact_score"], row["path"], row["kernel"]))
    assert report["leaderboard"] == [
        {**row, "rank": rank} for rank, row in enumerate(expected, 1)
    ]
    assert all(
        row["impact_score"] == sum(hit["points"] for hit in row["findings"])
        for row in expected
    )
    markdown = (reports / "ptx_perf_leaderboard.md").read_text(encoding="utf-8")
    assert all(f"]({name})" in markdown for name in report["files"])
