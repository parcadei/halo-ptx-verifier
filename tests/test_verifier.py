"""Original fixtures for the supported instruction and AST patterns."""

import json
import os
import subprocess
import sys
from pathlib import Path
from textwrap import dedent

import pytest

from halo_verifier.cli import TRACKS, WORKTREE_ROOT, audit_upstream
from halo_verifier.ptx_checker import Program, _deadlock, check_ptx
from halo_verifier.triton_checker import check_triton

GROUPED = """
.visible .entry grouped(.param .u32 M) {
    // The host tensor map has G * M rows.
    ld.param.u32 %m, [M];
    mov.u32 %group, %ctaid.y;
    mov.u32 %tile, %ctaid.x;
    mul.lo.u32 %local, %tile, 128;
    mad.lo.u32 %row, %group, %m, %local;
    cp.async.bulk.tensor.2d.global.shared::cta.bulk_group [%map, {%col, %row}], [%stage];
    ret;
}
"""
STORE = "cp.async.bulk.tensor.2d.global.shared::cta.bulk_group"
WAIT = """
.visible .entry producer() {
    elect.sync %leader|%elected, 0xffffffff;
tile:
poll:
    mbarrier.try_wait.parity.shared::cta.b64 %ready, [%empty], %phase;
    @!%ready bra poll;
    @%elected cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes
        [%stage], [%map, {%col, %row}], [%full];
    xor.b32 %phase, %phase, 1;
    @%more bra tile;
    ret;
}
"""
INIT = """
.visible .entry init_stage() {
    mov.u32 %warp, %warpid;
    setp.eq.u32 %producer, %warp, 4;
    @!%producer bra done;
    mbarrier.init.shared::cta.b64 [%barrier], 1;
done:
    ret;
}
"""
OVERFLOW = """
.visible .entry embedding(.param .u32 B, .param .u32 S, .param .u32 D) {
    ld.param.u32 %s, [S];
    ld.param.u32 %d, [D];
    mov.u32 %batch, %ctaid.x;
    mov.u32 %position, %ctaid.y;
    mad.lo.s32 %row, %batch, %s, %position;
    mul.wide.s32 %element, %row, %d;
    add.u64 %addr, %base, %element;
    ld.global.b16 %sample, [%addr];
    ret;
}
"""
SOFTMAX = """
.visible .entry normalize() {
    mov.f32 %running, 0fff800000;
tile:
    ld.global.f32 %block_max, [%ptr];
    max.f32 %new, %running, %block_max;
    sub.f32 %diff, %running, %new;
    mul.f32 %log2diff, %diff, 0f3fb8aa3b;
    ex2.approx.f32 %scale, %log2diff;
    mov.f32 %running, %new;
    @%more bra tile;
    ret;
}
"""


def findings(check, source):
    return [finding for report in check(dedent(source)) for finding in report.findings]


def get_one(check, source, code):
    result = findings(check, source)
    assert [finding.code for finding in result] == [code]
    assert json.loads(result[0].to_json())["counterexample"] == result[0].counterexample
    return result[0].counterexample


def test_ptx_group_overlap():
    model = get_one(check_ptx, GROUPED, "TMA_2D_GROUP_OVERWRITE")
    g, m, block, y, x, row = (
        model[key] for key in ("G", "M", "BLOCK_M", "cta_y", "cta_x", "row")
    )
    assert 0 <= y < model["peer_cta_y"] < g
    assert m % block and x * block < m
    assert y * m + x * block <= row < y * m + (x + 1) * block
    assert model["peer_cta_y"] * m <= row < model["peer_cta_y"] * m + block
    for fix in (
        GROUPED.replace(".tensor.2d.", ".tensor.3d.").replace(
            "{%col, %row}", "{%col, %local, %group}"
        ),
        GROUPED.replace(
            STORE,
            "rem.u32 %rem, %m, 128;\n"
            "setp.eq.u32 %aligned, %rem, 0;\n@%aligned " + STORE,
        ),
        GROUPED.replace(
            STORE,
            "add.u32 %end, %local, 128;\n"
            "setp.gt.u32 %tail, %end, %m;\n@%tail bra done;\n" + STORE,
        ).replace("    ret;", "done:\n    ret;"),
    ):
        assert findings(check_ptx, fix) == []
    just_first_row = GROUPED.replace(
        STORE, "setp.lt.u32 %ok, %local, %m; @%ok " + STORE
    )
    assert findings(check_ptx, just_first_row)


def test_ptx_warp_phase():
    model = get_one(check_ptx, WAIT, "MBARRIER_WARP_SYNC_DEADLOCK")
    assert model["W"] >= 2
    assert (
        model["elected_issue_tile0"]
        < model["tile0_completion"]
        <= model["leader_wait_tile1"]
    )
    assert (
        model["elected_issue_tile1"]
        < model["tile1_completion"]
        < model["peer_wait_tile0"]
    )
    assert model["observed_phase"] - model["expected_parity"] == 2
    assert _deadlock(True) is None
    assert (
        findings(
            check_ptx,
            WAIT.replace(
                "    @%elected cp", "    bar.warp.sync 0xffffffff;\n    @%elected cp"
            ),
        )
        == []
    )
    bypass = WAIT.replace(
        "    @%elected cp",
        "    @%skip bra issue;\n"
        "    bar.warp.sync 0xffffffff;\nissue:\n    @%elected cp",
    )
    assert findings(check_ptx, bypass)
    after = WAIT.replace("    xor.b32", "    bar.warp.sync 0xffffffff;\n    xor.b32")
    assert findings(check_ptx, after) == []
    single_tile = WAIT.replace("    @%more bra tile;", "")
    assert findings(check_ptx, single_tile) == []
    divergent = WAIT.replace(
        "    @%elected cp",
        "    @!%elected bra advance;\n    bar.warp.sync 0xffffffff;\n    @%elected cp",
    ).replace("    xor.b32", "advance:\n    xor.b32")
    assert findings(check_ptx, divergent)
    partial = WAIT.replace(
        "    @%elected cp", "    bar.warp.sync 0x00000001;\n    @%elected cp"
    )
    assert findings(check_ptx, partial)


def test_ptx_barrier_election():
    model = get_one(check_ptx, INIT, "MBARRIER_INIT_UNRESTRICTED")
    assert 0 <= model["first_lane"] < model["second_lane"] < 32
    for guard in (
        "elect.sync %leader|%one, 0xffffffff;",
        "mov.u32 %lane, %laneid; setp.eq.u32 %one, %lane, 0;",
    ):
        fixed = INIT.replace(
            "    mbarrier.init", f"    {guard}\n    @!%one bra done;\n    mbarrier.init"
        )
        assert findings(check_ptx, fixed) == []
        assert findings(check_ptx, fixed.replace("@!%one", "@%one"))


@pytest.mark.parametrize(
    ("operation", "limit"), [("mad.lo.s32", 2**31), ("mad.lo.u32", 2**32)]
)
def test_ptx_index(operation, limit):
    buggy = OVERFLOW.replace("mad.lo.s32", operation)
    model = get_one(check_ptx, buggy, "PTX_INT32_INDEX_OVERFLOW")
    assert model["ctaid.x"] < model["B"] and model["ctaid.y"] < model["S"]
    assert model["offset"] == model["ctaid.x"] * model["S"] + model["ctaid.y"] >= limit
    fixed = buggy.replace(operation, "mad.wide.s32").replace(
        "mul.wide.s32", "mul.lo.s64"
    )
    assert findings(check_ptx, fixed) == []
    assert findings(check_ptx, buggy.replace("[%addr]", "[%base]")) == []


def test_ptx_expression_reuses_shared_register_definitions():
    program = Program(
        "add.f32 %x, %input, %input;\n"
        "mul.f32 %y, %x, %x;\n"
        "add.f32 %x, %other, %other;\n",
        1,
    )
    op, left, right = program.expression(3, "%y")
    assert op == "mul.f32"
    assert left == ("add.f32", "%input", "%input")
    assert left is right
    assert program.expression(3, "%x") == ("add.f32", "%other", "%other")


def test_ptx_online_maximum():
    assert (
        get_one(check_ptx, SOFTMAX, "ONLINE_SOFTMAX_NEG_INF_NAN")["difference"] == "NaN"
    )
    fixed = SOFTMAX.replace(
        "    sub.f32",
        "    setp.eq.f32 %empty, %new, 0fff800000;\n"
        "    @%empty bra next_tile;\n    sub.f32",
    )
    fixed = fixed.replace(
        "    mov.f32 %running, %new;", "next_tile:\n    mov.f32 %running, %new;"
    )
    assert findings(check_ptx, fixed) == []
    assert findings(check_ptx, fixed.replace("@%empty", "@!%empty"))
    select = SOFTMAX.replace(
        "    mul.f32 %log2diff, %diff,",
        "    setp.eq.f32 %empty, %new, 0fff800000;\n"
        "    selp.f32 %safe, 0f00000000, %diff, %empty;\n"
        "    mul.f32 %log2diff, %safe,",
    )
    assert findings(check_ptx, select) == []
    assert findings(
        check_ptx, select.replace("%new, 0fff800000", "%block_max, 0fff800000")
    )


def test_ptx_body_and_comment_boundaries():
    comment = "/* mbarrier.init.shared.b64 [%bar], 1; */\n"
    plain = ".entry empty() {\n  ret;\n}\n"
    reports = check_ptx(comment + plain + INIT + plain.replace("empty", "last"))
    assert [report.kernel for report in reports] == ["empty", "init_stage", "last"]
    assert [len(report.findings) for report in reports] == [0, 1, 0]
    line = reports[1].findings[0].line
    assert (
        "mbarrier.init"
        in (comment + plain + INIT + plain.replace("empty", "last")).splitlines()[
            line - 1
        ]
    )


TRITON_OFFSET = """
@triton.jit
def embedding(out, stride_rows):
    row = tl.program_id(0)
    offset = row * stride_rows
    dest = out + offset
    tl.store(dest, 1)
"""
TRITON_TILE = """
@triton.jit()
def copy(src, dst, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(src + offsets)
    tl.store(dst + offsets, value, mask=offsets < n)
"""
TRITON_MASKED = """
@triton.jit
def reduce_rows(src, dst, n, BLOCK: tl.constexpr):
    offsets = tl.arange(0, BLOCK)
    values = tl.load(src + offsets, mask=offsets < n)
    shifted = values + 1.0
    total = tl.sum(shifted, axis=0)
    tl.store(dst, total)
"""
TRITON_SOFTMAX = """
@triton.jit
def normalize(src, dst, n, BLOCK: tl.constexpr):
    m_i = tl.full((), float("-inf"), tl.float32)
    idx = tl.arange(0, BLOCK)
    for start in range(0, n, BLOCK):
        scores = tl.load(src + start + idx, mask=start + idx < n, other=float("-inf"))
        m_new = tl.maximum(m_i, tl.max(scores, axis=0))
        alpha = tl.math.exp2((m_i - m_new) * 1.442695)
        m_i = m_new
        tl.store(dst, alpha)
"""
HOST = """
def launch(out):
    major, minor = torch.cuda.get_device_capability(out.device)
    if major >= 9:
        return launch_sm90(out)
    return portable(out)
"""


def test_triton_offset():
    model = get_one(check_triton, TRITON_OFFSET, "TRITON_INT32_OFFSET_OVERFLOW")
    assert 0 <= model["row"] < model["rows"]
    assert model["row"] * model["stride"] == model["offset"] >= 2**31
    fixed = TRITON_OFFSET.replace("tl.program_id(0)", "tl.program_id(0).to(tl.int64)")
    assert findings(check_triton, fixed) == []
    cast_too_late = TRITON_OFFSET.replace("out + offset", "out + offset.to(tl.int64)")
    assert findings(check_triton, cast_too_late)


@pytest.mark.parametrize(
    "zero, index",
    [
        ("tl.full((), 0, tl.int64)", "zero64 + tl.program_id(0)"),
        ("tl.full((), 0, dtype=tl.int64)", "tl.program_id(0) - zero64"),
        ("tl.cast(0, tl.int64)", "tl.maximum(zero64, tl.program_id(0))"),
        ("tl.cast(0, dtype=tl.int64)", "tl.minimum(tl.program_id(0), zero64)"),
        (
            "tl.full((), 0, tl.int64)",
            "tl.where(stride_rows > 0, zero64, tl.program_id(0))",
        ),
        ("0", "tl.arange(0, 32).to(tl.int64)"),
        ("1", "tl.program_id(0) % tl.cast(zero64 + 1, tl.int64)"),
        ("1", "tl.program_id(0) // (tl.full((), 1, tl.int64) * zero64)"),
    ],
)
def test_triton_offset_widening_propagates(zero, index):
    source = TRITON_OFFSET.replace(
        "row = tl.program_id(0)", f"zero64 = {zero}\n    row = {index}"
    )
    assert not any(
        item.code == "TRITON_INT32_OFFSET_OVERFLOW"
        for item in findings(check_triton, source)
    )


def test_triton_offset_requires_actual_widening():
    source = (
        TRITON_OFFSET.replace("stride_rows", "stride_64")
        .replace("out, stride_64", "out, stride_64: tl.int64")
        .replace("row * stride_64", "tl.program_id(0) * stride_64")
    )
    model = get_one(check_triton, source, "TRITON_INT32_OFFSET_OVERFLOW")
    assert model["row"] * model["stride"] == model["offset"] >= 2**31
    conditional = source.replace(
        "    offset =",
        "    if stride_64 > 0:\n        stride_64 = stride_64.to(tl.int64)\n    offset =",
    )
    get_one(check_triton, conditional, "TRITON_INT32_OFFSET_OVERFLOW")
    widened = source.replace(
        "    offset =", "    stride_64 = stride_64.to(tl.int64)\n    offset ="
    )
    assert findings(check_triton, widened) == []


def test_triton_tiles():
    get_one(check_triton, TRITON_TILE, "TRITON_UNMASKED_TILE_IO")
    assert (
        findings(
            check_triton,
            TRITON_TILE.replace("src + offsets)", "src + offsets, offsets < n)"),
        )
        == []
    )
    aligned = TRITON_TILE.replace(
        "    pid =", "    tl.static_assert(n % BLOCK == 0)\n    pid ="
    )
    assert findings(check_triton, aligned) == []
    assert findings(check_triton, aligned.replace("n % BLOCK == 0", "n % BLOCK != 0"))
    assert (
        findings(
            check_triton, TRITON_TILE.replace("tl.arange(0, BLOCK)", "tl.arange(0, 1)")
        )
        == []
    )


def test_triton_masked_reduction():
    get_one(check_triton, TRITON_MASKED, "TRITON_MASKED_LOAD_MISSING_OTHER")
    assert (
        findings(
            check_triton,
            TRITON_MASKED.replace("mask=offsets < n", "mask=offsets < n, other=0"),
        )
        == []
    )
    assert (
        findings(check_triton, TRITON_MASKED.replace("tl.sum(shifted, axis=0)", "0.0"))
        == []
    )
    sanitize = TRITON_MASKED.replace(
        "values + 1.0", "tl.where(offsets < n, values + 1.0, 0.0)"
    )
    assert findings(check_triton, sanitize) == []
    assert findings(
        check_triton, sanitize.replace("tl.where(offsets < n", "tl.where(offsets > n")
    )


def test_triton_online_softmax():
    assert (
        get_one(check_triton, TRITON_SOFTMAX, "TRITON_ONLINE_SOFTMAX_NAN")["difference"]
        == "NaN"
    )
    fixed = TRITON_SOFTMAX.replace(
        "m_i - m_new", 'tl.where(m_new == float("-inf"), 0.0, m_i - m_new)'
    )
    assert findings(check_triton, fixed) == []
    assert findings(check_triton, fixed.replace("m_new == ", "m_new != "))
    clamp = TRITON_SOFTMAX.replace("m_i - m_new", "tl.maximum(m_i - m_new, -80.0)")
    assert findings(check_triton, clamp) == []
    assert findings(
        check_triton,
        clamp.replace("-80.0)", "-80.0, propagate_nan=tl.PropagateNan.ALL)"),
    )
    guarded = TRITON_SOFTMAX.replace(
        "        alpha =", '        if m_new != float("-inf"):\n            alpha ='
    )
    assert findings(check_triton, guarded) == []


@pytest.mark.parametrize("exp", ["tl.exp", "tl.exp2", "tl.math.exp2"])
def test_triton_where_guards_online_softmax(exp):
    alpha = "tl.math.exp2((m_i - m_new) * 1.442695)"
    unguarded = TRITON_SOFTMAX.replace(alpha, f"{exp}(m_i - m_new)")
    assert (
        get_one(check_triton, unguarded, "TRITON_ONLINE_SOFTMAX_NAN")["difference"]
        == "NaN"
    )
    nested = unguarded.replace(
        f"{exp}(m_i - m_new)",
        f'tl.where(m_i == -float("inf"), 0.0, {exp}('
        'tl.where(m_i == -float("inf"), -float("inf"), m_i - m_new)))',
    )
    assert findings(check_triton, nested) == []
    inner_only = unguarded.replace(
        "m_i - m_new", 'tl.where(m_i == -float("inf"), -float("inf"), m_i - m_new)'
    )
    assert findings(check_triton, inner_only) == []

    named = unguarded.replace("m_i", "row_max").replace(
        f"alpha = {exp}(row_max - m_new)",
        "row_sum_exp = 1.0\n"
        '        has_prev_max = (row_sum_exp > 0.0) & (row_max != float("-inf"))\n'
        f"        alpha = tl.where(has_prev_max, {exp}(row_max - m_new), 0.0)",
    )
    assert findings(check_triton, named) == []
    wrong_arm = named.replace(
        f"{exp}(row_max - m_new), 0.0", f"0.0, {exp}(row_max - m_new)"
    )
    get_one(check_triton, wrong_arm, "TRITON_ONLINE_SOFTMAX_NAN")
    equality_guard = wrong_arm.replace(
        '(row_sum_exp > 0.0) & (row_max != float("-inf"))', 'row_max == -float("inf")'
    )
    assert findings(check_triton, equality_guard) == []


def test_hopper_admission():
    model = get_one(check_triton, HOST, "HOST_HOPPER_CAPABILITY_LEAK")
    assert model == {"accepted_major": 10, "required_major": 9}
    assert findings(check_triton, HOST.replace(">= 9", "== 9")) == []
    assert findings(check_triton, HOST.replace(">= 9", ">= 9 and major == 9")) == []
    assert findings(check_triton, HOST.replace("launch_sm90", "launch_generic")) == []
    direct = HOST.replace(
        "major >= 9", "9 <= torch.cuda.get_device_capability(out.device)[0]"
    )
    assert findings(check_triton, direct)


def test_all_jit_functions():
    reports = check_triton(dedent(TRITON_OFFSET + TRITON_TILE))
    assert {"embedding", "copy"} <= {report.kernel for report in reports}


def run_cli(*args):
    root = Path(__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONPATH": str(root / "src")}
    return subprocess.run(
        [sys.executable, "-m", "halo_verifier.cli", *args],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )


def test_audit_ptx_cli(tmp_path):
    source = tmp_path / "producer.ptx"
    source.write_text(WAIT, encoding="utf-8")
    result = run_cli("audit-ptx", str(source))
    assert "MBARRIER_WARP_SYNC_DEADLOCK" in result.stdout
    assert '"elected_issue_tile0":' in result.stdout


def test_real_worktree_cli(tmp_path):
    if not all((WORKTREE_ROOT / f"opt-{track}").is_dir() for track in TRACKS):
        pytest.skip("configured worktrees not available")
    report, markdown = tmp_path / "audit.json", tmp_path / "audit.md"
    run_cli("audit-halo", "--out-json", str(report), "--out-md", str(markdown))
    audit = json.loads(report.read_text(encoding="utf-8"))
    assert set(audit["files_scanned"]) == set(TRACKS)
    assert all(count > 0 for count in audit["files_scanned"].values())
    assert not audit["errors"]
    severities = [finding["severity"] for finding in audit["findings"]]
    assert severities == sorted(severities)
    assert any("/kernels/" in finding["path"] for finding in audit["findings"])
    assert "Unique findings:" in markdown.read_text(encoding="utf-8")


def test_upstream_audit_reads_only_unchanged_committed_python(tmp_path):
    def git(*args):
        return subprocess.run(
            ["git", "-C", str(tmp_path), *args],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()

    paths = [
        tmp_path / directory / "sample.py"
        for directory in ("halo/kernels", "halo/model_loading/liger", "halo/optimizers")
    ]
    git("init")
    git("config", "user.email", "test@example.com")
    git("config", "user.name", "Test")
    for path in paths:
        path.parent.mkdir(parents=True)
        path.write_text(TRITON_OFFSET, encoding="utf-8")
    git("add", ".")
    git("commit", "-m", "Base")
    base = git("rev-parse", "HEAD")
    paths[2].write_text("# changed on HEAD\n", encoding="utf-8")
    paths[2].with_name("added.py").write_text(TRITON_OFFSET, encoding="utf-8")
    git("add", ".")
    git("commit", "-m", "Update")
    paths[0].write_text("not valid Python!", encoding="utf-8")

    audit = audit_upstream(tmp_path, base)
    assert not audit.errors
    assert audit.files_scanned == {"upstream": 2}
    assert {item.path for item in audit.findings} == {
        path.relative_to(tmp_path).as_posix() for path in paths[:2]
    }
