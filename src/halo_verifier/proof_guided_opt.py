"""Gate vectorized BF16 kernels with address proofs and compiled PTX checks."""

import json
import re
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import z3

from ._smt import witness
from .autotune_gate import filter_autotune_configs
from .models import Severity
from .ptx_checker import _COMMENT, Program, check_ptx

REPORTS = Path(__file__).resolve().parents[2] / "reports"
DUMPS = REPORTS / "ptx_vectorize_ab"
TARGETS = {"H200": "sm_90a", "B200": "sm_100a", "B300": "sm_103a"}
KERNELS = ("fused_relu2", "fused_add_rmsnorm")
VECTOR_ELEMENTS = 8
ROW_WIDTH = 1024
# Entries are (BLOCK_SIZE or BLOCK_N, num_warps, num_stages).
TILES = ((1024, 4, 3), (1024, 8, 3), (512, 4, 3), (1024, 4, 16))
METRICS = (
    "scalar_loads",
    "wide_loads",
    "scalar_stores",
    "wide_stores",
    "div_rn",
    "div_full",
    "instructions",
)


def certify_tiles(target, kernel):
    # M/K=16 are the shared gate's minimum legal proxy tiles, not kernel dimensions.
    candidates = [(16, block, 16, stages, warps, 2) for block, warps, stages in TILES]
    bounds = {
        "M": 1,
        "N": ROW_WIDTH if kernel == KERNELS[1] else (1, 2**31 - 1),
        "K": 1,
    }
    receipt = filter_autotune_configs(candidates, bounds, target=target)
    for entry in receipt["certified_configs"]:
        block = entry["config"]["BLOCK_N"]
        entry["applicable"] = block % VECTOR_ELEMENTS == 0 and (
            kernel == KERNELS[0] or block == ROW_WIDTH
        )
    return receipt


def prove_write_equivalence(block_size, *, n_elements=None, broken_tail_mask=False):
    """Look for a mismatched byte, misaligned vector, or overlapping path."""
    if block_size <= 0 or block_size % VECTOR_ELEMENTS:
        raise ValueError("block size must be a positive multiple of eight")
    if n_elements is not None and n_elements <= 0:
        raise ValueError("n_elements must be positive")

    n, byte, address = z3.Ints("n_elements byte output_base")
    lane = byte / 2
    bulk = n - n % VECTOR_ELEMENTS
    vector_start = lane - lane % VECTOR_ELEMENTS
    tile_start = lane - lane % block_size
    launched = z3.And(tile_start >= 0, tile_start < n)
    fast = z3.And(launched, lane < bulk)
    tail_offset = lane - bulk
    tail = z3.And(
        launched,
        bulk < n,
        bulk >= tile_start,
        bulk < tile_start + block_size,
        tail_offset >= 0,
        tail_offset < VECTOR_ELEMENTS,
        z3.BoolVal(True) if broken_tail_mask else lane < n,
    )
    expected = z3.And(byte >= 0, byte < 2 * n)
    violation = z3.Or(
        expected != z3.Or(fast, tail),
        z3.And(fast, tail),
        z3.And(
            fast,
            z3.Or(
                (address + 2 * vector_start) % 16 != 0,
                vector_start < tile_start,
                vector_start + VECTOR_ELEMENTS > tile_start + block_size,
                vector_start + VECTOR_ELEMENTS > n,
            ),
        ),
    )
    domain = [n > 0, address >= 0, address % 16 == 0]
    if n_elements is not None:
        domain.append(n == n_elements)
    model = witness(
        [*domain, violation],
        n_elements=n,
        byte=byte,
        element=lane,
        vector_end=bulk,
        output_base=address,
    )
    return {
        "status": "unsat" if model is None else "sat",
        "block_size": block_size,
        "n_elements": n_elements,
        "broken_tail_mask": broken_tail_mask,
        "witness": model,
    }


def prove_rmsnorm_alignment():
    """Check the unchanged row mask and vector alignment for the BF16 outputs."""
    n_rows, byte, address = z3.Ints("n_rows byte output_base")
    element = byte / 2
    row, col = element / ROW_WIDTH, element % ROW_WIDTH
    vector_col = col - col % VECTOR_ELEMENTS
    vector_address = address + 2 * (row * ROW_WIDTH + vector_col)
    emitted = z3.And(row >= 0, row < n_rows, col < ROW_WIDTH)
    expected = z3.And(byte >= 0, byte < 2 * n_rows * ROW_WIDTH)
    model = witness(
        [
            n_rows > 0,
            address >= 0,
            address % 16 == 0,
            z3.Or(
                emitted != expected,
                z3.And(
                    emitted,
                    z3.Or(
                        vector_address % 16 != 0,
                        vector_col + VECTOR_ELEMENTS > ROW_WIDTH,
                    ),
                ),
            ),
        ],
        n_rows=n_rows,
        byte=byte,
        row=row,
        column=col,
        output_base=address,
    )
    return {"status": "unsat" if model is None else "sat", "witness": model}


def ptx_metrics(source):
    """Count static opcodes, including predicated instructions and cache modifiers."""
    ops = Counter(inst.op for inst in Program(_COMMENT.sub("", source), 1).instructions)
    counts = dict.fromkeys(METRICS, 0)
    counts.update(
        div_rn=ops["div.rn.f32"],
        div_full=ops["div.full.f32"],
        instructions=sum(ops.values()),
        global_opcodes={
            op: count
            for op, count in sorted(ops.items())
            if op.startswith(("ld.global.", "st.global."))
        },
    )
    for direction, kind in (("ld", "loads"), ("st", "stores")):
        for op, count in counts["global_opcodes"].items():
            if not op.startswith(f"{direction}.global."):
                continue
            modifiers = op.split(".")[2:]
            if {"v2", "v4", "v8"}.intersection(modifiers) or modifiers[-1] in {
                "b64",
                "b128",
                "u64",
                "s64",
                "u128",
                "s128",
            }:
                counts[f"wide_{kind}"] += count
            elif modifiers[-1] == "b16":
                counts[f"scalar_{kind}"] += count
    return counts


def audit_pair(target, kernel):
    pair = {"target": target, "kernel": kernel}
    for variant in ("before", "after"):
        file = DUMPS / f"{target}__{kernel}__{variant}.ptx"
        data = file.read_bytes()
        text = data.decode()
        if not re.search(rf"^\.target\s+{target}\b", text, re.MULTILINE):
            raise ValueError(f"incorrect PTX target: {file.name}")
        if not re.search(rf"\.entry\s+{kernel}\s*\(", text):
            raise ValueError(f"incorrect PTX entry: {file.name}")
        findings = [
            asdict(f)
            for report in check_ptx(text, path=file.name)
            for f in report.findings
        ]
        pair[variant] = {
            "path": file.relative_to(REPORTS).as_posix(),
            "sha256": sha256(data).hexdigest(),
            "metrics": ptx_metrics(text),
            "findings": findings,
        }
    before, after = pair["before"], pair["after"]
    original = Counter((f["severity"], f["code"]) for f in before["findings"])
    new = Counter((f["severity"], f["code"]) for f in after["findings"]) - original
    pair["new_findings"] = [
        {"severity": severity, "code": code, "count": count}
        for (severity, code), count in sorted(new.items())
    ]
    b, a = before["metrics"], after["metrics"]
    pair["instructions_saved"] = b["instructions"] - a["instructions"]
    pair["passed"] = (
        not new
        and not any(
            f["severity"] in (Severity.P0_CRITICAL, Severity.P1_HIGH)
            for f in after["findings"]
        )
        and a["scalar_loads"] < b["scalar_loads"]
        and a["wide_loads"] > b["wide_loads"]
        and a["scalar_stores"] < b["scalar_stores"]
        and a["wide_stores"] > b["wide_stores"]
        and pair["instructions_saved"] > 0
        and (
            kernel != KERNELS[1]
            or (b["div_rn"] + b["div_full"] == 2 and a["div_rn"] + a["div_full"] == 0)
        )
    )
    return pair


def write_report(compilation, autotune, proofs, rmsnorm_proof):
    pairs = [
        audit_pair(target, kernel) for target in TARGETS.values() for kernel in KERNELS
    ]
    passed = all(pair["passed"] for pair in pairs)
    scope = (
        "The address proof covers all positive integer lengths with 16-byte-aligned BF16 "
        "bases and correct CTA dispatch. The compiled ReLU2 ABI takes signed i32 lengths. "
        "RMSNorm vectorizes complete rows at D=1024 and retains its row mask. "
        "The reciprocal 1/1024 is exactly representable; the proof covers byte addresses, "
        "not floating-point values or runtime speed. Autotune receipts apply the shared "
        "static resource rules to proxy M/K tiles, not actual register allocation."
    )
    report = {
        "passed": passed,
        "scope": scope,
        "compilation": compilation,
        "solver_limits": {"memory_mb": 512, "timeout_ms_per_query": 2000},
        "autotune": autotune,
        "address_proofs": proofs,
        "rmsnorm_address_proof": rmsnorm_proof,
        "pairs": pairs,
    }
    (REPORTS / "proof_guided_opt_report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    lines = [
        "# Proof-guided vectorization",
        "",
        (
            f"Gate: **{'PASS' if passed else 'FAIL'}**. Triton {compilation['triton_version']} "
            f"compiled {2 * len(pairs)} PTX files on Modal CPUs."
        ),
        "",
        scope,
        "",
        (
            "Counts are static PTX instructions. Cached and uncached global opcodes are counted together. "
            "Wide counts include packed vector opcodes and 64/128-bit global accesses. "
            "See the JSON report for exact opcode counts."
        ),
        "",
        (
            "| Target | Kernel | Scalar loads | Wide loads | Scalar stores | Wide stores | "
            "div.rn.f32 | div.full.f32 | Instructions | Saved | New findings |"
        ),
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for pair in pairs:
        b, a = pair["before"], pair["after"]
        counts = " | ".join(f"{b['metrics'][m]} → {a['metrics'][m]}" for m in METRICS)
        lines.append(
            f"| {pair['target']} | [{pair['kernel']}]({b['path']}) → [after]({a['path']}) | "
            f"{counts} | {pair['instructions_saved']} | {sum(f['count'] for f in pair['new_findings'])} |"
        )
    lines += [
        "",
        "The unmodified RMSNorm baseline emits div.full.f32, not div.rn.f32.",
        "",
        "## Z3 receipts",
        "",
        "Limits: 512 MB and 2000 ms per query.",
        "",
        (
            f"- RMSNorm, complete BF16 rows with arbitrary positive row count: "
            f"**{rmsnorm_proof['status'].upper()}**."
        ),
    ]
    for proof in proofs:
        mask = "broken mask" if proof["broken_tail_mask"] else "valid mask"
        length = proof["n_elements"] if proof["n_elements"] is not None else "any N > 0"
        model = f"; witness: {json.dumps(proof['witness'])}" if proof["witness"] else ""
        lines.append(
            f"- Block {proof['block_size']}, {mask}, {length}: **{proof['status'].upper()}**{model}."
        )
    lines += [
        "",
        "| Target | Kernel | Static gate certified / rejected | Selected tile |",
        "| --- | --- | ---: | --- |",
    ]
    for entry in autotune:
        receipt = entry["receipt"]
        lines.append(
            f"| {receipt['architecture']} | {entry['kernel']} | "
            f"{len(receipt['certified_configs'])} / {len(receipt['rejected_configs'])} | "
            f"{tuple(entry['selected'])} |"
        )
    lines += [
        "",
        "See the [JSON report](proof_guided_opt_report.json) for full receipts and SHA-256 digests.",
    ]
    (REPORTS / "proof_guided_opt_report.md").write_text("\n".join(lines) + "\n")
    return passed
