"""Rank static PTX optimization opportunities without running kernels or SMT."""

import argparse
import json
import re
from bisect import bisect_right
from itertools import pairwise
from pathlib import Path

from .ptx_checker import _split_operands

_SYMBOL = r"[a-zA-Z_$%][\w.$%]*"
_ENTRY = re.compile(
    rf"\.(entry|func)\s+(?:\([^)]*\)\s*)?({_SYMBOL})(?=\s|\(|\{{)[^{{;]*\{{"
)
_TRIVIA = re.compile(r'"(?:\\.|[^"\\])*"|//[^\n]*|/\*[\s\S]*?\*/')
_BRACE = re.compile(r"[{}]")
_TOKEN = re.compile(
    rf"\s+|(?P<label>{_SYMBOL}):(?!=|:)|(?P<scope>[{{}}])"
    r"|(?P<debug>\.(?:loc|file|pragma)\b[^;\n{}]*;?)"
    r"|(?P<statement>[^;\s{}][^;]*);"
)
_INSTRUCTION = re.compile(
    r"(?:(@!?[\w%.$]+)\s+)?([\w.]+(?:::[\w.]+)*)(?:\s+(.*))?", re.DOTALL
)
_REGISTER = re.compile(rf"({_SYMBOL})(?:\s*<\s*(\d+)\s*>)?")
_REGISTER_TYPE = r"\.(?:pred|[bsuf]\d+)\b"
_TYPE = re.compile(
    r"(?:pred|bf16(?:x2)?|tf32|[bsu](?:8|16|32|64|128)|f(?:16x2|16|32|64))"
)
_WIDTH = re.compile(r"[bsuf](8|16|32|64|128)")
_PACKED_WIDTH = {"bf16": 16, "bf16x2": 32, "f16x2": 32, "tf32": 32}
_TRANSFER = {"bra", "brx", "ret", "exit", "trap"}
_DIRECTIVES = {
    ".align",
    ".callprototype",
    ".calltargets",
    ".const",
    ".global",
    ".local",
    ".param",
    ".shared",
    ".sreg",
}
_MATH = "sat relu ftz rn rz rm rp rni rzi rmi rpi lo hi wide approx"
_MEMORY = (
    "global shared const local param nc volatile weak relaxed acquire release "
    "cta gpu sys cluster mmio v2 v4 v8 ca cg cs lu cv wb wt "
    "shared::cta shared::cluster "
    "L1::evict_normal L1::evict_unchanged L1::evict_first L1::evict_last L1::no_allocate "
    "L2::cache_hint L2::64B L2::128B L2::256B"
)
# The catalog models families, not the complete ISA grammar. New families and
# family-specific modifiers stay visible rather than being silently accepted.
_KNOWN = {
    **dict.fromkeys(
        [
            "abs",
            "add",
            "addc",
            "sub",
            "subc",
            "mul",
            "mad",
            "madc",
            "fma",
            "neg",
            "min",
            "max",
            "cvt",
            "cvta",
            "sqrt",
        ],
        _MATH + " cc to global shared local const param",
    ),
    **dict.fromkeys(
        ["div", "rcp", "rsqrt", "ex2", "lg2", "sin", "cos"], _MATH + " full"
    ),
    **dict.fromkeys(
        [
            "and",
            "or",
            "xor",
            "not",
            "cnot",
            "lop3",
            "shl",
            "shr",
            "bfe",
            "bfi",
            "brev",
            "bfind",
            "clz",
            "popc",
            "prmt",
            "rem",
            "mov",
            "selp",
            "slct",
        ],
        "clamp wrap l r shiftamt",
    ),
    **dict.fromkeys(
        ["set", "setp"],
        "eq ne lt le gt ge lo ls hi hs equ neu ltu leu gtu geu num nan and or xor ftz",
    ),
    **dict.fromkeys(["ld", "st", "ldu", "prefetch", "prefetchu"], _MEMORY + " L1 L2"),
    **dict.fromkeys(["bra", "brx", "call", "ret"], "uni idx"),
    **dict.fromkeys(["exit", "trap", "brkpt", "nanosleep"], ""),
    "atom": "shared shared::cta cta gpu sys relaxed acquire release acq_rel add inc dec min max and or xor cas exch",
    "bar": "sync arrive red popc and or",
    "barrier": "sync aligned arrive red popc and or",
    "mbarrier": "init inval arrive expect_tx complete_tx test_wait try_wait parity shared shared::cta shared::cluster "
    "cta cluster relaxed release acquire noComplete drop expect_tx pending_count",
    "vote": "sync all any uni ballot",
    "createpolicy": "fractional range L2::evict_first L2::evict_last L2::evict_normal",
}
# These families are recognized as investigation targets, not scored as known costs.
_UNMODELED = {"cp", "red", "shfl", "st.bulk", "ld.bulk", "tcgen05", "wgmma"}
_TYPES_ALLOWED = set(_KNOWN) - _TRANSFER - {"call", "brkpt", "nanosleep"}
_METRICS = dict.fromkeys(
    [
        "instructions",
        "basic_blocks",
        "back_edges",
        "loop_instructions",
        "virtual_registers",
        "scalar_16bit_global_loads",
        "scalar_16bit_global_stores",
        "vector_v2_global_io",
        "vector_v4_global_io",
        "vector_128bit_global_io",
        "local_loads",
        "local_stores",
        "loop_local_loads",
        "loop_local_stores",
        "loop_div_sfu",
        "outside_loop_div_rn_f32",
        "cvt",
        "bf16_widen_narrow",
        "bf16_narrow_widen",
        "bar_sync",
        "mbarrier",
    ],
    0,
)


def _unexpected(op):
    base, *modifiers = op.split(".")
    if base in _UNMODELED or ".".join([base, *modifiers[:1]]) in _UNMODELED:
        return "unmodeled opcode family"
    if base not in _KNOWN:
        return "unknown opcode"
    allowed = _KNOWN[base].split()
    unknown = [
        mod
        for mod in modifiers
        if mod not in allowed and not (base in _TYPES_ALLOWED and _TYPE.fullmatch(mod))
    ]
    return f"unmodeled modifiers: {', '.join(unknown)}" if unknown else None


def _walk(start, edges):
    seen, pending = set(), [start]
    while pending:
        node = pending.pop()
        if node not in seen:
            seen.add(node)
            pending.extend(edges.get(node, ()))
    return seen


def _flow(instructions, labels, tables, anomalies):
    """Split blocks on labels and terminators; find cycles closed by backward edges."""
    count = len(instructions)
    if not count:
        return 0, 0, set()
    leaders = {0, count, *labels.values()}
    branches = {}
    for i, (base, _, operands, pred, line) in enumerate(instructions):
        if base not in _TRANSFER:
            continue
        leaders.add(i + 1)
        targets = ()
        if base in {"ret", "exit", "trap"} and operands:
            anomalies.append((base, "unexpected operands on terminator", line))
        if base == "bra":
            targets = operands[:1] or ("<missing>",)
        elif base == "brx":
            table = operands[-1] if operands else "<missing>"
            targets = tables.get(table, ())
            if not targets:
                anomalies.append((table, "missing branch target table", line))
        for label in targets:
            if label not in labels or labels[label] == count:
                anomalies.append((label, "missing branch target", line))
        branches[i] = {
            labels[label] for label in targets if labels.get(label, count) < count
        }
        if pred and i + 1 < count:
            branches[i].add(i + 1)

    ends = dict(pairwise(sorted(leaders)))
    edges = {
        start: branches.get(end - 1, {end} if end < count else set())
        for start, end in ends.items()
    }
    reachable = _walk(0, edges)
    reverse = {start: set() for start in reachable}
    for start in reachable:
        for target in edges[start]:
            reverse[target].add(start)

    cycles = set()
    back_edges = 0
    for header, predecessors in reverse.items():
        latches = {block for block in predecessors if block >= header}
        if not latches:
            continue
        forward = _walk(header, edges)
        for latch in latches:
            if latch not in forward:
                continue
            back_edges += 1
            # Do not walk out through incoming edges to the header.
            body, pending = {header}, [latch]
            while pending:
                block = pending.pop()
                if block in forward and block not in body:
                    body.add(block)
                    pending.extend(reverse[block])
            cycles.update(body)

    in_loop = {i for start in cycles for i in range(start, ends[start])}
    return len(ends), back_edges, in_loop


def _kernel(text, start, end, line_at, kind, name, anomalies):
    instructions, labels, tables = [], {}, {}
    registers = 0
    position = start
    last_label = None
    while position < end:
        token = _TOKEN.match(text, position, end)
        if not token:
            line_end = text.find("\n", position, end)
            line_end = end if line_end < 0 else line_end
            anomalies.append(
                (
                    text[position:line_end].strip(),
                    "unparsed statement",
                    line_at(position),
                )
            )
            position = line_end
            continue
        line = line_at(position)
        position = token.end()
        if label := token["label"]:
            if label in labels or label in tables:
                anomalies.append((label, "duplicate label", line))
            labels[label] = len(instructions)
            last_label = label
        if not (statement := token["statement"]):
            continue
        if statement.startswith("."):
            directive = statement.split()[0]
            if directive == ".reg":
                fields = re.split(_REGISTER_TYPE, statement, maxsplit=1)
                if len(fields) == 2:
                    registers += sum(
                        int(amount or 1) for _, amount in _REGISTER.findall(fields[1])
                    )
                else:
                    anomalies.append(
                        (directive, "unrecognized register declaration", line)
                    )
            elif directive == ".branchtargets" and last_label is not None:
                tables[last_label] = tuple(_split_operands(statement[len(directive) :]))
                del labels[last_label]
            elif directive not in _DIRECTIVES:
                anomalies.append((directive, "unmodeled directive", line))
        elif parsed := _INSTRUCTION.fullmatch(statement):
            pred, op, args = parsed.groups()
            base, *modifiers = op.split(".")
            instructions.append(
                (base, tuple(modifiers), tuple(_split_operands(args or "")), pred, line)
            )
            if reason := _unexpected(op):
                anomalies.append((op, reason, line))
        else:
            anomalies.append((statement, "unparsed instruction", line))
        last_label = None

    blocks, back_edges, in_loop = _flow(instructions, labels, tables, anomalies)
    metrics = _METRICS.copy()
    metrics.update(
        instructions=len(instructions),
        basic_blocks=blocks,
        back_edges=back_edges,
        loop_instructions=len(in_loop),
        virtual_registers=registers,
    )
    evidence = {}
    conversions = {}
    block_starts = set(labels.values())
    for i, (base, modifiers, operands, pred, line) in enumerate(instructions):
        if i in block_starts or (i and instructions[i - 1][0] in _TRANSFER):
            conversions.clear()
        in_cycle = i in in_loop
        suffix = modifiers[-1] if modifiers else ""
        if base in {"ld", "st"}:
            direction = "loads" if base == "ld" else "stores"
            if "global" in modifiers:
                vector = next(
                    (mod for mod in modifiers if mod in {"v2", "v4", "v8"}), None
                )
                if vector is None and suffix in {"b16", "u16", "s16", "bf16"}:
                    metrics[f"scalar_16bit_global_{direction}"] += 1
                    evidence.setdefault("SCALAR_BF16_IO", []).append(line)
                elif vector:
                    if vector in {"v2", "v4"}:
                        metrics[f"vector_{vector}_global_io"] += 1
                    width = _WIDTH.fullmatch(suffix)
                    bits = int(width[1]) if width else _PACKED_WIDTH.get(suffix, 0)
                    if int(vector[1:]) * bits == 128:
                        metrics["vector_128bit_global_io"] += 1
            if "local" in modifiers:
                metrics[f"local_{direction}"] += 1
                metrics[f"loop_local_{direction}"] += in_cycle
                evidence.setdefault("LOCAL_MEM_SPILL", []).append(line)
        div_sfu = base in {"rcp", "rsqrt", "ex2"} or (
            base == "div" and bool({"rn", "approx", "full"}.intersection(modifiers))
        )
        if div_sfu and in_cycle:
            metrics["loop_div_sfu"] += 1
            evidence.setdefault("HOT_LOOP_DIV_SFU", []).append(line)
        elif base == "div" and suffix == "f32" and "rn" in modifiers:
            metrics["outside_loop_div_rn_f32"] += 1
            evidence.setdefault("HOT_LOOP_DIV_SFU", []).append(line)

        if base == "cvt":
            metrics["cvt"] += 1
            types = modifiers[-2:]
            if len(operands) == 2 and types in {("f32", "bf16"), ("bf16", "f32")}:
                previous = conversions.get(operands[1])
                if (
                    previous
                    and previous[0] == types[::-1]
                    and previous[1] in (None, pred)
                ):
                    chain = (
                        "bf16_widen_narrow" if suffix == "f32" else "bf16_narrow_widen"
                    )
                    metrics[chain] += 1
                    evidence.setdefault("REDUNDANT_BF16_CVT", []).append(line)

        # shortcut: only follow direct conversion dependencies within a block,
        # upgrade to reaching definitions to prove chains across joins.
        if base == "cvt" and len(operands) == 2:
            conversions[operands[0]] = (modifiers[-2:], pred)
        elif base not in {"st", "bar", "barrier"} and operands:
            for register, _ in _REGISTER.findall(operands[0]):
                conversions.pop(register, None)
            if base in {"call", "setp", "mbarrier"} or _unexpected(
                ".".join((base, *modifiers))
            ):
                conversions.clear()

        if base == "bar" and "sync" in modifiers or base == "mbarrier":
            metrics["bar_sync" if base == "bar" else "mbarrier"] += 1
            evidence.setdefault("BARRIER_AND_REG_PRESSURE", []).append(line)

    return _score(name, kind, metrics, evidence, anomalies)


def _score(name, kind, metrics, evidence, anomalies):
    findings = []

    def add(rule, severity, points, advice):
        findings.append(
            {
                "rule": rule,
                "severity": severity,
                "points": points,
                "advice": advice,
                "lines": sorted(set(evidence.get(rule, ()))),
            }
        )

    m = metrics
    scalar = m["scalar_16bit_global_loads"] + m["scalar_16bit_global_stores"]
    if scalar and not m["vector_128bit_global_io"]:
        add(
            "SCALAR_BF16_IO",
            "P1_HIGH",
            min(20, 7 + scalar),
            "Check alignment and masks for 128-bit I/O. Eight scalar 16-bit "
            "instructions move the same bytes as one 128-bit instruction; PTX types alone do not prove BF16.",
        )
    local = m["local_loads"] + m["local_stores"]
    loop_local = m["loop_local_loads"] + m["loop_local_stores"]
    if local:
        add(
            "LOCAL_MEM_SPILL",
            "P0_CRITICAL" if loop_local else "P1_HIGH",
            (100 + min(20, loop_local)) if loop_local else min(16, 8 + local),
            "Check loop-carried live ranges and stack objects. PTX local traffic can also be explicit "
            "and does not include spills inserted later by ptxas.",
        )
    if m["loop_div_sfu"] or m["outside_loop_div_rn_f32"]:
        add(
            "HOT_LOOP_DIV_SFU",
            "P1_HIGH" if m["loop_div_sfu"] else "P2_REVIEW",
            min(22, 7 + 3 * m["loop_div_sfu"] + m["outside_loop_div_rn_f32"]),
            "Check for invariant operands to hoist. For div.rn.f32, consider a precomputed reciprocal "
            "only if shared denominators and the numerical contract allow changed rounding.",
        )
    chains = m["bf16_widen_narrow"] + m["bf16_narrow_widen"]
    m["cvt_share"] = (
        round(m["cvt"] / m["instructions"], 4) if m["instructions"] else 0.0
    )
    high_cvt = m["cvt"] >= 4 and 5 * m["cvt"] >= m["instructions"]
    if chains or high_cvt:
        add(
            "REDUNDANT_BF16_CVT",
            "P2_REVIEW",
            min(14, 4 + 2 * chains + 3 * high_cvt),
            "Check whether data can stay in one type. FP32 → BF16 → FP32 rounds; "
            "do not remove it if that rounding is required.",
        )
    if m["virtual_registers"] > 512 or m["bar_sync"] > 4:
        add(
            "BARRIER_AND_REG_PRESSURE",
            "P1_HIGH",
            min(16, 7 + max(0, m["bar_sync"] - 4) + m["virtual_registers"] // 256),
            "Check physical registers and occupancy after ptxas, and review repeated block barriers.",
        )
    grouped = {}
    for token, reason, line in anomalies:
        grouped.setdefault((token, reason), []).append(line)
    if grouped:
        rule = "UNKNOWN_OPCODE_DISCOVERY"
        evidence[rule] = [line for _, _, line in anomalies]
        add(
            rule,
            "P2_REVIEW",
            min(6, len(grouped)),
            "Inspect unmodeled instructions or malformed control flow before interpreting the score.",
        )
    return {
        "kernel": name,
        "kind": kind,
        "impact_score": sum(f["points"] for f in findings),
        "metrics": m,
        "findings": findings,
        "anomalies": [
            {"token": token, "reason": reason, "count": len(lines), "lines": lines}
            for (token, reason), lines in sorted(grouped.items())
        ],
    }


def scan_text(text):
    """Return one result per entry or device function, preserving source line numbers."""
    text = _TRIVIA.sub(lambda match: re.sub(r"[^\n]", " ", match[0]), text)
    newlines = [match.start() for match in re.finditer("\n", text)]

    def line_at(position):
        return bisect_right(newlines, position - 1) + 1

    results = []
    position = 0
    while entry := _ENTRY.search(text, position):
        depth = 1
        anomalies = []
        end = len(text)
        for brace in _BRACE.finditer(text, entry.end()):
            depth += 1 if brace[0] == "{" else -1
            if depth == 0:
                end = brace.start()
                break
        if depth:
            anomalies.append(
                (entry[2], "unclosed function body", line_at(entry.start()))
            )
        results.append(
            _kernel(text, entry.end(), end, line_at, *entry.groups(), anomalies)
        )
        position = end + 1
    if not results:
        results.append(
            _score(
                "<module>",
                "module",
                _METRICS.copy(),
                {},
                [(".entry/.func", "no function body found", 1)],
            )
        )
    return results


def write_leaderboard(reports, paths=None):
    """Scan the combined SM90 corpus, or an explicit list of PTX paths."""
    reports = Path(reports).resolve()
    if paths is None:
        paths = [
            *reports.glob("ptx_dumps/sm90/*.ptx"),
            *reports.glob("ptx_dumps_hot/sm90/*.ptx"),
        ]
    files = []
    rows = []
    for path in sorted({Path(path).resolve() for path in paths}):
        source = path.read_text(encoding="utf-8")
        name = (
            path.relative_to(reports) if path.is_relative_to(reports) else path
        ).as_posix()
        files.append(name)
        rows.extend({"path": name, **row} for row in scan_text(source))
    rows.sort(key=lambda row: (-row["impact_score"], row["path"], row["kernel"]))
    for rank, row in enumerate(rows, 1):
        row["rank"] = rank
    note = "Static triage score, not a measured speedup or occupancy estimate."
    report = {
        "schema_version": 1,
        "score_note": note,
        "files": files,
        "leaderboard": rows,
    }
    reports.mkdir(parents=True, exist_ok=True)
    (reports / "ptx_perf_leaderboard.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# Speedup opportunity leaderboard",
        "",
        f"{len(rows)} entries across {len(files)} PTX files. {note}",
        "",
        "| Rank | Kernel | PTX | Bottleneck impact score | Findings |",
        "| ---: | --- | --- | ---: | --- |",
    ]
    for row in rows:
        findings = ", ".join(f"`{hit['rule']}`" for hit in row["findings"]) or "None"
        lines.append(
            f"| {row['rank']} | `{row['kernel']}` | [{Path(row['path']).name}]({row['path']}) | "
            f"{row['impact_score']} | {findings} |"
        )
    for row in rows:
        if not row["findings"]:
            continue
        lines.extend(("", f"### {row['rank']}. `{row['kernel']}`", ""))
        for hit in row["findings"]:
            lines.append(
                f"- `{hit['rule']}` ({hit['severity']}, +{hit['points']}): {hit['advice']}"
            )
        for anomaly in row["anomalies"]:
            lines.append(
                f"  - `{anomaly['token']}`: {anomaly['reason']} "
                f"({anomaly['count']} occurrences; first at line {anomaly['lines'][0]})."
            )
    (reports / "ptx_perf_leaderboard.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "paths",
        nargs="*",
        type=Path,
        help="PTX files; defaults to both SM90 dump folders",
    )
    parser.add_argument(
        "--reports-dir",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "reports",
    )
    args = parser.parse_args()
    paths = args.paths or None
    if paths is None and not any(
        any(args.reports_dir.glob(pattern))
        for pattern in ("ptx_dumps/sm90/*.ptx", "ptx_dumps_hot/sm90/*.ptx")
    ):
        parser.error("no SM90 PTX files found")
    report = write_leaderboard(args.reports_dir, paths)
    print(
        f"Ranked {len(report['leaderboard'])} entries from {len(report['files'])} PTX files."
    )


if __name__ == "__main__":
    main()
