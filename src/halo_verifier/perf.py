# SPDX-License-Identifier: Apache-2.0
"""Offline performance audit. Each command writes one explicitly selected file."""

import argparse
import json
import sys
from pathlib import Path

from .perf_compare import compare, self_test
from .perf_egraph import RULES, capsule, corpus_findings
from .perf_inventory import inventory
from .perf_model import predict


def _read(path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path is not None else default


def _select_ptx(path, root):
    if root is None:
        raise ValueError("PTX-backed findings require --ptx-dir")
    path = (root / path).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("finding path is outside the PTX directory")
    return path.read_bytes()


def _search(args):
    findings = _read(args.finding)
    if findings is None:
        if args.ptx_dir is None:
            raise ValueError("search requires --finding or --ptx-dir")
        findings = list(corpus_findings(inventory(args.ptx_dir)))
    if isinstance(findings, dict):
        findings = [findings]
    rule_config = _read(args.rules, {})
    if set(rule_config) - {"rules", "budget", "top_k"}:
        raise ValueError("unknown search setting")
    rules = frozenset(rule_config.get("rules", RULES))
    if not rules <= RULES:
        raise ValueError("unknown rewrite rule")
    capsules = []
    for finding in findings:
        baseline = (
            _select_ptx(finding["file"], args.ptx_dir)
            if finding.get("ptx_sha256")
            else None
        )
        capsules.append(
            capsule(
                finding,
                baseline,
                rules=rules,
                budget=rule_config.get("budget", 32),
                top_k=rule_config.get("top_k", 4),
            )
        )
    return {"schema": "ptx-perf-search-v1", "capsules": capsules}


def _markdown(audit):
    predictions = audit["predictions"]
    rows = list(
        {(row["file"], row["ptx_sha256"]): row for row in predictions["rows"]}.values()
    )
    lines = [
        "# PTX continuous performance audit",
        "",
        "## Static inventory",
        "",
        "Counts are raw instruction sites, not dynamic issues. Full SHA-256 digests are in the JSON.",
        "",
        "| Source | Track | SHA-256 prefix | Scalar b16 load/store | All global load/store | div.full.f32 |",
        "|---|---|---|---:|---:|---:|",
    ]
    totals = dict.fromkeys(
        (
            "scalar_b16_loads",
            "scalar_b16_stores",
            "global_loads",
            "global_stores",
            "div_full_f32",
        ),
        0,
    )
    for row in rows:
        entry = row["file"].split("__")[-1].removesuffix(".ptx")
        counts = row["inventory"]["counts"]["value"]
        for key in totals:
            totals[key] += counts[key]
        lines.append(
            f"| {entry} | {row['inventory']['track_name']} | `{row['ptx_sha256'][:12]}` | "
            f"{counts['scalar_b16_loads']} / {counts['scalar_b16_stores']} | "
            f"{counts['global_loads']} / {counts['global_stores']} | {counts['div_full_f32']} |"
        )
    lines.append(
        f"| **Total** | | | **{totals['scalar_b16_loads']} / {totals['scalar_b16_stores']}** | "
        f"**{totals['global_loads']} / {totals['global_stores']}** | **{totals['div_full_f32']}** |"
    )
    other = {
        key: sum(row["inventory"]["counts"]["value"][key] for row in rows)
        for key in (
            "vector_global_loads",
            "vector_global_stores",
            "div_rn_f32",
            "tensor_sites",
            "shared_atomics",
            "opaque_sites",
        )
    }
    lines.extend(
        [
            "",
            (
                f"Vector global load/store: {other['vector_global_loads']} / {other['vector_global_stores']}. "
                f"`div.rn.f32`: {other['div_rn_f32']}. Tensor opcodes: {other['tensor_sites']}. "
                f"Shared atomics: {other['shared_atomics']}. Opaque sites: {other['opaque_sites']}."
            ),
            "",
            "PTX launch directives constrain legal launches; they do not measure a runtime launch.",
        ]
    )
    if predictions["coverage_gaps"]:
        lines.append("")
    for gap in predictions["coverage_gaps"]:
        lines.append(f"- Coverage gap: {gap['track']} ({gap['reason']}).")
    lines.extend(["", "## Detector", ""])
    if not audit["residuals"] and not audit["timelines"]:
        lines.extend(
            [
                "No hardware timing, stall counters, or rank-complete traces were supplied.",
                "",
            ]
        )
    lines.append(
        f"Observation receipts compared: {len(audit['residuals'])}. "
        f"Timeline replays: {len(audit['timelines'])}. Unknown buckets: {len(audit['unknown_buckets'])}."
    )
    for finding in audit["unknown_buckets"]:
        if finding["axis"] == "raw_vs_lift":
            lines.extend(
                [
                    "",
                    (
                        f"`{finding['entry']}`: {finding['lexed_sites']} lexed sites, "
                        f"{finding['reported_original_sites']} archived original sites, "
                        f"{finding['reported_frontend_sites']} archived frontend sites. "
                        "Without a per-site mapping, the difference cannot be attributed to expansion or copies."
                    ),
                ]
            )
            if gap := finding.get("lexical_gap"):
                missed = ", ".join(
                    f"{count} `{opcode}`"
                    for opcode, count in sorted(gap["value"].items())
                )
                lines.extend(
                    ["", f"The line-lexer replay accounts for the gap: {missed}."]
                )
    if checks := audit.get("self_test"):
        lines.extend(
            ["", "| Sealed synthetic case | Detected | Result |", "|---|---|---|"]
        )
        for case in checks["cases"]:
            lines.append(
                f"| {case['case']} | {', '.join(case['detected']) or 'None'} | "
                f"{'Pass' if case['pass'] else 'Fail'} |"
            )
        lines.extend(
            [
                "",
                "Synthetic recall and false-alert rates do not estimate hardware alert rates.",
            ]
        )
    if search := audit.get("search"):
        lines.extend(["", "## Proof-guided search", ""])
        for receipt in search["capsules"]:
            finding, result = receipt["finding"], receipt["result"]
            if finding["kind"] == "vectorize":
                widths = [
                    str(item["expression"]["data"]["width"])
                    for item in result["exact_candidates"]
                    if item["expression"]["op"] == "vector_map"
                ]
                lines.append(
                    f"- `{finding['entry']}`: exact slice recipes at vector widths "
                    f"{', '.join(widths) or 'none'}, with scalar fallback. "
                    "The proof covers the specified pointwise map, not regenerated PTX."
                )
            elif finding["kind"] == "divide":
                lines.append(
                    f"- `{finding['entry']}` site {finding['site']}: constant {finding['divisor']}; "
                    + (
                        "bounded slice refinement only."
                        if result["bounded_refinements"]
                        else "no admitted rewrite in this audit; baseline retained."
                        if not result["exact_explanations"]
                        else "exact under the supplied slice contract."
                    )
                )
        lines.extend(
            [
                "",
                "No candidate was assembled, measured, or promoted. A faster kernel or training step is not claimed.",
            ]
        )
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    collect = commands.add_parser(
        "inventory", help="lex PTX and join optional launch/lift receipts"
    )
    collect.add_argument("--ptx-dir", type=Path, required=True)
    collect.add_argument(
        "--launch-contract", type=Path, help="JSON object keyed by relative PTX path"
    )
    collect.add_argument(
        "--lift", type=Path, help="JSON array of digest-keyed lift receipts"
    )
    model = commands.add_parser(
        "predict", help="model explicit dynamic issue and address evidence"
    )
    model.add_argument("--inventory", type=Path, required=True)
    model.add_argument("--resources", type=Path, help="JSON object keyed by PTX digest")
    model.add_argument(
        "--calibration", type=Path, help="JSON object keyed by reference profile"
    )
    check = commands.add_parser(
        "compare", help="compare matched counters, durations and timelines"
    )
    check.add_argument("--predictions", type=Path, required=True)
    check.add_argument(
        "--inventory", type=Path, help="raw/lift evidence for the rotation report"
    )
    check.add_argument(
        "--counters", type=Path, help="JSON array of chronological observation receipts"
    )
    check.add_argument(
        "--timeline", type=Path, help="JSON array of multi-rank timeline receipts"
    )
    check.add_argument("--self-test", action="store_true")
    check.add_argument(
        "--search-results", type=Path, help="include capsule results in the audit"
    )
    search = commands.add_parser(
        "search", help="search supplied slices or the PTX pilot corpus"
    )
    search.add_argument(
        "--finding", type=Path, help="JSON slice contract or array of contracts"
    )
    search.add_argument(
        "--ptx-dir", type=Path, help="original corpus or root for referenced PTX files"
    )
    search.add_argument(
        "--rules", type=Path, help="JSON rules, budget and top_k settings"
    )
    for cmd in (collect, model, check, search):
        cmd.add_argument(
            "--out", type=Path, required=True, help="output JSON (or compare Markdown)"
        )

    args = parser.parse_args(argv)
    try:
        output = args.out.resolve()
        for name, path in vars(args).items():
            if (
                isinstance(path, Path)
                and name != "out"
                and (
                    output == path.resolve()
                    or (
                        path.is_dir()
                        and output.suffix == ".ptx"
                        and output.is_relative_to(path.resolve())
                    )
                )
            ):
                raise ValueError("--out must not overwrite an input")
        if args.command == "inventory":
            result = inventory(
                args.ptx_dir, _read(args.launch_contract), _read(args.lift, ())
            )
        elif args.command == "predict":
            result = predict(
                _read(args.inventory), _read(args.resources), _read(args.calibration)
            )
        elif args.command == "compare":
            result = compare(
                _read(args.predictions),
                counters=_read(args.counters, ()),
                timelines=_read(args.timeline, ()),
                source_inventory=_read(args.inventory),
            )
            if args.self_test:
                result["self_test"] = self_test()
            if args.search_results:
                result["search"] = _read(args.search_results)
        else:
            result = _search(args)
        if output.suffix == ".md" and args.command == "compare":
            rendered = _markdown(result)
        elif output.suffix == ".md":
            raise ValueError("Markdown rendering is available for compare")
        else:
            rendered = (
                json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
            )
        args.out.write_text(rendered, encoding="utf-8")
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f"perf: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
