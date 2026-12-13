# SPDX-License-Identifier: Apache-2.0
"""Replay Reject-the-Fast-Patch and Observer-CEGAR on a CPU."""

import argparse
import json
import sys
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from ._smt import Inconclusive
from .observer_cegar import run_showcase
from .pckr import _json_bytes, _manifest
from .perf_compare import compare
from .perf_egraph import VectorPlan, prove_vector, replay_capsule

_REPORTS = Path(__file__).resolve().parents[2] / "reports"
_PTX = Path("ptx_dumps/sm90/track06__fused_relu2.ptx")
_STEM = "overall_demo_audit"


def _replay_relu2(reports):
    baseline = (reports / _PTX).read_bytes()
    digest = sha256(baseline).hexdigest()
    archive = json.loads((reports / "perf_continuous_audit.json").read_bytes())
    (receipt,) = (
        item
        for item in archive["search"]["capsules"]
        if item["finding"]["entry"] == "fused_relu2"
        and item["finding"]["file"] == _PTX.name
        and item["finding"]["kind"] == "vectorize"
    )
    if not replay_capsule(receipt, baseline):
        raise ValueError("archived ReLU2 capsule did not replay")
    result = receipt["result"]
    widths = sorted(
        recipe["expression"]["data"]["width"]
        for recipe in result["exact_candidates"]
        if recipe["expression"]["op"] == "vector_map"
    )
    proofs = [edge["proof"] for edge in result["exact_explanations"]]
    if (
        widths != [2, 4]
        or len(proofs) != 2
        or any(
            proof["tag"] != "exact_under" or proof["value"] != "unsat"
            for proof in proofs
        )
    ):
        raise ValueError("archived capsule must prove both v2 and v4 slice recipes")
    accept = {
        "ptx": (Path("reports") / _PTX).as_posix(),
        "ptx_sha256": digest,
        "vector_widths": widths,
        "claim": "Exact vector recipes under the capsule's pointwise BF16 slice contract.",
        "receipt": receipt,
    }

    wrong_digest = "0" * 64
    tampered = _manifest(
        {
            **{key: value for key, value in receipt.items() if key != "root_sha256"},
            "finding": {**receipt["finding"], "ptx_sha256": wrong_digest},
            "artifacts": {**receipt["artifacts"], "baseline_ptx_sha256": wrong_digest},
        }
    )
    try:
        replay_capsule(tampered, baseline)
    except ValueError as error:
        if str(error) != "baseline PTX digest mismatch":
            raise
        digest_rejection = {
            "reason": str(error),
            "claimed_sha256": wrong_digest,
            "actual_sha256": digest,
            "recomputed_capsule_root_sha256": tampered["root_sha256"],
        }
    else:
        raise ValueError("digest tamper was not rejected at the PTX binding")

    mutant = VectorPlan(width=4, lane_order=(1, 0, 2, 3), mask="le")
    max_extent = receipt["finding"].get("max_extent", 4096)
    checks = prove_vector(mutant, max_extent=max_extent)["checks"]
    ownership = checks["byte_lane_and_writer_correspondence"]
    tail = checks["bounds_and_no_wrap"]
    if any(check["status"] != "sat" for check in (ownership, tail)):
        raise ValueError("expected SAT ownership and tail-mask counterexamples")
    reject = {
        "digest_tamper": digest_rejection,
        "mutant": {
            "width": mutant.width,
            "lane_order": list(mutant.lane_order),
            "tail_mask": "index <= extent",
            "max_extent": max_extent,
        },
        "wrong_ownership": ownership,
        "broken_tail_mask": tail,
    }
    return accept, reject


def _replay_gap():
    receipt = {
        "clock_receipt": "synthetic-common-clock",
        "units": "ms",
        "expected_ranks": [0, 1],
        "events": [
            {
                "id": "rank0_producer",
                "rank": 0,
                "stream": 0,
                "start": 3,
                "end": 7,
                "ready_at": 0,
                "ready_gap": 3,
            }
        ],
    }
    (result,) = compare({"rows": []}, timelines=[receipt])["timelines"]
    if result["replay"]["tag"] != "unknown" or result["comparison"] is not None:
        raise ValueError("incomplete rank coverage must not produce a comparison")
    return {
        **result,
        "missing_ranks": sorted(
            set(receipt["expected_ranks"]) - {e["rank"] for e in receipt["events"]}
        ),
        "decision": "refuse_promotion",
    }


def build_audit(reports: Path = _REPORTS) -> dict:
    """Replay the archived receipt, two negative controls, and the alias queries."""
    accept, reject = _replay_relu2(reports)
    return {
        "schema": "reject-the-fast-patch-v1",
        "cases": {
            "ACCEPT": accept,
            "REJECT": reject,
            "UNKNOWN": _replay_gap(),
            "OBSERVER_CEGAR": run_showcase(),
        },
    }


def _inline(value):
    return ", ".join(f"`{field}={item}`" for field, item in value.items())


def _markdown(panel):
    accept, reject, unknown, observer = (
        panel["cases"][key] for key in ("ACCEPT", "REJECT", "UNKNOWN", "OBSERVER_CEGAR")
    )
    lines = [
        "# Reject the fast patch",
        "",
        "| Verdict | Replayed evidence |",
        "| --- | --- |",
        "| **ACCEPT** | SM90 ReLU2 v2/v4 PCKR slice receipt matches the archived PTX. |",
        "| **REJECT** | Rehashing the tampered receipt does not fix its PTX digest. Z3 finds both a wrong source lane and an out-of-bounds tail access in the mutant. |",
        "| **UNKNOWN** | The two-rank gap receipt has no rank-1 events. Rank 0 alone cannot justify a cross-rank conclusion. |",
        "| **OBSERVER_CEGAR** | Three SAT aliases. The cheapest sufficient probe rules out all aliases in each of the three models. |",
        "",
        "## Accept: scoped SM90 ReLU2 receipt",
        "",
        f"- PTX: `{accept['ptx']}`",
        f"- PTX SHA-256: `{accept['ptx_sha256']}`",
        f"- Capsule root: `{accept['receipt']['root_sha256']}`",
        "",
        accept["claim"],
        "Replay does not re-lift the pointwise contract or establish whole-kernel correctness, deployability, or speedup.",
        "",
        "## Reject: digest and vector plan controls",
        "",
        f"- Digest check: {reject['digest_tamper']['reason']}.",
        f"- Swapped source lanes (SAT): {_inline(reject['wrong_ownership']['counterexample'])}.",
        f"- Inclusive tail mask (SAT): {_inline(reject['broken_tail_mask']['counterexample'])}.",
        "",
        "## Unknown: incomplete two-rank gap receipt",
        "",
        (
            f"Timeline replay returned `{unknown['replay']['tag']}`: {unknown['replay']['reason']}. "
            "Promotion refused; no gap exposure or makespan was inferred."
        ),
        "",
        "## Observer-CEGAR",
        "",
        "Z3 uses a 512 MB memory cap and a 2,000 ms timeout per query. Probe costs are catalog units, not timings.",
        "A post-probe query checks for any pair with the same refined observation and different policy decisions.",
    ]
    for name, case in observer["cases"].items():
        alias, probe = case["alias"], case["probe"]
        checks = ", ".join(
            f"`{item['name']}` (cost {item['cost']}): {item['status'].upper()}"
            for item in case["refinement_checks"]
        )
        lines.extend(
            [
                "",
                f"### {name.replace('_', ' ').capitalize()}",
                "",
                case["universe"],
                "",
                f"Naive observation (SAT): {_inline(alias['observation'])}.",
                "",
                "| Execution | Witness | Selected probe reading |",
                "| --- | --- | --- |",
                *(
                    f"| {side} | {_inline(alias[side])} | {_inline(probe[side])} |"
                    for side in ("x", "y")
                ),
                "",
                f"Catalog checks in cost order: {checks}. The UNSAT check proves separation within the stated bounds.",
            ]
        )
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="output directory or report .json/.md path",
    )
    out = parser.parse_args(argv).out
    stem = out if out.suffix in {".json", ".md"} else out / _STEM
    try:
        panel = build_audit()
        outputs = {".md": _markdown(panel).encode("utf-8"), ".json": _json_bytes(panel)}
        stem.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=stem.parent) as stage:
            for suffix, data in outputs.items():
                destination = stem.with_suffix(suffix)
                staged = Path(stage) / destination.name
                staged.write_bytes(data)
                staged.replace(destination)
    except (Inconclusive, OSError, ValueError, KeyError) as error:
        print(f"Demo replay failed: {error}", file=sys.stderr)
        return 1
    print("ACCEPT  SM90 ReLU2 v2/v4 slice receipt replayed")
    print("REJECT  PTX digest mismatch; Z3 found ownership and tail violations")
    print("UNKNOWN  rank 1 is missing; promotion refused")
    print("OBSERVER_CEGAR  three SAT aliases; all three refined queries are UNSAT")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
