# SPDX-License-Identifier: Apache-2.0
"""Matched residuals, raw/lift rotation, and rank-complete counterfactual replay."""

import itertools
import re
from collections import Counter, defaultdict
from graphlib import CycleError, TopologicalSorter
from math import isfinite, log
from statistics import median

from .pckr import _manifest
from .perf_inventory import VOCABULARY, metric, scan_sites
from .perf_model import bank_rounds, coalescing, lane_accesses, occupancy

_IDENTITY = (
    "ptx_sha256",
    "cubin_sha256",
    "shape_sha256",
    "device",
    "toolchain",
    "clock_policy",
    "scope",
    "dtype",
    "phase",
    "track",
)
_REGISTER = re.compile(r"%[\w.$]+")
_SPECIAL = re.compile(
    r"%(?:tid|ntid|ctaid|nctaid|laneid|warpid|smid|clock|clock64|"
    r"globaltimer|lanemask_(?:eq|le|lt|ge|gt))(?:\.[xyz])?\Z"
)


def _finite(value):
    return type(value) in (int, float) and isfinite(value)


def _match(left, right):
    return bool(
        left and right and left == right and all(left.get(key) for key in _IDENTITY)
    )


def residual(prediction, observation):
    """Compare only one fully matched duration; a floor gap is not a residual."""
    obs = observation.get("duration")
    unknown = metric("unknown", reason="missing or incomparable duration")
    result = {
        "raw": observation,
        "model_residual": unknown,
        "floor_gap": unknown,
        "findings": [],
    }
    if not _match(prediction.get("identity"), observation.get("identity")):
        result["findings"].append("unmatched_identity")
        return result
    if (
        not _finite(obs)
        or obs <= 0
        or not observation.get("receipt")
        or not observation.get("units")
    ):
        return result
    error = observation.get("uncertainty", 0)
    if not _finite(error) or error < 0:
        raise ValueError("invalid duration uncertainty")
    result["observed"] = metric(
        "measured", obs, units=observation["units"], receipt=observation["receipt"]
    )
    floor = prediction.get("floor", {})
    if (
        _finite(floor.get("value"))
        and floor["value"] >= 0
        and floor.get("units") == observation["units"]
    ):
        result["floor_gap"] = metric(
            floor["tag"],
            obs - floor["value"],
            units=observation["units"],
            true_floor=floor.get("true_floor", False),
        )
        if (
            floor.get("true_floor") is True
            and floor.get("tag") == "exact_under"
            and obs + error < floor["value"]
        ):
            result["findings"].append("faster_than_floor_model_scope_or_counter_error")
    estimate = prediction.get("duration", {})
    value = estimate.get("value")
    if _finite(value) and value > 0 and estimate.get("units") == observation["units"]:
        bounds = estimate.get("interval")
        result["model_residual"] = metric(
            "estimated",
            log(obs) - log(value),
            model="log observed / predicted",
            prediction_interval=bounds,
            prediction_units=observation["units"],
        )
        if bounds is not None:
            low, high = bounds
            if not all(map(_finite, (low, high))) or not 0 < low <= value <= high:
                raise ValueError("invalid duration prediction interval")
            if obs + error < low or obs - error > high:
                result["findings"].append("outside_duration_interval")
    return result


def cusum(
    values, baseline, *, allowance=0.5, threshold=5, noise_floor=0.01, persistence=2
):
    """Two-sided standardized CUSUM; report shifts only on consecutive crossings."""
    if (
        len(baseline) < 2
        or not all(_finite(x) for x in baseline)
        or not all(_finite(x) for x in (allowance, threshold, noise_floor))
        or allowance < 0
        or min(threshold, noise_floor) <= 0
        or type(persistence) is not int
        or persistence < 1
    ):
        raise ValueError("invalid CUSUM reference or parameters")
    center = median(baseline)
    scale = max(noise_floor, 1.4826 * median(abs(x - center) for x in baseline))
    sums = [0.0, 0.0]
    streaks = [0, 0]
    alerts = []
    for index, value in enumerate(values):
        if value is None:
            sums, streaks = [0.0, 0.0], [0, 0]
            continue
        if not _finite(value):
            raise ValueError("nonfinite residual")
        standardized = (value - center) / scale
        for direction, sign in enumerate((1, -1)):
            sums[direction] = max(0, sums[direction] + sign * standardized - allowance)
            streaks[direction] = (
                streaks[direction] + 1 if sums[direction] >= threshold else 0
            )
            if streaks[direction] == persistence:
                alerts.append(
                    {"index": index, "direction": "up" if sign > 0 else "down"}
                )
                sums[direction] = streaks[direction] = 0
    return metric(
        "estimated",
        alerts,
        center=center,
        scale=scale,
        threshold=threshold,
        assumptions="chronological matched scalar residuals; missing data resets state",
    )


def fingerprint(function):
    """Normalize lexical register and label identity without erasing use patterns."""
    registers = {}

    def rename(match):
        value = match[0]
        return (
            value
            if _SPECIAL.fullmatch(value)
            else f"%r{registers.setdefault(value, len(registers))}"
        )

    return [
        [
            site["opcode"],
            _REGISTER.sub(rename, site["predicate"] or ""),
            [
                function["labels"][op]
                if op in function["labels"]
                else _REGISTER.sub(rename, op)
                for op in site["operands"]
            ],
        ]
        for site in function["sites"]
    ]


def rotate(row, *, vocabulary=None):
    """Keep source records for unsupported sites and unmatched lift provenance."""
    findings = []
    for function in row["functions"]:
        opaque = [
            site
            for site in function["sites"]
            if site["opaque"]
            or (vocabulary is not None and site["opcode"] not in vocabulary)
        ]
        if opaque:
            findings.append(
                {
                    "axis": "raw_opcode",
                    "tag": "unknown",
                    "vocabulary": VOCABULARY,
                    "entry": function["name"],
                    "sites": [
                        {
                            "id": s["id"],
                            "opcode": s["opcode"],
                            "span": s["span"],
                            "source": s["source"],
                            "reason": s["opaque"] or "outside supplied vocabulary",
                        }
                        for s in opaque
                    ],
                    "rival": "toolchain or opcode vocabulary changed",
                }
            )
        lift = function.get("lift")
        if not lift:
            continue
        lexed, original, frontend = (
            len(function["sites"]),
            lift["reported_original_sites"],
            lift["frontend_sites"],
        )
        provenance = lift.get("provenance")
        mapped = None
        if (
            isinstance(provenance, list)
            and len(provenance) == frontend
            and all(type(site) is int and 0 <= site < lexed for site in provenance)
        ):
            mapped = {
                "matched_original_sites": len(set(provenance)),
                "mapped_copies": len(provenance) - len(set(provenance)),
                "unmapped_original_sites": sorted(set(range(lexed)) - set(provenance)),
            }
        if (
            not lift["lift_ok"]
            or lexed != original
            or frontend != original
            or (mapped and mapped["unmapped_original_sites"])
        ):
            # A line-oriented opcode lexer can lose qualifiers containing colons.
            sites = function["sites"]
            missing = [
                s["opcode"]
                for s in sites
                if not re.fullmatch(r"[a-z][\w.]*", s["opcode"] or "")
            ]
            lexical_gap = None
            if (
                original < lexed
                and len(missing) == lexed - original
                and all(opcode and "::" in opcode for opcode in missing)
                and len({s["span"][0] for s in sites}) == lexed
            ):
                lexical_gap = metric(
                    "exact_under",
                    dict(Counter(missing)),
                    assumptions="one opcode per source line, excluding scoped opcode qualifiers",
                )
            findings.append(
                {
                    "axis": "raw_vs_lift",
                    "tag": "unknown",
                    "entry": function["name"],
                    "lexed_sites": lexed,
                    "reported_original_sites": original,
                    "reported_frontend_sites": frontend,
                    "provenance": mapped,
                    "lexical_gap": lexical_gap,
                    "rival": "lexical coverage, lowering or copied frontend sites; require per-site mapping",
                }
            )
    return findings


def replay_timeline(events, expected_ranks, *, clock_uncertainty=0):
    """Replay a common-clock launch DAG, removing one independently observed ready gap at a time."""
    data = {event["id"]: event for event in events}
    if (
        not _finite(clock_uncertainty)
        or clock_uncertainty < 0
        or len(data) != len(events)
        or len(set(expected_ranks)) != len(expected_ranks)
    ):
        raise ValueError("invalid timeline metadata or duplicate event")
    if not expected_ranks or {event["rank"] for event in events} != set(expected_ranks):
        return metric("unknown", reason="rank coverage incomplete")
    streams = defaultdict(list)
    predecessors = {}
    for event in events:
        start, end, gap = event["start"], event["end"], event.get("ready_gap", 0)
        if not all(map(_finite, (start, end, gap))) or end < start or gap < 0:
            raise ValueError("invalid event interval")
        if gap and event.get("ready_at") is None:
            return metric(
                "unknown",
                reason="ready gap lacks readiness observation",
                event=event["id"],
            )
        if gap and (
            not _finite(event["ready_at"])
            or abs(start - event["ready_at"] - gap) > clock_uncertainty
        ):
            return metric(
                "unknown",
                reason="ready gap disagrees with observed readiness",
                event=event["id"],
            )
        streams[event["rank"], event["stream"]].append(event)
        predecessors[event["id"]] = set(event.get("depends", ()))
        if not predecessors[event["id"]] <= data.keys():
            return metric("unknown", reason="missing dependency", event=event["id"])
    for stream in streams.values():
        stream.sort(key=lambda event: (event["start"], event["end"], event["id"]))
        for previous, current in itertools.pairwise(stream):
            predecessors[current["id"]].add(previous["id"])
    try:
        order = tuple(
            TopologicalSorter(
                {key: sorted(deps) for key, deps in sorted(predecessors.items())}
            ).static_order()
        )
    except CycleError:
        return metric("unknown", reason="launch graph has a dependency cycle")

    origin = min(event["start"] - event.get("ready_gap", 0) for event in events)
    fixed_releases = {}
    for key in order:
        event = data[key]
        dependencies = predecessors[key]
        ready = event["start"] - event.get("ready_gap", 0)
        dependency_end = max((data[dep]["end"] for dep in dependencies), default=origin)
        if ready < dependency_end - clock_uncertainty:
            return metric(
                "unknown", reason="dependency violates clock correlation", event=key
            )
        # Preserve unexplained delay rather than attributing it to a ready gap.
        fixed_releases[key] = (
            ready
            if ready > dependency_end + clock_uncertainty or not dependencies
            else origin
        )

    def makespan(skip=None):
        ends = {}
        for key in order:
            event = data[key]
            available = max((ends[dep] for dep in predecessors[key]), default=origin)
            start = max(fixed_releases[key], available)
            ends[key] = (
                start
                + (0 if key == skip else event.get("ready_gap", 0))
                + event["end"]
                - event["start"]
            )
        return max(ends.values()) - origin

    baseline = makespan()
    exposures = []
    for event in sorted(events, key=lambda item: item["id"]):
        if event.get("ready_gap"):
            alternative = makespan(event["id"])
            exposed = max(0, baseline - alternative)
            error = 2 * len(events) * clock_uncertainty
            exposures.append(
                {
                    "event": event["id"],
                    "rank": event["rank"],
                    "counterfactual": alternative,
                    "exposed": exposed,
                    "interval": [max(0, exposed - error), exposed + error],
                }
            )
    rank_totals = {}
    for rank in sorted(expected_ranks):
        spans = sorted(
            (event["start"], event["end"]) for event in events if event["rank"] == rank
        )
        finish, union = spans[0][0], 0
        for start, end in spans:
            union += max(0, end - max(start, finish))
            finish = max(end, finish)
        rank_totals[rank] = {
            "busy_union": union,
            "self_time": sum(end - start for start, end in spans),
            "elapsed": finish - spans[0][0],
        }
    return metric(
        "bounded" if clock_uncertainty else "exact_under",
        {"makespan": baseline, "rank_spans": rank_totals, "gaps": exposures},
        assumptions="supplied complete DAG, FIFO streams, common clocks and fixed external releases",
        clock_uncertainty=clock_uncertainty,
    )


def _counter_residual(prediction, observation):
    comparison = {}
    for name in sorted(prediction.keys() | observation.keys()):
        expected, actual = prediction.get(name), observation.get(name)
        common = ("units", "channel", "denominator")
        if (
            not expected
            or not actual
            or not actual.get("receipt")
            or not all(
                expected.get(key) is not None and expected[key] == actual.get(key)
                for key in common
            )
            or not all(_finite(item.get("value")) for item in (expected, actual))
        ):
            comparison[name] = metric(
                "unknown", reason="missing or incomparable counter channel"
            )
        else:
            comparison[name] = metric(
                "estimated",
                actual["value"] - expected["value"],
                units=actual["units"],
                comparison_scope={key: actual[key] for key in common},
            )
    return comparison


def diagnostic_axes(evidence, reference):
    """Name scoped changes after rotating beyond a duration or issue-mix residual."""
    found, metrics = [], {}
    if "memory" in evidence:
        metrics["traffic"] = coalescing(evidence["memory"])
        if "memory" in reference:
            previous = coalescing(reference["memory"])["value"]
            current = metrics["traffic"]["value"]
            if (
                previous["lane_bytes"] == current["lane_bytes"]
                and previous["distinct_bytes"] == current["distinct_bytes"]
                and current["request_bytes"] > previous["request_bytes"]
            ):
                found.append("extra_sector")
    if "occupancy" in evidence:
        metrics["occupancy"] = occupancy(**evidence["occupancy"])
        if "occupancy" in reference:
            previous = occupancy(**reference["occupancy"])["value"]
            current = metrics["occupancy"]["value"]
            if current["ctas"] < previous["ctas"] and "register" in current["limiting"]:
                found.append("register_cliff")
    if "atomic" in evidence:
        metrics["atomic"] = bank_rounds(evidence["atomic"], operation="atomic")
        if "atomic" in reference and metrics["atomic"]["tag"] == "exact_under":
            previous = bank_rounds(reference["atomic"], operation="atomic")
            if (
                previous["tag"] == "exact_under"
                and len(reference["atomic"]) == len(evidence["atomic"])
                and metrics["atomic"]["value"]["max_atomic_contention"]
                > previous["value"]["max_atomic_contention"]
            ):
                found.append("atomic_contention")
    if "timeline" in evidence:
        metrics["timeline"] = replay_timeline(**evidence["timeline"])
        if any(
            gap["interval"][0] > 0
            for gap in (metrics["timeline"]["value"] or {}).get("gaps", ())
        ):
            found.append("exposed_rank_gap")
    if evidence.get("ptx") and reference.get("ptx"):
        actual, expected = (scan_sites(side["ptx"]) for side in (evidence, reference))
        if (
            not actual["failures"]
            and not expected["failures"]
            and [fingerprint(fn) for fn in actual["functions"]]
            != [fingerprint(fn) for fn in expected["functions"]]
        ):
            found.append("structural_change")
    return {"findings": found, "metrics": metrics}


def compare(predictions, *, counters=(), timelines=(), source_inventory=None):
    """Keep immutable evidence, comparison failures and scalar residual series."""
    by_digest = defaultdict(list)
    for row in predictions["rows"]:
        by_digest[row["ptx_sha256"]].append(row)

    def matched_prediction(observation):
        identity = observation.get("identity") or {}
        choices = by_digest.get(identity.get("ptx_sha256"), ())
        matched = [row for row in choices if _match(row.get("identity"), identity)]
        return matched[0] if len(matched) == 1 else {}

    results, series, references = [], defaultdict(list), defaultdict(list)
    for observation in counters:
        prediction = matched_prediction(observation)
        result = residual(prediction, observation)
        if prediction:
            channels = _counter_residual(
                prediction.get("counters", {}), observation.get("counters", {})
            )
            result["counter_residuals"] = channels
            if "axes" in observation and observation.get("receipt"):
                result["axes"] = diagnostic_axes(
                    observation["axes"], prediction.get("axes_reference", {})
                )
            key = _manifest({"identity": observation["identity"]})["root_sha256"]
            value = result["model_residual"]["value"]
            if observation.get("reference") is True:
                if value is not None:
                    references[key].append(value)
            else:
                series[key].append((observation["identity"], value))
        results.append(result)
    shifts = [
        {
            "identity": values[0][0],
            "alerts": cusum([value for _, value in values], references[key])
            if len(references[key]) >= 2
            else metric(
                "unknown", reason="insufficient matched clean reference residuals"
            ),
        }
        for key, values in series.items()
    ]
    replays = []
    for item in timelines:
        if not item.get("clock_receipt") or not item.get("units"):
            replay = metric(
                "unknown", reason="missing common-clock receipt or time units"
            )
        else:
            replay = replay_timeline(
                item["events"],
                item["expected_ranks"],
                clock_uncertainty=item.get("clock_uncertainty", 0),
            )
        comparison = None
        if replay["tag"] != "unknown" and (prediction := matched_prediction(item)):
            measured = item.get("makespan_receipt")
            if measured is not None:
                comparison = residual(
                    prediction,
                    {
                        "identity": item["identity"],
                        "receipt": measured["receipt"],
                        "units": item["units"],
                        "duration": measured["duration"],
                        "uncertainty": measured.get("uncertainty", 0),
                    },
                )
        replays.append({"raw": item, "replay": replay, "comparison": comparison})
    return {
        "schema": "ptx-comparison-v1",
        "predictions": predictions,
        "residuals": results,
        "level_shifts": shifts,
        "timelines": replays,
        "unknown_buckets": [
            {"ptx_sha256": row["sha256"], **finding}
            for row in (source_inventory or {}).get("rows", ())
            for finding in rotate(row)
        ],
    }


def self_test():
    """Classify controls from the same evidence axes without passing labels to the detectors."""
    reference_ptx = ".entry probe() { mov.u32 %a, %tid.x; st.global.u32 [%b], %a; }"
    reference = {
        "ptx": reference_ptx,
        "memory": [lane_accesses(0, 2, 2, 32), lane_accesses(0, 2, 2, 49, first=32)],
        "occupancy": {"threads": 128, "registers": 64},
        "atomic": [(4 * index, 4) for index in range(8)],
    }
    timeline = {
        "events": [
            {"id": "producer", "rank": 0, "stream": 0, "start": 0, "end": 2},
            {
                "id": "consumer",
                "rank": 1,
                "stream": 0,
                "start": 5,
                "end": 7,
                "depends": ["producer"],
                "ready_gap": 3,
                "ready_at": 2,
            },
        ],
        "expected_ranks": [0, 1],
    }
    cases = (
        (
            "misaligned_tail",
            {
                "memory": [
                    lane_accesses(2, 2, 2, 32),
                    lane_accesses(2, 2, 2, 49, first=32),
                ]
            },
            ["extra_sector"],
        ),
        (
            "register_cliff",
            {"occupancy": {"threads": 128, "registers": 65}},
            ["register_cliff"],
        ),
        ("atomic_skew", {"atomic": [(0, 4)] * 8}, ["atomic_contention"]),
        ("inserted_rank_gap", {"timeline": timeline}, ["exposed_rank_gap"]),
        (
            "harmless_register_rename",
            {"ptx": reference_ptx.replace("%a", "%x").replace("%b", "%y")},
            [],
        ),
        ("padding", {"memory": [*reference["memory"], []]}, []),
    )
    verdicts = []
    for name, evidence, expected in cases:
        result = diagnostic_axes(evidence, reference)
        verdicts.append(
            {
                "case": name,
                "seal": _manifest(
                    {"inputs": evidence, "reference": reference, "expected": expected}
                )["root_sha256"],
                "detected": result["findings"],
                "metrics": result["metrics"],
                "expected": expected,
                "pass": result["findings"] == expected,
            }
        )
    anomalies = sum(bool(case["expected"]) for case in verdicts)
    controls = len(verdicts) - anomalies
    return {
        "cases": verdicts,
        "recall": metric(
            "exact_under",
            sum(case["pass"] and bool(case["expected"]) for case in verdicts)
            / anomalies,
            assumptions="sealed synthetic cases only",
        ),
        "false_alert_rate": metric(
            "exact_under",
            sum(not case["pass"] and not case["expected"] for case in verdicts)
            / controls,
            assumptions="sealed synthetic controls only",
        ),
    }
