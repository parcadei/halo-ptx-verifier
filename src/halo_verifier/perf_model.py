# SPDX-License-Identifier: Apache-2.0
"""Address, resource and scoreboard models for explicitly instantiated work."""

from collections import Counter
from math import ceil, isfinite

from .perf_inventory import metric

_BYTE_LIMIT = 1 << 64


def _spans(accesses):
    spans = []
    for address, width in accesses:
        if (
            type(address) is not int
            or type(width) is not int
            or address < 0
            or width <= 0
            or width > 256
            or address + width > _BYTE_LIMIT
        ):
            raise ValueError("invalid byte interval")
        spans.append((address, address + width))
    return spans


def _union_size(spans):
    count = end = 0
    for start, stop in sorted(spans):
        count += max(0, stop - max(start, end))
        end = max(end, stop)
    return count


def lane_accesses(base, stride, width, extent, *, first=0, lanes=32):
    """Instantiate an affine masked access in the original lane order."""
    if any(type(x) is not int for x in (base, stride, width, extent, first, lanes)):
        raise ValueError("expected integer address and extent inputs")
    if first < 0 or extent < 0 or lanes not in range(1, 33):
        raise ValueError("invalid extent, first index or lane count")
    accesses = [
        (base + index * stride, width)
        for index in range(first, min(first + lanes, extent))
    ]
    _spans(accesses)
    return accesses


def affine_cases(bases, stride, width, extents, *, first=0, lanes=32, budget=256):
    """Enumerate an explicit finite domain of alignment and tail cases."""
    if not bases or not extents:
        return metric("unknown", reason="base or extent domain unresolved")
    if len(bases) * len(extents) > budget:
        return metric("unknown", reason="address enumeration budget")
    cases = [
        coalescing(
            [lane_accesses(base, stride, width, extent, first=first, lanes=lanes)]
        )["value"]
        for base in sorted(set(bases))
        for extent in sorted(set(extents))
    ]
    return metric(
        "bounded",
        len(cases),
        intervals={
            key: [min(c[key] for c in cases), max(c[key] for c in cases)]
            for key in ("distinct_bytes", "request_bytes", "lane_bytes")
        },
        assumptions="enumeration of supplied finite domains only",
    )


def coalescing(groups, *, sector_size=32):
    """Each group is one simultaneous issue in one direction, never a cache model."""
    if type(sector_size) is not int or sector_size <= 0:
        raise ValueError("invalid sector size")
    lane_bytes = distinct = sectors = 0
    for group in groups:
        spans = _spans(group)
        lane_bytes += sum(stop - start for start, stop in spans)
        distinct += _union_size(spans)
        sectors += _union_size(
            [
                (start // sector_size, (stop - 1) // sector_size + 1)
                for start, stop in spans
            ]
        )
    requested = sectors * sector_size
    return metric(
        "exact_under",
        {
            "lane_bytes": lane_bytes,
            "distinct_bytes": distinct,
            "reuse_bytes": lane_bytes - distinct,
            "sectors": sectors,
            "request_bytes": requested,
            "efficiency": distinct / requested if requested else None,
        },
        assumptions=f"{sector_size}-byte sectors; separate simultaneous issue groups and directions",
        zero_denominator=requested == 0,
    )


def bank_rounds(accesses, *, operation="read"):
    """One already-split wavefront, 32 banks, linear 4-byte words."""
    if operation not in {"read", "write", "atomic"}:
        raise ValueError("invalid shared memory operation")
    spans = _spans(accesses)
    if operation == "atomic" and any(
        start % 4 or stop - start != 4 for start, stop in spans
    ):
        return metric("unknown", reason="atomic width/alignment not modeled")
    words = Counter(
        word for start, stop in spans for word in range(start // 4, (stop - 1) // 4 + 1)
    )
    banks = Counter()
    for word, count in words.items():
        banks[word % 32] += 1 if operation == "read" else count
    rounds = max(banks.values(), default=0)
    return metric(
        "exact_under",
        {
            "rounds": rounds,
            "excess_rounds": max(0, rounds - 1),
            "distinct_words": len(words),
            "max_atomic_contention": max(words.values(), default=0)
            if operation == "atomic"
            else None,
        },
        assumptions="one service per bank per round; only reads broadcast; not a cycle estimate",
    )


def occupancy(
    threads,
    registers,
    *,
    shared_bytes=0,
    shared_per_sm=None,
    shared_quantum=1,
    barrier_cta_limit=None,
    cluster_cta_limit=None,
):
    """Aggregate Hopper/Blackwell residency ceiling, not subpartition placement."""
    if (
        any(
            type(x) is not int
            for x in (threads, registers, shared_bytes, shared_quantum)
        )
        or not 0 < threads <= 1024
        or not 0 <= registers <= 255
        or shared_bytes < 0
        or shared_quantum <= 0
        or any(
            x is not None and (type(x) is not int or x < 0)
            for x in (shared_per_sm, barrier_cta_limit, cluster_cta_limit)
        )
    ):
        raise ValueError("invalid residency resources")
    warps = ceil(threads / 32)
    regs_per_warp = 256 * ceil(registers * 32 / 256)
    regs_per_cta = regs_per_warp * warps
    rounded_shared = shared_quantum * ceil(shared_bytes / shared_quantum)
    limits = {"cta": 32, "warp": 64 // warps, "thread": 2048 // threads}
    if regs_per_cta:
        limits["register"] = 65536 // regs_per_cta
    if rounded_shared and shared_per_sm is not None:
        limits["shared"] = shared_per_sm // rounded_shared
    if barrier_cta_limit is not None:
        limits["barrier"] = barrier_cta_limit
    if cluster_cta_limit is not None:
        limits["cluster"] = cluster_cta_limit
    ctas = min(limits.values())
    return metric(
        "bounded",
        {
            "ctas": ctas,
            "warps": ctas * warps,
            "fraction": ctas * warps / 64,
            "warps_per_cta": warps,
            "registers_per_cta": regs_per_cta,
            "limits": limits,
            "limiting": sorted(key for key, limit in limits.items() if limit == ctas),
        },
        lo=0,
        hi=ctas,
        assumptions="aggregate CTA ceiling; subpartition placement not modeled",
        missing=[
            name
            for name, value in (
                ("shared", shared_per_sm if rounded_shared else 0),
                ("barrier", barrier_cta_limit),
                ("cluster", cluster_cta_limit),
            )
            if value is None
        ],
    )


def _nonnegative(*values):
    if any(type(x) not in (int, float) or not isfinite(x) or x < 0 for x in values):
        raise ValueError("expected finite nonnegative quantity")


def little_law(
    rate,
    latency,
    *,
    resident_warps,
    independent_requests,
    sectors_per_request,
    queue_limit,
):
    """Match all operands to the same population (e.g. miss sectors on one SM)."""
    _nonnegative(
        rate,
        latency,
        resident_warps,
        independent_requests,
        sectors_per_request,
        queue_limit,
    )
    if latency == 0:
        raise ValueError("zero mean latency")
    would_need = rate * latency
    supply = min(
        queue_limit, resident_warps * independent_requests * sectors_per_request
    )
    return metric(
        "bounded",
        {
            "required_sectors": would_need,
            "supply_sectors": supply,
            "rate_ceiling": supply / latency,
            "underfill": supply < would_need,
        },
        lo=0,
        hi=supply / latency,
        assumptions="matching steady-window sector population",
    )


def arithmetic_intensity(operations, memory_groups, *, hbm=None):
    """Operations are dynamic groups. Tensor tiles appear once per issuing group."""
    flops = useful_flops = sparse_executed = 0
    issues = Counter()
    for op in operations:
        count = op.get("groups", 1)
        lanes = op.get("active_lanes", 1)
        useful_lanes = op.get("useful_lanes", lanes)
        if (
            any(type(x) is not int for x in (count, lanes, useful_lanes))
            or not 0 <= useful_lanes <= lanes <= 32
            or count < 0
        ):
            raise ValueError("invalid active or useful work")
        kind, dtype = op["kind"], op["dtype"]
        if (
            kind
            not in {"fp", "fma", "int", "address", "divide", "sfu", "tensor", "other"}
            or not dtype
        ):
            raise ValueError("unknown issue class or dtype")
        issues[f"{kind}:{dtype}"] += count
        if kind == "tensor":
            m, n, k = op["tile"]
            if any(type(x) is not int or x <= 0 for x in (m, n, k)):
                raise ValueError("invalid tensor tile")
            work = 2 * m * n * k
            executed = op.get("executed_flops", None if op.get("sparse") else work)
            useful = op.get("useful_flops", work)
            _nonnegative(useful)
            if useful > work:
                raise ValueError("useful tensor work exceeds dense-equivalent tile")
            if executed is None:
                sparse_executed = None
            else:
                _nonnegative(executed)
                if executed > work:
                    raise ValueError(
                        "executed tensor work exceeds dense-equivalent tile"
                    )
                if sparse_executed is not None:
                    sparse_executed += count * executed
        else:
            factor = {"fp": 1, "fma": 2, "divide": 1}.get(kind, 0)
            work, useful = factor * lanes, factor * useful_lanes
        flops += count * work
        useful_flops += count * useful
    traffic = coalescing(memory_groups)
    logical, requested = (traffic["value"][k] for k in ("lane_bytes", "request_bytes"))
    result = {
        "issue_vector": metric(
            "exact_under", dict(issues), assumptions="supplied dynamic issue groups"
        ),
        "flops": metric(
            "exact_under",
            {"dense_equivalent": flops, "useful": useful_flops},
            assumptions="supplied groups; FMA counts twice; tensor counted once per issuing group",
        ),
        "tensor_executed_flops": (
            metric("unknown", reason="sparse executed work missing")
            if sparse_executed is None
            else metric("exact_under", sparse_executed)
        ),
        "coalescing": traffic,
    }
    for name, size in (
        ("logical_bytes", logical),
        ("modeled_request_bytes", requested),
    ):
        result[name] = metric("exact_under", size, assumptions=traffic["assumptions"])
        result[f"flops_per_{name}"] = (
            metric("exact_under", flops / size, assumptions=traffic["assumptions"])
            if size
            else metric("unknown", reason="zero denominator")
        )
    result["hbm_bytes"] = metric("unknown", reason="no matched HBM measurement")
    result["flops_per_hbm_byte"] = result["hbm_bytes"]
    if hbm is not None:
        size = hbm["bytes"]
        _nonnegative(size)
        if not hbm.get("receipt"):
            raise ValueError("HBM byte count requires a measurement receipt")
        result["hbm_bytes"] = metric("measured", size, receipt=hbm["receipt"])
        result["flops_per_hbm_byte"] = (
            metric(
                "measured",
                flops / size,
                receipt=hbm["receipt"],
                assumptions="supplied FLOP model",
            )
            if size
            else metric("unknown", reason="zero denominator")
        )
    return result


def time_floor(
    demand,
    capacity,
    min_dep_latency,
    *,
    certified=False,
    scope="one SM",
    calibration=None,
):
    _nonnegative(min_dep_latency, *demand.values(), *capacity.values())
    if missing := sorted(resource for resource in demand if not capacity.get(resource)):
        return metric("unknown", reason="missing positive capacity", resources=missing)
    terms = {
        resource: amount / capacity[resource]
        for resource, amount in sorted(demand.items())
    }
    value = max(min_dep_latency, *terms.values()) if terms else min_dep_latency
    return metric(
        "exact_under" if certified else "estimated",
        value,
        units="cycles",
        true_floor=certified,
        scope=scope,
        terms=terms,
        dependency=min_dep_latency,
        assumptions="same-scope lower demands and upper capacities"
        if certified
        else "demand and capacities supplied; not certified bounds",
        calibration=calibration,
    )


def scoreboard(
    programs,
    issue_limits,
    queue_limits,
    *,
    schedulers=1,
    max_cycles=10000,
    calibration=None,
):
    """In-order warps and explicit completion dependencies, including barrier arrivals."""
    if any(
        type(n) is not int or n <= 0
        for n in (
            schedulers,
            max_cycles,
            *issue_limits.values(),
            *queue_limits.values(),
        )
    ):
        raise ValueError("invalid scoreboard capacities or budget")
    ops = {op["id"]: op for warp in programs for op in warp}
    if len(ops) != sum(map(len, programs)):
        raise ValueError("duplicate scoreboard operation")
    for op in ops.values():
        latency, slots = op["latency"], op.get("slots", 1)
        if (
            type(latency) is not int
            or latency <= 0
            or type(slots) is not int
            or slots <= 0
        ):
            raise ValueError("invalid operation latency or queue demand")
        if (
            op["pipe"] not in issue_limits
            or any(dep not in ops for dep in op.get("deps", ()))
            or (op.get("queue") is not None and op.get("queue") not in queue_limits)
        ):
            return metric(
                "unknown",
                reason="unmodeled pipe, dependency or queue",
                operation=op["id"],
            )
        if op.get("queue") and slots > queue_limits[op["queue"]]:
            return metric(
                "unknown", reason="single request exceeds queue", operation=op["id"]
            )

    ready_at, active, stalls = {}, [], Counter()
    next_op = [0] * len(programs)
    cursor = 0
    for cycle in range(max_cycles + 1):
        active = [item for item in active if item[0] > cycle]
        if len(ready_at) == len(ops) and all(end <= cycle for end in ready_at.values()):
            return metric(
                "estimated",
                cycle,
                units="cycles",
                warp_cycle_counts=dict(stalls),
                model="in-order warps, explicit latencies, queues and issue slots",
                calibration=calibration,
            )
        if cycle == max_cycles:
            break
        queued = Counter()
        for _, queue, slots in active:
            queued[queue] += slots
        reasons, eligible = Counter(), []
        for step in range(len(programs)):
            warp = (cursor + step) % len(programs)
            if next_op[warp] >= len(programs[warp]):
                reasons["drained_warp"] += 1
                continue
            op = programs[warp][next_op[warp]]
            queue = op.get("queue")
            blocked = any(
                ready_at.get(dep, cycle + 1) > cycle for dep in op.get("deps", ())
            )
            full = (
                queue is not None
                and queued[queue] + op.get("slots", 1) > queue_limits[queue]
            )
            reasons["dependency"] += blocked
            reasons["queue"] += full
            if not blocked and not full:
                eligible.append((warp, op))
        reasons["eligible"] = len(eligible)
        issued = 0
        pipes = Counter()
        for warp, op in eligible:
            pipe, queue, slots = op["pipe"], op.get("queue"), op.get("slots", 1)
            if issued == schedulers or pipes[pipe] == issue_limits[pipe]:
                reasons["issue_slot"] += 1
            elif queue is not None and queued[queue] + slots > queue_limits[queue]:
                reasons["queue"] += 1
            else:
                issued += 1
                pipes[pipe] += 1
                next_op[warp] += 1
                ready_at[op["id"]] = cycle + op["latency"]
                if queue is not None:
                    queued[queue] += slots
                    active.append((ready_at[op["id"]], queue, slots))
                cursor = (warp + 1) % len(programs)
        stalls.update(reasons)
        if not issued and not any(end > cycle for end in ready_at.values()):
            return metric("unknown", reason="dependency cycle or unsatisfied barrier")
    return metric("unknown", reason="cycle budget exhausted", budget=max_cycles)


def _predict_run(row, run, calibration):
    digest = row["sha256"]
    result = {
        "file": row["file"],
        "ptx_sha256": digest,
        "identity": None,
        "inventory": {
            key: row[key] for key in ("track_name", "counts", "launch", "static_sites")
        },
        "duration": metric(
            "unknown", reason="no matched dynamic scoreboard and calibration"
        ),
        "floor": metric("unknown", reason="no matched resource demand and capacity"),
        "arithmetic": metric(
            "unknown", reason="no concrete dynamic issue and address groups"
        ),
        "occupancy": metric(
            "unknown", reason="no matched assembled resources and launch"
        ),
    }
    if not run:
        return result
    identity = {"ptx_sha256": digest, **run.get("identity", {})}
    if identity["ptx_sha256"] != digest:
        raise ValueError("resource identity does not match PTX")
    result["identity"] = identity
    if "operations" in run and "memory_groups" in run:
        groups = [
            group["accesses"]
            if "accesses" in group
            else lane_accesses(**group["affine"])
            for group in run["memory_groups"]
        ]
        hbm = run.get("hbm")
        result["arithmetic"] = arithmetic_intensity(
            run["operations"],
            groups,
            hbm=hbm
            if hbm and hbm.get("identity") == identity and identity.get("cubin_sha256")
            else None,
        )
    if "occupancy" in run:
        result["occupancy"] = occupancy(**run["occupancy"])
    if "little_law" in run:
        result["little_law"] = little_law(**run["little_law"])
    if "shared_groups" in run:
        result["shared_groups"] = [
            bank_rounds(**group) for group in run["shared_groups"]
        ]
    profile = calibration.get(run.get("calibration"), {})
    matched = profile.get("receipt") and all(
        profile.get(key) and profile[key] == identity.get(key)
        for key in ("device", "toolchain", "clock_policy", "scope")
    )
    if not matched or run.get("scope", identity.get("scope")) != profile["scope"]:
        return result

    if "demand" in run and "min_dep_latency" in run:
        result["floor"] = time_floor(
            run["demand"],
            profile["capacity"],
            run["min_dep_latency"],
            certified=profile.get("capacity_upper_bound") is True
            and run.get("demand_lower_bound") is True,
            scope=profile["scope"],
            calibration=profile["receipt"],
        )
    if "programs" in run:
        result["duration"] = scoreboard(
            run["programs"],
            profile["issue_limits"],
            profile["queue_limits"],
            schedulers=profile.get("schedulers", 1),
            calibration=profile["receipt"],
        )
        error = profile.get("duration_error_cycles")
        if error is not None and result["duration"]["value"] is not None:
            _nonnegative(error)
            value = result["duration"]["value"]
            if value > error:
                result["duration"]["interval"] = [value - error, value + error]
    for key in ("counters", "axes_reference"):
        if key in run:
            result[key] = run[key]
    return result


def predict(inventory, resources=None, calibration=None):
    """Key runs by PTX digest; multiple launch regimes can share the same dump."""
    resources, calibration = resources or {}, calibration or {}
    results = []
    for row in inventory["rows"]:
        runs = resources.get(row["sha256"])
        runs = (runs if isinstance(runs, list) else [runs]) or [None]
        results.extend(_predict_run(row, run, calibration) for run in runs)
    return {
        "schema": "ptx-prediction-v1",
        "rows": results,
        "coverage_gaps": inventory["coverage_gaps"],
    }
