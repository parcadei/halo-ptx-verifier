"""Bounded DeepEP trace checks for rank 0 sending to rank 1 on one slot.

Run with `python -m halo_verifier.deepep_checker` to regenerate the audit.
"""

import json
import re
import subprocess
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import z3

from ._smt import witness

MISSING_SIGNAL = "DEEPEP_MISSING_SIGNAL"
EARLY_REUSE = "DEEPEP_EARLY_SLOT_REUSE"
SPLIT_REFUSAL = "DEEPEP_SPLIT_BRAIN_CAPACITY_REFUSAL"
TOKEN_MISMATCH = "DEEPEP_TOKEN_CONSERVATION_MISMATCH"
CHECKS = (MISSING_SIGNAL, EARLY_REUSE, SPLIT_REFUSAL, TOKEN_MISMATCH)

ABSENT = -1  # Missing event or padding, depending on the field.
LAST_TICK = 23
ROOT = Path(__file__).resolve().parents[2]
TOOLCHAIN = "leanprover/lean4:v4.34.0"
THEOREMS = {
    "max_neg_consensus_iff_all_equal",
    "coordinated_refusal_no_hang",
    "no_read_before_publish",
    "no_overwrite_before_retire",
    "reservation_within_capacity",
    "token_conservation",
    "local_flush_insufficient",
}

IntTerm = int | z3.ArithRef


@dataclass(frozen=True)
class Route:
    token: int
    expert: int
    weight: int


# Two weighted expert routes for one token, followed by explicit padding.
EXAMPLE_ROUTES = (Route(0, 0, 2), Route(0, 1, 3), None)


@dataclass(frozen=True)
class Transfer:
    reserve: IntTerm
    publish: IntTerm
    local_flush: IntTerm
    signal: IntTerm
    acquire: IntTerm
    read: IntTerm
    combine: IntTerm
    retire: IntTerm

    @classmethod
    def symbolic(cls, generation):
        return cls(*(z3.Int(f"g{generation}_{field.name}") for field in fields(cls)))


@dataclass(frozen=True)
class Batch:
    # The dispatch handle maps each non-padding wire position to its weighted route.
    dispatched: tuple[Route | None, ...]
    received: tuple[IntTerm, ...]
    recombined: tuple[IntTerm, ...]


@dataclass(frozen=True)
class Trace:
    capacity_ok: tuple[IntTerm, IntTerm]
    vote: tuple[IntTerm, IntTerm]
    enter: tuple[IntTerm, IntTerm]
    transfers: tuple[Transfer, Transfer]
    batches: tuple[Batch, Batch]


def before(first: IntTerm, second: IntTerm) -> z3.BoolRef:
    return z3.And(first >= 0, first < second)


def _route_mismatch(dispatched, actual):
    expected = [index for index, route in enumerate(dispatched) if route is not None]
    valid_count = z3.Sum([z3.If(item >= 0, 1, 0) for item in actual])
    return z3.Or(
        valid_count != len(expected),
        *(
            z3.Sum([z3.If(item == index, 1, 0) for item in actual]) != 1
            for index in expected
        ),
    )


def check_trace(trace: Trace, *constraints):
    """Return each violation's witness, or None only when UNSAT.

    Supplied constraints describe the implementation/schedule under test. An
    infeasible schedule is rejected rather than reported as safe. Times are
    logical ticks; unrelated events may share a tick.
    """
    if (
        any(len(pair) != 2 for pair in (trace.capacity_ok, trace.vote, trace.enter))
        or len(trace.transfers) != 2
        or len(trace.batches) != 2
    ):
        raise ValueError("expected two ranks and two generations of one slot")

    times = {}
    values = {}
    base = list(constraints)
    for rank, (capacity, vote, enter) in enumerate(
        zip(trace.capacity_ok, trace.vote, trace.enter)
    ):
        times.update({f"r{rank}_vote": vote, f"r{rank}_enter": enter})
        values[f"r{rank}_capacity_ok"] = capacity
        base.extend((z3.Or(capacity == 0, capacity == 1), vote >= 0))
        base.append(z3.Implies(enter >= 0, before(vote, enter)))

    # The bounded model treats all vote attempts as completed. It checks a
    # skipped dispatch, not failure to reach the pre-dispatch vote itself.
    missing = []
    mismatches = []
    for gen, (transfer, batch) in enumerate(zip(trace.transfers, trace.batches)):
        times.update(
            {
                f"g{gen}_{field.name}": getattr(transfer, field.name)
                for field in fields(transfer)
            }
        )
        for parent, child in (
            (trace.enter[0], transfer.reserve),
            (transfer.reserve, transfer.publish),
            (transfer.reserve, transfer.local_flush),
            (transfer.reserve, transfer.signal),
            (trace.enter[1], transfer.read),
            (transfer.read, transfer.combine),
            (transfer.combine, transfer.retire),
        ):
            base.append(z3.Implies(child >= 0, before(parent, child)))

        missing.append(
            z3.And(
                transfer.read >= 0,
                z3.Not(
                    z3.And(
                        before(transfer.publish, transfer.signal),
                        before(transfer.signal, transfer.acquire),
                        before(transfer.acquire, transfer.read),
                    )
                ),
            )
        )
        for label, items, ready in (
            ("received", batch.received, transfer.read),
            ("recombined", batch.recombined, transfer.combine),
        ):
            for index, item in enumerate(items):
                base.append(item >= ABSENT)
                values[f"g{gen}_{label}_{index}"] = item
            mismatches.append(
                z3.And(ready >= 0, _route_mismatch(batch.dispatched, items))
            )

    first, second = trace.transfers
    base.append(z3.Implies(second.reserve >= 0, before(first.reserve, second.reserve)))
    base.extend(z3.And(t >= ABSENT, t <= LAST_TICK) for t in times.values())
    values.update(times)
    if witness(base) is None:
        raise ValueError("infeasible DeepEP trace constraints")

    violations = {
        MISSING_SIGNAL: z3.Or(*missing),
        EARLY_REUSE: z3.And(
            second.reserve >= 0, z3.Not(before(first.retire, second.reserve))
        ),
        SPLIT_REFUSAL: z3.Xor(trace.enter[0] >= 0, trace.enter[1] >= 0),
        TOKEN_MISMATCH: z3.Or(*mismatches),
    }
    return {
        check: witness([*base, violation], **values)
        for check, violation in violations.items()
    }


def example_trace(fault=None, *, refuse=False):
    """Symbolic schedules for one deliberate mutation, or the synchronized baseline."""
    if fault not in (None, *CHECKS) or (refuse and fault is not None):
        raise ValueError("expected one known fault or the coordinated refusal baseline")

    capacity = z3.Ints("capacity0 capacity1")
    vote = z3.Ints("vote0 vote1")
    enter = z3.Ints("enter0 enter1")
    first, second = Transfer.symbolic(0), Transfer.symbolic(1)
    received = z3.Ints("wire0 wire1 pad")
    recombined = z3.Ints("output0 output1")
    # The second generation has no valid routes. Rank 1 only receives.
    trace = Trace(
        tuple(capacity),
        tuple(vote),
        tuple(enter),
        (first, second),
        (Batch(EXAMPLE_ROUTES, tuple(received), tuple(recombined)), Batch((), (), ())),
    )

    both_fit = z3.And(*(value == 1 for value in capacity))
    capacity_failure = refuse or fault == SPLIT_REFUSAL
    rules = [capacity[0] == 1, capacity[1] == (0 if capacity_failure else 1)]
    for rank in range(2):
        if fault == SPLIT_REFUSAL:
            rules.append((enter[rank] >= 0) == (capacity[rank] == 1))
        else:
            rules.append((enter[rank] >= 0) == both_fit)
            rules.append(
                z3.Implies(enter[rank] >= 0, before(vote[1 - rank], enter[rank]))
            )

    if capacity_failure:
        rules.extend(
            getattr(transfer, field.name) == ABSENT
            for transfer in trace.transfers
            for field in fields(transfer)
        )
        rules.extend(item == ABSENT for item in (*received, *recombined))
        return trace, rules

    for transfer in trace.transfers:
        rules.extend((transfer.reserve >= 0, transfer.retire >= 0))
        if fault == MISSING_SIGNAL and transfer is first:
            rules.extend(
                (
                    transfer.signal == ABSENT,
                    transfer.acquire == ABSENT,
                    before(transfer.local_flush, transfer.read),
                    before(transfer.read, transfer.publish),
                )
            )
        else:
            rules.extend(
                (
                    before(transfer.publish, transfer.signal),
                    before(transfer.signal, transfer.acquire),
                    before(transfer.acquire, transfer.read),
                    transfer.local_flush == ABSENT,
                )
            )
    if fault == EARLY_REUSE:
        rules.append(before(second.publish, first.read))
    else:
        rules.append(before(first.retire, second.reserve))

    # Allow either wire order. The inverse must consume each handle entry once.
    rules.extend(
        (
            z3.Or(received[0] == 0, received[0] == 1),
            z3.Or(received[1] == 0, received[1] == 1),
            z3.Distinct(*received),
            received[2] == ABSENT,
        )
    )
    if fault == TOKEN_MISMATCH:
        rules.extend(item == received[0] for item in recombined)
    else:
        rules.extend(
            z3.Or(item == received[0], item == received[1]) for item in recombined
        )
        rules.append(z3.Distinct(*recombined))
    return trace, rules


def audit_lean(package: Path):
    if (package / "lean-toolchain").read_text().strip() != TOOLCHAIN:
        raise RuntimeError(f"expected {TOOLCHAIN}")
    build = subprocess.run(
        ["lake", "build"],
        cwd=package,
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )
    audit = subprocess.run(
        ["lake", "env", "lean", "Audit.lean"],
        cwd=package,
        check=True,
        capture_output=True,
        text=True,
        timeout=30,
    )

    dependencies = {}
    for line in audit.stdout.splitlines():
        match = re.fullmatch(
            r"'DeepEP\.(\w+)' (?:depends on axioms: \[([^\]]*)\]|does not depend on any axioms)",
            line,
        )
        if match is None or match[1] in dependencies:
            raise RuntimeError(f"unexpected axiom audit output: {line}")
        dependencies[match[1]] = match[2].split(", ") if match[2] else []

    if dependencies.keys() != THEOREMS:
        raise RuntimeError(f"incomplete axiom audit: {dependencies.keys()}")
    allowed = {"propext", "Quot.sound", "Classical.choice"}
    unexpected = {name for axioms in dependencies.values() for name in axioms} - allowed
    if unexpected:
        raise RuntimeError(f"unexpected Lean axioms: {sorted(unexpected)}")
    return {
        "toolchain": TOOLCHAIN,
        "build": build.stdout.strip(),
        "sorry_ax": 0,
        "custom_axioms": 0,
        "axioms_by_theorem": dependencies,
    }


def write_audit(root=ROOT):
    lean = audit_lean(root / "deepep_lean")
    scenarios = {}
    for fault, refuse in [
        (None, False),
        (None, True),
        *((code, False) for code in CHECKS),
    ]:
        name = fault or ("coordinated_refusal" if refuse else "synchronized")
        trace, rules = example_trace(fault, refuse=refuse)
        results = check_trace(trace, *rules)
        found = {code for code, model in results.items() if model is not None}
        if found != ({fault} if fault else set()):
            raise RuntimeError(f"unexpected trace results for {name}: {sorted(found)}")
        scenarios[name] = {
            code: {"status": "sat", "witness": model}
            if model is not None
            else {"status": "unsat"}
            for code, model in results.items()
        }

    report = {
        "lean": lean,
        "model": {
            "sender": 0,
            "receiver": 1,
            "slot": 0,
            "generations": [0, 1],
            "ticks": [0, LAST_TICK],
            "absent_event_or_padding": ABSENT,
            "handle_by_wire_position": [
                asdict(route) if route is not None else None for route in EXAMPLE_ROUTES
            ],
        },
        "scenarios": scenarios,
    }
    destination = root / "reports"
    (destination / "deepep_transport_audit.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )

    lines = [
        "# DeepEP transport audit",
        "",
        f"`lake build` passed with `{lean['toolchain']}`. The `#print axioms`",
        "results contain no `sorryAx` or custom axioms.",
        "",
        "| Lean theorem | Axioms |",
        "| --- | --- |",
    ]
    lines.extend(
        f"| `{name}` | {', '.join(axioms) or 'None'} |"
        for name, axioms in lean["axioms_by_theorem"].items()
    )
    lines.extend(
        (
            "",
            "## Bounded Z3 checks",
            "",
            "Rank 0 sends to rank 1 on slot 0 for generations 0 and 1. Ticks range from 0 to",
            f"{LAST_TICK}; a value of -1 marks a missing event or padding. SAT means a concrete",
            "violation exists. UNSAT rules out the violation within this scenario's constraints.",
            "",
            "| Scenario | Missing signal | Early reuse | Split refusal | Token mismatch |",
            "| --- | --- | --- | --- | --- |",
        )
    )
    for name, results in scenarios.items():
        statuses = " | ".join(results[code]["status"].upper() for code in CHECKS)
        lines.append(f"| `{name}` | {statuses} |")
    lines.extend(
        (
            "",
            "Concrete event times and handle indices are in the [JSON audit](deepep_transport_audit.json).",
            "The generation-0 batch routes one weighted token to two experts and includes padding.",
            "Generation 1 has no valid tokens. The token mutation duplicates one inverse handle",
            "entry and drops the other without changing the count.",
            "",
            "## Scope",
            "",
            "The model targets DeepEP revision `af9a040` and NCCL `2.31.2` as API references.",
            "An acquire must match the signal for this payload and generation. An attached GIN",
            "signal covers its put; the model does not assume that it covers unrelated puts.",
            "A local put flush only establishes local consumption, not remote completion",
            "([NCCL 2.31.2 GIN API](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2312/user-guide/docs/api/device_gin.html)).",
            "",
            "The Lean transport assumes that each backend implements the modeled ordering edge",
            "and delivers each valid wire entry once. The collective assumes a known roster and",
            "a completed pre-dispatch vote. Neither proof establishes process-failure tolerance,",
            "backend progress, PTX scope/proxy correctness, or behavior on physical GPUs.",
            "",
        )
    )
    (destination / "deepep_transport_audit.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    return report


if __name__ == "__main__":
    write_audit()
