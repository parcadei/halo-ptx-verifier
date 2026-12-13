# SPDX-License-Identifier: Apache-2.0
"""Find policy aliases and prove which single probe can separate them."""

from collections.abc import Callable
from dataclasses import dataclass

import z3

from ._smt import witness


@dataclass(frozen=True)
class _Probe:
    cost: int
    fields: dict[str, z3.ArithRef]


@dataclass(frozen=True)
class _State:
    fields: dict[str, z3.ArithRef]
    domain: tuple[z3.BoolRef, ...]
    observation: dict[str, z3.ArithRef]
    policy: z3.BoolRef
    probes: dict[str, _Probe]


def _equal(left, right):
    return z3.And(*(value == right[key] for key, value in left.items()))


def _refine(make_state: Callable[[str], _State], decisions: tuple[str, str]) -> dict:
    x, y = make_state("x"), make_state("y")
    alias = (
        *x.domain,
        *y.domain,
        _equal(x.observation, y.observation),
        x.policy != y.policy,
    )
    readings = {
        "observation": x.observation,
        "x": x.fields,
        "y": y.fields,
        **{
            f"{side}.{name}": probe.fields
            for side, state in (("x", x), ("y", y))
            for name, probe in state.probes.items()
        },
    }
    values = {
        f"{group}.{key}": value
        for group, fields in readings.items()
        for key, value in fields.items()
    }

    def search(*extra):
        return witness([*alias, *extra], **values)

    # Orient the displayed witness only; refinement checks the full pair space.
    model = search(x.policy)
    if model is None:
        raise ValueError("expected an alias under the naive observer")

    def read(group, pair=model):
        return {key: pair[f"{group}.{key}"] for key in readings[group]}

    catalog = sorted((probe.cost, name) for name, probe in x.probes.items())
    counterexamples = [model]
    checks = []
    for cost, name in catalog:
        remaining = next(
            (
                pair
                for pair in counterexamples
                if read(f"x.{name}", pair) == read(f"y.{name}", pair)
            ),
            None,
        )
        if remaining is None:
            remaining = search(_equal(x.probes[name].fields, y.probes[name].fields))
            if remaining is not None:
                counterexamples.append(remaining)
        status = "unsat" if remaining is None else "sat"
        checks.append({"name": name, "cost": cost, "status": status})
        if remaining is None:
            return {
                "alias": {
                    "status": "sat",
                    "observation": read("observation"),
                    "x": {**read("x"), "policy": decisions[0]},
                    "y": {**read("y"), "policy": decisions[1]},
                },
                "catalog": [{"name": key, "cost": price} for price, key in catalog],
                "refinement_checks": checks,
                "probe": {
                    "name": name,
                    "cost": cost,
                    "x": read(f"x.{name}"),
                    "y": read(f"y.{name}"),
                },
                "post_refinement": {"status": status, "witness": None},
            }
    raise ValueError("no catalog probe separates the policy in this universe")


def _gradient(side):
    d, e, expert = z3.Ints(f"{side}_d {side}_e {side}_expert_bucket")
    fields = {"d": d, "e": e, "expert_bucket": expert}
    dense_update = z3.If(expert == 0, e, d)
    observation = {"l2_squared": d * d + e * e}
    return _State(
        fields,
        (
            d >= -4,
            d <= 4,
            d != 0,
            e >= -4,
            e <= 4,
            e != 0,
            expert >= 0,
            expert <= 1,
            dense_update > 0,
        ),
        observation,
        z3.And(d > 0, e > 0),
        {
            "owner_only": _Probe(1, {"expert_bucket": expert}),
            "owned_bucket_directions": _Probe(
                2,
                {
                    "expert_bucket": expert,
                    "d_direction": z3.If(d > 0, 1, -1),
                    "e_direction": z3.If(e > 0, 1, -1),
                },
            ),
            "full_gradient": _Probe(3, fields),
        },
    )


def _schedule(side):
    p1_ticks, p2_ticks, c = z3.Ints(f"{side}_p1_ticks {side}_p2_ticks {side}_c")
    p1, p2 = 5 * p1_ticks, 5 * p2_ticks
    fields = {"p1_ms": p1, "p2_ms": p2, "consumer_ms": c}
    makespan = z3.If(p1 >= p2, p1, p2) + c
    delayed = z3.If(p1 + 5 >= p2, p1 + 5, p2) + c
    delta = delayed - makespan
    return _State(
        fields,
        (p1_ticks >= 1, p1_ticks <= 4, p2_ticks >= 1, p2_ticks <= 4, c >= 1, c <= 20),
        {"total_self_ms": p1 + p2 + c, "makespan_ms": makespan},
        delta == 5,
        {
            "consumer_duration": _Probe(1, {"consumer_ms": c}),
            "causal_delay_p1_5ms": _Probe(2, {"makespan_shift_ms": delta}),
            "full_schedule": _Probe(3, fields),
        },
    )


def _stores(side):
    # The executions share an allocation; addresses are byte offsets from its base.
    extent = z3.Int("extent_bytes")
    addr0, val0, addr1, val1 = z3.Ints(f"{side}_a0 {side}_v0 {side}_a1 {side}_v1")
    fields = {
        "extent_bytes": extent,
        "addr0": addr0,
        "val0": val0,
        "addr1": addr1,
        "val1": val1,
    }
    return _State(
        fields,
        (
            extent >= 3,
            extent <= 15,
            extent % 2 == 1,
            addr0 >= 0,
            addr1 > addr0,
            addr1 <= extent,
            val0 >= 0,
            val0 <= 255,
            val1 >= 0,
            val1 <= 255,
        ),
        {"addr0": addr0, "val0": val0},
        z3.And(addr0 >= 0, addr0 < extent, addr1 >= 0, addr1 < extent),
        {
            "second_store_value": _Probe(1, {"val1": val1}),
            "whole_footprint_bounds": _Probe(
                2,
                {
                    "start_byte": addr0,
                    "end_byte_exclusive": addr1 + 1,
                    "extent_bytes": extent,
                },
            ),
            "full_store_trace": _Probe(3, fields),
        },
    )


def run_showcase() -> dict:
    """Replay all three finite universes using the shared 512 MB / 2 s SMT limits."""
    cases = (
        (
            "equal_norm_different_update",
            _gradient,
            ("accept", "reject"),
            (
                "Nonzero integer slots d and e in [-4, 4]; the dense slot stays positive. "
                "Either slot can own the expert update. The reference direction is (+1, +1)."
            ),
        ),
        (
            "equal_top30_different_critical_path",
            _schedule,
            ("critical", "slack"),
            (
                "Two parallel producers take 5, 10, 15 or 20 ms. A consumer takes 1–20 ms "
                "and waits for both. Only total self-time and makespan are observed initially."
            ),
        ),
        (
            "equal_first_store_broken_second_store",
            _stores,
            ("accept", "reject"),
            (
                "Two one-byte stores in increasing address order share an odd extent of 3–15 bytes. "
                "The last store may hit the first byte past the end."
            ),
        ),
    )
    return {
        "solver": {"memory_max_size": 512, "timeout": 2000},
        "cases": {
            name: {"universe": universe, **_refine(state, decisions)}
            for name, state, decisions, universe in cases
        },
    }
