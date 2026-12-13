# SPDX-License-Identifier: Apache-2.0
"""Bounded exact saturation, separate numeric refinement and replayable receipts."""

import json
import re
import struct
from dataclasses import asdict, dataclass
from fractions import Fraction
from hashlib import sha256
from itertools import islice, product
from math import gcd

import z3

from .cegis_synth import _query
from .pckr import _canonical, _manifest
from .perf_inventory import metric, scan_sites

RULES = frozenset({"vectorize", "divide", "conversion"})
_F32_NORMAL = Fraction(2) ** -126
_F32_MAX = Fraction(2) ** 128 - Fraction(2) ** 104
_UNIT = Fraction(2) ** -24


@dataclass(frozen=True)
class VectorPlan:
    width: int
    element_bytes: int = 2
    lane_order: tuple[int, ...] = ()
    alignment: int | None = None
    mask: str = "lt"
    stride: int | None = None


def prove_vector(plan, *, max_extent=4096):
    """Check a two-buffer map with unchanged, lane-local, bit-deterministic element math."""
    width, size = plan.width, plan.element_bytes
    if (
        width not in (2, 4)
        or size not in (2, 4)
        or type(max_extent) is not int
        or not width < max_extent <= 2**31 - 1
    ):
        raise ValueError("unsupported vector width, element size or extent bound")
    order = plan.lane_order or tuple(range(width))
    alignment = plan.alignment if plan.alignment is not None else size * width
    stride = plan.stride if plan.stride is not None else width
    if (
        len(order) != width
        or any(type(i) is not int or not 0 <= i < width for i in order)
        or alignment not in (size, size * width)
        or type(stride) is not int
        or not 1 <= stride <= width
        or plan.mask not in {"lt", "le", "unmasked"}
    ):
        raise ValueError("unsupported vector plan")

    n, x, y, group, j = z3.Ints("extent input_base output_base group component")
    address_limit = 2**64
    domain = [
        n > 0,
        n <= max_extent,
        x > 0,
        y > 0,
        x % size == 0,
        y % size == 0,
        x + size * n <= address_limit,
        y + size * n <= address_limit,
        z3.Or(x + size * n <= y, y + size * n <= x),
        group >= 0,
        group * width < n,
        j >= 0,
        j < width,
    ]
    i = group * width + j
    offset = group * stride
    full = z3.And(x % alignment == 0, y % alignment == 0, group * width + width <= n)
    active_scalar = {"lt": i < n, "le": i <= n, "unmasked": z3.BoolVal(True)}[plan.mask]
    active = z3.Or(full, active_scalar)
    lane = j
    for index, source in reversed(list(enumerate(order))):
        lane = z3.If(j == index, source, lane)
    read_index = z3.If(full, offset + lane, i)
    write_index = z3.If(full, offset + j, i)

    def query(*constraints):
        return _query(
            [*domain, *constraints],
            extent=n,
            input_base=x,
            output_base=y,
            group=group,
            component=j,
            scalar_index=i,
            read_index=read_index,
            write_index=write_index,
        )

    arms = {
        "aligned_interior": query(full),
        "odd_tail": query(z3.Not(full), group * width + width > n, i >= n),
        "misaligned_fallback": query(
            z3.Not(full),
            group * width + width <= n,
            z3.Or(x % (width * size) != 0, y % (width * size) != 0),
        ),
    }
    # Feasibility receipts do not depend on the solver's choice of SAT model.
    arms = {
        name: {key: value for key, value in result.items() if key != "counterexample"}
        for name, result in arms.items()
    }
    if any(result["status"] != "sat" for result in arms.values()):
        inconclusive = next(
            (r for r in arms.values() if r["status"] == "unknown"), None
        )
        if inconclusive:
            return metric("unknown", reason=inconclusive.get("reason"), arms=arms)
        if arms["misaligned_fallback"]["status"] != "sat":
            invalid = query(
                full,
                z3.Or(
                    (x + offset * size) % (width * size) != 0,
                    (y + offset * size) % (width * size) != 0,
                ),
            )
            if invalid["status"] == "sat":
                return metric(
                    "exact_under",
                    "sat",
                    violation="alignment",
                    checks={"alignment": invalid},
                    arms=arms,
                )
        return metric("unknown", reason="guard or fallback is vacuous", arms=arms)

    other_group, other_lane = z3.Ints("other_group other_component")
    index = z3.Int("observed_index")
    owner = index / width
    owner_lane = index % width
    other_active, other_index = (
        z3.substitute(term, (group, other_group), (j, other_lane))
        for term in (active, write_index)
    )
    owner_active, owner_index = (
        z3.substitute(term, (group, owner), (j, owner_lane))
        for term in (active, write_index)
    )
    checks = {
        "mask_and_default": query(active != (i < n)),
        "alignment": query(
            full,
            z3.Or(
                (x + size * offset) % (size * width) != 0,
                (y + size * offset) % (size * width) != 0,
            ),
        ),
        "bounds_and_no_wrap": query(
            active,
            z3.Or(read_index < 0, read_index >= n, write_index < 0, write_index >= n),
        ),
        "byte_lane_and_writer_correspondence": query(
            active, z3.Or(read_index != i, write_index != i)
        ),
        "one_writer": _query(
            [
                *domain,
                active,
                other_active,
                other_group >= 0,
                other_group * width < n,
                other_lane >= 0,
                other_lane < width,
                write_index == other_index,
                z3.Or(group != other_group, j != other_lane),
            ],
            extent=n,
            input_base=x,
            output_base=y,
            group=group,
            component=j,
            other_group=other_group,
            other_component=other_lane,
            write_index=write_index,
        ),
        "coverage": _query(
            [
                *domain,
                index >= 0,
                index < n,
                z3.Or(z3.Not(owner_active), owner_index != index),
            ],
            extent=n,
            input_base=x,
            output_base=y,
            index=index,
        ),
    }
    status = (
        "sat"
        if any(item["status"] == "sat" for item in checks.values())
        else (
            "unknown"
            if any(item["status"] == "unknown" for item in checks.values())
            else "unsat"
        )
    )
    return metric(
        "unknown" if status == "unknown" else "exact_under",
        status,
        checks=checks,
        arms=arms,
        assumptions=[
            f"extent 1..{max_extent}; both allocations contain extent times element width bytes",
            "disjoint allocations; natural scalar alignment; independent groups",
            "whole-array group ownership by quotient and remainder",
            "ordinary input reads/output writes; no volatile, atomic, alias or cross-element effects",
            "identical per-element bit computation and inactive output unchanged",
        ],
    )


@dataclass(frozen=True)
class Facts:
    # Facts are premises, or derived from already equivalent expressions.
    low: Fraction | None = None
    high: Fraction | None = None
    constant: Fraction | None = None
    alignment: int = 1

    def __post_init__(self):
        if (
            (self.low is None) != (self.high is None)
            or (self.low is not None and self.low > self.high)
            or self.alignment <= 0
        ):
            raise ValueError("invalid e-class facts")
        if (
            self.constant is not None
            and self.low is not None
            and not self.low <= self.constant <= self.high
        ):
            raise ValueError("constant outside e-class range")

    def merge(self, other):
        lows = [value for value in (self.low, other.low) if value is not None]
        highs = [value for value in (self.high, other.high) if value is not None]
        if (
            self.constant is not None
            and other.constant is not None
            and self.constant != other.constant
        ):
            raise ValueError("conflicting e-class constants")
        return Facts(
            max(lows, default=None),
            min(highs, default=None),
            self.constant if self.constant is not None else other.constant,
            self.alignment * other.alignment // gcd(self.alignment, other.alignment),
        )


@dataclass(frozen=True)
class Node:
    op: str
    dtype: str
    children: tuple[int, ...] = ()
    data: str | VectorPlan | None = None


_COST_FIELDS = (
    "traffic",
    "critical_path",
    "peak_liveness",
    "launch_edges",
    "spill_risk",
    "error",
)
_COSTS = {
    "input": (0, 0, 0, 0, 0),
    "constant": (0, 0, 0, 0, 0),
    "scalar_map": (1, 4, 1, 0, 0),
    "vector_map": (1, 1, 3, 0, 1),
    "div.rn.f32": (0, 8, 1, 0, 0),
    "div.full.f32": (0, 8, 1, 0, 0),
    "mul.rn.f32": (0, 1, 1, 0, 0),
    "cvt": (0, 1, 1, 0, 0),
}


def _frontier(options, k):
    unique = sorted(set(options), key=lambda item: (item[0], item[1]))
    frontier = []
    for cost, recipe in unique:
        if not any(
            other != cost and all(a <= b for a, b in zip(other, cost, strict=True))
            for other, _ in unique
        ):
            frontier.append((cost, recipe))
    return frontier[:k]


class EGraph:
    """Small hash-consed congruence closure; only checked rules call exact union."""

    def __init__(self, budget=32):
        if type(budget) is not int or not 0 <= budget <= 256:
            raise ValueError("rewrite budget must be between 0 and 256")
        self.budget = budget
        self.parent = []
        self.nodes = []
        self.facts = []
        self.index = {}
        self.explanations = []
        self.refinements = []
        self.rejections = []

    def find(self, key):
        while key != self.parent[key]:
            self.parent[key] = self.parent[self.parent[key]]
            key = self.parent[key]
        return key

    def _canonical(self, node):
        return Node(
            node.op,
            node.dtype,
            tuple(self.find(child) for child in node.children),
            node.data,
        )

    def _validate(self, node):
        if node.op not in _COSTS or not node.dtype:
            raise ValueError("unknown typed operation")
        child_types = tuple(
            self.nodes[self.find(child)].dtype for child in node.children
        )
        if node.op in {"input", "constant"} and not child_types:
            return
        if (
            node.op == "cvt"
            and len(child_types) == 1
            and {node.dtype, *child_types} <= {"bf16", "f32"}
        ):
            return
        if (
            node.op in {"div.rn.f32", "div.full.f32", "mul.rn.f32"}
            and node.dtype == "f32"
            and child_types == ("f32", "f32")
        ):
            return
        if (
            node.op in {"scalar_map", "vector_map"}
            and node.dtype == "bf16[]"
            and not child_types
        ):
            return
        raise ValueError("unsupported SSA typing")

    def add(self, node, facts=Facts()):
        self._validate(node)
        node = self._canonical(node)
        if node.op == "constant":
            value = Fraction(node.data)
            facts = facts.merge(Facts(value, value, value))
        if node in self.index:
            root = self.find(self.index[node])
            self.facts[root] = self.facts[root].merge(facts)
            return root
        if len(self.nodes) >= 512:
            raise ValueError("e-graph node budget exceeded")
        key = len(self.nodes)
        self.nodes.append(node)
        self.facts.append(facts)
        self.parent.append(key)
        self.index[node] = key
        return key

    def _merge(self, left, right, reason):
        first, second = sorted((self.find(left), self.find(right)))
        if self.nodes[first].dtype != self.nodes[second].dtype:
            raise ValueError("cannot merge different observation types")
        if first == second:
            return False
        self.facts[first] = self.facts[first].merge(self.facts[second])
        self.parent[second] = first
        self.explanations.append({"left": left, "right": right, **reason})
        return True

    def _rebuild(self):
        changed = True
        while changed:
            changed = False
            self.index = {}
            for key, node in enumerate(self.nodes):
                canonical = self._canonical(node)
                if canonical in self.index:
                    changed |= self._merge(
                        self.index[canonical], key, {"rule": "congruence"}
                    )
                else:
                    self.index[canonical] = key

    def saturate(self, *, rules=RULES, max_extent=4096, tolerance=None):
        attempted = set()
        remaining = self.budget
        while remaining:
            queue = []
            for key, node in enumerate(self.nodes):
                proposals = self._proposals(node, rules)
                queue.extend(
                    (key, rule, data)
                    for rule, data in proposals
                    if (key, rule, data) not in attempted
                )
            if not queue:
                break
            for key, rule, data in islice(queue, remaining):
                attempted.add((key, rule, data))
                remaining -= 1
                node = self.nodes[key]
                if rule == "vectorize":
                    proof = prove_vector(data, max_extent=max_extent)
                    replacement = Node("vector_map", node.dtype, data=data)
                elif rule == "divide":
                    numerator, denominator = (
                        self.facts[self.find(child)] for child in node.children
                    )
                    proof = divide_proof(
                        node.op, numerator, denominator.constant, tolerance=tolerance
                    )
                    if proof["tag"] in {"exact_under", "bounded"}:
                        reciprocal = self.add(
                            Node("constant", "f32", data=proof["reciprocal"])
                        )
                        replacement = Node(
                            "mul.rn.f32", "f32", (node.children[0], reciprocal)
                        )
                else:
                    replacement = self.nodes[data]
                    bits = z3.BitVec("bf16_bits", 16)
                    bf16 = z3.FPSort(8, 8)
                    source = z3.fpBVToFP(bits, bf16)
                    wide = z3.fpToFP(z3.RNE(), source, z3.Float32())
                    narrow = z3.fpToFP(z3.RNE(), wide, bf16)
                    checked = _query(
                        [
                            z3.Or(z3.fpIsNormal(source), z3.fpIsZero(source)),
                            z3.fpToIEEEBV(narrow) != bits,
                        ],
                        bits=bits,
                    )
                    proof = metric(
                        "exact_under" if checked["status"] == "unsat" else "unknown",
                        checked["status"],
                        solver=checked,
                        assumptions="BF16 signed zero or finite normal; RN, no FTZ; compare bit patterns",
                    )
                if proof["tag"] == "exact_under" and proof["value"] == "unsat":
                    other = self.add(replacement)
                    self._merge(key, other, {"rule": rule, "proof": proof})
                    self._rebuild()
                elif proof["tag"] == "bounded":
                    self.refinements.append(
                        {"from": key, "to": self.add(replacement), "proof": proof}
                    )
                else:
                    self.rejections.append({"node": key, "rule": rule, "proof": proof})
        return {
            "attempted": len(attempted),
            "budget": self.budget,
            "exhausted": remaining == 0,
        }

    def _proposals(self, node, rules):
        if node.op == "scalar_map" and "vectorize" in rules:
            return [("vectorize", VectorPlan(width)) for width in (2, 4)]
        if node.op in {"div.full.f32", "div.rn.f32"} and "divide" in rules:
            return [("divide", None)]
        if (
            node.op != "cvt"
            or node.dtype != "bf16"
            or node.data != "rn"
            or "conversion" not in rules
        ):
            return []
        source = self.find(node.children[0])
        for key, inner in enumerate(self.nodes):
            if (
                self.find(key) == source
                and inner.op == "cvt"
                and inner.dtype == "f32"
                and inner.data == "rn"
            ):
                original = self.find(inner.children[0])
                facts = self.facts[original]
                if (
                    self.nodes[original].dtype == "bf16"
                    and facts.low is not None
                    and (
                        0 < facts.low <= facts.high <= _F32_MAX
                        and facts.low >= _F32_NORMAL
                        or -_F32_MAX <= facts.low <= facts.high <= -_F32_NORMAL
                        or facts.low == facts.high == 0
                    )
                ):
                    return [("conversion", original)]
        return []

    def extract(self, root, *, top_k=4):
        """Bounded Pareto extraction. Cyclic e-classes need a finite seed."""
        if type(top_k) is not int or not 1 <= top_k <= 16:
            raise ValueError("top_k must be between 1 and 16")
        choices = {}
        for _ in range(len(self.nodes)):
            options = {}
            for key, node in enumerate(self.nodes):
                children = [
                    choices.get(self.find(child), ()) for child in node.children
                ]
                base = _COSTS[node.op]
                if node.op == "vector_map" and node.data.width == 2:
                    base = (1, 2, 2, 0, 0)
                for combo in islice(product(*children), 4 * top_k):
                    costs = [item[0] for item in combo]
                    cost = (
                        base[0] + sum(c[0] for c in costs),
                        base[1] + max((c[1] for c in costs), default=0),
                        max(base[2], *(c[2] + i for i, c in enumerate(costs)))
                        if costs
                        else base[2],
                        base[3] + sum(c[3] for c in costs),
                        base[4] + sum(c[4] for c in costs),
                        Fraction(0),
                    )
                    recipe = _canonical(
                        {
                            "op": node.op,
                            "dtype": node.dtype,
                            "data": asdict(node.data)
                            if isinstance(node.data, VectorPlan)
                            else node.data,
                            "inputs": [item[1].decode() for item in combo],
                        }
                    )
                    options.setdefault(self.find(key), []).append((cost, recipe))
            updated = {
                key: _frontier(candidates, top_k) for key, candidates in options.items()
            }
            if updated == choices:
                break
            choices = updated
        return choices.get(self.find(root), [])


def divide_proof(op, numerator, denominator, *, tolerance=None):
    """Analytic FP32 envelope checked as rational arithmetic, not a div.full emulation."""
    if (
        op not in {"div.rn.f32", "div.full.f32"}
        or numerator.low is None
        or denominator in (None, 0)
    ):
        return metric(
            "unknown", reason="missing finite numerator range or constant denominator"
        )
    denominator = Fraction(denominator)
    try:
        encoded = struct.unpack("f", struct.pack("f", float(denominator)))[0]
        reciprocal = Fraction(
            struct.unpack("f", struct.pack("f", float(1 / denominator)))[0]
        )
    except (OverflowError, ValueError):
        return metric("unknown", reason="constant or reciprocal is outside FP32 range")
    if encoded != denominator or not _F32_NORMAL <= abs(reciprocal) <= _F32_MAX:
        return metric(
            "unknown",
            reason="denominator is not exact FP32 or reciprocal is not normal",
        )
    low, high = sorted(map(Fraction, (numerator.low, numerator.high)))
    near = min(abs(low), abs(high))
    far = max(abs(low), abs(high))
    min_factor, max_factor = sorted((abs(reciprocal), abs(1 / denominator)))
    if (
        low <= 0 <= high
        or near < _F32_NORMAL
        or near * min_factor < 2 * _F32_NORMAL
        or far * max_factor > _F32_MAX / 2
        or far > _F32_MAX
    ):
        return metric(
            "unknown",
            reason="guard does not exclude signed zero, underflow or overflow",
        )
    x = z3.Real("numerator")
    ideal, candidate = x / str(denominator), x * str(reciprocal)
    domain = [x >= str(low), x <= str(high)]
    if op == "div.rn.f32" and 1 / denominator == reciprocal:
        result = _query([*domain, ideal != candidate], numerator=x)
        if result["status"] != "unsat":
            return metric(
                "unknown",
                reason="could not establish equal exact operands",
                solver=result,
            )
        return metric(
            "exact_under",
            "unsat",
            solver=result,
            reciprocal=str(reciprocal),
            assumptions="finite normal FP32 values in the stated range; identical RN rounding, no FTZ",
        )
    if tolerance is None:
        return metric(
            "unknown",
            reason="local numeric tolerance required; div.full is not IEEE RN",
        )
    tolerance = Fraction(str(tolerance))
    incumbent_round = (
        (8 * _UNIT if op == "div.full.f32" else _UNIT) * far / abs(denominator)
    )
    multiply_round = _UNIT * far * abs(reciprocal)
    max_error = (
        far * abs(1 / denominator - reciprocal) + incumbent_round + multiply_round
    )
    result = _query(
        [
            *domain,
            z3.Or(
                ideal - candidate > str(tolerance - incumbent_round - multiply_round),
                candidate - ideal > str(tolerance - incumbent_round - multiply_round),
            ),
        ],
        numerator=x,
    )
    if result["status"] != "unsat":
        return metric(
            "unknown",
            reason="numeric envelope does not fit the local tolerance",
            solver=result,
        )
    return metric(
        "bounded",
        str(max_error),
        lo="0",
        hi=str(max_error),
        tolerance=str(tolerance),
        solver=result,
        reciprocal=str(reciprocal),
        assumptions="finite normal range, non-FTZ; two ULP envelope for div.full; local output only",
    )


def _trees(graph, root, top_k, error=Fraction(0)):
    results = []
    for cost, recipe in graph.extract(root, top_k=top_k):
        expression = json.loads(recipe)
        candidate = {
            "expression": expression,
            "sha256": sha256(recipe).hexdigest(),
            "cost": metric(
                "estimated",
                dict(zip(_COST_FIELDS, [*cost[:-1], str(error)], strict=True)),
                model="relative slice weights; vector cost assumes a full aligned group",
            ),
        }
        if expression["op"] == "vector_map":
            plan = expression["data"]
            width, size = plan["width"], plan["element_bytes"]
            candidate["lowering"] = {
                "index": f"group * {width}",
                "guard": f"index + {width} <= extent and input_base % {width * size} == 0 and output_base % {width * size} == 0",
                "interior": [
                    f"ld.global.v{width}.b16",
                    "apply unchanged element map componentwise",
                    f"st.global.v{width}.b16",
                ],
                "residue": [
                    "ld.global.b16",
                    "apply unchanged element map",
                    "st.global.b16",
                ],
                "residue_mask": "index + component < extent",
                "inactive": "no read or write",
            }
        results.append(candidate)
    return results


def search_slice(finding, *, rules=RULES, budget=32, top_k=4):
    """Search an explicit slice contract, never infer a numeric domain from static PTX."""
    if not rules <= RULES:
        raise ValueError("unknown rewrite rule")
    graph = EGraph(budget)
    kind = finding["kind"]
    if kind == "vectorize":
        if finding.get("effect") != "disjoint_pointwise_bf16_map":
            raise ValueError(
                "vectorization requires an explicit disjoint pointwise map contract"
            )
        root = graph.add(Node("scalar_map", "bf16[]"))
    elif kind == "divide":
        if finding["opcode"] not in {"div.rn.f32", "div.full.f32"}:
            raise ValueError("unsupported divide opcode or observation policy")
        interval = finding.get("range")
        facts = (
            Facts(*(Fraction(str(x)) for x in interval))
            if interval is not None
            else Facts()
        )
        x = graph.add(Node("input", "f32", data="numerator"), facts)
        d = graph.add(
            Node("constant", "f32", data=str(Fraction(str(finding["divisor"]))))
        )
        root = graph.add(Node(finding["opcode"], "f32", (x, d)))
    elif kind == "conversion":
        interval = finding.get("range")
        facts = (
            Facts(*(Fraction(str(x)) for x in interval))
            if interval is not None
            else Facts()
        )
        x = graph.add(Node("input", "bf16", data="input"), facts)
        widen = graph.add(Node("cvt", "f32", (x,), "rn"))
        root = graph.add(Node("cvt", "bf16", (widen,), "rn"))
    else:
        raise ValueError("unsupported slice kind")

    baseline = _trees(graph, root, top_k)[0]
    resources = graph.saturate(
        rules=rules,
        max_extent=finding.get("max_extent", 4096),
        tolerance=finding.get("tolerance"),
    )
    candidates = _trees(graph, root, top_k)
    refinements = [
        {
            "from_class": graph.find(edge["from"]),
            "to_class": graph.find(edge["to"]),
            "proof": edge["proof"],
            "candidates": _trees(
                graph, edge["to"], top_k, Fraction(edge["proof"]["hi"])
            ),
        }
        for edge in graph.refinements
    ]
    return {
        "budget": resources,
        "baseline": baseline,
        "exact_candidates": candidates,
        "exact_explanations": graph.explanations,
        "bounded_refinements": refinements,
        "rejections": graph.rejections,
    }


def _bound_sites(finding, baseline_ptx):
    functions = scan_sites(baseline_ptx.decode("utf-8"))["functions"]
    (function,) = (fn for fn in functions if fn["name"] == finding["entry"])
    if finding["kind"] == "divide":
        site = next(
            (s for s in function["sites"] if s["id"] == finding.get("site")), None
        )
        if site is None or site["opcode"] != finding["opcode"] or site["opaque"]:
            raise ValueError("divide finding does not match a supported PTX site")
        divisor = _literal_divisor(function, site)
        if divisor is None or Fraction(divisor) != Fraction(finding["divisor"]):
            raise ValueError(
                "divide constant does not match the supported reaching definition"
            )
    if finding["kind"] == "conversion":
        raise ValueError("PTX-linked conversion requires a supported slice binding")
    if finding["kind"] == "vectorize":
        sites = function["sites"]
        if any(
            site["opaque"]
            or site["effect"] in {"atomic", "sync", "call"}
            or {"volatile", "acquire", "release", "relaxed", "sc", "mmio"}.intersection(
                site["modifiers"]
            )
            for site in sites
        ):
            raise ValueError(
                "pointwise slice blocked by opaque instructions or effects"
            )
        if not {"ld.global.b16", "st.global.b16"} <= {site["opcode"] for site in sites}:
            raise ValueError("no scalar b16 global load/store pilot")
    if finding["kind"] == "vectorize":
        return {
            "tag": "unknown",
            "reason": "PTX digest anchors the pilot; pointwise slice contract has not been re-lifted",
        }
    return {
        "tag": "exact_under",
        "site": finding["site"],
        "assumptions": "straight-line literal PTX definition",
    }


def capsule(finding, baseline_ptx=None, *, rules=RULES, budget=32, top_k=4):
    """Additive receipt using the same canonical content root as the registry."""
    digest = finding.get("ptx_sha256")
    binding = metric("unknown", reason="standalone slice, no PTX origin")
    if baseline_ptx is not None:
        if sha256(baseline_ptx).hexdigest() != digest:
            raise ValueError("baseline PTX digest mismatch")
        binding = _bound_sites(finding, baseline_ptx)
    elif digest is not None:
        raise ValueError("a declared PTX digest requires the original bytes")
    result = search_slice(finding, rules=rules, budget=budget, top_k=top_k)
    return _manifest(
        {
            "schema_version": 1,
            "kind": "ptx-perf-rewrite",
            "artifacts": {
                "baseline_ptx_sha256": digest,
                "recipe_sha256": sha256(_canonical(result)).hexdigest(),
                "candidate_ptx_sha256": None,
                "baseline_cubin_sha256": None,
                "candidate_cubin_sha256": None,
            },
            "finding": finding,
            "site_binding": binding,
            "policy": {"rules": sorted(rules), "budget": budget, "top_k": top_k},
            "solver": {"memory_mb": 512, "timeout_ms": 2000},
            "result": result,
            "fallback": "unchanged baseline outside the slice premises",
            "promotion": metric(
                "unknown",
                reason="no assembled candidate, whole-kernel replay or paired timing",
            ),
            "lean": metric(
                "unknown", reason="solver and algebraic slice receipts only"
            ),
            "calibration": metric("unknown", reason="no hardware calibration attached"),
            "paired_performance": metric(
                "unknown", reason="no paired baseline and candidate runs"
            ),
        }
    )


def replay_capsule(receipt, baseline_ptx=None):
    """Reject changed metadata, proofs or artifacts, even if the outer hash is recomputed."""
    policy = receipt["policy"]
    regenerated = capsule(
        receipt["finding"],
        baseline_ptx,
        rules=frozenset(policy["rules"]),
        budget=policy["budget"],
        top_k=policy["top_k"],
    )
    return _canonical(receipt) == _canonical(regenerated)


def _literal_divisor(function, site):
    if len(site["operands"]) != 3:
        return None
    denominator = site["operands"][-1]
    joins = {edge["to"] for edge in function["edges"] if edge["kind"] == "branch"}
    if None in joins:
        return None
    # shortcut: only straight-line literal definitions, upgrade to reaching definitions.
    for prior in reversed(function["sites"][: site["id"]]):
        if (
            prior["id"] + 1 in joins
            or prior["effect"] in {"branch", "call"}
            or prior["opaque"]
        ):
            return None
        # Stop at any other use as well: it might be a multi-output definition.
        if not any(
            denominator in operand["registers"] for operand in prior["operand_facts"]
        ):
            continue
        # Another divide can read the same constant without redefining it.
        if (
            prior["opcode"] == site["opcode"]
            and len(prior["operands"]) == 3
            and prior["operands"][0] != denominator
            and prior["operands"][-1] == denominator
        ):
            continue
        operands = prior["operands"]
        if (
            not prior["predicate"]
            and prior["opcode"] == "mov.b32"
            and len(operands) == 2
            and operands[0] == denominator
            and re.fullmatch(r"0[fF][0-9A-Fa-f]{8}", operands[1])
        ):
            encoded = struct.unpack(">f", bytes.fromhex(operands[1][2:]))[0]
            if encoded and abs(encoded) <= _F32_MAX:
                return str(encoded)
        return None
    return None


def corpus_findings(inventory):
    """Bind the pointwise pilot and literal divide candidates to their origin sites."""
    for row in inventory["rows"]:
        for fn in row["functions"]:
            identity = {
                "entry": fn["name"],
                "ptx_sha256": row["sha256"],
                "file": row["file"],
            }
            if fn["name"] == "fused_relu2":
                yield {
                    **identity,
                    "kind": "vectorize",
                    "effect": "disjoint_pointwise_bf16_map",
                }
            for site in fn["sites"]:
                if site["opcode"] not in {"div.full.f32", "div.rn.f32"}:
                    continue
                divisor = _literal_divisor(fn, site)
                if divisor is not None:
                    yield {
                        **identity,
                        "kind": "divide",
                        "opcode": site["opcode"],
                        "site": site["id"],
                        "divisor": divisor,
                    }
