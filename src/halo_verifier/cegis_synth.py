"""Offline relational proofs and counterexample-guided Triton source repairs."""

import ast
from dataclasses import asdict
from difflib import unified_diff
from fractions import Fraction

import z3

from . import _smt
from . import triton_checker as tc
from .fp_and_pipeline import FP32_U, _gamma
from .models import Severity

_OVERFLOW = "TRITON_INT32_OFFSET_OVERFLOW"
_MASKED = "TRITON_MASKED_LOAD_MISSING_OTHER"
_SOFTMAX = "TRITON_ONLINE_SOFTMAX_NAN"
_NEG_INF = '-float("inf")'


def _query(constraints, **inputs):
    """Real/FP counterpart to _smt.witness, which decodes only integers."""
    # Importing _smt sets the process-wide 512 MB limit.
    solver = z3.Solver()
    solver.set(timeout=2000)
    solver.add(*constraints)
    result = solver.check()
    receipt = {"status": str(result)}
    if result == z3.sat:
        model = solver.model()
        receipt["counterexample"] = {
            name: str(model.eval(value, model_completion=True))
            for name, value in inputs.items()
        }
    elif result == z3.unknown:
        receipt["reason"] = solver.reason_unknown()
    return receipt


def _balanced_sum(values):
    if len(values) == 1:
        return values[0]
    mid = len(values) // 2
    return _balanced_sum(values[:mid]) + _balanced_sum(values[mid:])


def _rms_models(width, wrong_scale):
    x = z3.Reals(" ".join(f"x_{i}" for i in range(width)))
    residual = z3.Reals(" ".join(f"r_{i}" for i in range(width)))
    eps, ref_root, fused_root = z3.Reals("eps reference_root fused_root")
    ref_add = [a + b for a, b in zip(x, residual)]
    fused_add = [b + a for a, b in zip(x, residual)]
    ref_mean = sum(v * v for v in ref_add) / width
    fused_mean = _balanced_sum([v * v for v in fused_add]) * z3.RealVal(
        Fraction(1, width)
    )
    domain = [
        eps > 0,
        ref_root > 0,
        fused_root > 0,
        ref_root * ref_root == z3.simplify(ref_mean + eps, som=True),
        fused_root * fused_root == z3.simplify(fused_mean + eps, som=True),
    ]
    scale = 2 if wrong_scale else 1
    # Positive roots let us cross-multiply the normalized outputs exactly.
    differs = z3.Or(
        *(a * fused_root != scale * b * ref_root for a, b in zip(ref_add, fused_add))
    )
    inputs = {str(value): value for value in (*x, *residual, eps)}
    return _query([*domain, differs], **inputs)


def _fp_envelope(depth, low, high, unit_roundoff):
    gamma = _gamma(depth, unit_roundoff)
    if gamma is None:
        return {"status": "unknown", "reason": "depth * unit_roundoff must be < 1"}
    exact, ratio = z3.Reals("exact_output rounded_to_exact_ratio")
    rounded = exact * ratio
    bound = z3.RealVal(gamma) * z3.If(exact >= 0, exact, -exact)
    return {
        **_query(
            [
                ratio >= z3.RealVal(low),
                ratio <= z3.RealVal(high),
                z3.Or(rounded - exact > bound, exact - rounded > bound),
            ],
            exact_output=exact,
            rounded_to_exact_ratio=ratio,
        ),
        "depth": depth,
        "gamma": str(gamma),
        "ratio_interval": [str(low), str(high)],
        "bound": "abs(rounded - exact) <= gamma * abs(exact)",
    }


def _rms_fp_envelope(tree_depth, u, *, rounded_reciprocal=False):
    # Each nonnegative square carries two residual-add factors and one square
    # factor. Positive sums preserve the common interval. Mean and +eps add
    # one factor apiece; adding exact positive eps cannot widen the interval.
    radicand_depth = 2 + 1 + tree_depth + 2 + int(rounded_reciprocal)
    low, high = 1 - u, 1 + u
    final_depth = radicand_depth + 3
    if _gamma(final_depth, u) is None:
        return {"status": "unknown", "reason": "depth * unit_roundoff must be < 1"}
    reduction = _fp_envelope(tree_depth, low**tree_depth, high**tree_depth, u)
    if reduction["status"] != "unsat":
        return reduction
    radicand_ratio, inverse_root_ratio = z3.Reals("radicand_ratio inverse_root_ratio")
    root = _query(
        [
            radicand_ratio >= z3.RealVal(low**radicand_depth),
            radicand_ratio <= z3.RealVal(high**radicand_depth),
            inverse_root_ratio > 0,
            radicand_ratio * inverse_root_ratio**2 == 1,
            z3.Or(
                inverse_root_ratio < z3.RealVal(high ** (-radicand_depth)),
                inverse_root_ratio > z3.RealVal(low ** (-radicand_depth)),
            ),
        ],
        radicand_ratio=radicand_ratio,
        inverse_root_ratio=inverse_root_ratio,
    )
    if root["status"] != "unsat":
        return root
    # The rounded sqrt contributes an inverse factor; residual addition and
    # final division each contribute a forward factor. No rsqrt approximation.
    inverse_depth = radicand_depth + 1
    return {
        **_fp_envelope(
            final_depth,
            low**2 / high**inverse_depth,
            high**2 / low**inverse_depth,
            u,
        ),
        "reduction_depth": tree_depth,
        "reduction_bound": reduction,
        "inverse_root_interval": root,
    }


def check_relational_equiv(
    kernel: str,
    variant: str = "correct",
    *,
    width: int = 4,
    unit_roundoff: Fraction = FP32_U,
) -> dict:
    """Check the named real models and bound each rounding tree separately.

    FP assumes exact inputs/constants and normal round-to-nearest operations
    (or exact zero), with no overflow, underflow, FTZ, or approximate intrinsics.
    An RMS width is a fixed symbolic row shape, not a sampled set of inputs.
    """
    if not isinstance(unit_roundoff, Fraction) or not 0 < unit_roundoff < 1:
        raise ValueError("unit_roundoff must be an exact Fraction between 0 and 1")
    if kernel == "fused_relu2" and variant in {"correct", "missing_clamp"}:
        x = z3.Real("x")
        clamped = z3.If(x > 0, x, 0)
        fused_input = x if variant == "missing_clamp" else z3.If(x <= 0, 0, x)
        exact = _query([clamped * clamped != fused_input**2], x=x)
        depth = {"reference": 0, "fused": 0}
    elif kernel == "fused_add_rmsnorm" and variant in {"correct", "wrong_scale"}:
        if type(width) is not int or width < 1:
            raise ValueError("width must be a positive integer")
        exact = _rms_models(width, variant == "wrong_scale")
        depth = {"reference": width - 1, "fused": (width - 1).bit_length()}
    else:
        raise ValueError(f"unsupported model or variant: {kernel}/{variant}")

    bounds = {}
    if exact["status"] == "unsat":
        for side, reduction_depth in depth.items():
            bounds[side] = (
                _fp_envelope(1, 1 - unit_roundoff, 1 + unit_roundoff, unit_roundoff)
                if kernel == "fused_relu2"
                else _rms_fp_envelope(
                    reduction_depth,
                    unit_roundoff,
                    rounded_reciprocal=side == "fused" and width.bit_count() != 1,
                )
            )
    return {
        "kernel": kernel,
        "variant": variant,
        "width": width if kernel == "fused_add_rmsnorm" else None,
        "unit_roundoff": str(unit_roundoff),
        "exact": exact,
        "fp_bounds": bounds,
        "certified": exact["status"] == "unsat"
        and all(bound["status"] == "unsat" for bound in bounds.values()),
    }


def _fill_for(load, flow):
    """Find the first reductions consuming the load, following local aliases."""

    def reaches_before_reduction(args):
        pending, seen = list(args), set()
        while pending:
            value = flow.resolve(pending.pop())
            if value is load:
                return True
            if value is None or value in seen or tc._call(value) in tc._REDUCTIONS:
                continue
            seen.add(value)
            pending.extend(
                value.values
                if isinstance(value, tc.Choice)
                else ast.iter_child_nodes(value)
            )
        return False

    operations = {
        tc._call(call)
        for call in flow.nodes
        if tc._call(call) in tc._REDUCTIONS
        and reaches_before_reduction(call.args)
        and any(load in tc._unfilled_loads(flow, arg) for arg in call.args)
    }
    if "tl.max" in operations:
        # A shared load needs a per-consumer rewrite if the identities differ.
        return _NEG_INF if operations == {"tl.max"} else None
    return "0.0" if operations else None


def _edits(finding, flow, segment):
    code, line, example = finding.code, finding.line, finding.counterexample
    if code == _OVERFLOW and example.get("offset", 0) >= 2**31:
        for access in flow.nodes:
            op = tc._call(access)
            pointer = tc._kw(access, "pointer", 0) if op in tc._IO else None
            if pointer is None:
                continue
            for product in tc._pointer_dependencies(flow, pointer):
                if not (
                    isinstance(product, ast.BinOp)
                    and isinstance(product.op, ast.Mult)
                    and product.lineno == line
                    and not tc._wide(flow, product)
                ):
                    continue
                for index, stride in (
                    (product.left, product.right),
                    (product.right, product.left),
                ):
                    if (
                        tc._index(flow, index)
                        and tc._stride(flow, stride)
                        and tc._offset_model(flow, access, index, stride) is not None
                    ):
                        operand = segment(index)
                        if not isinstance(
                            index, (ast.Name, ast.Call, ast.Subscript, ast.Attribute)
                        ):
                            operand = f"({operand})"
                        yield index, f"{operand}.to(tl.int64)", False
                        break

    for node in flow.nodes:
        if not isinstance(node, ast.Call) or node.lineno != line:
            continue
        if (
            code == _MASKED
            and tc._call(node) == "tl.load"
            and example.get("mask") == 0
            and example["first"] != example["second"]
        ):
            fill = _fill_for(node, flow)
            if (
                fill is None
                or any(kw.arg is None for kw in node.keywords)
                or any(isinstance(arg, ast.Starred) for arg in node.args)
            ):
                continue
            other = next((kw.value for kw in node.keywords if kw.arg == "other"), None)
            if other is None and len(node.args) > 2:
                other = node.args[2]
            if other is not None:
                if tc._literal(other, None):
                    yield other, fill, False
            else:
                last = (node.keywords or node.args)[-1]
                yield last, f", other={fill}", True

        if code == _SOFTMAX and example.get("difference") == "NaN":
            if tc._call(node) not in tc._EXP or not node.args:
                continue
            argument = node.args[0]
            candidates = [
                shapes
                for shapes in tc._softmax_difference(flow, argument)
                if not any(
                    tc._finite_guard(flow, cond, truth, shapes)
                    for cond, truth in (*flow.guards[node], *flow.selections[node])
                )
            ]
            if not candidates:
                continue
            # shortcut: local/scaled subtractions and simple aliases, not merged dataflow.
            subtractions = [
                sub
                for sub in ast.walk(argument)
                if isinstance(sub, ast.BinOp)
                and isinstance(sub.op, ast.Sub)
                and isinstance(sub.left, ast.Name)
                and (flow.shape(sub.left), flow.shape(sub.right)) in candidates
            ]
            guarded_node = subtractions[0] if len(subtractions) == 1 else None
            if guarded_node is None and isinstance(argument, ast.Name):
                alias = flow.resolve(argument)
                if (
                    isinstance(alias, ast.BinOp)
                    and isinstance(alias.op, ast.Sub)
                    and isinstance(alias.left, ast.Name)
                    and (flow.shape(alias.left), flow.shape(alias.right)) in candidates
                    and not any(
                        isinstance(item, ast.Name)
                        and isinstance(item.ctx, ast.Store)
                        and item.id == alias.left.id
                        and alias.lineno <= item.lineno <= node.lineno
                        for item in flow.nodes
                    )
                ):
                    subtractions = [alias]
                    guarded_node = argument
            if guarded_node is None:
                continue
            sub = subtractions[0]
            prev = segment(sub.left)
            guarded = (
                f"tl.where({prev} != {_NEG_INF}, {segment(guarded_node)}, {_NEG_INF})"
            )
            yield (
                node,
                (guarded_node, guarded, f"tl.where({prev} == {_NEG_INF}, 0.0, ", ")"),
                False,
            )


def _rewrite(source, reports, findings):
    data = source.encode()
    line_offsets = [0]
    for line in data.splitlines(keepends=True):
        line_offsets.append(line_offsets[-1] + len(line))

    def span(node):
        return (
            line_offsets[node.lineno - 1] + node.col_offset,
            line_offsets[node.end_lineno - 1] + node.end_col_offset,
        )

    def segment(node):
        start, end = span(node)
        return data[start:end].decode()

    replacements = {}
    kernels = [
        node
        for node in ast.walk(ast.parse(source))
        if isinstance(node, tc._FUNCTION) and tc._jit(node)
    ]
    for kernel, report in zip(kernels, reports):
        flow = tc.Flow(kernel.body)
        for finding in report.findings:
            if finding not in findings:
                continue
            for node, replacement, insert in _edits(finding, flow, segment):
                start, end = span(node)
                if isinstance(replacement, tuple):
                    sub, guarded, prefix, suffix = replacement
                    left, right = span(sub)
                    replacement = (
                        prefix
                        + data[start:left].decode()
                        + guarded
                        + (data[right:end].decode() + suffix)
                    )
                start = end if insert else start
                replacements.setdefault(
                    (start, end), (replacement.encode(), finding.code)
                )

    applied = set()
    boundary = len(data)
    for (start, end), (replacement, code) in sorted(replacements.items(), reverse=True):
        if end <= boundary:
            data = data[:start] + replacement + data[end:]
            boundary = start
            applied.add(code)
    return data.decode(), sorted(applied)


def _repair_obligation(code):
    if code == _OVERFLOW:
        row, stride = z3.Ints("row stride")
        example = _smt.witness(
            [row >= 0, row < 2**31, stride > 0, stride < 2**31, row * stride >= 2**63],
            row=row,
            stride=stride,
        )
        return (
            {"status": "unsat"}
            if example is None
            else {
                "status": "sat",
                "counterexample": example,
            }
        )
    if code == _MASKED:
        mask = z3.Bool("mask")
        a, b, fill = z3.Ints("masked_lane_a masked_lane_b fill")
        first, second = z3.If(mask, a, fill), z3.If(mask, b, fill)
        return {
            **_query([z3.Not(mask), z3.Or(first != second, first != fill)]),
            "scope": "An explicit fill makes the masked lane deterministic.",
        }
    sort = z3.Float32()
    old, block = z3.FPs("old_max block_max", sort)
    neg_inf = z3.fpMinusInfinity(sort)
    zero = z3.fpPlusZero(sort)
    new = z3.fpMax(old, block)
    inactive = z3.fpEQ(old, neg_inf)
    guarded = z3.If(inactive, neg_inf, z3.fpSub(z3.RNE(), old, new))
    active_scale = z3.FP("active_exp_result", sort)
    output = z3.If(inactive, zero, active_scale)
    return _query(
        [
            z3.Or(
                z3.fpEQ(old, neg_inf),
                z3.And(z3.Not(z3.fpIsInf(old)), z3.Not(z3.fpIsNaN(old))),
            ),
            z3.Or(
                z3.fpEQ(block, neg_inf),
                z3.And(z3.Not(z3.fpIsInf(block)), z3.Not(z3.fpIsNaN(block))),
            ),
            z3.Or(z3.fpIsNaN(guarded), z3.And(inactive, z3.Not(z3.fpEQ(output, zero)))),
        ],
        old_max=old,
        block_max=block,
    )


def cegis_repair_triton_source(source: str, *, max_iterations: int = 5) -> dict:
    """Audit and patch matched spans, with at most five repair rounds.

    UNSAT covers the modeled repair obligations and absence of P0/P1 static
    findings, not arbitrary kernel behavior.
    """
    if type(max_iterations) is not int or not 0 <= max_iterations <= 5:
        raise ValueError("max_iterations must be an integer from 0 to 5")
    original = source
    trace, obligations = [], {}
    receipt = {"status": "unknown", "findings": [], "obligations": obligations}
    for iteration in range(max_iterations + 1):
        try:
            reports = tc.check_triton(source)
            if not any(
                isinstance(n, tc._FUNCTION) and tc._jit(n)
                for n in ast.walk(ast.parse(source))
            ):
                receipt["reason"] = "no @triton.jit kernel"
                break
            findings = [
                finding
                for report in reports
                for finding in report.findings
                if finding.severity in {Severity.P0_CRITICAL, Severity.P1_HIGH}
            ]
            for finding in findings:
                if finding.code == _MASKED and not finding.counterexample:
                    # The checker identifies the lane but does not model its value.
                    a, b = z3.Ints("masked_lane_a masked_lane_b")
                    finding.counterexample = _smt.witness(
                        [a != b], mask=0, first=a, second=b
                    )
            receipt["findings"] = [asdict(finding) for finding in findings]
            if not findings:
                receipt["status"] = (
                    "unsat"
                    if all(p["status"] == "unsat" for p in obligations.values())
                    else "unknown"
                )
                trace.append({"iteration": iteration, "findings": [], "applied": []})
                break
            receipt["status"] = "sat"
            patched, applied = (
                _rewrite(source, reports, findings)
                if iteration < max_iterations
                else (source, [])
            )
            trace.append(
                {
                    "iteration": iteration,
                    "findings": receipt["findings"],
                    "applied": applied,
                }
            )
            if patched == source:
                receipt["reason"] = (
                    "iteration limit reached"
                    if iteration == max_iterations
                    else "no supported repair for the remaining findings"
                )
                break
            ast.parse(patched)
            for code in applied:
                if code not in obligations:
                    obligations[code] = _repair_obligation(code)
            source = patched
        except (_smt.Inconclusive, SyntaxError) as error:
            receipt.update(status="unknown", reason=str(error))
            break
    diff = unified_diff(
        original.splitlines(keepends=True),
        source.splitlines(keepends=True),
        fromfile="original.py",
        tofile="repaired.py",
    )
    return {
        "repaired_source": source,
        "diff": "".join(
            line if line.endswith("\n") else line + "\n\\ No newline at end of file\n"
            for line in diff
        ),
        "iterations": trace,
        "verification": receipt,
    }
