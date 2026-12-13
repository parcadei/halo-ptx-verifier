"""Extract and check selected Triton boundary layouts without importing the worktrees."""

import argparse
import ast
import json
import operator
import re
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations_with_replacement
from pathlib import Path

import z3

from ._smt import Inconclusive, witness

ROOT = Path(__file__).resolve().parents[2]
WIDTHS = {"bf16": 2, "fp32": 4, "i32": 4, "i64": 8}
# The compile recipe provides types and constexpr values that an untyped Triton
# signature cannot express. These are the launch inputs for each checked case.
CASES = {
    "fused_relu2": ({"n_elements": 1031}, 2),
    "softcap_cross_entropy": (
        {
            "n_rows": 3,
            "vocab_size": 1537,
            "stride_logits": 1552,
            "ignore_index": -100,
            "mult": 2.0,
            "softcap": 4.0,
            "mult_over_cap": 0.5,
        },
        3,
    ),
    "fused_add_rmsnorm": ({"n_rows": 3, "eps": 1e-6}, 2),
}
OUTPUTS = {
    "fused_relu2": {"y_ptr"},
    "softcap_cross_entropy": {
        "logits_ptr",
        "row_losses_ptr",
        "row_correct_ptr",
        "row_valid_ptr",
    },
    "fused_add_rmsnorm": {"h_out_ptr", "y_ptr", "rstd_ptr"},
}
ARCHES = {"sm90": "sm_90a", "sm100": "sm_100a", "sm103": "sm_103a"}
PID, LANE, ROW_LANE, TILE, TARGET = z3.Ints("pid lane row_lane tile target")
COORDS = (PID, LANE, ROW_LANE, TILE, TARGET)
TRUE = z3.BoolVal(True)


@dataclass(frozen=True)
class Buffer:
    dtype: str
    shape: tuple[int, ...]
    strides: tuple[int, ...]
    base: int
    elements: int

    @property
    def width(self):
        return WIDTHS[self.dtype]


@dataclass(frozen=True)
class Access:
    operation: str
    pointer: str
    line: int
    source_offset: str
    source_mask: str
    source_control: tuple[str, ...]
    offset: z3.ArithRef
    path: z3.BoolRef
    mask: z3.BoolRef
    domain: z3.BoolRef
    axes: tuple
    overflows: tuple


@dataclass(frozen=True)
class Value:
    expr: object
    bits: int = 0
    overflows: tuple = ()


def integer(expr, bits, inherited=()):
    if not bits:
        return Value(expr, bits, inherited)
    limit = 1 << (bits - 1)
    return Value(expr, bits, (*inherited, z3.Or(expr < -limit, expr >= limit)))


def call_name(node):
    return ast.unparse(node.func) if isinstance(node, ast.Call) else ""


def evaluate(node, env, axes):
    if isinstance(node, ast.Constant) and type(node.value) in (bool, int):
        return Value(
            z3.BoolVal(node.value)
            if isinstance(node.value, bool)
            else z3.IntVal(node.value)
        )
    if isinstance(node, ast.Name) and env.get(node.id) is not None:
        return env[node.id]
    if isinstance(node, ast.Subscript) and ast.unparse(node.slice) in (
        "(:, None)",
        "(None, :)",
    ):
        return evaluate(node.value, env, axes)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        value = evaluate(node.operand, env, axes)
        return Value(z3.Not(value.expr), overflows=value.overflows)
    if isinstance(node, (ast.BinOp, ast.Compare)):
        left = evaluate(node.left, env, axes)
        if isinstance(node, ast.BinOp):
            right, op = evaluate(node.right, env, axes), node.op
        elif len(node.ops) == 1:
            right, op = evaluate(node.comparators[0], env, axes), node.ops[0]
        else:
            raise ValueError(f"unsupported comparison: {ast.unparse(node)}")
        operations = {
            ast.Add: operator.add,
            ast.Sub: operator.sub,
            ast.Mult: operator.mul,
            ast.Lt: operator.lt,
            ast.LtE: operator.le,
            ast.Gt: operator.gt,
            ast.GtE: operator.ge,
            ast.Eq: operator.eq,
            ast.NotEq: operator.ne,
            ast.BitAnd: z3.And,
            ast.BitOr: z3.Or,
        }
        if type(op) in operations:
            lhs, rhs = z3.simplify(left.expr), z3.simplify(right.expr)
            if isinstance(op, ast.Mult) and not (
                z3.is_int_value(lhs) or z3.is_int_value(rhs)
            ):
                raise ValueError("unresolved runtime product")
            result = operations[type(op)](lhs, rhs)
            bits = max(left.bits, right.bits) if z3.is_int(result) else 0
            return integer(result, bits, left.overflows + right.overflows)
    name = call_name(node)
    if name == "tl.program_id" and ast.unparse(node.args[0]) == "0":
        return integer(PID, 32)
    if name == "tl.arange" and ast.unparse(node.args[0]) == "0":
        extent = z3.simplify(evaluate(node.args[1], env, axes).expr).as_long()
        return integer(axes[extent], 32)
    if (
        name == "tl.full"
        and ast.unparse(node.args[0]) == "()"
        and ast.unparse(node.args[1]) == "0"
    ):
        dtype = (
            node.args[2]
            if len(node.args) == 3
            else next(field.value for field in node.keywords if field.arg == "dtype")
        )
        if ast.unparse(dtype) == "tl.int64":
            return integer(z3.IntVal(0), 64)
    if name.endswith(".to") and ast.unparse(node.args[0]) in ("tl.int32", "tl.int64"):
        value = evaluate(node.func.value, env, axes)
        bits = 32 if ast.unparse(node.args[0]) == "tl.int32" else 64
        return integer(value.expr, bits, value.overflows)
    raise ValueError(f"unresolved layout expression: {ast.unparse(node)}")


def extract_accesses(function, scalars, constants, signature, axes, domain):
    accesses = []

    def invalidate(statement, env):
        # No SSA phi nodes: a later address using a branch- or loop-carried
        # mutable value is unresolved rather than evaluated with a stale value.
        for node in ast.walk(statement):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                env[node.id] = None

    def visit(body, env, path, loop, controls):
        for statement in body:
            if isinstance(statement, ast.If):
                test = evaluate(statement.test, env, axes)
                simplified = z3.simplify(test.expr)
                if z3.is_true(simplified):
                    visit(statement.body, env, path, loop, controls)
                elif z3.is_false(simplified):
                    visit(statement.orelse, env, path, loop, controls)
                else:
                    text = ast.unparse(statement.test)
                    for branch, guard, label in (
                        (statement.body, test.expr, text),
                        (statement.orelse, z3.Not(test.expr), f"not ({text})"),
                    ):
                        visit(
                            branch,
                            env.copy(),
                            Value(
                                z3.And(path.expr, guard),
                                overflows=(path.overflows + test.overflows),
                            ),
                            loop,
                            (*controls, label),
                        )
                    invalidate(statement, env)
                continue
            if isinstance(statement, ast.For):
                start, end, step = statement.iter.args
                if (
                    call_name(statement.iter) != "range"
                    or ast.unparse(start) != "0"
                    or statement.orelse
                ):
                    raise ValueError("unsupported layout loop")
                stop = evaluate(end, env, axes)
                increment = evaluate(step, env, axes)
                step_size = z3.simplify(increment.expr).as_long()
                if step_size <= 0:
                    raise ValueError("layout loop requires a positive step")
                index = TILE * step_size
                visit(
                    statement.body,
                    {**env, statement.target.id: integer(index, 32)},
                    path,
                    z3.And(TILE >= 0, index < stop.expr),
                    (*controls, ast.unparse(statement.iter)),
                )
                invalidate(statement, env)
                continue
            if not isinstance(statement, (ast.Assign, ast.AnnAssign, ast.Expr)):
                raise TypeError(
                    f"unsupported kernel statement: {type(statement).__name__}"
                )
            value = statement.value
            target = (
                statement.targets[0]
                if isinstance(statement, ast.Assign)
                else statement.target
                if isinstance(statement, ast.AnnAssign)
                else None
            )
            loaded = None
            for call in ast.walk(value):
                name = call_name(call)
                if name not in {"tl.load", "tl.store"}:
                    continue
                address = call.args[0]
                parts = []
                while isinstance(address, ast.BinOp) and isinstance(
                    address.op, ast.Add
                ):
                    parts.append(address.right)
                    address = address.left
                if not isinstance(address, ast.Name) or not signature.get(
                    address.id, ""
                ).startswith("*"):
                    raise ValueError("unresolved base pointer")
                pointer = address.id
                offset = Value(z3.IntVal(0))
                for part in reversed(parts):
                    term = evaluate(part, env, axes)
                    # Each pointer addition scales its integer operand at address width.
                    offset = integer(
                        offset.expr + term.expr, 64, offset.overflows + term.overflows
                    )
                mask_node = next(
                    (kw.value for kw in call.keywords if kw.arg == "mask"), None
                )
                if len(call.args) != (1 if name == "tl.load" else 2):
                    raise ValueError(
                        "mask or operands must use the supported call form"
                    )
                mask = (
                    Value(TRUE) if mask_node is None else evaluate(mask_node, env, axes)
                )
                used = set(
                    z3.z3util.get_vars(
                        z3.And(
                            path.expr,
                            loop,
                            mask.expr,
                            offset.expr == 0,
                        )
                    )
                )
                accesses.append(
                    Access(
                        name[3:],
                        pointer,
                        call.lineno,
                        " + ".join(ast.unparse(part) for part in reversed(parts))
                        or "0",
                        ast.unparse(mask_node) if mask_node else "True",
                        controls,
                        z3.simplify(offset.expr),
                        z3.simplify(path.expr),
                        z3.simplify(mask.expr),
                        z3.And(domain, loop),
                        tuple(axis for axis in COORDS[:-1] if axis in used),
                        offset.overflows + path.overflows + mask.overflows,
                    )
                )
                if name == "tl.load" and signature[pointer] == "*i64":
                    if pointer != "targets_ptr":
                        raise ValueError(
                            "unsupported data-dependent address or control"
                        )
                    loaded = integer(TARGET, 64)
            if isinstance(target, ast.Name):
                try:
                    env[target.id] = (
                        loaded if loaded is not None else evaluate(value, env, axes)
                    )
                except ValueError:
                    # Only dead numerical expressions may stay unresolved. Layout uses fail closed.
                    env[target.id] = None

    env = {
        name: integer(z3.IntVal(value), 32)
        for name, value in scalars.items()
        if type(value) is int
    }
    env.update(
        {
            name: evaluate(ast.Constant(value), {}, {})
            for name, value in constants.items()
        }
    )
    visit(function.body, env, Value(TRUE), TRUE, ())
    return accesses


def compile_case(name):
    recipe = ast.parse((ROOT / "src/modal_ptx_dump.py").read_bytes())
    bindings = {
        node.targets[0].id: node.value
        for node in recipe.body
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
    }
    tracks = ast.literal_eval(bindings["TRACKS"])
    (selection,) = (
        item
        for item in bindings["SELECTIONS"].elts
        if ast.literal_eval(item.args[3]) == name
    )
    track, module, symbol, _, signature, constants = selection.args
    warps = next(
        (ast.literal_eval(kw.value) for kw in selection.keywords if kw.arg == "warps"),
        4,
    )
    track_index = ast.literal_eval(track.slice)
    return (
        tracks[track_index],
        ast.literal_eval(module),
        ast.literal_eval(symbol),
        ast.literal_eval(signature),
        ast.literal_eval(constants),
        warps,
        track_index + 1,
    )


def read_kernel(name, worktrees, mutation):
    track, module, symbol, types, constants, warps, track_id = compile_case(name)
    scalars, grid = CASES[name]
    data = (worktrees / track / "halo/kernels" / f"{module}.py").read_bytes()
    functions = [
        node
        for node in ast.walk(ast.parse(data))
        if isinstance(node, ast.FunctionDef)
        and node.name == symbol
        and any(
            ast.unparse(dec.func if isinstance(dec, ast.Call) else dec) == "triton.jit"
            for dec in node.decorator_list
        )
    ]
    (function,) = functions
    runtime = [
        arg.arg
        for arg in function.args.args
        if arg.annotation is None or ast.unparse(arg.annotation) != "tl.constexpr"
    ]
    if set(runtime) != scalars.keys() | {
        arg for arg in runtime if arg.endswith("_ptr")
    }:
        raise ValueError("runtime scalar ABI changed")
    if {arg.arg for arg in function.args.args} - set(runtime) != constants.keys():
        raise ValueError("constexpr ABI changed")
    signature = dict(zip(runtime, types.split(), strict=True))
    if mutation:
        before, after = {
            "wrong_stride": ("row_id * stride_logits", "row_id * (stride_logits - 1)"),
            "bad_tail_mask": ("mask = offs < n_i64", "mask = offs <= n_i64"),
            "int32_wrap": (
                "row_id * stride_logits",
                "row_id.to(tl.int32) * stride_logits",
            ),
        }[mutation]
        original = ast.unparse(function)
        if original.count(before) != 1:
            raise ValueError(f"mutation did not match exactly once: {mutation}")
        function = ast.parse(original.replace(before, after)).body[0]
        if mutation == "int32_wrap":
            scalars = {**scalars, "stride_logits": 1 << 30}
    return (
        function,
        sha256(data).hexdigest(),
        signature,
        constants,
        scalars,
        grid,
        warps,
        track_id,
    )


def layout_contract(name, signature, scalars, constants, grid):
    if name == "fused_relu2":
        size, block = scalars["n_elements"], constants["BLOCK_SIZE"]
        axes = {block: LANE}
        domain = z3.And(0 <= PID, PID < grid, 0 <= LANE, LANE < block)
        offset = PID * block + LANE
        views = {
            pointer: ((size,), (1,), offset, offset < size)
            for pointer in ("x_ptr", "y_ptr")
        }
        legal = [size > 0, grid == (size + block - 1) // block]
    elif name == "softcap_cross_entropy":
        rows, cols, stride = (
            scalars[key] for key in ("n_rows", "vocab_size", "stride_logits")
        )
        block = constants["BLOCK_V"]
        axes = {block: LANE}
        domain = z3.And(
            0 <= PID,
            PID < grid,
            0 <= LANE,
            LANE < block,
            -(1 << 31) <= TARGET,
            TARGET < (1 << 31),
        )
        views = {
            pointer: ((rows,), (1,), PID, PID < rows)
            for pointer in (
                "targets_ptr",
                "row_losses_ptr",
                "row_correct_ptr",
                "row_valid_ptr",
            )
        }
        col = TILE * block + LANE
        views["logits_ptr"] = (
            (rows, cols),
            (stride, 1),
            PID * stride + col,
            z3.And(PID < rows, col < cols),
        )
        legal = [
            rows > 0,
            cols > 0,
            stride >= cols,
            stride < (1 << 31),
            grid == rows,
            block == max(128, min(4096, 1 << (cols - 1).bit_length())),
            scalars["softcap"] > 0,
            scalars["mult_over_cap"] == scalars["mult"] / scalars["softcap"],
        ]
    else:
        rows, cols = scalars["n_rows"], constants["D"]
        block, tile_rows = constants["BLOCK_N"], constants["ROWS"]
        axes = {block: LANE, tile_rows: ROW_LANE}
        domain = z3.And(
            0 <= PID,
            PID < grid,
            0 <= LANE,
            LANE < block,
            0 <= ROW_LANE,
            ROW_LANE < tile_rows,
        )
        row = PID * tile_rows + ROW_LANE
        views = {
            pointer: (
                (rows, cols),
                (cols, 1),
                row * cols + LANE,
                z3.And(row < rows, LANE < cols),
            )
            for pointer in ("res_ptr", "delta_ptr", "h_out_ptr", "y_ptr")
        }
        views["w_ptr"] = ((cols,), (1,), LANE, LANE < cols)
        views["rstd_ptr"] = ((rows,), (1,), row, row < rows)
        legal = [
            rows > 0,
            cols > 0,
            block >= cols,
            grid == (rows + tile_rows - 1) // tile_rows,
            scalars["eps"] > 0,
        ]
    buffers, base = {}, 4096
    for pointer, (shape, strides, _, _) in views.items():
        dtype = signature[pointer][1:]
        elements = 1 + sum(
            (dim - 1) * stride for dim, stride in zip(shape, strides, strict=True)
        )
        buffers[pointer] = Buffer(dtype, shape, strides, base, elements)
        base = ((base + elements * WIDTHS[dtype] + 63) // 64) * 64
    return views, buffers, axes, domain, legal


def check_accesses(name, accesses, views, buffers, scalars, constants, domain, legal):
    launch = dict(scalars)
    launch.update({pointer: buf.base for pointer, buf in buffers.items()})
    launch_guard = [z3.BoolVal(fact) for fact in legal] + [domain]
    for buf in buffers.values():
        launch_guard.extend(
            [
                buf.base > 0,
                buf.base % buf.width == 0,
                buf.elements > 0,
                buf.base + buf.elements * buf.width <= 1 << 64,
            ]
        )
    for a, b in combinations_with_replacement(buffers.values(), 2):
        if a is not b:
            launch_guard.append(a.base + a.elements * a.width <= b.base)
    model = witness(launch_guard, pid=PID)
    checks = {
        "legal_launch": {
            "status": "proved" if model is not None else "rejected",
            "witness": ({**launch, **model} if model is not None else None),
        }
    }
    if model is None:
        return checks

    violations = {
        key: []
        for key in (
            "bounds",
            "alignment",
            "address_equivalence",
            "tail_mask",
            "no_int32_or_int64_wrap",
            "no_write_overlap",
            "destination_coverage",
        )
    }
    for access in accesses:
        pointer = access.pointer
        buf = buffers[pointer]
        _, _, expected, valid = views[pointer]
        if pointer == "logits_ptr" and TILE not in access.axes:
            cols = scalars["vocab_size"]
            expected = PID * buf.strides[0] + TARGET
            valid = z3.And(PID < scalars["n_rows"], 0 <= TARGET, TARGET < cols)
        width = buf.width
        address = buf.base + access.offset * width
        active = z3.And(access.domain, access.path, access.mask)
        applicable = z3.And(access.domain, access.path)
        violations["bounds"].append(
            z3.And(
                active,
                z3.Or(
                    address < buf.base,
                    address + width > buf.base + buf.elements * width,
                ),
            )
        )
        violations["alignment"].append(z3.And(active, address % width != 0))
        violations["address_equivalence"].append(
            z3.And(active, access.offset != expected)
        )
        violations["tail_mask"].append(z3.And(applicable, access.mask != valid))
        # Arithmetic is unbounded here; the range checks justify each narrowing/operation.
        violations["no_int32_or_int64_wrap"].append(
            z3.And(
                access.domain,
                z3.Or(
                    *access.overflows,
                    z3.And(active, z3.Or(address < 0, address + width > 1 << 64)),
                ),
            )
        )

    writes = [access for access in accesses if access.operation == "store"]
    other = z3.Ints("other_pid other_lane other_row_lane other_tile other_target")
    substitutions = tuple(zip(COORDS, other, strict=True))
    for a, b in combinations_with_replacement(writes, 2):
        if a.pointer != b.pointer:
            continue  # The legal fixture gives distinct, disjoint buffer allocations.
        if a.axes != b.axes:
            raise ValueError("unresolved execution axes for writes to one buffer")
        active_a = z3.And(a.domain, a.path, a.mask)
        active_b = z3.substitute(z3.And(b.domain, b.path, b.mask), *substitutions)
        distinct = (
            True
            if a is not b
            else z3.Or(
                *(axis != z3.substitute(axis, *substitutions) for axis in a.axes)
            )
        )
        violations["no_write_overlap"].append(
            z3.And(
                active_a,
                active_b,
                distinct,
                z3.Implies(PID == other[0], TARGET == other[-1]),
                a.offset == z3.substitute(b.offset, *substitutions),
            )
        )

    declared_stores = {access.pointer for access in writes}
    violations["destination_coverage"].append(
        z3.BoolVal(declared_stores != OUTPUTS[name])
    )
    for pointer, buf in buffers.items():
        sites = [access for access in writes if access.pointer == pointer]
        if pointer not in OUTPUTS[name]:
            continue
        row, col = z3.Ints("out_row out_col")
        if "BLOCK_SIZE" in constants:
            block = constants["BLOCK_SIZE"]
            coordinates = [(PID, row / block), (LANE, row % block)]
        elif "BLOCK_V" in constants:
            block = constants["BLOCK_V"]
            coordinates = [(PID, row), (LANE, col % block), (TILE, col / block)]
        else:
            tile_rows = constants["ROWS"]
            coordinates = [
                (PID, row / tile_rows),
                (ROW_LANE, row % tile_rows),
                (LANE, col),
            ]
        desired = row * buf.strides[0] + col
        covered = z3.Or(
            *(
                z3.substitute(
                    z3.And(
                        access.domain,
                        access.path,
                        access.mask,
                        access.offset == desired,
                    ),
                    *coordinates,
                )
                for access in sites
            )
        )
        violations["destination_coverage"].append(
            z3.And(
                0 <= row,
                row < buf.shape[0],
                0 <= col,
                col < (buf.shape[1] if len(buf.shape) == 2 else 1),
                -(1 << 31) <= TARGET,
                TARGET < 1 << 31,
                z3.Not(covered),
            )
        )

    for key, counterexamples in violations.items():
        try:
            model = witness(
                [z3.simplify(z3.Or(*counterexamples))],
                **{
                    str(axis): axis
                    for axis in (*COORDS, *other, *z3.Ints("out_row out_col"))
                },
            )
            checks[key] = (
                {"status": "proved"}
                if model is None
                else {
                    "status": "rejected",
                    "counterexample": model,
                }
            )
        except Inconclusive as exc:
            checks[key] = {"status": "unknown", "reason": str(exc)}
    return checks


def check_ptx_widths(path, name, signature, buffers, accesses):
    source = re.sub(r"//[^\n]*", "", path.read_text())
    header = re.search(
        r"\.entry\s+" + re.escape(name) + r"\s*\((.*?)\)", source, re.DOTALL
    )
    if not header:
        raise ValueError("missing PTX entry signature")
    params = [item.strip() for item in header[1].split(",")]
    param_pattern = (
        r"\.param\s+\.(u32|u64|f32)\s+(\.ptr\s+\.global\s+\.align\s+\d+\s+)?\w+"
    )
    parsed = [re.fullmatch(param_pattern, item) for item in params]
    if any(match is None for match in parsed):
        raise ValueError("unsupported PTX parameter declaration")
    expected = [
        ("u64", True)
        if dtype.startswith("*")
        else ({"i32": "u32", "fp32": "f32"}[dtype], False)
        for dtype in signature.values()
    ]
    actual = [(match[1], bool(match[2])) for match in parsed]
    abi_ok = (
        actual[: len(expected)] == expected
        and actual[len(expected) :] == [("u64", True)] * 2
    )
    global_ops = re.findall(r"\b(ld|st)\.global\.([\w.:]+)", source)
    actual_widths = {"ld": set(), "st": set()}
    for op, suffix in global_ops:
        width = re.fullmatch(r"[bsuf](8|16|32|64)", suffix.split(".")[-1])
        if not width:
            raise ValueError(f"unsupported global element type: {suffix}")
        actual_widths[op].add(int(width[1]) // 8)
    expected_widths = {
        op: {buffers[a.pointer].width for a in accesses if a.operation == operation}
        for op, operation in (("ld", "load"), ("st", "store"))
    }
    return {
        "status": "proved"
        if abi_ok and actual_widths == expected_widths
        else "rejected",
        "abi_matches": abi_ok,
        "ptx_element_bytes": {
            op: sorted(values) for op, values in actual_widths.items()
        },
    }


def ptx_instructions(source):
    """Reader for the scalar ReLU PTX subset; reject unfamiliar body syntax."""
    instructions, labels = [], {}
    lines = iter(re.sub(r"//[^\n]*", "", source).splitlines())
    if not any(line.strip() == "{" for line in lines):
        raise ValueError("missing PTX body")
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith((".reg ", ".loc\t", ".loc ")):
            continue
        if line == "}":
            break
        if line.endswith(":"):
            if line[:-1] in labels:
                raise ValueError("duplicate PTX label")
            labels[line[:-1]] = len(instructions)
            continue
        match = re.fullmatch(r"(?:@(!?%\w+)\s+)?([\w.]+)(?:\s+(.*?))?;", line)
        if not match:
            raise ValueError(f"unrecognized PTX statement: {line}")
        guard, op, operands = match.groups()
        instructions.append(
            (
                guard,
                op,
                [arg.strip().strip("{} ").strip() for arg in operands.split(",")]
                if operands
                else [],
            )
        )
    else:
        raise ValueError("unterminated PTX body")
    return instructions, labels


def replay_relu_ptx(path, buffers, n, grid, block, threads):
    """Compare each PTX path and scalar memory site to the checked BF16 layout."""
    data = path.read_bytes()
    source = data.decode()
    metadata = re.search(
        r"\.entry\s+(\w+)\s*\((.*?)\)\s*\.reqntid\s+(\d+)", source, re.DOTALL
    )
    if not metadata or metadata[1] != "fused_relu2" or int(metadata[3]) != threads:
        raise ValueError("unexpected PTX launch ABI")
    if not re.search(
        r"^\.target\s+" + ARCHES[path.parent.name] + r"\s*$", source, re.MULTILINE
    ):
        raise ValueError("unexpected PTX target")
    params = re.findall(
        r"\.param\s+\.(u32|u64)\s+(?:\.ptr\s+\.global\s+\.align\s+1\s+)?(\w+)",
        metadata[2],
    )
    if [kind for kind, _ in params] != ["u64", "u64", "u32", "u64", "u64"]:
        raise ValueError("unexpected PTX parameter layout")
    ins, labels = ptx_instructions(source)
    cta, lane = z3.BitVecs("cta_x thread_x", 32)
    bv = z3.BitVecVal
    launch = z3.And(z3.ULT(cta, grid), z3.ULT(lane, threads))
    base = z3.ZeroExt(32, cta) * block
    domain_count = bv(n, 64)
    inputs = {
        params[0][1]: bv(buffers["x_ptr"].base, 64),
        params[1][1]: bv(buffers["y_ptr"].base, 64),
        params[2][1]: bv(n, 32),
    }
    if block % threads or any(buf.width != 2 for buf in buffers.values()):
        raise ValueError("PTX BF16 contract requires two-byte elements")
    entry = {"%ctaid.x": cta, "%tid.x": lane}
    paths = [(0, entry, TRUE, [], frozenset())]
    differences = []
    completed = []
    while paths:
        pc, registers, condition, memory, visited = paths.pop()
        while pc not in visited and 0 <= pc < len(ins):
            visited = visited | {pc}
            guard, op, args = ins[pc]
            pc += 1

            def val(token, bits, regs=registers):
                value = (
                    regs[token] if token.startswith("%") else bv(int(token, 0), bits)
                )
                if value.size() != bits:
                    raise ValueError(f"wrong register width for {token}")
                return value

            predicate = TRUE
            if guard:
                predicate = registers[guard.lstrip("!")]
                if guard.startswith("!"):
                    predicate = z3.Not(predicate)
            if op in {"bra", "bra.uni"}:
                if guard:
                    paths.append(
                        (
                            pc,
                            registers.copy(),
                            z3.And(condition, z3.Not(predicate)),
                            memory.copy(),
                            visited,
                        )
                    )
                    condition = z3.And(condition, predicate)
                pc = labels[args[0]]
                continue
            if op == "ret" and not guard:
                completed.append(condition)
                for write, buf in ((False, buffers["x_ptr"]), (True, buffers["y_ptr"])):
                    sites = [site for site in memory if site[0] == write]
                    if len(sites) != block // threads:
                        raise ValueError("wrong number of PTX memory sites on a path")
                    for slot, (_, addr, active) in enumerate(sites):
                        index = base + z3.ZeroExt(32, lane) + slot * threads
                        expected = bv(buf.base, 64) + index * buf.width
                        differences.append(
                            z3.And(
                                condition,
                                z3.Or(
                                    active != (index < domain_count),
                                    z3.And(active, addr != expected),
                                ),
                            )
                        )
                break
            if op in {"ld.global.b16", "st.global.b16"}:
                write = op.startswith("st")
                operand = args[0 if write else 1]
                match = re.fullmatch(r"\[\s*(%\w+)\s*(?:\+\s*(\d+))?\s*\]", operand)
                if not match:
                    raise ValueError("invalid PTX global address operand")
                reg, offset = match.groups()
                memory.append((write, val(reg, 64) + int(offset or 0), predicate))
                if not write:
                    registers.pop(args[0], None)
                continue
            if guard:
                raise ValueError("unexpected predicated PTX computation")
            if op in {"ld.param.b64", "ld.param.s32"}:
                expected_width = 64 if op == "ld.param.b64" else 32
                value = inputs[args[1][1:-1].strip()]
                if value.size() != expected_width:
                    raise ValueError("PTX parameter load width mismatch")
                registers[args[0]] = (
                    z3.SignExt(32, value) if expected_width == 32 else value
                )
            elif op == "mov.u32":
                registers[args[0]] = val(args[1], 32)
            elif op in {"mul.wide.u32", "cvt.u64.u32"}:
                value = z3.ZeroExt(32, val(args[1], 32))
                registers[args[0]] = (
                    value * z3.ZeroExt(32, val(args[2], 32))
                    if len(args) == 3
                    else value
                )
            elif op in {"or.b64", "or.b32", "and.b32", "add.s64", "shl.b64"}:
                bits = int(op[-2:])
                operation = {
                    "or": operator.or_,
                    "and": operator.and_,
                    "add": operator.add,
                    "shl": operator.lshift,
                }[op.split(".")[0]]
                registers[args[0]] = operation(val(args[1], bits), val(args[2], bits))
            elif op in {"setp.gt.s64", "setp.lt.s64"}:
                compare = operator.gt if op == "setp.gt.s64" else operator.lt
                registers[args[0]] = compare(val(args[1], 64), val(args[2], 64))
            elif op in {
                "mov.u16",
                "mov.b16",
                "cvt.f32.bf16",
                "setp.le.bf16",
                "selp.f32",
                "mul.f32",
                "cvt.rn.bf16.f32",
            }:
                registers.pop(
                    args[0], None
                )  # Numerical data is outside this address proof.
            else:
                raise ValueError(f"unsupported PTX operation {op}")
        else:
            raise ValueError("cyclic or incomplete PTX path")
    gaps_or_overlaps = [z3.Not(z3.Or(*completed))]
    gaps_or_overlaps.extend(
        z3.And(a, b) for i, a in enumerate(completed) for b in completed[i + 1 :]
    )
    model = witness(
        [launch, z3.Or(*differences, *gaps_or_overlaps)],
        cta=z3.BV2Int(cta),
        thread=z3.BV2Int(lane),
    )
    if model is not None:
        return {
            "status": "rejected",
            "counterexample": model,
            "sha256": sha256(data).hexdigest(),
        }

    # The matched slots partition the element indices. With two-byte aligned,
    # disjoint buffers, equality of indices is also equality of byte ranges.
    index, left_cta, left_lane, left_slot, right_cta, right_lane, right_slot = z3.Ints(
        "element left_cta left_lane left_slot right_cta right_lane right_slot"
    )
    cta_of_index, offset = index / block, index % block
    missing = witness(
        [
            0 <= index,
            index < n,
            z3.Or(
                cta_of_index >= grid,
                cta_of_index * block + offset % threads + offset / threads * threads
                != index,
            ),
        ],
        element=index,
    )
    duplicate = witness(
        [
            0 <= left_cta,
            left_cta < grid,
            0 <= right_cta,
            right_cta < grid,
            0 <= left_lane,
            left_lane < threads,
            0 <= right_lane,
            right_lane < threads,
            0 <= left_slot,
            left_slot < block // threads,
            0 <= right_slot,
            right_slot < block // threads,
            index == left_cta * block + left_lane + left_slot * threads,
            index < n,
            index == right_cta * block + right_lane + right_slot * threads,
            z3.Or(
                left_cta != right_cta, left_lane != right_lane, left_slot != right_slot
            ),
        ],
        element=index,
    )
    return {
        "status": "proved" if missing is None and duplicate is None else "rejected",
        "sha256": sha256(data).hexdigest(),
        "paths": len(completed),
        "bounded_one_writer_byte_coverage": {
            "missing": missing,
            "duplicate": duplicate,
            "elements": n,
            "element_width_bytes": 2,
        },
    }


def lean_layout(name, signature, buffers, accesses, constants, scalars, grid, warps):
    lines = ["import Spec.SpecDefinition", "", "open Spec", ""]
    entries = {}
    for direction, operation in (("Inputs", "load"), ("Outputs", "store")):
        pointers = {
            access.pointer for access in accesses if access.operation == operation
        }
        fields = [
            (pointer, ("ℤ" if buf.dtype.startswith("i") else "α"), buf.shape)
            for pointer, buf in buffers.items()
            if pointer in pointers
        ]
        if direction == "Inputs":
            fields += [
                (arg, "ℤ" if dtype.startswith("i") else "α", ())
                for arg, dtype in signature.items()
                if not dtype.startswith("*")
            ]
        lines.append(f"structure {name}_{direction} (α : Type) where")
        terms = []
        owner = "input" if direction == "Inputs" else "output"
        for field, typ, shape in fields:
            if not shape:
                lines.append(f"  {field} : {typ}")
                terms.append(f"{{ tensor := {owner}.{field}  var := {field} }}")
                continue
            lines.append(f"  {field} : Tensor {typ} [{', '.join(map(str, shape))}]")
            indices = ("i", "j")[: len(shape)]
            offset = " + ".join(
                f"{i} * {s}" if s != 1 else i
                for i, s in zip(indices, buffers[field].strides, strict=True)
            )
            view = f"{owner}.{field}[{', '.join(indices)}]"
            terms.append(f"{{ tensor := {view}  var := {field}  layout := {offset} }}")
        entries[direction] = terms
        lines.append("")
    integer_scalars = {
        arg: value for arg, value in scalars.items() if type(value) is int
    }
    preconditions = [f"input.{arg} = {value}" for arg, value in integer_scalars.items()]
    if name == "softcap_cross_entropy":
        preconditions.append(
            f"(∀ i : Fin {buffers['targets_ptr'].shape[0]}, "
            "(-2147483648 : ℤ) ≤ input.targets_ptr[i] ∧ input.targets_ptr[i] < 2147483648)"
        )
    lines.extend(
        [
            "-- Specialization: "
            + ", ".join(f"{k} = {v}" for k, v in constants.items()),
            f"def {name}_spec {{α : Type}}",
            f"    (math : Unit → {name}_Inputs α → {name}_Outputs α) :",
            f"    KernelSpec ({name}_Inputs α) ({name}_Outputs α) where",
            "  Pre _ input := " + " ∧\n    ".join(preconditions),
            "  f_math := math",
            "  Layout := with (" + ", ".join(signature) + ")",
        ]
    )
    entries["Inputs"].extend(
        [
            f"{{ grid := ({grid}, 1, 1) }}",
            f"{{ block := ({32 * warps}, 1, 1) }}",
            *(
                f"{{ holds := {pointer} % {buf.width} = 0 }}"
                for pointer, buf in buffers.items()
            ),
            *(
                f"{{ holds := {arg} = {value if value >= 0 else f'(Layout.Expr.lit ({value}))'} }}"
                for arg, value in integer_scalars.items()
            ),
        ]
    )
    lines += [
        "    { inputs := [",
        "        " + ",\n        ".join(entries["Inputs"]),
        "      ]",
        "      outputs := [",
        "        " + ",\n        ".join(entries["Outputs"]),
        "      ] }",
    ]
    return "\n".join(lines)


def audit_kernel(name, worktrees=ROOT.parent / "halo_wt", *, mutation=None):
    function, source_hash, signature, constants, scalars, grid, warps, track_id = (
        read_kernel(
            name,
            worktrees,
            mutation,
        )
    )
    views, buffers, axes, domain, legal = layout_contract(
        name, signature, scalars, constants, grid
    )
    accesses = extract_accesses(function, scalars, constants, signature, axes, domain)
    checks = check_accesses(
        name, accesses, views, buffers, scalars, constants, domain, legal
    )
    widths = {}
    for subdir, arch in ARCHES.items():
        path = ROOT / "reports/ptx_dumps" / subdir / f"track{track_id:02d}__{name}.ptx"
        try:
            widths[arch] = check_ptx_widths(path, name, signature, buffers, accesses)
        except (OSError, ValueError) as exc:
            widths[arch] = {"status": "unknown", "reason": str(exc)}
    statuses = {check["status"] for check in widths.values()}
    checks["typed_width"] = {
        "status": "rejected"
        if "rejected" in statuses
        else "unknown"
        if "unknown" in statuses
        else "proved",
        "scope": "runtime ABI widths and global load/store element widths; not a pointer-provenance check",
        "ptx": widths,
    }
    binary_checks = {}
    if mutation is None and name == "fused_relu2":
        for subdir, arch in ARCHES.items():
            path = (
                ROOT / "reports/ptx_dumps" / subdir / f"track{track_id:02d}__{name}.ptx"
            )
            try:
                binary_checks[arch] = replay_relu_ptx(
                    path,
                    buffers,
                    scalars["n_elements"],
                    grid,
                    constants["BLOCK_SIZE"],
                    warps * 32,
                )
            except (Inconclusive, OSError, ValueError, KeyError) as exc:
                binary_checks[arch] = {"status": "unknown", "reason": str(exc)}
    else:
        binary_checks = {
            arch: {"status": "unknown", "reason": "no PTX replay for this source case"}
            for arch in ARCHES.values()
        }
    return {
        "kernel": name,
        "source_sha256": source_hash,
        "abi": [
            {"position": pos, "binding": arg, "type": dtype}
            for pos, (arg, dtype) in enumerate(signature.items())
        ],
        "constexpr": constants,
        "launch": {
            "grid": [grid, 1, 1],
            "threads_per_cta": warps * 32,
            "scalars": scalars,
        },
        "buffers": {
            pointer: {**vars(buf), "width_bytes": buf.width}
            for pointer, buf in buffers.items()
        },
        "accesses": [
            {
                "operation": access.operation,
                "pointer": access.pointer,
                "line": access.line,
                "source_element_offset": access.source_offset,
                "source_mask": access.source_mask,
                "path": access.source_control,
                "element_offset": str(access.offset),
                "byte_offset": str(
                    z3.simplify(access.offset * buffers[access.pointer].width)
                ),
                "mask": str(access.mask),
            }
            for access in accesses
        ],
        "checks": checks,
        "ptx_address_and_mask_equivalence": binary_checks,
        "spec_layout": lean_layout(
            name, signature, buffers, accesses, constants, scalars, grid, warps
        ),
    }


MUTATIONS = {
    "wrong_stride": ("softcap_cross_entropy", "address_equivalence"),
    "bad_tail_mask": ("fused_relu2", "tail_mask"),
    "int32_wrap": ("softcap_cross_entropy", "no_int32_or_int64_wrap"),
}


def write_reports(worktrees, directory):
    kernels = [audit_kernel(name, worktrees) for name in CASES]
    mutations = []
    for mutation, (name, check) in MUTATIONS.items():
        result = audit_kernel(name, worktrees, mutation=mutation)
        evidence = result["checks"][check]
        mutations.append(
            {
                "mutation": mutation,
                "kernel": name,
                "check": check,
                **evidence,
                "launch_witness": result["checks"]["legal_launch"]["witness"],
            }
        )
    scope = (
        "Checks cover the listed fixed launches with disjoint allocations. The ABI and launch "
        "specialization come from the compile and caller contracts; address and mask expressions "
        "come from the Triton AST. Z3 checks address arithmetic, not numerical results. "
        "CE target values are signed 32-bit integers stored as i64; its gather uses the extracted guard. Only ReLU² has PTX replay."
    )
    report = {
        "scope": scope,
        "solver": {"memory_mb": 512, "timeout_ms": 2000},
        "kernels": kernels,
        "mutations": mutations,
    }
    output = directory / "spec_layout_audit"
    output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    lines = [
        "# Triton spec_layout audit",
        "",
        scope,
        "",
        "| Kernel | Source checks | PTX address and mask |",
        "| --- | --- | --- |",
    ]
    for kernel in kernels:
        source = ", ".join(
            f"{name}: {check['status']}" for name, check in kernel["checks"].items()
        )
        binary = ", ".join(
            f"{arch}: {check['status']}"
            for arch, check in kernel["ptx_address_and_mask_equivalence"].items()
        )
        lines.append(f"| {kernel['kernel']} | {source} | {binary} |")
    lines += ["", "## Negative mutations", ""]
    for row in mutations:
        explanation = ", ".join(
            f"{k}={v}" for k, v in row.get("counterexample", {}).items() if v
        )
        lines.append(
            f"- `{row['mutation']}`: {row['status']} by `{row['check']}` ({explanation})."
        )
    for kernel in kernels:
        lines += [
            "",
            f"## {kernel['kernel']}",
            "",
            f"Legal launch: `{kernel['checks']['legal_launch']['witness']}`.",
            "",
            "| Access | Buffer | Element offset | Mask | Path |",
            "| --- | --- | --- | --- | --- |",
        ]
        for site in kernel["accesses"]:
            control = "; ".join(site["path"]) or "always"
            lines.append(
                f"| {site['operation']} | {site['pointer']} | `{site['source_element_offset']}` | "
                f"`{site['source_mask']}` | `{control}` |"
            )
        lines += ["", "```lean", kernel["spec_layout"], "```"]
    output.with_suffix(".md").write_text("\n".join(lines) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worktrees", type=Path, default=ROOT.parent / "halo_wt")
    parser.add_argument("--output", type=Path, default=ROOT / "reports")
    args = parser.parse_args()
    report = write_reports(args.worktrees, args.output)
    if (
        any(row["status"] != "rejected" for row in report["mutations"])
        or any(
            check["status"] != "proved"
            for kernel in report["kernels"]
            for check in kernel["checks"].values()
        )
        or any(
            check["status"] != "proved"
            for check in report["kernels"][0][
                "ptx_address_and_mask_equivalence"
            ].values()
        )
    ):
        raise SystemExit("layout checks did not meet expectations; see the audit")
