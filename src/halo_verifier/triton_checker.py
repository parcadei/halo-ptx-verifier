"""Analyze Triton source without importing or running it."""

import ast
import re
from dataclasses import dataclass

import z3

from ._smt import negative_infinity_nan, witness
from .models import Finding, KernelReport, Severity

_FUNCTION = (ast.FunctionDef, ast.AsyncFunctionDef)
_IO = {"tl.load", "tl.store"}
_REDUCTIONS = {
    "tl.sum",
    "tl.max",
    "tl.dot",
    "tl.exp",
    "tl.exp2",
    "tl.math.exp",
    "tl.math.exp2",
}
_EXP = {"tl.exp", "tl.exp2", "tl.math.exp", "tl.math.exp2"}
_POINTER_OPS = (ast.Add, ast.Sub, ast.Mult)
_INTEGER_OPS = (*_POINTER_OPS, ast.FloorDiv, ast.Mod)
_WIDE_DTYPES = {"tl.int64", "tl.uint64"}
_HOPPER = re.compile(r"hopper|sm_?90|(?:^|_)tma(?:_|$)|quack", re.IGNORECASE)


def _name(node):
    if isinstance(node, ast.Call):
        return _name(node.func)
    if isinstance(node, ast.Attribute):
        return f"{_name(node.value)}.{node.attr}"
    if isinstance(node, ast.Name):
        return node.id
    return ""


def _call(node):
    return _name(node.func) if isinstance(node, ast.Call) else ""


def _jit(node):
    return any(_name(decorator) == "triton.jit" for decorator in node.decorator_list)


def _literal(node, value):
    return (
        isinstance(node, ast.Constant)
        and type(node.value) is type(value)
        and node.value == value
    )


def _kw(call, key, position):
    value = next((kw.value for kw in call.keywords if kw.arg == key), None)
    if value is None and len(call.args) > position:
        value = call.args[position]
    return value if not _literal(value, None) else None


@dataclass(frozen=True)
class Choice:
    values: tuple


class Flow:
    """Record lexical definitions at uses and guards for supported statement forms."""

    def __init__(self, statements):
        self.nodes = []
        self.uses = {}
        self.guards = {}
        self.selections = {}
        self.shapes = {}
        self.shape_ids = {}
        self._block(statements, {}, ())

    def _expr(self, node, env, guards, selections=()):
        self.nodes.append(node)
        self.guards[node] = guards
        if (
            isinstance(node, ast.Name)
            and isinstance(node.ctx, ast.Load)
            and node.id in env
        ):
            self.uses[node] = env[node.id]
        if _call(node) in _EXP:
            self.selections[node] = selections
        is_where = _call(node) == "tl.where" and len(node.args) == 3
        for child in ast.iter_child_nodes(node):
            # A mask on the result of a reduction cannot guard its input lanes.
            selected = selections if isinstance(node, (ast.BinOp, ast.UnaryOp)) else ()
            if is_where and child in node.args[1:]:
                selected = (*selections, (node.args[0], child is node.args[1]))
            self._expr(child, env, guards, selected)

    def _bind(self, target, value, env):
        if isinstance(target, ast.Name):
            env[target.id] = value
        if isinstance(target, (ast.Tuple, ast.List)):
            if isinstance(value, (ast.Tuple, ast.List)) and len(target.elts) == len(
                value.elts
            ):
                for item, source in zip(target.elts, value.elts):
                    self._bind(item, source, env)
            elif _call(value).endswith(".get_device_capability"):
                for index, item in enumerate(target.elts):
                    self._bind(
                        item, ast.Subscript(value=value, slice=ast.Constant(index)), env
                    )

    def _block(self, statements, env, guards):
        for stmt in statements:
            if isinstance(stmt, (*_FUNCTION, ast.ClassDef)):
                continue
            if isinstance(stmt, ast.If):
                self._expr(stmt.test, env, guards)
                branches = []
                for branch, truth in ((stmt.body, True), (stmt.orelse, False)):
                    branch_env, branch_guards = self._block(
                        branch, env.copy(), (*guards, (stmt.test, truth))
                    )
                    if branch_guards is not None:
                        branches.append((branch_env, branch_guards))
                if not branches:
                    return env, None
                if len(branches) == 1:
                    env, guards = branches[0]
                    continue
                self._merge(env, branches[0][0], branches[1][0])
                continue
            if isinstance(stmt, (ast.For, ast.While, ast.With)):
                for child in ast.iter_child_nodes(stmt):
                    if not isinstance(child, ast.stmt):
                        self._expr(child, env, guards)
                after, _ = self._block(stmt.body, env.copy(), guards)
                self._merge(env, env.copy(), after)
                self._block(getattr(stmt, "orelse", []), env, guards)
                continue
            self._expr(stmt, env, guards)
            if isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    self._bind(target, stmt.value, env)
            if isinstance(stmt, ast.AnnAssign) and stmt.value:
                self._bind(stmt.target, stmt.value, env)
            if isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name):
                left = ast.Name(id=stmt.target.id, ctx=ast.Load())
                left.lineno = stmt.lineno
                product = ast.BinOp(left=left, op=stmt.op, right=stmt.value)
                product.lineno = stmt.lineno
                self._expr(product, env, guards)
                self._bind(stmt.target, product, env)
            if isinstance(stmt, ast.Assert):
                guards = (*guards, (stmt.test, True))
            if (
                isinstance(stmt, ast.Expr)
                and _call(stmt.value) == "tl.static_assert"
                and stmt.value.args
            ):
                guards = (*guards, (stmt.value.args[0], True))
            if isinstance(stmt, (ast.Return, ast.Raise, ast.Break, ast.Continue)):
                return env, None
        return env, guards

    @staticmethod
    def _merge(env, left, right):
        for key in left.keys() | right.keys():
            old, new = left.get(key), right.get(key)
            env[key] = old if old is new else Choice((old, new))

    def resolve(self, node):
        while isinstance(node, ast.Name) and node in self.uses:
            node = self.uses[node]
        return node

    def dependencies(self, start):
        pending, seen = [start], set()
        while pending:
            node = self.resolve(pending.pop())
            if node in seen or node is None:
                continue
            seen.add(node)
            yield node
            if isinstance(node, Choice):
                pending.extend(node.values)
            else:
                pending.extend(ast.iter_child_nodes(node))

    def shape(self, node):
        node = self.resolve(node)
        if isinstance(node, list):
            return tuple(self.shape(value) for value in node)
        if not isinstance(node, (ast.AST, Choice)):
            return (type(node), node)
        if node not in self.shapes:
            if isinstance(node, Choice):
                key = (Choice, *(self.shape(value) for value in node.values))
            else:
                key = (
                    type(node),
                    *(self.shape(value) for _, value in ast.iter_fields(node)),
                )
            self.shapes[node] = self.shape_ids.setdefault(key, len(self.shape_ids))
        return self.shapes[node]

    def facts(self, condition, truth, *, tensor=False):
        node = self.resolve(condition)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            yield from self.facts(node.operand, not truth, tensor=tensor)
        elif isinstance(node, ast.BoolOp) and isinstance(
            node.op, ast.And if truth else ast.Or
        ):
            for value in node.values:
                yield from self.facts(value, truth, tensor=tensor)
        elif (
            tensor
            and isinstance(node, ast.BinOp)
            and isinstance(node.op, ast.BitAnd if truth else ast.BitOr)
        ):
            for value in (node.left, node.right):
                yield from self.facts(value, truth, tensor=tensor)
        else:
            yield node, truth


def _wide(flow, node):
    node = flow.resolve(node)
    if isinstance(node, Choice):
        return all(_wide(flow, value) for value in node.values)
    if isinstance(node, ast.Subscript):
        return _wide(flow, node.value)
    if isinstance(node, ast.BinOp) and isinstance(node.op, _INTEGER_OPS):
        return _wide(flow, node.left) or _wide(flow, node.right)
    if not isinstance(node, ast.Call):
        return False
    op = _call(node)
    if op == "tl.int64":
        return True
    if op in {"tl.maximum", "tl.minimum", "tl.where"}:
        operands = node.args[1:3] if op == "tl.where" else node.args[:2]
        return any(_wide(flow, operand) for operand in operands)
    if isinstance(node.func, ast.Attribute) and node.func.attr == "to":
        position = 0
    else:
        position = {"tl.full": 2, "tl.cast": 1}.get(op, len(node.args))
    return _name(flow.resolve(_kw(node, "dtype", position))) in _WIDE_DTYPES


def _index(flow, node):
    return any(
        _call(part) in {"tl.program_id", "tl.arange"}
        or isinstance(part, ast.Name)
        and re.fullmatch(r"(?:w+_)?(?:row|rows|pid|row_idx)", part.id)
        for part in flow.dependencies(node)
    )


def _stride(flow, node):
    return any(
        isinstance(part, ast.Name) and "stride" in part.id.lower()
        for part in (node, *flow.dependencies(node))
    )


def _offset_model(flow, access, index, stride):
    rows, row, step = z3.Ints("rows row stride")
    scalar, origin = flow.resolve(stride), flow.resolve(index)
    constraints = [row >= 0, row < rows, rows <= 2**31, step > 0, step < 2**31]
    if isinstance(scalar, ast.Constant) and type(scalar.value) is int:
        constraints.append(step == scalar.value)
    if _call(origin) == "tl.arange" and len(origin.args) == 2:
        end = flow.resolve(origin.args[1])
        if isinstance(end, ast.Constant) and type(end.value) is int:
            constraints.append(row < end.value)
    if isinstance(origin, ast.BinOp) and isinstance(origin.op, ast.Mod):
        end = flow.resolve(origin.right)
        if isinstance(end, ast.Constant) and type(end.value) is int and end.value > 0:
            constraints.append(row < end.value)
    for condition, truth in flow.guards[access]:
        for test, active in flow.facts(condition, truth):
            if not active or not isinstance(test, ast.Compare) or len(test.ops) != 1:
                continue
            if (
                isinstance(test.ops[0], ast.Lt)
                and isinstance(test.left, ast.Name)
                and (test.left.id == "rows" or test.left.id.startswith("n_rows"))
                and isinstance(test.comparators[0], ast.Constant)
                and type(test.comparators[0].value) is int
            ):
                constraints.append(rows < test.comparators[0].value)
    offset = row * step
    return witness(
        [*constraints, offset >= 2**31], rows=rows, row=row, stride=step, offset=offset
    )


def _pointer_dependencies(flow, address):
    pending, seen = [address], set()
    while pending:
        node = flow.resolve(pending.pop())
        if node in seen:
            continue
        seen.add(node)
        yield node
        if isinstance(node, Choice):
            pending.extend(node.values)
        if isinstance(node, ast.BinOp) and isinstance(node.op, _POINTER_OPS):
            pending.extend((node.left, node.right))
        if isinstance(node, ast.Subscript):
            pending.append(node.value)
        if isinstance(node, ast.Call) and (
            _call(node)
            in {
                "tl.multiple_of",
                "tl.max_contiguous",
                "tl.reshape",
                "tl.broadcast_to",
                "tl.expand_dims",
                "tl.trans",
                "tl.cast",
                "tl.int64",
            }
        ):
            pending.extend(node.args[:1])
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "to"
        ):
            pending.append(node.func.value)


def _aligned(flow, call, tile, pointer_terms):
    block = flow.shape(tile.args[1])
    has_tile_step = any(
        isinstance(term, ast.BinOp)
        and isinstance(term.op, ast.Mult)
        and any(
            flow.shape(step) == block and _call(flow.resolve(pid)) == "tl.program_id"
            for step, pid in ((term.left, term.right), (term.right, term.left))
        )
        for term in pointer_terms
    )
    if not has_tile_step:
        return False
    # shortcut: a single tiled axis with an explicit extent contract; launch grids are not inferred.
    for condition, truth in flow.guards[call]:
        for test, active in flow.facts(condition, truth):
            if not isinstance(test, ast.Compare) or len(test.ops) != 1:
                continue
            equal = isinstance(test.ops[0], ast.Eq) and active
            unequal = isinstance(test.ops[0], ast.NotEq) and not active
            if not (equal or unequal):
                continue
            right = test.comparators[0]
            for mod, zero in (
                (flow.resolve(test.left), right),
                (flow.resolve(right), test.left),
            ):
                if (
                    isinstance(mod, ast.BinOp)
                    and isinstance(mod.op, ast.Mod)
                    and flow.shape(mod.right) == block
                    and _literal(flow.resolve(zero), 0)
                ):
                    return True
    return False


def _neg_inf(flow, node):
    node = flow.resolve(node)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        positive = flow.resolve(node.operand)
        if _name(positive) == "math.inf":
            return True
        if _call(positive) == "float" and positive.args:
            value = flow.resolve(positive.args[0])
            return isinstance(value, ast.Constant) and str(value.value).lower() in {
                "inf",
                "infinity",
            }
    if not isinstance(node, ast.Call):
        return False
    if _call(node) == "float" and node.args:
        arg = flow.resolve(node.args[0])
        return isinstance(arg, ast.Constant) and str(arg.value).lower() in {
            "-inf",
            "-infinity",
        }
    if _call(node) == "tl.full":
        return _neg_inf(flow, _kw(node, "value", 1))
    return False


def _finite_guard(flow, condition, truth, candidates):
    for test, active in flow.facts(condition, truth, tensor=True):
        if not isinstance(test, ast.Compare) or len(test.ops) != 1:
            continue
        if not isinstance(test.ops[0], ast.NotEq if active else ast.Eq):
            continue
        left, right = test.left, test.comparators[0]
        if any(
            flow.shape(value) in candidates and _neg_inf(flow, other)
            for value, other in ((left, right), (right, left))
        ):
            return True
    return False


def _softmax_difference(flow, node):
    diff = flow.resolve(node)
    if isinstance(diff, Choice):
        for value in diff.values:
            yield from _softmax_difference(flow, value)
    if _call(diff) == "tl.where" and len(diff.args) == 3:
        condition, yes, no = diff.args
        for branch, active in ((yes, True), (no, False)):
            for candidate in _softmax_difference(flow, branch):
                if not _finite_guard(flow, condition, active, candidate):
                    yield candidate
    if _call(diff) in {"tl.minimum", "tl.maximum", "tl.clamp"}:
        clamp = _call(diff) == "tl.clamp"
        propagate = _kw(diff, "propagate_nan", 3 if clamp else 2)

        def numeric(arg):
            arg = flow.resolve(arg)
            if isinstance(arg, ast.UnaryOp) and isinstance(
                arg.op, (ast.USub, ast.UAdd)
            ):
                arg = flow.resolve(arg.operand)
            return isinstance(arg, ast.Constant) and type(arg.value) in {float, int}

        bounded = (
            len(diff.args) == 3 and all(numeric(arg) for arg in diff.args[1:])
            if clamp
            else any(numeric(arg) for arg in diff.args)
        )
        if (
            propagate is not None
            and not _name(flow.resolve(propagate)).endswith(".NONE")
        ) or not bounded:
            for arg in diff.args:
                yield from _softmax_difference(flow, arg)
    if isinstance(diff, ast.UnaryOp):
        yield from _softmax_difference(flow, diff.operand)
    if isinstance(diff, ast.BinOp) and isinstance(diff.op, ast.Mult):
        for value in (diff.left, diff.right):
            yield from _softmax_difference(flow, value)
    if not isinstance(diff, ast.BinOp) or not isinstance(diff.op, ast.Sub):
        return
    old, new = diff.left, flow.resolve(diff.right)
    if (
        _neg_inf(flow, old)
        and _call(new) == "tl.maximum"
        and any(flow.shape(arg) == flow.shape(old) for arg in new.args)
    ):
        yield flow.shape(old), flow.shape(new)


def _unfilled_loads(flow, expression):
    pending = [(expression, frozenset())]
    seen = set()
    while pending:
        node, fills = pending.pop()
        node = flow.resolve(node)
        if node is None or (node, fills) in seen:
            continue
        seen.add((node, fills))
        if _call(node) == "tl.load":
            mask = _kw(node, "mask", 1)
            if (
                mask is not None
                and not _literal(flow.resolve(mask), True)
                and _kw(node, "other", 2) is None
                and flow.shape(mask) not in fills
            ):
                yield node
            continue
        if _call(node) == "tl.where" and len(node.args) == 3:
            test, yes, no = node.args
            pending.extend(((yes, fills | {flow.shape(test)}), (no, fills)))
        elif isinstance(node, Choice):
            pending.extend((value, fills) for value in node.values)
        else:
            pending.extend((child, fills) for child in ast.iter_child_nodes(node))


def _kernel(function, path):
    report = KernelReport(function.name, path)
    flow = Flow(function.body)

    def add(code, node, message, model=None, severity=Severity.P1_HIGH):
        report.findings.append(
            Finding(
                code, severity, message, node.lineno, function.name, path, model or {}
            )
        )

    seen = set()
    for node in flow.nodes:
        if not isinstance(node, ast.Call):
            continue
        op = _call(node)
        pointer = _kw(node, "pointer", 0) if op in _IO else None
        if pointer is not None:
            terms = list(_pointer_dependencies(flow, pointer))
            products = [
                term
                for term in terms
                if isinstance(term, ast.BinOp)
                and isinstance(term.op, ast.Mult)
                and not _wide(flow, term)
            ]
            for product in products:
                for index, stride in (
                    (product.left, product.right),
                    (product.right, product.left),
                ):
                    if (
                        product not in seen
                        and _index(flow, index)
                        and _stride(flow, stride)
                    ):
                        seen.add(product)
                        model = _offset_model(flow, node, index, stride)
                        if model is not None:
                            add(
                                "TRITON_INT32_OFFSET_OVERFLOW",
                                product,
                                "An index-times-stride product can wrap before pointer addition.",
                                model,
                            )
            tiles = [
                part
                for part in terms
                if _call(part) == "tl.arange"
                and len(part.args) == 2
                and _literal(flow.resolve(part.args[0]), 0)
                and not _literal(flow.resolve(part.args[1]), 1)
            ]
            mask = _kw(node, "mask", 1 if op == "tl.load" else 2)
            has_mask = mask is not None and not _literal(flow.resolve(mask), True)
            if (
                tiles
                and not has_mask
                and not all(_aligned(flow, node, tile, terms) for tile in tiles)
            ):
                add(
                    "TRITON_UNMASKED_TILE_IO",
                    node,
                    "Unmasked vector I/O has no proved full-tile extent.",
                    severity=Severity.P2_INFO,
                )

        if op in _REDUCTIONS:
            for arg in node.args:
                for load in _unfilled_loads(flow, arg):
                    if load not in seen:
                        seen.add(load)
                        add(
                            "TRITON_MASKED_LOAD_MISSING_OTHER",
                            load,
                            f"Masked-off load values can reach {op} without an explicit fill value.",
                        )

        if op in _EXP and node.args:
            for candidate in _softmax_difference(flow, node.args[0]):
                guarded = any(
                    _finite_guard(flow, cond, truth, candidate)
                    for cond, truth in (*flow.guards[node], *flow.selections[node])
                )
                if not guarded:
                    add(
                        "TRITON_ONLINE_SOFTMAX_NAN",
                        node,
                        "An all-negative-infinity tile can feed NaN to an exponential.",
                        negative_infinity_nan(),
                    )
                    break
    return report


def _capability_major(flow, node):
    expr = flow.resolve(node)
    return (
        isinstance(expr, ast.Subscript)
        and _literal(flow.resolve(expr.slice), 0)
        and _call(flow.resolve(expr.value)).split(".")[-1] == "get_device_capability"
    )


def _hopper_context(name, nodes):
    return bool(
        _HOPPER.search(name)
        or any(
            _HOPPER.search(_name(node))
            for node in nodes
            if isinstance(node, (ast.Name, ast.Attribute))
        )
    )


def _host(name, statements, path, module_context):
    report = KernelReport(name, path)
    flow = Flow(statements)
    if not _hopper_context(name, flow.nodes) and not module_context:
        return report
    for node in flow.nodes:
        if not isinstance(node, ast.Compare) or len(node.ops) != 1:
            continue
        lhs, rhs = node.left, node.comparators[0]
        operator = node.ops[0]
        if isinstance(operator, ast.LtE):
            lhs, rhs = rhs, lhs
        if not (
            isinstance(operator, (ast.GtE, ast.LtE))
            and _literal(flow.resolve(rhs), 9)
            and _capability_major(flow, lhs)
        ):
            continue
        constraining = [
            test
            for test, truth in flow.guards[node]
            for test, active in flow.facts(test, truth)
            if active
        ]

        # Do not treat an already restricted path as admitting newer devices.
        def exact(test):
            return (
                isinstance(test, ast.Compare)
                and len(test.ops) == 1
                and isinstance(test.ops[0], ast.Eq)
                and any(
                    _capability_major(flow, a) and _literal(flow.resolve(b), 9)
                    for a, b in (
                        (test.left, test.comparators[0]),
                        (test.comparators[0], test.left),
                    )
                )
            )

        if any(exact(test) for test in constraining):
            continue
        if any(
            isinstance(parent, ast.BoolOp)
            and isinstance(parent.op, ast.And)
            and node in parent.values
            and any(exact(test) for test in parent.values)
            for parent in flow.nodes
        ):
            continue
        major = z3.Int("major")
        model = witness(
            [major >= 9, major > 9, major <= 10], accepted_major=major, required_major=9
        )
        report.findings.append(
            Finding(
                "HOST_HOPPER_CAPABILITY_LEAK",
                Severity.P1_HIGH,
                "A Hopper-specific capability gate also accepts newer architectures.",
                node.lineno,
                name,
                path,
                model,
            )
        )
    return report


def check_triton(text: str, path: str = "") -> list[KernelReport]:
    """Return reports for every JIT kernel and host code with matching findings."""
    module = ast.parse(text, filename=path or "<python>")
    module_context = _hopper_context(path, [])
    reports = []
    host_reports = [_host("<module>", module.body, path, module_context)]
    for node in ast.walk(module):
        if isinstance(node, _FUNCTION):
            if _jit(node):
                reports.append(_kernel(node, path))
            else:
                host_reports.append(_host(node.name, node.body, path, module_context))
        if isinstance(node, ast.ClassDef):
            host_reports.append(_host(node.name, node.body, path, module_context))
    reports.extend(report for report in host_reports if report.findings)
    return reports
