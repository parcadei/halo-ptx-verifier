"""Parse and check the PTX instruction subset used by the five rules."""

import re
from bisect import bisect_left
from collections import defaultdict
from dataclasses import dataclass

import z3

from ._smt import negative_infinity_nan, witness
from .models import Finding, KernelReport, Severity

_COMMENT = re.compile(r"//[^\n]*|/\*[\s\S]*?\*/")
_ENTRY = re.compile(r"\.(?:entry|func)\s+(?:\([^)]*\)\s*)?([\w$]+)[^{;]*\{")
_REG = re.compile(r"%[\w.$]+")
_TOKEN = re.compile(
    r"(?m)^\s*\.(?:version|target|address_size|loc|file|pragma)\b[^\n]*"
    r"|(?<![\w$])([\w$]+):(?!:)|([^;{}\s][^;]*);"
)
_OP = re.compile(r"(?:(@!?%[\w.$]+)\s+)?([\w.]+(?:::[\w.]+)*)\s*(.*)", re.DOTALL)
_STORE_2D = re.compile(r"^cp\.async\.bulk\.tensor\.2d\.global\.shared(?=[:.]|$)")
_NEG_INF = {"0fff800000", "-inf", "-infinity"}


def _split_operands(text):
    depth, begin = 0, 0
    for i, char in enumerate(text):
        if char in "[{(":
            depth += 1
        elif char in "]})":
            depth -= 1
        elif char == "," and not depth:
            yield text[begin:i].strip()
            begin = i + 1
    if text:
        yield text[begin:].strip()


@dataclass(frozen=True)
class Instruction:
    op: str
    args: tuple[str, ...]
    pred: str
    line: int

    @property
    def outputs(self):
        if not self.args or self.op.startswith(
            (
                "st.",
                "cp.",
                "bar.",
                "mbarrier.init",
                "bra",
                "exit",
                "ret",
                "red.",
                "TMA_",
            )
        ):
            return ()
        return tuple(_REG.findall(self.args[0]))


class Program:
    def __init__(self, text, first_line):
        self.instructions = []
        self.labels = {}
        self.definitions = defaultdict(list)
        self.predicates = set()
        self._expressions = {}
        for match in _TOKEN.finditer(text):
            label, statement = match.groups()
            if label:
                self.labels[label] = len(self.instructions)
            if not statement or statement.startswith("."):
                continue
            parsed = _OP.fullmatch(statement)
            if not parsed:
                continue
            pred, op, operands = parsed.groups()
            line = first_line + text.count("\n", 0, match.start(2))
            inst = Instruction(
                op, tuple(_split_operands(operands)), (pred or "")[1:], line
            )
            self.instructions.append(inst)
            for name in inst.outputs:
                self.definitions[name].append(len(self.instructions) - 1)
            if op.startswith(("elect.sync", "setp.")):
                self.predicates.add(
                    operands.split(",", 1)[0]
                    .split("|")[-1 if op.startswith("elect.") else 0]
                    .strip()
                )

    def edges(self, index):
        inst = self.instructions[index]
        if inst.op.startswith("bra") and inst.args and inst.args[0] in self.labels:
            yield self.labels[inst.args[0]], inst.pred
        if inst.pred or not inst.op.startswith(("bra", "ret", "exit", "trap")):
            yield index + 1, negated(inst.pred) if inst.pred else ""

    def reaches(self, start, dest, *, blocked=()):
        pending, seen = [start], set(blocked)
        while pending:
            index = pending.pop()
            if index in seen or index >= len(self.instructions):
                continue
            if index == dest:
                return True
            seen.add(index)
            pending.extend(target for target, _ in self.edges(index))
        return False

    def requires(self, index, pred):
        inst = self.instructions[index]
        if inst.pred == pred:
            return True
        # Only branch edges express a control-flow predicate.
        pending, seen = [0], set()
        while pending:
            current = pending.pop()
            if current in seen or current >= len(self.instructions):
                continue
            if current == index:
                return False
            seen.add(current)
            for target, fact in self.edges(current):
                if (
                    self.instructions[current].op.startswith("bra")
                    and fact == pred
                    and self.definition(current, bare(pred))
                    == self.definition(index, bare(pred))
                ):
                    continue
                pending.append(target)
        return True

    def definition(self, index, operand):
        definitions = self.definitions.get(operand, ())
        position = bisect_left(definitions, index)
        return definitions[position - 1] if position else None

    def predicate_definitions(self, index):
        for name in sorted(self.predicates):
            source = self.definition(index, name)
            if (
                source is not None
                and not self.instructions[source].pred
                and not self.reaches(0, index, blocked=[source])
            ):
                yield name, source

    def expression(self, index, operand):
        # shortcut: lexical reaching definitions, upgrade to SSA for register merges.
        operand = operand.strip("[] ")
        source = self.definition(index, operand)
        if source is None:
            return operand
        key = (source, operand)
        if key not in self._expressions:
            inst = self.instructions[source]
            if inst.op.startswith("ld.param") and len(inst.args) >= 2:
                expression = inst.args[1].strip("[] ")
            elif inst.op.startswith("ld.global"):
                expression = f"{operand}@{source}"
            elif inst.op.startswith(("mov.", "cvt.", "cvta.")) and len(inst.args) == 2:
                expression = self.expression(source, inst.args[1])
            else:
                expression = (
                    inst.op,
                    *(self.expression(source, arg) for arg in inst.args[1:]),
                )
            self._expressions[key] = expression
        return self._expressions[key]

    def dependencies(self, index, operands):
        pending = [(index, operand) for operand in operands]
        seen = set()
        while pending:
            use, operand = pending.pop()
            for register in _REG.findall(operand):
                source = self.definition(use, register)
                if source is not None and source not in seen:
                    seen.add(source)
                    inst = self.instructions[source]
                    if inst.op.startswith(
                        (
                            "add.",
                            "sub.",
                            "mul.",
                            "mad.",
                            "shl.",
                            "or.",
                            "mov.",
                            "cvt.",
                            "cvta.",
                            "fma.",
                            "selp.",
                        )
                    ):
                        pending.extend((source, arg) for arg in inst.args[1:])
        return seen


def bare(pred):
    return pred.removeprefix("!")


def negated(pred):
    return bare(pred) if pred.startswith("!") else "!" + pred


def _integer(value):
    try:
        return int(value, 0)
    except (TypeError, ValueError):
        return None


def _single_lane(program, index):
    for name, source in program.predicate_definitions(index):
        inst = program.instructions[source]
        if (
            inst.op.startswith("elect.sync")
            and inst.args
            and "|" in inst.args[0]
            and name == inst.args[0].split("|")[-1].strip()
            and program.requires(index, name)
        ):
            return inst
        if (
            not inst.op.startswith(("setp.eq.", "setp.ne."))
            or len(inst.args) != 3
            or name != inst.args[0].split("|")[0].strip()
        ):
            continue
        left, right = (program.expression(source, arg) for arg in inst.args[1:])
        for lane, number in ((left, right), (right, left)):
            limit = 32 if lane == "%laneid" else 1024 if lane == "%tid.x" else 0
            value = _integer(number)
            pred = name if inst.op.startswith("setp.eq.") else "!" + name
            if (
                value is not None
                and 0 <= value < limit
                and program.requires(index, pred)
            ):
                return inst
    return None


def _overlap(aligned, clamped, block=None, rows=None):
    groups, m, tile, group, x, row = z3.Ints("G M BLOCK_M cta_y cta_x row")
    first = group * m + x * tile
    next_group = (group + 1) * m
    constraints = [
        groups >= 2,
        groups <= 65535,
        group >= 0,
        group + 1 < groups,
        m > 0,
        m < 2**32,
        tile >= 1,
        tile <= 256,
        x >= 0,
        x * tile < m,
        first <= row,
        row < first + tile,
        next_group <= row,
        row < next_group + tile,
        row < groups * m,
    ]
    if aligned:
        constraints.append(m % tile == 0)
    if clamped:
        constraints.append(row < next_group)
    if block is not None:
        constraints.append(tile == block)
    if rows is not None:
        constraints.append(m == rows)
    # The two half-open intervals cannot overlap if an aligned group's final tile fits.
    if aligned:
        constraints.append(first + tile <= next_group)
    return witness(
        constraints,
        G=groups,
        M=m,
        BLOCK_M=tile,
        cta_y=group,
        cta_x=x,
        peer_cta_y=group + 1,
        peer_cta_x=0,
        row=row,
    )


def _deadlock(synchronized):
    width, leader_wait, issue0, done0, wait1, issue1, done1, peer_poll = z3.Ints(
        "W leader_wait issue0 done0 wait1 issue1 done1 peer_poll"
    )
    phase0, observed = z3.Ints("phase0 observed")
    # A reusable two-phase handshake can lap a peer still polling tile 0.
    constraints = [
        width >= 2,
        width <= 32,
        leader_wait == 0,
        leader_wait < issue0,
        issue0 < done0,
        done0 <= wait1,
        wait1 < issue1,
        issue1 < done1,
        done1 < peer_poll,
        phase0 >= 0,
        phase0 <= 1,
        observed == phase0 + 2,
        observed % 2 == phase0,
    ]
    if synchronized:
        constraints.append(peer_poll < issue1)
    return witness(
        constraints,
        W=width,
        leader_wait_tile0=leader_wait,
        elected_issue_tile0=issue0,
        tile0_completion=done0,
        leader_wait_tile1=wait1,
        elected_issue_tile1=issue1,
        tile1_completion=done1,
        peer_wait_tile0=peer_poll,
        expected_parity=phase0,
        observed_phase=observed,
    )


def _overflow(program, source):
    inst = program.instructions[source]
    bits = 31 if inst.op.endswith(".s32") else 32
    symbols = {}
    constraints = []

    def translate(expr):
        literal = _integer(expr)
        if literal is not None:
            return literal
        if isinstance(expr, str):
            if expr not in symbols:
                var = symbols[expr] = z3.Int(expr)
                dimension = {"%ctaid.x": "B", "%ctaid.y": "S", "%tid.x": "D"}.get(expr)
                if dimension and dimension not in symbols:
                    symbols[dimension] = z3.Int(dimension)
                    constraints.append(symbols[dimension] >= 1)
                constraints.extend(
                    (var >= (1 if expr in {"B", "S", "D"} else 0), var < 2**bits)
                )
                if dimension:
                    constraints.append(var < symbols[dimension])
                if expr in {"%tid.x", "%tid.y", "%tid.z"}:
                    constraints.append(var < 1024)
            return symbols[expr]
        op, *args = expr
        if len(args) in (2, 3) and op.startswith(("add.", "sub.", "mul.", "mad.")):
            values = [translate(arg) for arg in args]
            if any(value is None for value in values):
                return None
            left, right, *extra = values
            if op.startswith("add."):
                return left + right
            if op.startswith("sub."):
                return left - right
            return left * right + (extra[0] if extra else 0)
        return None

    offset = translate(
        (inst.op, *(program.expression(source, arg) for arg in inst.args[1:]))
    )
    if offset is None:
        return None
    values = {name.lstrip("%"): value for name, value in symbols.items()}
    for dimension in ("B", "S", "D"):
        values.setdefault(dimension, 1)
    return witness(
        [*constraints, offset >= 2**bits],
        **(values | {"offset": offset, "limit": 2**bits}),
    )


def _grouped_tile(program, index, inst, hints):
    if not inst.args:
        return None
    coords = re.search(r"\{([^}]+)\}", inst.args[0])
    if coords:
        for arg in _split_operands(coords[1]):
            expr = program.expression(index, arg)
            if not isinstance(expr, tuple) or len(expr) < 3:
                continue
            op, *terms = expr
            if op.startswith("mad.") and len(terms) == 3:
                terms = [("mul.", *terms[:2]), terms[2]]
            elif not op.startswith("add."):
                continue
            for group, tile in (terms, terms[::-1]):
                if not all(
                    isinstance(term, tuple)
                    and len(term) == 3
                    and term[0].startswith("mul.")
                    for term in (group, tile)
                ):
                    continue
                for group_idx, rows in (group[1:], group[:0:-1]):
                    if group_idx != "%ctaid.y":
                        continue
                    for tile_idx, block in (tile[1:], tile[:0:-1]):
                        if tile_idx == "%ctaid.x":
                            return rows, block
    if re.search(r"\bG\s*\*\s*M\b|\bM\s*\*\s*G\b", hints):
        return "M", "BLOCK_M"
    return None


def _tile_guards(program, index, rows, block, hints):
    aligned = bool(re.search(r"\bM\s*%\s*BLOCK_M\s*==\s*0\b", hints))
    clamped = bool(re.search(r"\brow_clamped\b", hints))
    for name, source in program.predicate_definitions(index):
        inst = program.instructions[source]
        if (
            not inst.op.startswith("setp.")
            or len(inst.args) != 3
            or name != inst.args[0].split("|")[0].strip()
        ):
            continue
        left, right = (program.expression(source, arg) for arg in inst.args[1:])
        cmp = inst.op.split(".")[1]
        if cmp in {"eq", "ne"} and program.requires(
            index, name if cmp == "eq" else "!" + name
        ):
            for expr, zero in ((left, right), (right, left)):
                if (
                    zero == "0"
                    and isinstance(expr, tuple)
                    and expr[0].startswith("rem.")
                    and expr[1:] == (rows, block)
                ):
                    aligned = True
        if (
            right == rows
            and cmp in {"le", "gt"}
            and isinstance(left, tuple)
            and left[0].startswith("add.")
            and len(left) == 3
            and left[2] == block
            and isinstance(left[1], tuple)
            and left[1][0].startswith("mul.")
            and set(left[1][1:]) == {"%ctaid.x", block}
            and program.requires(index, name if cmp == "le" else "!" + name)
        ):
            clamped = True
    return aligned, clamped


def _is_neg_inf(value):
    return isinstance(value, str) and value.lower() in _NEG_INF


def _softmax(program, index):
    def finite_fact(pred, new):
        if pred is None:
            return ""
        test = program.instructions[pred]
        if (
            test.pred
            or not test.op.startswith(("setp.eq.f32", "setp.ne.f32"))
            or len(test.args) != 3
        ):
            return ""
        left, right = (program.expression(pred, arg) for arg in test.args[1:])
        if (left == new and _is_neg_inf(right)) or (right == new and _is_neg_inf(left)):
            return test.args[0] if test.op.startswith("setp.ne") else "!" + test.args[0]
        return ""

    pending = [(index, arg, ()) for arg in program.instructions[index].args[1:]]
    while pending:
        use, operand, guards = pending.pop()
        source = program.definition(use, operand)
        if source is None:
            continue
        inst = program.instructions[source]
        if inst.op.startswith("sub.f32") and len(inst.args) == 3:
            old, new = (program.expression(source, arg) for arg in inst.args[1:])
            if not (
                _is_neg_inf(old)
                and isinstance(new, tuple)
                and new[0].startswith("max.f32")
                and old in new[1:]
            ):
                continue
            guarded = any(
                finite_fact(program.definition(site, bare(pred)), new) == pred
                for site, pred in guards
                if pred
            )
            for site in (source, index):
                guarded |= any(
                    fact and program.requires(site, fact)
                    for _, definition in program.predicate_definitions(site)
                    if (fact := finite_fact(definition, new))
                )
            if not guarded:
                return negative_infinity_nan()
        elif inst.op.startswith("selp.") and len(inst.args) == 4:
            _, yes, no, predicate = inst.args
            pending.extend(
                (
                    (source, yes, (*guards, (source, predicate))),
                    (source, no, (*guards, (source, negated(predicate)))),
                )
            )
        elif inst.op.startswith(("mul.", "mov.", "cvt.")):
            pending.extend((source, arg, guards) for arg in inst.args[1:])
    return None


def check_ptx(text: str, path: str = "") -> list[KernelReport]:
    """Check PTX text. Optional verifier comments declare descriptor/host facts."""
    clean = _COMMENT.sub(lambda match: re.sub(r"[^\n]", " ", match[0]), text)
    entries = list(_ENTRY.finditer(clean))
    parts = []
    for entry in entries:
        depth = 1
        for brace in re.finditer(r"[{}]", clean[entry.end() :]):
            depth += 1 if brace[0] == "{" else -1
            if not depth:
                end = entry.end() + brace.start()
                parts.append((entry[1], entry.start(), entry.end(), end))
                break
        else:
            raise ValueError(f"Unclosed PTX body: {entry[1]}")
    if not parts:
        parts.append(("<ptx>", 0, 0, len(text)))
    reports = []
    for kernel, header, start, end in parts:
        hints = " ".join(
            match[1]
            for match in re.finditer(r"//\s*verifier:\s*(.*)", text[header:end])
        )
        report = KernelReport(kernel, path)
        program = Program(clean[start:end], 1 + clean.count("\n", 0, start))
        reports.append(report)
        _check_program(program, hints, report)
    return reports


def _check_program(program, hints, report):
    def add(code, index, message, model, severity=Severity.P1_HIGH):
        if model is not None:
            report.findings.append(
                Finding(
                    code,
                    severity,
                    message,
                    program.instructions[index].line,
                    report.kernel,
                    report.path,
                    model,
                )
            )

    barriers = [
        index
        for index, inst in enumerate(program.instructions)
        if not inst.pred
        and (
            inst.op == "__syncwarp"
            or (
                inst.op.startswith("bar.warp.sync")
                and inst.args
                and _integer(program.expression(index, inst.args[0]))
                in {0xFFFFFFFF, -1}
            )
        )
    ]
    waits = []
    checked_offsets = set()
    for i, inst in enumerate(program.instructions):
        op = inst.op
        if not program.reaches(0, i):
            continue
        if op.startswith("mbarrier.init") and not _single_lane(program, i):
            first, second = z3.Ints("first_lane second_lane")
            add(
                "MBARRIER_INIT_UNRESTRICTED",
                i,
                "Multiple lanes can initialize the barrier.",
                witness(
                    [first >= 0, second < 32, first < second],
                    first_lane=first,
                    second_lane=second,
                ),
            )

        if op.startswith("mbarrier.try_wait"):
            waits.append(i)
        if (
            op.startswith("cp.async.bulk")
            and not _STORE_2D.match(op)
            and ".global.shared" not in op
        ) or op == "TMA_LOAD":
            guard = _single_lane(program, i)
            if guard and guard.op.startswith("elect.sync"):
                for wait in reversed(waits):
                    if not program.reaches(wait, i):
                        continue
                    backedges = [
                        end
                        for end in range(i + 1, len(program.instructions))
                        if any(
                            target <= wait and program.reaches(target, wait)
                            for target, _ in program.edges(end)
                        )
                    ]
                    loop_paths = [
                        end for end in backedges if program.reaches(i + 1, end)
                    ]
                    if not loop_paths:
                        continue
                    # Peers skip the elected copy, so convergence must cover their path too.
                    sync = not any(
                        program.reaches(wait, end, blocked=barriers)
                        for end in loop_paths
                    )
                    add(
                        "MBARRIER_WARP_SYNC_DEADLOCK",
                        i,
                        "The elected lane can lap a peer polling a reused phase.",
                        _deadlock(sync),
                        Severity.P0_CRITICAL,
                    )
                    break

        if _STORE_2D.match(op) or op in {"TMA_STORE", "TMA_STORE.2d"}:
            tile = _grouped_tile(program, i, inst, hints)
            if tile is not None:
                rows, block = tile
                aligned, clamped = _tile_guards(program, i, rows, block, hints)
                add(
                    "TMA_2D_GROUP_OVERWRITE",
                    i,
                    "Adjacent groups can store to the same row.",
                    _overlap(aligned, clamped, _integer(block), _integer(rows)),
                    Severity.P0_CRITICAL,
                )

        if op.startswith(("ld.global", "st.global")):
            address = next((arg for arg in inst.args if arg.startswith("[")), "")
            for source in sorted(program.dependencies(i, [address]) - checked_offsets):
                if re.fullmatch(
                    r"(?:mul|mad)\.lo\.[su]32", program.instructions[source].op
                ):
                    checked_offsets.add(source)
                    add(
                        "PTX_INT32_INDEX_OVERFLOW",
                        source,
                        "A 32-bit product or multiply-add can wrap before global addressing.",
                        _overflow(program, source),
                    )

        if op.startswith("ex2.approx"):
            add(
                "ONLINE_SOFTMAX_NEG_INF_NAN",
                i,
                "An all-negative-infinity tile can feed NaN to exp2.",
                _softmax(program, i),
            )
