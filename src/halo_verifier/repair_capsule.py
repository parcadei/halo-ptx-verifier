"""Build CPU-replayable capsules for Triton int32 offset counterexamples."""

import ast
import json
import subprocess
import sys
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import dedent

from . import triton_checker as tc
from ._smt import Inconclusive
from .cegis_synth import cegis_repair_triton_source
from .models import Severity

_OVERFLOW = "TRITON_INT32_OFFSET_OVERFLOW"
_HIGH = {Severity.P0_CRITICAL, Severity.P1_HIGH}


def _high_findings(source):
    return [
        finding
        for report in tc.check_triton(source)
        for finding in report.findings
        if finding.severity in _HIGH
    ]


def _product_site(source, finding):
    functions = [
        node
        for node in ast.walk(ast.parse(source))
        if isinstance(node, tc._FUNCTION)
        and tc._jit(node)
        and node.name == finding.kernel
    ]
    sites = set()
    for function in functions:
        flow = tc.Flow(function.body)
        for access in flow.nodes:
            if tc._call(access) not in tc._IO:
                continue
            pointer = tc._kw(access, "pointer", 0)
            for product in tc._pointer_dependencies(flow, pointer):
                if (
                    isinstance(product, ast.BinOp)
                    and isinstance(product.op, ast.Mult)
                    and product.lineno == finding.line
                    and not tc._wide(flow, product)
                    and (
                        tc._index(flow, product.left)
                        and tc._stride(flow, product.right)
                        or tc._index(flow, product.right)
                        and tc._stride(flow, product.left)
                    )
                ):
                    sites.add(
                        (
                            product.lineno,
                            product.col_offset,
                            product.end_lineno,
                            product.end_col_offset,
                        )
                    )
    if len(sites) != 1:
        raise ValueError("counterexample does not identify a unique offset product")
    return sites.pop()


def _repro(site, model):
    return dedent(f"""\
        # Replay the checker's scalar product, without importing either kernel.
        import ast
        from pathlib import Path

        SITE = {site!r}
        ROW = {model["row"]}
        ROWS = {model["rows"]}
        STRIDE = {model["stride"]}
        EXPECTED = {model["offset"]}
        HERE = Path(__file__).resolve().parent


        def products(name):
            tree = ast.parse((HERE / name).read_bytes())
            return (
                node for node in ast.walk(tree)
                if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult)
                and (node.lineno, node.col_offset) == SITE[:2]
            )


        def unwiden(operand):
            if (
                isinstance(operand, ast.Call)
                and isinstance(operand.func, ast.Attribute)
                and operand.func.attr == "to"
                and not operand.keywords
                and len(operand.args) == 1
                and ast.unparse(operand.args[0]) == "tl.int64"
            ):
                return operand.func.value, 64
            return operand, 32


        def offset(width):
            sign = 1 << (width - 1)
            return (ROW * STRIDE + sign) % (2 * sign) - sign


        before = next(
            node for node in products("before.py")
            if (node.end_lineno, node.end_col_offset) == SITE[2:]
        )
        operands = (ast.dump(before.left), ast.dump(before.right))
        repaired = [
            node for node in products("after.py")
            if tuple(ast.dump(unwiden(part)[0]) for part in (node.left, node.right)) == operands
        ]
        if len(repaired) != 1:
            raise SystemExit("could not identify the repaired product with the original operands")
        after = repaired[0]
        before_width = max(unwiden(node)[1] for node in (before.left, before.right))
        after_width = max(unwiden(node)[1] for node in (after.left, after.right))
        if not (
            0 <= ROW < ROWS <= 2**31 and 0 < STRIDE < 2**31
            and EXPECTED == ROW * STRIDE >= 2**31
            and offset(before_width) != EXPECTED == offset(after_width)
        ):
            raise SystemExit("expected a wrapped offset before repair and the exact offset after")
        print(f"offset: {{offset(before_width)}} -> {{offset(after_width)}}")
        """)


def build_repair_capsule(source: str, out: Path) -> dict:
    """Replay one witnessed offset finding, then publish the verified capsule."""
    try:
        findings = _high_findings(source)
    except Inconclusive as error:
        raise ValueError(f"initial Triton check was inconclusive: {error}") from error
    # shortcut: one offset product per capsule; add case-specific replay for other findings.
    if (
        len(findings) != 1
        or findings[0].code != _OVERFLOW
        or not findings[0].counterexample
    ):
        raise ValueError(
            "expected one high-severity Triton offset finding with a witness"
        )
    finding = findings[0]
    repro = _repro(_product_site(source, finding), finding.counterexample)
    repair = cegis_repair_triton_source(source)
    verification = repair["verification"]
    repaired = repair["repaired_source"]
    if (
        verification["status"] != "unsat"
        or verification["findings"]
        or repaired == source
    ):
        raise ValueError(f"repair did not verify: {verification}")
    if _high_findings(repaired):
        raise ValueError("repaired source still has P0/P1 findings")

    diff = repair["diff"].splitlines(keepends=True)
    files = {
        "before.py": source,
        "after.py": repaired,
        "patch.diff": "".join(["--- before.py\n", "+++ after.py\n", *diff[2:]]),
        "repro.py": repro,
    }
    out = Path(out).absolute()
    with TemporaryDirectory(dir=out.parent) as temp:
        stage = Path(temp) / "capsule"
        stage.mkdir()
        for name, contents in files.items():
            (stage / name).write_bytes(contents.encode("utf-8"))
        run = subprocess.run(
            [sys.executable, "-I", str(stage / "repro.py")],
            cwd=stage,
            capture_output=True,
            check=True,
            text=True,
            timeout=10,
        )
        receipt = {
            "schema_version": 1,
            "finding": asdict(finding),
            "verification": verification,
            "repro": {"returncode": run.returncode, "stdout": run.stdout},
            "sha256": {
                name: sha256((stage / name).read_bytes()).hexdigest() for name in files
            },
        }
        # The manifest lists all payloads, not its own self-referential digest.
        (stage / "capsule.json").write_text(
            json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        stage.rename(out)
    return receipt
