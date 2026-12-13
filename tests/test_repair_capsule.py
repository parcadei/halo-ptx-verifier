import json
import subprocess
import sys
from hashlib import sha256
from textwrap import dedent

import pytest

from halo_verifier import triton_checker
from halo_verifier.repair_capsule import build_repair_capsule

OFFSET = dedent("""\
    @triton.jit
    def copy(src, dst, stride):
        row = tl.program_id(0)
        offset = stride * row
        tl.store(dst + row, tl.load(src + offset))
    """)


@pytest.mark.parametrize(
    "product", ["stride * row", "row * stride", "row * stride * 2"]
)
def test_capsule_repairs_and_replays_offset(tmp_path, monkeypatch, product):
    source = OFFSET.replace("stride * row", product)
    out = tmp_path / "capsule"
    checks = []
    checker = triton_checker.check_triton

    def record_check(*args, **kwargs):
        reports = checker(*args, **kwargs)
        checks.append(reports)
        return reports

    monkeypatch.setattr(triton_checker, "check_triton", record_check)
    receipt = build_repair_capsule(source, out)
    assert json.loads((out / "capsule.json").read_bytes()) == receipt
    assert {file.name for file in out.iterdir()} == {*receipt["sha256"], "capsule.json"}
    assert set(receipt["sha256"]) == {"before.py", "after.py", "patch.diff", "repro.py"}
    for name, expected in receipt["sha256"].items():
        assert sha256((out / name).read_bytes()).hexdigest() == expected

    (finding,) = checks[0][0].findings
    assert receipt["finding"]["counterexample"] == finding.counterexample
    assert receipt["verification"]["status"] == "unsat"
    assert receipt["verification"]["findings"] == []
    assert receipt["verification"]["obligations"][finding.code]["status"] == "unsat"
    assert (out / "before.py").read_text() == source
    assert not checker((out / "after.py").read_text())[0].findings
    assert (out / "patch.diff").read_text().startswith("--- before.py\n+++ after.py\n")

    command = [sys.executable, "-I", str(out / "repro.py")]
    run = subprocess.run(
        command, cwd=tmp_path, capture_output=True, text=True, check=True
    )
    assert receipt["repro"] == {"returncode": 0, "stdout": run.stdout}
    exact = finding.counterexample["offset"]
    wrapped = (exact + 2**31) % 2**32 - 2**31
    assert run.stdout == f"offset: {wrapped} -> {exact}\n"

    (out / "after.py").write_text(source)
    assert subprocess.run(command, check=False, capture_output=True).returncode != 0


def test_capsule_rejects_source_without_witness(tmp_path):
    out = tmp_path / "capsule"
    with pytest.raises(ValueError, match="offset finding with a witness"):
        build_repair_capsule(
            OFFSET.replace("row\n    tl.store", "row.to(tl.int64)\n    tl.store"), out
        )
    assert not out.exists()
