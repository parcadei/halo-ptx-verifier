import json
import re
import runpy
import subprocess
import sys
from hashlib import sha256
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GENERATOR = ROOT / "deep_lean/witness_gen.py"
TARGETS = {"sm_90a": "sm90", "sm_100a": "sm100", "sm_103a": "sm103"}
STANDARD_AXIOMS = {"propext", "Quot.sound", "Classical.choice"}


@pytest.mark.skipif(
    not (ROOT / "vendor/TensorLean/lean").exists(),
    reason="Optional external vendor/TensorLean not installed in standalone export",
)
@pytest.mark.parametrize("structural", [True, False], ids=["structural", "full"])
def test_dice2_proofcore_replays_all_real_ptx(structural):
    paths = {
        target: Path("reports/ptx_dumps") / folder / "track06__fused_relu2.ptx"
        for target, folder in TARGETS.items()
    }
    digests = {
        target: sha256((ROOT / path).read_bytes()).hexdigest()
        for target, path in paths.items()
    }
    command = [sys.executable, GENERATOR]
    if structural:
        command.append("--structure-only")
    result = subprocess.run(
        command,
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
        timeout=1200,
    )
    assert result.returncode == 0, result.stdout + result.stderr

    stem = ROOT / "reports/dice2_proofcore_witness"
    report = json.loads(stem.with_suffix(".json").read_text(encoding="utf-8"))
    markdown = stem.with_suffix(".md").read_text(encoding="utf-8")
    witness = (ROOT / "deep_lean/ProofCoreWitness.lean").read_text(encoding="utf-8")
    assert report["status"] == ("structural_only" if structural else "verified")
    assert report["toolchain"] == "leanprover/lean4:v4.34.1"
    assert report["kernel"] == "fused_relu2"
    rows = {row["target"]: row for row in report["architectures"]}
    assert len(report["architectures"]) == len(rows) == 3
    assert rows.keys() == TARGETS.keys()
    for target, row in rows.items():
        path = paths[target]
        digest = digests[target]
        assert sha256((ROOT / path).read_bytes()).hexdigest() == digest
        assert (row["ptx"], row["sha256"]) == (str(path), digest)
        assert f"| `{target}` | `{path}` | `{digest}` |" in markdown
        assert f'haloPTX% "{path}" target "{target}" sha256 "{digest}"' in witness
        prefix = f"ProofCoreWitness.{TARGETS[target]}_"
        suffixes = {"structure"}
        if not structural:
            suffixes.update(("accesses", "deadlock", "footprint_computed", "footprint"))
        assert set(row["theorems"]) == {prefix + suffix for suffix in suffixes}
        assert set(row["theorems"]) <= report["axioms"].keys()

    printed = set(re.findall(r"^#print axioms (\S+)$", witness, re.MULTILINE))
    assert report["axioms"].keys() == printed
    for name, dependencies in report["axioms"].items():
        assert set(dependencies) <= STANDARD_AXIOMS
        expected = ", ".join(f"`{dep}`" for dep in dependencies) or "None"
        assert f"| `{name}` | {expected} |" in markdown


@pytest.mark.parametrize("dependency", ["sorryAx", "ProofCoreWitness.untrusted"])
def test_dice2_proofcore_rejects_nonstandard_axioms(dependency):
    check_axioms = runpy.run_path(str(GENERATOR))["check_axioms"]
    name = "ProofCoreWitness.example"
    with pytest.raises(ValueError, match="invalid Lean axiom report"):
        check_axioms(f"'{name}' depends on axioms: [propext, {dependency}]", [name])
