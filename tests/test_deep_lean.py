import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "vendor/TensorLean/lean"
REPORT = ROOT / "reports/tensorlean_ptx_lift_audit.json"
TARGETS = {"sm90": "sm_90a", "sm100": "sm_100a", "sm103": "sm_103a"}


def test_tensorlean_audit_covers_original_ptx_dumps():
    rows = json.loads(REPORT.read_text())
    files = {
        path.relative_to(ROOT).as_posix(): (target, path.stem.split("__", 1)[1])
        for directory, target in TARGETS.items()
        for path in (ROOT / "reports/ptx_dumps" / directory).glob("*.ptx")
    }
    assert len(rows) == len(files) == 24
    assert {row["file"]: (row["target"], row["kernel_name"]) for row in rows} == files
    assert sum(row["parse_ok"] for row in rows) == 24
    assert sum(row["translate_ok"] for row in rows) == 24
    for row in rows:
        assert row["parse_ok"] and row["translate_ok"]
        assert row["num_instrs"] > 0 and row["unsupported_instrs_or_error"] == []


@pytest.mark.skipif(
    not VENDOR.exists(),
    reason="Optional external vendor/TensorLean not installed in standalone export",
)
def test_deep_lean_certificates_and_live_audit(tmp_path):
    oleans = tmp_path / "oleans"
    subprocess.run(
        [sys.executable, "deep_lean/build_frontend.py", oleans],
        cwd=ROOT,
        check=True,
        timeout=300,
    )

    # Lake can write config cache files; give it a disposable workspace.
    lake_workspace = tmp_path / "tensorlean"
    (lake_workspace / ".lake").mkdir(parents=True)
    for name in ("lean-toolchain", "lakefile.toml", "lake-manifest.json"):
        shutil.copyfile(VENDOR / name, lake_workspace / name)
    (lake_workspace / ".lake/packages").symlink_to(VENDOR / ".lake/packages")
    toolchain = (VENDOR / "lean-toolchain").read_text().strip()

    def lean(*args):
        result = subprocess.run(
            [
                "elan",
                "run",
                toolchain,
                "lake",
                "-d",
                lake_workspace,
                "env",
                "lean",
                "-j",
                "4",
                "-DwarningAsError=true",
                *args,
            ],
            cwd=ROOT,
            env={**os.environ, "LEAN_PATH": str(oleans)},
            check=False,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        return result.stdout

    output = lean("deep_lean/HaloPtxCerts.lean")
    axioms = {}
    for line in output.splitlines():
        match = re.fullmatch(
            r"'([^']+)' (?:does not depend on any axioms|depends on axioms: \[([^\]]+)\])",
            line,
        )
        assert match, line
        name, dependencies = match.groups()
        axioms[name] = set(dependencies.split(", ")) if dependencies else set()
    assert axioms.keys() == {
        "HaloPtxCerts.fused_relu2_sm90_layout",
        "HaloPtxCerts.fused_relu2_sm100_layout",
    }
    assert all(
        deps <= {"propext", "Quot.sound", "Classical.choice"}
        for deps in axioms.values()
    )

    lean("--run", "deep_lean/PtxLiftAudit.lean", tmp_path)
    for report in (REPORT, REPORT.with_suffix(".md")):
        assert (tmp_path / report.name).read_bytes() == report.read_bytes()
