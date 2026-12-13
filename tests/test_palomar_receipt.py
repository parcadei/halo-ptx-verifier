"""Authentic tests for `halo_ptx_verifier/src/palomar_receipt.py` (`comparator.json` + `formalization.yaml` v0.4)."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PALOMAR_PATH = ROOT / "src" / "palomar_receipt.py"


def _load_palomar():
    spec = importlib.util.spec_from_file_location("palomar_receipt_mod", PALOMAR_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["palomar_receipt_mod"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize(
    ("suite", "min_pinned"),
    [
        ("lean_certs", 40),
        ("deepep_lean", 7),
    ],
)
def test_write_suite_receipts_emits_valid_comparator_and_v04_yaml(
    tmp_path: Path,
    suite: str,
    min_pinned: int,
) -> None:
    """Invariant: Every standalone suite emits exact 6-key `comparator.json` and v0.4-valid `formalization.yaml`."""
    mod = _load_palomar()
    out_dir = tmp_path / suite
    receipt = mod.write_suite_receipts(suite, out_dir, halo_root=ROOT)

    assert receipt["suite"] == suite
    assert receipt["theorem_count"] >= min_pinned

    comp = json.loads((out_dir / "comparator.json").read_text(encoding="utf-8"))
    assert set(comp.keys()) == {
        "challenge_module",
        "solution_module",
        "theorem_names",
        "definition_names",
        "permitted_axioms",
        "enable_nanoda",
    }
    assert comp["challenge_module"] == "FrozenSpecs"
    assert comp["permitted_axioms"] == ["propext", "Quot.sound", "Classical.choice"]
    assert comp["enable_nanoda"] is True
    assert len(comp["theorem_names"]) >= min_pinned

    form_doc = mod.build_formalization_v04(suite, halo_root=ROOT)
    assert mod.validate_formalization_v04(form_doc) == []
    assert form_doc["version"] == "v0.4"
    assert form_doc["status"]["sorry_count"] == 0
    assert form_doc["status"]["sorry_in_definitions"] == 0
    for item in form_doc["status"]["main_results"]:
        assert "axioms" not in item

    yaml_text = (out_dir / "formalization.yaml").read_text(encoding="utf-8")
    assert "version: v0.4" in yaml_text
    assert "license: Apache-2.0" in yaml_text
    assert "comparator_config: comparator.json" in yaml_text


def test_validate_formalization_v04_rejects_main_results_axioms_violation() -> None:
    """Negative test: v0.4 schema forbids `axioms` key inside `status.main_results[*]`."""
    mod = _load_palomar()
    doc = mod.build_formalization_v04("deepep_lean", halo_root=ROOT)
    doc["status"]["main_results"][0]["axioms"] = ["propext"]
    errors = mod.validate_formalization_v04(doc)
    assert any("must not contain 'axioms'" in err for err in errors), errors


def test_external_verifier_check_is_honest_when_absent_locally(
    tmp_path: Path, monkeypatch
) -> None:
    """Invariant: Never fabricates comparator/nanoda execution; reports `not_installed_locally` cleanly."""
    mod = _load_palomar()
    monkeypatch.setattr(mod.shutil, "which", lambda _name: None)
    monkeypatch.delenv("PALOMAR_LANDRUN_BIN", raising=False)

    status = mod.inspect_external_verifiers()
    assert status["status"] == "not_installed_locally"
    assert status["comparator"] is None
    assert status["nanoda"] is None
    assert status["ready_for_linux_ci"] is True

    out_dir = tmp_path / "out"
    mod.write_suite_receipts("deepep_lean", out_dir, halo_root=ROOT)
    run_res = mod.run_external_comparator_if_installed(
        ROOT / "deepep_lean", out_dir / "comparator.json"
    )
    assert run_res["status"] == "not_installed_locally"
    assert run_res["executed"] is False

    # Also test CLI end-to-end.
    proc = subprocess.run(
        [
            sys.executable,
            str(PALOMAR_PATH),
            "deepep_lean",
            "--out-dir",
            str(tmp_path / "cli_out"),
            "--run-external",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    cli_payload = json.loads(proc.stdout)
    assert cli_payload["suite"] == "deepep_lean"
    assert cli_payload["theorem_count"] == 7
    assert cli_payload["external_run"]["status"] == "not_installed_locally"
