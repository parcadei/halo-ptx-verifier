import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RUNNER = Path("src/lean_cert_runner.py")
REPORT = Path("reports/lean_certificates.json")


def run(root):
    return subprocess.run(
        [sys.executable, root / RUNNER],
        cwd=root,
        capture_output=True,
        text=True,
        check=False,
    )


def test_certificate_suite_passes():
    result = run(ROOT)
    assert result.returncode == 0, result.stderr
    report = json.loads((ROOT / REPORT).read_text())
    assert report["status"] == "passed"
    assert report["build"]["status"] == "passed"
    assert report["spec_freeze"] == {"status": "passed", "file": "FrozenSpecs.lean"}
    assert report["blueprint"]["status"] == "passed"
    assert report["axiom_audit"]["status"] == "passed"
    assert report["allowed_axioms"] == ["Classical.choice", "Quot.sound", "propext"]
    assert "Lean.ofReduceBool" not in report["allowed_axioms"]
    assert "Lean.trustCompiler" not in report["allowed_axioms"]
    assert len(report["tracks"]) == 7
    audit = report["axiom_audit"]["theorems"]
    assert len(report["certificate_theorems"]) >= 20
    assert set(report["certificate_theorems"]) <= audit.keys()
    assert {entry["proof_kind"] for entry in audit.values()} == {"kernel"}
    for kernel_thm in (
        "HaloCerts.KernelDyadicBound.checkForm_sound",
        "HaloCerts.KernelDyadicBound.psd3_certified",
        "HaloCerts.KernelDyadicBound.lyapunov4_certified",
        "HaloCerts.KernelDyadicBound.psd3_coercive",
        "HaloCerts.KernelDyadicBound.lyapunov4_contraction",
    ):
        assert kernel_thm in audit
        assert audit[kernel_thm]["proof_kind"] == "kernel"
        assert audit[kernel_thm]["compiler_axioms"] == []
        assert audit[kernel_thm]["disallowed_axioms"] == []

    project = ROOT / "lean_certs"
    sources = {*project.glob("*.lean"), *(project / "HaloCerts").glob("*.lean")}
    assert "FrozenSpecs.lean" in report["sha256"]
    assert "HaloCerts/KernelDyadicBound.lean" in report["sha256"]
    assert report["sha256"] == {
        path.relative_to(project).as_posix(): hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        for path in sources
    }
    markdown = (ROOT / REPORT).with_suffix(".md").read_text()
    assert all(name in markdown for name in report["certificate_theorems"])


@pytest.mark.parametrize(
    ("declaration", "diagnostic"),
    [
        ("theorem synthetic_unsound : False := by sorry", "sorryAx"),
        ("axiom synthetic_custom : True", "custom axiom: synthetic_custom"),
        (
            "theorem synthetic_native : 1 + 1 = 2 := by native_decide",
            "_native.native_decide.ax",
        ),
        (
            "theorem synthetic_compiler_ax (h : Lean.reduceBool true = true) : true = true := "
            "Lean.ofReduceBool true true h",
            "Lean.ofReduceBool",
        ),
    ],
)
def test_runner_rejects_unsound_declarations(tmp_path, declaration, diagnostic):
    project = tmp_path / "lean_certs"
    shutil.copytree(
        ROOT / "lean_certs",
        project,
        ignore=shutil.ignore_patterns(".lake", "lake-manifest.json"),
    )
    (tmp_path / "src").mkdir()
    shutil.copy2(ROOT / RUNNER, tmp_path / RUNNER)
    (tmp_path / "vendor").symlink_to(ROOT / "vendor", target_is_directory=True)

    # Let the negative fixture build so this test reaches the independent audit.
    config = project / "lakefile.toml"
    config.write_text(
        config.read_text().replace("warningAsError = true", "warningAsError = false")
    )
    proof = project / "HaloCerts" / "BF16Archive.lean"
    with proof.open("a") as file:
        file.write(f"\n{declaration}\n")

    result = run(tmp_path)
    assert result.returncode == 1, result.stdout
    assert diagnostic in result.stderr
    report = json.loads((tmp_path / REPORT).read_text())
    assert report["status"] == "failed"
    assert report["build"]["status"] == "passed"
    assert report["axiom_audit"]["status"] == "failed"
    if diagnostic == "sorryAx":
        entry = report["axiom_audit"]["theorems"]["synthetic_unsound"]
        assert entry["disallowed_axioms"] == ["sorryAx"]
        assert entry["proof_kind"] == "rejected"
    if diagnostic == "Lean.ofReduceBool":
        entry = report["axiom_audit"]["theorems"]["synthetic_compiler_ax"]
        assert "Lean.ofReduceBool" in entry["disallowed_axioms"]
        assert "Lean.trustCompiler" in entry["disallowed_axioms"]
        assert "Lean.ofReduceBool" in entry["compiler_axioms"]
        assert entry["proof_kind"] == "rejected"


def test_runner_independently_rejects_compiler_axioms_without_audit_meta_guard(
    tmp_path,
):
    """Prove `lean_cert_runner.py` itself rejects `Lean.ofReduceBool`, `Lean.trustCompiler`,
    and Lean 4.34 `native_decide` axioms even if `Audit.lean` only emits `#print axioms`."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("lean_cert_runner_mod", ROOT / RUNNER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.ALLOWED_AXIOMS == {"propext", "Classical.choice", "Quot.sound"}
    assert "Lean.ofReduceBool" not in mod.ALLOWED_AXIOMS
    assert "Lean.trustCompiler" not in mod.ALLOWED_AXIOMS

    project = tmp_path / "lean_certs"
    shutil.copytree(
        ROOT / "lean_certs",
        project,
        ignore=shutil.ignore_patterns(".lake", "lake-manifest.json"),
    )
    (tmp_path / "src").mkdir()
    shutil.copy2(ROOT / RUNNER, tmp_path / RUNNER)
    (tmp_path / "vendor").symlink_to(ROOT / "vendor", target_is_directory=True)

    config = project / "lakefile.toml"
    config.write_text(
        config.read_text().replace("warningAsError = true", "warningAsError = false")
    )
    proof = project / "HaloCerts" / "BF16Archive.lean"
    with proof.open("a") as file:
        file.write(
            "\ntheorem synthetic_native_only : 2 + 2 = 4 := by native_decide\n"
            "theorem synthetic_compiler_only (h : Lean.reduceBool true = true) : "
            "true = true := Lean.ofReduceBool true true h\n"
        )
    # Strip Audit.lean down to pure `#print axioms` (zero meta throw) to prove the
    # Python runner itself enforces the compiler-axiom ban!
    (project / "Audit.lean").write_text(
        "import HaloCerts\n"
        "#print axioms synthetic_native_only\n"
        "#print axioms synthetic_compiler_only\n",
        encoding="utf-8",
    )

    result = run(tmp_path)
    assert result.returncode == 1, result.stdout
    assert "Disallowed theorem axioms" in result.stderr
    assert "Lean.ofReduceBool" in result.stderr
    assert "Lean.trustCompiler" in result.stderr
    assert "_native.native_decide.ax" in result.stderr
    report = json.loads((tmp_path / REPORT).read_text())
    assert report["status"] == "failed"
    assert report["axiom_audit"]["status"] == "failed"
    native_entry = report["axiom_audit"]["theorems"]["synthetic_native_only"]
    assert any(
        "_native.native_decide.ax" in ax for ax in native_entry["disallowed_axioms"]
    )
    assert native_entry["proof_kind"] == "rejected"
    comp_entry = report["axiom_audit"]["theorems"]["synthetic_compiler_only"]
    assert "Lean.ofReduceBool" in comp_entry["disallowed_axioms"]
    assert "Lean.trustCompiler" in comp_entry["disallowed_axioms"]
    assert "Lean.ofReduceBool" in comp_entry["compiler_axioms"]
    assert "Lean.trustCompiler" in comp_entry["compiler_axioms"]
    assert comp_entry["proof_kind"] == "rejected"


def test_runner_rejects_statement_drift_against_frozen_specs(tmp_path):
    project = tmp_path / "lean_certs"
    shutil.copytree(
        ROOT / "lean_certs",
        project,
        ignore=shutil.ignore_patterns(".lake", "lake-manifest.json"),
    )
    (tmp_path / "src").mkdir()
    shutil.copy2(ROOT / RUNNER, tmp_path / RUNNER)
    (tmp_path / "vendor").symlink_to(ROOT / "vendor", target_is_directory=True)

    # Adversarially weaken a certificate theorem statement to `True` while
    # keeping `HaloCerts` and `FrozenSpecs` building cleanly on their own.
    target = project / "HaloCerts" / "GroupedGemmBounds.lean"
    original = target.read_text()
    weakened = original.replace(
        "theorem clamped_3d_tile_in_bounds (g M blockM x r : Nat)\n"
        "    (h : x * blockM + r < M) :\n"
        "    g * M + (x * blockM + r) < (g + 1) * M := by\n"
        "  rw [Nat.add_mul, Nat.one_mul]\n"
        "  omega",
        "theorem clamped_3d_tile_in_bounds : True := trivial",
    )
    assert weakened != original
    target.write_text(weakened)

    result = run(tmp_path)
    assert result.returncode == 1, result.stdout
    assert "FrozenSpecs" in result.stderr or "Type mismatch" in result.stderr
    report = json.loads((tmp_path / REPORT).read_text())
    assert report["status"] == "failed"
    assert report["build"]["status"] == "passed"
    assert report["spec_freeze"]["status"] == "failed"
    assert report["axiom_audit"]["status"] == "failed"
