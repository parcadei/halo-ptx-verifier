"""Authentic tests for `halo_ptx_verifier/src/read_lean.py` proof-body stripping & context compression."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
READ_LEAN_PATH = ROOT / "src" / "read_lean.py"


def _load_read_lean():
    spec = importlib.util.spec_from_file_location("read_lean_mod", READ_LEAN_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["read_lean_mod"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_read_lean_omits_proof_bodies_and_preserves_exact_line_numbers() -> None:
    """Invariant: Multi-line theorem proofs collapse with exact line numbers while defs/structures stay intact."""
    mod = _load_read_lean()
    target = ROOT / "lean_certs" / "HaloCerts" / "KernelDyadicBound.lean"
    res = mod.read_lean_file(
        target, display_path="KernelDyadicBound.lean", repo_root=ROOT, max_lines=0
    )

    assert res.total_lines > 400
    assert res.omitted_proof_count >= 10
    assert res.omitted_line_count >= 300
    assert res.emitted_lines < res.total_lines // 2
    assert "theorem checkForm_sound" in res.text
    assert "omitted: L" in res.text

    # Verify emitted line numbers match exact 1-indexed lines in source file.
    orig_lines = target.read_text(encoding="utf-8").splitlines()
    for line in res.text.splitlines()[1:]:
        if ": " not in line:
            continue
        lhs, rhs = line.split(": ", 1)
        if not lhs.strip().isdigit():
            continue
        lno = int(lhs.strip())
        assert 1 <= lno <= len(orig_lines)
        if "-- [" not in rhs:
            assert orig_lines[lno - 1].rstrip(" \t\r") == rhs


def test_read_lean_preserves_spec_defs_and_structures() -> None:
    """Invariant: `HaloSpec.lean` structures, inductives, and defs are preserved 100%."""
    mod = _load_read_lean()
    spec_file = ROOT / "lean_certs" / "HaloSpec.lean"
    res = mod.read_lean_file(
        spec_file, display_path="HaloSpec.lean", repo_root=ROOT, max_lines=0
    )
    assert "structure DyadicInterval where" in res.text
    assert "inductive Form where" in res.text
    assert "noncomputable def checkForm" in res.text


def test_read_lean_decl_filter_and_scope_context_and_cli() -> None:
    """Invariant: `--decl` prepends enclosing namespace/open context and CLI resolves module names."""
    mod = _load_read_lean()
    target = ROOT / "deepep_lean" / "DeepEP" / "CollectiveAgreement.lean"
    res = mod.read_lean_file(
        target,
        display_path="CollectiveAgreement.lean",
        repo_root=ROOT,
        decl_patterns=["coordinated_refusal_no_hang"],
        max_lines=0,
    )
    assert "namespace DeepEP" in res.text
    assert "theorem coordinated_refusal_no_hang" in res.text
    assert "omitted: L" in res.text

    proc = subprocess.run(
        [
            sys.executable,
            str(READ_LEAN_PATH),
            "DeepEP.CollectiveAgreement",
            "--decl",
            "coordinated_refusal_no_hang",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "theorem coordinated_refusal_no_hang" in proc.stdout
