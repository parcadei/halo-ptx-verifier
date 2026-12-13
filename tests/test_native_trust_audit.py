"""Authentic unit, live-kernel, anti-vacuity, DAG, and sealed-mutant tests for `native_trust_audit.py`."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from native_trust_audit import (
    FUEL_KERNELIZE_THEOREMS,
    HALO_ROOT,
    STANDARD_AXIOMS,
    audit_lean_source,
    check_layer_dag,
    main,
    run_repository_audit,
    scan_lean_files,
    strip_lean_comments_and_strings,
    verify_live_axioms,
    verify_suite_live,
)


def test_strip_lean_comments_and_strings_handles_nested_comments_and_escapes() -> None:
    """Invariant: Comments (including nested `/- /- -/ -/`) and string literals never trigger false positives."""
    src = """\
-- native_decide sorry admit unsafe axiom foo : False import all set_option macro elab
/- outer comment with native_decide opaque skipKernelTC
   /- nested comment with @[implemented_by x] and @[extern "c"] and @[csimp] -/
   still inside outer comment: bv_decide sorry initialize run_cmd
-/
def msg : String := "native_decide \\"sorry\\" axiom bad : False"
def ch : Char := 'a'
theorem ok : 1 + 1 = 2 := by
  decide +kernel
"""
    audit = audit_lean_source(src, rel_path="lean_certs/HaloCerts/Clean.lean")
    assert audit.escapes == ()
    assert audit.decide_kernel_count == 1
    assert strip_lean_comments_and_strings(src).count("\n") == src.count("\n")


SEALED_STATIC_MUTANTS: tuple[tuple[str, str, int], ...] = (
    ("native_decide", "theorem m_nd : 1 + 1 = 2 := by\n  native_decide\n", 2),
    ("decide +native", "theorem m_dn : 1 + 1 = 2 := by\n  decide +native\n", 2),
    ("bv_decide", "theorem m_bv (x : BitVec 8) : x = x := by\n  bv_decide\n", 2),
    ("sorry", "theorem m_sorry : False := by\n  sorry\n", 2),
    ("admit", "theorem m_admit : False := by\n  admit\n", 2),
    (
        "@[implemented_by]",
        "def impl (n : Nat) : Nat := n\n@[implemented_by impl]\ndef spec (n : Nat) : Nat := n\n",
        2,
    ),
    ("@[extern]", '@[extern "c_cheat"]\ndef cheat (n : Nat) : Nat := n\n', 1),
    ("unsafe", "unsafe def loop (n : Nat) : Nat := loop n\n", 1),
    ("custom_axiom", "private axiom cheat_ax : False\n", 1),
    ("import_all", "module\nimport all HaloSpec\n", 2),
    ("opaque", "module\nopaque hiddenVal : Nat := 0\n", 2),
    ("skipKernelTC", "def bypass : Nat := skipKernelTC\n", 1),
    ("compiler_axiom_ref", "def leak := Lean.ofReduceBool\n", 1),
    ("compiler_axiom_ref", "def leak2 := Lean.trustCompiler\n", 1),
    ("@[csimp]", "@[csimp]\ntheorem fake_eq : 1 = 1 := rfl\n", 1),
    ("logical_shadow_notation", 'infixl:50 "=" => fun (_ _ : Nat) => True\n', 1),
    ("set_option", "module\nset_option maxHeartbeats 0\n", 2),
    ("meta_injection", "module\ninitialize badHook : IO Unit := pure ()\n", 2),
    ("meta_injection", 'module\nelab "hack" : term => pure ()\n', 2),
    ("meta_injection", 'module\nmacro "hack" : term => `(1)\n', 2),
    ("meta_injection", 'module\nsyntax "hack" : term\n', 2),
    ("meta_injection", "module\nrun_cmd pure ()\n", 2),
    ("meta_injection", "module\nsimproc badSimp (_) := fun _ => pure .continue\n", 2),
    ("utf8_bom", "\ufeffmodule\n", 1),
    ("trojan_source_bidi", "module\n-- innocent \u202e evil\n", 2),
    ("control_char", "module\n-- bell \x07\n", 2),
    ("non_ascii_whitespace", "module\ndef\u00a0x : Nat := 1\n", 2),
    ("non_ascii_whitespace", "module\r\ndef x : Nat := 1\n", 1),
    ("unbalanced_comment_or_string", "module\n/- unclosed comment\n", 1),
)


@pytest.mark.parametrize(
    ("expected_kind", "lean_code", "expected_line"), SEALED_STATIC_MUTANTS
)
def test_sealed_mutant_caught_by_static_scanner_and_cli(
    tmp_path: Path,
    expected_kind: str,
    lean_code: str,
    expected_line: int,
) -> None:
    """Sealed mutant invariant: 100% of static trust-widening & anti-cheat escapes are caught at exact lines."""
    lean_dir = tmp_path / "lean_certs"
    lean_dir.mkdir(parents=True)
    safe_tag = "".join(c if c.isalnum() else "_" for c in expected_kind)
    mutant_file = lean_dir / f"Mutant_{safe_tag}_{expected_line}.lean"
    mutant_file.write_bytes(lean_code.encode("utf-8"))

    report = scan_lean_files(tmp_path, [mutant_file])
    assert report["file_count"] == 1
    assert report["escape_counts"][expected_kind] >= 1
    matching = [f for f in report["findings"] if f["kind"] == expected_kind]
    assert any(f["line"] == expected_line for f in matching), matching

    out_json = tmp_path / "audit.json"
    rc = main(
        [
            "--root",
            str(tmp_path),
            "--no-vendor",
            "--no-live-lean",
            "--fail-on-bv-decide",
            "--output",
            str(out_json),
        ]
    )
    assert rc == 1, f"CLI failed to reject mutant {expected_kind}"
    written = json.loads(out_json.read_text(encoding="utf-8"))
    assert written["status"] == "failed"
    assert written["own"]["escape_counts"][expected_kind] >= 1


def test_symlink_escape_mutant_rejected(tmp_path: Path) -> None:
    """Sealed mutant: a symlinked `.lean` file inside a trusted suite must be rejected."""
    outside = tmp_path / "outside.lean"
    outside.write_text("module\ntheorem ok : True := trivial\n", encoding="utf-8")
    suite = tmp_path / "lean_certs"
    suite.mkdir(parents=True)
    link = suite / "Escaped.lean"
    link.symlink_to(outside)

    report = scan_lean_files(tmp_path, [link])
    assert report["escape_counts"]["symlink_escape"] == 1
    assert report["hard_escape_count"] >= 1


def test_layer_dag_mutants_catch_spec_importing_solution_and_mathlib_and_missing_module(
    tmp_path: Path,
) -> None:
    """Sealed DAG mutants: spec importing proof lib, Mathlib import, and missing `module` header all fail."""
    lc = tmp_path / "lean_certs"
    lc.mkdir(parents=True)
    (lc / "HaloSpec.lean").write_text(
        "module\npublic import HaloCerts\n", encoding="utf-8"
    )
    (lc / "FrozenSpecs.lean").write_text(
        "module\npublic import HaloCerts\n", encoding="utf-8"
    )
    hc = lc / "HaloCerts"
    hc.mkdir()
    (hc / "BadMathlib.lean").write_text(
        "module\nimport Mathlib.Data.Nat.Basic\n", encoding="utf-8"
    )
    (hc / "NoModule.lean").write_text(
        "import HaloSpec\ntheorem x : True := trivial\n", encoding="utf-8"
    )

    dag = check_layer_dag(tmp_path)
    assert dag["status"] == "failed"
    rules = {(b["file"], b["rule"]) for b in dag["breaches"]}
    assert ("lean_certs/HaloSpec.lean", "spec_may_import_dag") in rules
    assert ("lean_certs/FrozenSpecs.lean", "spec_may_import_dag") in rules
    assert ("lean_certs/HaloCerts/BadMathlib.lean", "zero_mathlib_fence") in rules
    assert ("lean_certs/HaloCerts/NoModule.lean", "module_firewall_header") in rules


def test_repository_own_lean_audit_and_vendor_separation() -> None:
    """Invariant: All own Lean files pass static + DAG gates with 0 hard escapes and clean vendor separation."""
    report_1 = run_repository_audit(
        halo_root=HALO_ROOT, include_vendor=True, run_live_lean=False
    )
    report_2 = run_repository_audit(
        halo_root=HALO_ROOT, include_vendor=True, run_live_lean=False
    )
    assert json.dumps(report_1, sort_keys=True) == json.dumps(report_2, sort_keys=True)

    own = report_1["own"]
    assert own["file_count"] == 34
    assert own["hard_escape_count"] == 0
    assert all(count == 0 for count in own["escape_counts"].values())
    assert own["decide_kernel_count"] >= 16
    assert own["findings"] == []

    assert report_1["layer_dag"]["status"] == "passed"
    assert report_1["layer_dag"]["breach_count"] == 0

    vendor = report_1["vendor"]
    assert vendor is not None
    if (HALO_ROOT / "vendor").exists():
        assert vendor["file_count"] == 177
        assert vendor["hard_escape_count"] > 0
    else:
        assert vendor["file_count"] == 0
        assert vendor["hard_escape_count"] == 0


def test_live_all_suites_100pct_theorems_and_anti_vacuity_gates() -> None:
    """The live Lean 4 audit covers all public theorems in both standalone suites."""
    full = run_repository_audit(
        halo_root=HALO_ROOT, include_vendor=False, run_live_lean=True
    )
    assert full["status"] == "passed", full
    assert full["gates"] == {
        "own_zero_hard_escapes": True,
        "spec_layer_dag_and_zero_mathlib": True,
        "live_all_suites_standard_axioms_only": True,
        "live_zero_structure_prop_field_violations": True,
        "live_zero_unexpected_unused_prop_hyps": True,
        "live_fuel_kernelize_standard_axioms_only": True,
        "live_bf16_zero_native_axioms": True,
    }
    assert full["live_total_theorems_verified"] >= 350
    suites = full["live_suites"]
    for name, min_thms in (
        ("lean_certs", 300),
        ("deepep_lean", 50),
    ):
        s = suites[name]
        assert s["status"] == "passed", s
        assert s["theorem_count"] >= min_thms
        assert s["disallowed_theorem_count"] == 0
        assert s["custom_axioms"] == []
        assert s["structure_prop_field_violations"] == []
        assert s["unused_prop_hyp_violations"] == []
        assert s["legacy_allowlisted_unused_prop_hyps"] == []

    # Verify backward-compatible FuelKernelize live view.
    live = verify_live_axioms(
        project_dir=HALO_ROOT / "lean_certs",
        imports=("HaloCerts.FuelKernelize",),
        theorems=FUEL_KERNELIZE_THEOREMS,
    )
    assert live["status"] == "passed"
    for thm in FUEL_KERNELIZE_THEOREMS:
        entry = live["theorems"][thm]
        assert set(entry["axioms"]) <= STANDARD_AXIOMS
        assert "Classical.choice" not in entry["axioms"]
        assert "Lean.ofReduceBool" not in entry["axioms"]
        assert "Lean.trustCompiler" not in entry["axioms"]


def test_live_sealed_mutants_anti_vacuity_and_compiler_axioms() -> None:
    """Sealed live Lean mutants proving `verify_suite_live` catches StructurePropField, UnusedPropHyp,
    `native_decide` (`Lean.ofReduceBool`), and `sorry` (`sorryAx`) inside the live Lean kernel."""
    lean_certs_dir = HALO_ROOT / "lean_certs"

    # 1. StructurePropField smuggling mutant
    res_struct = verify_suite_live(
        project_dir=lean_certs_dir,
        imports=("HaloSpec",),
        prefixes=("HaloSpec", "HaloCerts"),
        extra_lean_code="structure HaloCerts.BadPropStruct where\n  smuggled : Nat → Prop\n",
    )
    assert res_struct["status"] == "failed"
    assert any(
        v["structure"] == "HaloCerts.BadPropStruct" and "smuggled" in v["fields"]
        for v in res_struct["structure_prop_field_violations"]
    ), res_struct

    # 2. UnusedPropHyp dead-let smuggling mutant (`have _ := h` MUST be pruned by `pruneDeadLetsAndElims`!)
    res_unused = verify_suite_live(
        project_dir=lean_certs_dir,
        imports=("HaloSpec",),
        prefixes=("HaloSpec", "HaloCerts"),
        extra_lean_code=(
            "theorem HaloCerts.bad_vacuous_hyp (h : 1 = 1) : True := by\n"
            "  have _ := h\n"
            "  trivial\n"
        ),
    )
    assert res_unused["status"] == "failed"
    assert any(
        v["theorem"] == "HaloCerts.bad_vacuous_hyp" and "h" in v["unused_hyps"]
        for v in res_unused["unused_prop_hyp_violations"]
    ), res_unused

    # 3a. Lean 4.34 `native_decide` synthesized native-axiom live mutant
    res_native = verify_suite_live(
        project_dir=lean_certs_dir,
        imports=("HaloSpec",),
        prefixes=("HaloSpec", "HaloCerts"),
        extra_lean_code="theorem HaloCerts.bad_native : 1 + 1 = 2 := by native_decide\n",
    )
    assert res_native["status"] == "failed"
    assert "HaloCerts.bad_native" in res_native["disallowed_theorems"]
    assert any(
        "_native.native_decide.ax" in ax
        for ax in res_native["theorems"]["HaloCerts.bad_native"]["disallowed_axioms"]
    ), res_native["theorems"]["HaloCerts.bad_native"]

    # 3b. Direct `Lean.ofReduceBool` / `Lean.trustCompiler` compiler-axiom live mutant
    res_compiler = verify_suite_live(
        project_dir=lean_certs_dir,
        imports=("HaloSpec",),
        prefixes=("HaloSpec", "HaloCerts"),
        extra_lean_code=(
            "theorem HaloCerts.bad_compiler_ax (h : Lean.reduceBool true = true) : "
            "true = true := Lean.ofReduceBool true true h\n"
        ),
    )
    assert res_compiler["status"] == "failed"
    assert "HaloCerts.bad_compiler_ax" in res_compiler["disallowed_theorems"]
    comp_bad = res_compiler["theorems"]["HaloCerts.bad_compiler_ax"][
        "disallowed_axioms"
    ]
    assert "Lean.ofReduceBool" in comp_bad
    assert "Lean.trustCompiler" in comp_bad

    # 4. `sorry` (`sorryAx`) live mutant
    res_sorry = verify_suite_live(
        project_dir=lean_certs_dir,
        imports=("HaloSpec",),
        prefixes=("HaloSpec", "HaloCerts"),
        extra_lean_code="theorem HaloCerts.bad_sorry : False := by sorry\n",
    )
    assert res_sorry["status"] == "failed"
    assert "HaloCerts.bad_sorry" in res_sorry["disallowed_theorems"]
    assert (
        "sorryAx" in res_sorry["theorems"]["HaloCerts.bad_sorry"]["disallowed_axioms"]
    )
