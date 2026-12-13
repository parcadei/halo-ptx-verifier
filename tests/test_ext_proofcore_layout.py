"""Replay the new solver and Lean checks on the original inputs."""

import json
import runpy
import subprocess
from hashlib import sha256
from pathlib import Path

import pytest

from halo_verifier.spec_layout_gen import (
    ARCHES,
    CASES,
    MUTATIONS,
    audit_kernel,
    compile_case,
)

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


@pytest.fixture(scope="module")
def archived_sources(tmp_path_factory):
    """Replay the checked-in receipt against the source revision it describes."""
    worktrees = ROOT.parent / "halo_wt"
    if not worktrees.is_dir():
        pytest.skip("Layout replay requires the optional sibling halo_wt worktrees")
    snapshot = tmp_path_factory.mktemp("layout-sources")
    saved = json.loads((REPORTS / "spec_layout_audit.json").read_text())
    for row in saved["kernels"]:
        track, module, *_ = compile_case(row["kernel"])
        worktree = worktrees / track
        local_path = Path("halo", "kernels", f"{module}.py")
        source = (worktree / local_path).read_bytes()
        if sha256(source).hexdigest() != row["source_sha256"]:
            git = ["git", "-C", str(worktree)]
            revisions = subprocess.check_output(
                [
                    *git,
                    "log",
                    "--all",
                    "--format=%H",
                    "--diff-filter=AM",
                    "--",
                    local_path.as_posix(),
                ],
                text=True,
            ).splitlines()
            for revision in revisions:
                source = subprocess.check_output(
                    [*git, "show", f"{revision}:{local_path.as_posix()}"]
                )
                if sha256(source).hexdigest() == row["source_sha256"]:
                    break
        assert sha256(source).hexdigest() == row["source_sha256"], (
            "archived source not present"
        )
        destination = snapshot / track / local_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(source)
    return snapshot


@pytest.mark.parametrize("kernel", CASES)
def test_legal_layout_launch(kernel, archived_sources):
    result = audit_kernel(kernel, archived_sources)
    assert all(check["status"] == "proved" for check in result["checks"].values()), (
        result["checks"]
    )
    launch = result["checks"]["legal_launch"]["witness"]
    assert launch is not None
    for pointer, buffer in result["buffers"].items():
        assert launch[pointer] == buffer["base"] > 0
        assert buffer["base"] % buffer["width_bytes"] == 0
    assert "Layout := with (" in result["spec_layout"]
    assert (
        "Pre _ input :=" in result["spec_layout"]
        and "f_math := math" in result["spec_layout"]
    )
    assert any(site["source_mask"] != "True" for site in result["accesses"])
    expected = "proved" if kernel == "fused_relu2" else "unknown"
    for arch, target in ARCHES.items():
        binary = result["ptx_address_and_mask_equivalence"][target]
        assert binary["status"] == expected, binary
        if expected == "proved":
            path = REPORTS / "ptx_dumps" / arch / "track06__fused_relu2.ptx"
            assert binary["sha256"] == sha256(path.read_bytes()).hexdigest()
            assert binary["bounded_one_writer_byte_coverage"] == {
                "missing": None,
                "duplicate": None,
                "elements": launch["n_elements"],
                "element_width_bytes": 2,
            }

    saved = json.loads((REPORTS / "spec_layout_audit.json").read_text())
    assert saved["solver"] == {"memory_mb": 512, "timeout_ms": 2000}
    assert saved["kernels"][list(CASES).index(kernel)] == json.loads(json.dumps(result))


@pytest.mark.parametrize("mutation", MUTATIONS)
def test_negative_mutations_reject_a_legal_launch(mutation, archived_sources):
    kernel, obligation = MUTATIONS[mutation]
    result = audit_kernel(kernel, archived_sources, mutation=mutation)
    checks = result["checks"]
    assert checks["legal_launch"]["status"] == "proved"
    assert checks[obligation]["status"] == "rejected", checks
    model = checks[obligation]["counterexample"]
    launch = checks["legal_launch"]["witness"]
    if mutation == "int32_wrap":
        assert model["pid"] * launch["stride_logits"] >= 1 << 31
    elif mutation == "bad_tail_mask":
        assert (
            model["pid"] * result["constexpr"]["BLOCK_SIZE"] + model["lane"]
            == launch["n_elements"]
        )
    else:
        assert model["pid"] > 0


@pytest.fixture(scope="module")
def live_inventory():
    if not (ROOT / "vendor/TensorLean/lean").exists():
        pytest.skip(
            "Optional external vendor/TensorLean not installed in standalone export"
        )
    runner = runpy.run_path(str(ROOT / "deep_lean/run_proofcore_inventory.py"))
    return runner["inventory"]()


def test_proofcore_typechecks_without_sorry_or_custom_axioms(live_inventory):
    relu = [row for row in live_inventory if row["entry"] == "fused_relu2"]
    assert {row["target"] for row in relu} == set(ARCHES.values())
    for row in relu:
        assert len(row["theorems"]) == 1
        ((name, deps),) = row["theorems"].items()
        assert name == f"HaloProofCore.relu_{Path(row['file']).parent.name}_structural"
        assert set(deps) <= {"propext", "Quot.sound", "Classical.choice"}
        for obligation in (
            "no_sync_instructions",
            "no_shared_declarations",
            "no_strong_memory_ops",
            "typed_global_access_sites",
        ):
            assert row["obligations"][obligation] == "proved"
        for direction in ("load", "store"):
            sites = row[f"global_{direction}_sites"]
            assert len({site["site"] for site in sites}) == len(sites) == 16
            assert sum(site["pred"] is not None for site in sites) == 8
            assert all(
                site["widthBytes"] == 2 and site["immediate"] == 0 for site in sites
            )
        assert row["obligations"]["cta_deadlock_freedom"] == "unknown"


def test_proofcore_inventory_covers_all_original_artifacts(live_inventory):
    paths = {
        path.relative_to(ROOT).as_posix(): (
            target,
            sha256(path.read_bytes()).hexdigest(),
        )
        for arch, target in ARCHES.items()
        for path in (REPORTS / "ptx_dumps" / arch).glob("*.ptx")
    }
    assert len(live_inventory) == len(paths) == 24
    assert {
        row["file"]: (row["target"], row["sha256"]) for row in live_inventory
    } == paths
    for row in live_inventory:
        assert row["obligations"]["parse"] == row["obligations"]["cfg_lift"] == "proved"
        assert (
            row["counts"]["instructions"]
            >= row["counts"]["ld"] + row["counts"]["st"]
            > 0
        )
        if row["entry"] != "fused_relu2":
            assert row["theorems"] == {}
            assert row["obligations"]["typed_global_access_sites"] == "unknown"
    assert live_inventory == json.loads(
        (REPORTS / "proofcore_24row_inventory.json").read_text()
    )
