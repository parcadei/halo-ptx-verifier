import json
import os
import re
import shutil
import subprocess
import sys
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import pytest

PROJECT = Path(__file__).resolve().parents[1]
REPORTS = PROJECT / "reports"


def cli(cwd, *args):
    return subprocess.run(
        [sys.executable, "-m", "halo_verifier.pckr", *map(str, args)],
        cwd=cwd,
        check=False,
        env={
            **os.environ,
            "PYTHONPATH": str(PROJECT / "src"),
            "PYTHONDONTWRITEBYTECODE": "1",
        },
        timeout=10,
        capture_output=True,
        text=True,
    )


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    work = tmp_path_factory.mktemp("registry")
    bundle = work / "bundle"
    run = cli(work, "build", "--out", bundle)
    assert run.returncode == 0, run.stderr
    return bundle


def test_build_and_verify_real_rows_offline(built, tmp_path):
    manifest_file = built / "manifest.json"
    published = REPORTS / "pckr_bundle"
    assert (published / "manifest.json").read_bytes() == manifest_file.read_bytes()
    assert {p.name for p in (published / "blobs").glob("*.json")} == {
        p.name for p in (built / "blobs").glob("*.json")
    }
    manifest = json.loads(manifest_file.read_bytes())
    rows = manifest["rows"]
    assert len(rows) == 24
    assert {row["path"] for row in rows} == {
        file.relative_to(REPORTS).as_posix()
        for file in (REPORTS / "ptx_dumps").glob("*/*.ptx")
    }
    assert sum(row["proof_witness"] for row in rows) == 3
    for row in rows:
        ptx = (REPORTS / row["path"]).read_bytes()
        assert row["sha256"] == sha256(ptx).hexdigest()
        assert (built / "blobs" / f"{row['sha256']}.ptx").read_bytes() == ptx
    for role, filename in {
        "z3_audit": "halo_ptx_audit.json",
        "lift_inventory": "proofcore_24row_inventory.json",
        "proof_witness": "dice2_proofcore_witness.json",
    }.items():
        digest = manifest["receipts"][role]["sha256"]
        assert (built / "blobs" / f"{digest}.json").read_bytes() == (
            REPORTS / filename
        ).read_bytes()
    lean = manifest["receipts"]["lean_certificates"]
    original = REPORTS / "lean_certificates.json"
    assert lean["source_sha256"] == sha256(original.read_bytes()).hexdigest()
    assert "tracks" not in json.loads(
        (built / "blobs" / f"{lean['sha256']}.json").read_bytes()
    )

    root = manifest.pop("root_sha256")
    assert (
        root
        == sha256(
            json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
    )
    isolated = shutil.copytree(built, tmp_path / "isolated")
    start = perf_counter()
    result = cli(tmp_path, "verify", "--root", root, isolated)
    assert perf_counter() - start < 2.0
    assert result.returncode == 0, result.stderr
    elapsed = re.search(r"Verified 24 rows in ([\d.]+) ms", result.stdout)
    assert elapsed and float(elapsed[1]) < 2000

    rebuilt = tmp_path / "rebuilt"
    run = cli(tmp_path, "build", "--out", rebuilt)
    assert run.returncode == 0, run.stderr
    assert (rebuilt / "manifest.json").read_bytes() == manifest_file.read_bytes()
    run = cli(tmp_path, "verify", "--root", root, "--lean-receipt", original, isolated)
    assert run.returncode == 0, run.stderr
    audit = json.loads((REPORTS / "pckr_audit.json").read_bytes())
    assert audit["root_sha256"] == root
    run = cli(tmp_path, "verify", "--root", root, "--lean-receipt", original, published)
    assert run.returncode == 0, run.stderr
    changed_receipt = tmp_path / "lean.json"
    changed_receipt.write_bytes(original.read_bytes() + b"\n")
    run = cli(
        tmp_path, "verify", "--root", root, "--lean-receipt", changed_receipt, isolated
    )
    assert run.returncode != 0
    assert "original Lean receipt mismatch" in run.stderr


@pytest.mark.parametrize(
    ("mutation", "reason"),
    [
        ("ptx", "digest mismatch"),
        ("receipt", "digest mismatch"),
        ("manifest", "root mismatch"),
        ("wrong_root", "root mismatch"),
        ("missing_row", "expected 24 manifest rows"),
    ],
)
def test_verify_rejects_tampering(built, tmp_path, mutation, reason):
    bundle = shutil.copytree(built, tmp_path / "bundle")
    file = bundle / "manifest.json"
    manifest = json.loads(file.read_bytes())
    root = manifest["root_sha256"]
    if mutation in {"ptx", "receipt"}:
        if mutation == "ptx":
            name = f"{manifest['rows'][0]['sha256']}.ptx"
        else:
            name = f"{manifest['receipts']['z3_audit']['sha256']}.json"
        blob = bundle / "blobs" / name
        blob.write_bytes(blob.read_bytes() + b"\n")
    elif mutation == "wrong_root":
        root = "0" * 64
    else:
        if mutation == "missing_row":
            manifest["rows"].pop()
            del manifest["root_sha256"]
            # A trusted root for a malformed manifest still must not pass schema checks.
            root = sha256(
                json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()
            ).hexdigest()
            manifest["root_sha256"] = root
        else:
            manifest["rows"][0]["z3_audit_status"] = "modified"
        file.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")

    run = cli(tmp_path, "verify", "--root", root, bundle)
    assert run.returncode != 0
    assert reason in run.stderr
