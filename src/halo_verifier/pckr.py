"""Build and verify the offline, content-addressed PTX receipt registry."""

import argparse
import json
import re
import sys
from collections import Counter
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

_REPORTS = Path(__file__).resolve().parents[2] / "reports"
_ARCHES = ("sm90", "sm100", "sm103")
_ROW_COUNT = 24
_RECEIPTS = {
    "z3_audit": "halo_ptx_audit.json",
    "lift_inventory": "proofcore_24row_inventory.json",
    "proof_witness": "dice2_proofcore_witness.json",
    "lean_certificates": "lean_certificates.json",
}


def _canonical(value):
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def _json_bytes(value):
    return (
        json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()


def _digest(data):
    return sha256(data).hexdigest()


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _index(rows, key, prefix=""):
    index = {}
    for row in rows:
        path = row[key]
        _require(path.startswith(prefix), f"invalid receipt path: {path}")
        path = path.removeprefix(prefix)
        _require(path not in index, f"duplicate receipt path: {path}")
        index[path] = row
    return index


def _registry_rows(ptx, receipts):
    paths = set(ptx)
    groups = {arch: set() for arch in _ARCHES}
    for path in paths:
        match = re.fullmatch(r"ptx_dumps/(sm90|sm100|sm103)/(track\d+__\w+\.ptx)", path)
        _require(match is not None, f"invalid PTX path: {path}")
        arch, name = match.groups()
        groups[arch].add(name)
    _require(
        len(paths) == _ROW_COUNT
        and len(groups["sm90"]) == 8
        and groups["sm90"] == groups["sm100"] == groups["sm103"],
        "expected the same eight PTX entries on each of three architectures",
    )

    audit = receipts["z3_audit"]
    _require(
        audit["compiled"] == audit["audited"] == _ROW_COUNT, "incomplete PTX audit"
    )
    audited = _index(audit["files"], "path")
    compiled = _index(audit["compile_manifest"], "path")
    lifted = _index(receipts["lift_inventory"], "file", "reports/")
    _require(
        paths == audited.keys() == compiled.keys() == lifted.keys(),
        "receipt row sets differ",
    )

    witness = receipts["proof_witness"]
    witnessed = _index(witness["architectures"], "ptx", "reports/")
    _require(
        witness["status"] == "verified"
        and len(witnessed) == len(_ARCHES)
        and witnessed.keys() <= paths
        and {path.split("/")[1] for path in witnessed} == set(_ARCHES),
        "invalid proof witness coverage",
    )
    lean = receipts["lean_certificates"]
    _require(
        "tracks" not in lean
        and lean["status"] == "passed"
        and all(
            lean[part]["status"] == "passed"
            for part in ("axiom_audit", "build", "blueprint")
        )
        and lean["certificate_theorems"]
        and all(
            lean["axiom_audit"]["theorems"][name]["proof_kind"] == "kernel"
            for name in lean["certificate_theorems"]
        ),
        "invalid pure-kernel certificate receipt",
    )

    rows = []
    for path, blob in sorted(ptx.items()):
        digest = _digest(blob)
        arch = int(path.split("/")[1][2:])
        target = f"sm_{arch}a"
        check, compile_row, lift = audited[path], compiled[path], lifted[path]
        _require(
            check["sha256"] == lift["sha256"] == digest
            and check["target"] == compile_row["target"] == lift["target"] == target
            and check["arch"] == compile_row["arch"] == arch
            and check["ptx_bytes"] == compile_row["ptx_bytes"] == len(blob)
            and compile_row["status"] == "COMPILED"
            and check["compiled_this_run"] is True
            and lift["parse"] is True
            and lift["lift"] is True
            and compile_row["kernel"] == lift["entry"],
            f"compile, audit or lift receipt disagrees with {path}",
        )
        if path in witnessed:
            proof = witnessed[path]
            _require(
                proof["sha256"] == digest
                and proof["target"] == target
                and proof["theorems"]
                and witness["kernel"] == lift["entry"],
                f"proof witness disagrees with {path}",
            )
        rows.append(
            {
                "path": path,
                "sha256": digest,
                "target": target,
                "z3_audit_status": check["status"],
                "proof_witness": path in witnessed,
            }
        )
    return rows


def _manifest(body):
    return {**body, "root_sha256": _digest(_canonical(body))}


def _clean_lean(data):
    receipt = json.loads(data)
    # The track labels are not needed to check any certificate.
    receipt.pop("tracks", None)
    return _json_bytes(receipt)


def build_registry(out: Path, reports: Path = _REPORTS) -> dict:
    """Bind the exact input digests and stage the offline bundle."""
    ptx = {
        file.relative_to(reports).as_posix(): file.read_bytes()
        for arch in _ARCHES
        for file in (reports / "ptx_dumps" / arch).glob("*.ptx")
    }
    raw_receipts = {
        role: (reports / name).read_bytes() for role, name in _RECEIPTS.items()
    }
    receipt_blobs = {
        **raw_receipts,
        "lean_certificates": _clean_lean(raw_receipts["lean_certificates"]),
    }
    receipts = {role: {"sha256": _digest(blob)} for role, blob in receipt_blobs.items()}
    receipts["lean_certificates"]["source_sha256"] = _digest(
        raw_receipts["lean_certificates"]
    )
    manifest = _manifest(
        {
            "schema_version": 1,
            "receipts": receipts,
            "rows": _registry_rows(
                ptx, {role: json.loads(blob) for role, blob in receipt_blobs.items()}
            ),
        }
    )

    blob_dir = out / "blobs"
    blob_dir.mkdir(parents=True, exist_ok=True)
    _require(not blob_dir.is_symlink(), "bundle blob directory must not be a symlink")
    with TemporaryDirectory(dir=out) as temp:
        stage = Path(temp)
        blobs = {f"{row['sha256']}.ptx": ptx[row["path"]] for row in manifest["rows"]}
        blobs.update(
            {
                f"{receipts[role]['sha256']}.json": blob
                for role, blob in receipt_blobs.items()
            }
        )
        for name, blob in blobs.items():
            file = stage / name
            file.write_bytes(blob)
            file.replace(blob_dir / name)
        file = stage / "manifest.json"
        file.write_bytes(_json_bytes(manifest))
        file.replace(out / file.name)
    return manifest


def _valid_digest(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _read_blob(bundle, digest, suffix):
    _require(_valid_digest(digest), "invalid blob digest")
    file = bundle / "blobs" / f"{digest}.{suffix}"
    _require(not file.is_symlink(), f"blob must not be a symlink: {file.name}")
    blob = file.read_bytes()
    _require(_digest(blob) == digest, f"digest mismatch: {file.name}")
    return blob


def verify_registry(
    bundle: Path, expected_root: str, lean_receipt: Path | None = None
) -> dict:
    """Verify bundled bytes and receipt links without running a solver or Lean."""
    _require(
        _valid_digest(expected_root), "expected root must be a lowercase SHA-256 digest"
    )
    _require(
        not (bundle / "blobs").is_symlink(),
        "bundle blob directory must not be a symlink",
    )
    file = bundle / "manifest.json"
    _require(not file.is_symlink(), "bundle manifest must not be a symlink")
    data = file.read_bytes()
    manifest = json.loads(data)
    _require(
        set(manifest) == {"schema_version", "receipts", "rows", "root_sha256"}
        and type(manifest["schema_version"]) is int
        and manifest["schema_version"] == 1
        and _json_bytes(manifest) == data,
        "invalid or noncanonical manifest",
    )
    body = {key: value for key, value in manifest.items() if key != "root_sha256"}
    _require(
        _manifest(body)["root_sha256"] == manifest["root_sha256"] == expected_root,
        "root mismatch",
    )
    rows, receipts = manifest["rows"], manifest["receipts"]
    _require(
        isinstance(rows, list) and len(rows) == _ROW_COUNT, "expected 24 manifest rows"
    )
    _require(set(receipts) == set(_RECEIPTS), "unexpected receipt set")

    receipt_blobs = {}
    for role, ref in receipts.items():
        fields = (
            {"sha256", "source_sha256"} if role == "lean_certificates" else {"sha256"}
        )
        _require(set(ref) == fields, f"invalid receipt reference: {role}")
        receipt_blobs[role] = _read_blob(bundle, ref["sha256"], "json")
    lean_digest = receipts["lean_certificates"]["source_sha256"]
    _require(_valid_digest(lean_digest), "invalid original Lean receipt digest")
    if lean_receipt is not None:
        original = lean_receipt.read_bytes()
        _require(
            _digest(original) == lean_digest
            and _clean_lean(original) == receipt_blobs["lean_certificates"],
            "original Lean receipt mismatch",
        )

    ptx = {row["path"]: _read_blob(bundle, row["sha256"], "ptx") for row in rows}
    expected_rows = _registry_rows(
        ptx, {role: json.loads(blob) for role, blob in receipt_blobs.items()}
    )
    _require(
        _canonical(rows) == _canonical(expected_rows),
        "manifest rows differ from receipt rows",
    )
    return manifest


def _write_audit(manifest, bundle, elapsed_ms):
    statuses = Counter(row["z3_audit_status"] for row in manifest["rows"])
    witnessed = sum(row["proof_witness"] for row in manifest["rows"])
    audit = {
        "root_sha256": manifest["root_sha256"],
        "rows": len(manifest["rows"]),
        "rows_per_architecture": dict(
            Counter(row["target"] for row in manifest["rows"])
        ),
        "z3_audit_statuses": dict(statuses),
        "proof_witness_rows": witnessed,
        "verification_elapsed_ms": round(elapsed_ms, 3),
        "receipts": manifest["receipts"],
        "original_lean_receipt_verified": True,
    }
    markdown = f"""# Proof-carrying kernel registry audit

- Root SHA-256: `{audit["root_sha256"]}`
- Verified rows: {audit["rows"]} (eight per architecture)
- Verification time: {elapsed_ms:.3f} ms
- PTX audit results: {", ".join(f"{status}: {count}" for status, count in sorted(statuses.items()))}
- Rows covered by the concrete proof witness: {witnessed}

Verification checks the artifact bytes and their receipt links. It does not rerun
Z3 or Lean. The pure-kernel certificate receipt applies to its theorem suite,
not to every compiled entry. The bundle omits the certificate's track labels
and commits to the exact original receipt; pass `--lean-receipt` to check the
original bytes as well. The audit build checked both.
"""
    with TemporaryDirectory(dir=bundle) as temp:
        for suffix, data in (("json", _json_bytes(audit)), ("md", markdown.encode())):
            file = Path(temp) / f"pckr_audit.{suffix}"
            file.write_bytes(data)
            file.replace(_REPORTS / file.name)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build")
    build.add_argument("--out", type=Path, required=True)
    verify = commands.add_parser("verify")
    verify.add_argument("--root", required=True, help="trusted expected SHA-256")
    verify.add_argument(
        "--lean-receipt", type=Path, help="also verify the exact original Lean receipt"
    )
    verify.add_argument("bundle", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.command == "build":
            manifest = build_registry(args.out)
            bundle, root = args.out, manifest["root_sha256"]
            lean_receipt = _REPORTS / _RECEIPTS["lean_certificates"]
        else:
            bundle, root, lean_receipt = args.bundle, args.root, args.lean_receipt
        start = perf_counter()
        manifest = verify_registry(bundle, root, lean_receipt)
        elapsed_ms = (perf_counter() - start) * 1000
        if args.command == "build" and bundle.resolve() == _REPORTS / "pckr_bundle":
            _write_audit(manifest, bundle, elapsed_ms)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        print(f"PCKR: {error}", file=sys.stderr)
        return 1
    print(
        f"Verified {len(manifest['rows'])} rows in {elapsed_ms:.3f} ms; root_sha256={root}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
