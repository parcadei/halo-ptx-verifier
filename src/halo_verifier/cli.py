"""Audit PTX and worktrees, screen configurations, and verify receipts."""

import argparse
import json
import os
import subprocess
import sys
import tokenize
from collections import Counter
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile

from ._smt import Inconclusive
from .models import AuditReport, Severity
from .ptx_checker import check_ptx
from .receipt_v1 import GPU_ARCH, build_config_receipt, verify_receipt
from .triton_checker import check_triton

WORKTREE_ROOT = Path(os.environ.get("HALO_WORKTREE_ROOT", "."))
TRACKS = ("mistral", "inkling", "meta", "gemma", "gpt-oss", "hf", "nemotron")
BASE = "db5cca3f2f529557a50dc9c76d116469dfbbdb32"
_NATIVE = {".c", ".cc", ".cpp", ".cu", ".cuh", ".h", ".hpp"}
_UPSTREAM_DIRS = ("halo/kernels/", "halo/model_loading/liger/", "halo/optimizers/")


def _git(worktree, *args):
    result = subprocess.run(
        ["git", "--no-optional-locks", "-C", str(worktree), *args],
        check=True,
        capture_output=True,
    )
    return result.stdout


def _git_paths(output):
    return filter(None, output.decode("utf-8", "surrogateescape").split("\0"))


def audit_worktrees(root=WORKTREE_ROOT, tracks=TRACKS, base=BASE):
    audit = AuditReport(base=base)
    distinct = {}
    for track in tracks:
        audit.files_scanned[track] = 0
        audit.files_unsupported[track] = 0
        worktree = root / f"opt-{track}"
        try:
            changed = _git(
                worktree,
                "diff",
                "--name-only",
                "-z",
                "--no-ext-diff",
                "--diff-filter=ACMR",
                base,
                "--",
            )
        except subprocess.CalledProcessError as error:
            detail = error.stderr.decode("utf-8", "replace").strip()
            audit.errors.append(f"{track}: git diff failed: {detail}")
            continue
        for filename in _git_paths(changed):
            relative = Path(filename)
            if any(
                part in {"tests", "test", "docs", "benchmarks"}
                for part in relative.parts[:-1]
            ):
                continue
            if relative.suffix in _NATIVE:
                audit.files_unsupported[track] += 1
                continue
            if relative.suffix not in {".py", ".ptx"}:
                continue
            source = worktree / relative
            try:
                if source.is_symlink() or not source.resolve().is_relative_to(
                    worktree.resolve()
                ):
                    raise ValueError("source resolves outside the audited file tree")
                if relative.suffix == ".py":
                    with tokenize.open(source) as stream:
                        reports = check_triton(stream.read(), filename)
                else:
                    reports = check_ptx(source.read_text(encoding="utf-8"), filename)
            except (OSError, SyntaxError, ValueError, Inconclusive) as error:
                audit.errors.append(f"{track}/{filename}: {error}")
                continue
            audit.files_scanned[track] += 1
            for report in reports:
                for finding in report.findings:
                    record = distinct.setdefault(_finding_key(finding), finding)
                    if track not in record.tracks:
                        record.tracks.append(track)
    audit.findings = sorted(distinct.values(), key=_finding_key)
    return audit


def _finding_key(item):
    return item.severity.value, item.code, item.path, item.line, item.kernel


def audit_upstream(repo, base=BASE):
    audit = AuditReport(
        base=base, files_scanned={"upstream": 0}, files_unsupported={"upstream": 0}
    )
    distinct = {}
    try:
        changed = set(
            _git_paths(
                _git(
                    repo,
                    "diff",
                    "--name-only",
                    "-z",
                    "--no-renames",
                    "--no-ext-diff",
                    "--no-relative",
                    f"{base}..HEAD",
                    "--",
                    *_UPSTREAM_DIRS,
                )
            )
        )
        files = _git_paths(
            _git(
                repo, "ls-tree", "--full-tree", "-r", "-z", base, "--", *_UPSTREAM_DIRS
            )
        )
    except subprocess.CalledProcessError as error:
        audit.errors.append(
            f"upstream: {error.stderr.decode('utf-8', 'replace').strip()}"
        )
        return audit

    for entry in files:
        metadata, filename = entry.split("\t", 1)
        mode, kind, blob = metadata.split()
        if (
            mode == "120000"
            or kind != "blob"
            or not filename.endswith(".py")
            or filename in changed
        ):
            continue
        try:
            # Read the committed blob, never a potentially dirty checkout.
            source = _git(repo, "cat-file", "blob", blob)
            encoding, _ = tokenize.detect_encoding(BytesIO(source).readline)
            reports = check_triton(source.decode(encoding), filename)
        except (
            subprocess.CalledProcessError,
            OSError,
            SyntaxError,
            ValueError,
            Inconclusive,
        ) as error:
            audit.errors.append(f"upstream/{filename}: {error}")
            continue
        audit.files_scanned["upstream"] += 1
        for report in reports:
            for finding in report.findings:
                finding.tracks.append("upstream")
                distinct.setdefault(_finding_key(finding), finding)
    audit.findings = sorted(distinct.values(), key=_finding_key)
    return audit


def _markdown(audit, *, upstream=False):
    counts = Counter(item.severity for item in audit.findings)
    scope = (
        f"Unchanged Python in {', '.join(f'`{path}`' for path in _UPSTREAM_DIRS)}. "
        "Files changed between the base and HEAD are excluded; sources are read from the base commit. "
        if upstream
        else "Changed production Python and PTX. Native source is counted but not analyzed. "
    )
    lines = [
        "# Upstream kernel audit" if upstream else "# Seven-track kernel audit",
        "",
        f"Base: `{audit.base}`",
        "",
        (
            f"Scope: {scope}Python is parsed, not imported. Findings are conditional on the "
            "modeled paths and unconstrained dimensions; this is not a GPU test."
        ),
        "",
        f"Unique findings: **{len(audit.findings)}** ("
        + ", ".join(f"{severity.value}: {counts[severity]}" for severity in Severity)
        + ").",
        "",
        "| Track | Files scanned | Native files not analyzed |",
        "| --- | ---: | ---: |",
    ]
    lines.extend(
        f"| {track} | {count} | {audit.files_unsupported[track]} |"
        for track, count in audit.files_scanned.items()
    )
    for severity in Severity:
        findings = [
            finding for finding in audit.findings if finding.severity == severity
        ]
        if not findings:
            continue
        lines.extend(("", f"## {severity.value}", ""))
        for finding in findings:
            location = f"{finding.path}:{finding.line}"
            model = ", ".join(
                f"{key}={value}" for key, value in finding.counterexample.items()
            )
            tracks = ", ".join(finding.tracks)
            lines.append(
                f"- **{finding.code}** at `{location}`, `{finding.kernel}` "
                f"({tracks}): {finding.message}"
                + (f" Witness: `{model}`." if model else "")
            )
    if audit.errors:
        lines.extend(
            ("", "## Scan errors", "", *(f"- {error}" for error in audit.errors))
        )
    return "\n".join(lines) + "\n"


def _write_output(output, content):
    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=output.parent, delete=False
    ) as stream:
        temp = Path(stream.name)
        try:
            stream.write(content)
            stream.close()
            os.replace(temp, output)
        finally:
            temp.unlink(missing_ok=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    ptx = commands.add_parser("audit-ptx", help="check one PTX file")
    ptx.add_argument("path", type=Path)
    halo = commands.add_parser(
        "audit-halo", help="check changed source across the configured worktrees"
    )
    upstream = commands.add_parser(
        "audit-upstream", help="check unchanged upstream Python"
    )
    upstream.add_argument("--repo", type=Path, required=True)
    for audit_parser in (halo, upstream):
        audit_parser.add_argument("--out-json", type=Path, required=True)
        audit_parser.add_argument("--out-md", type=Path, required=True)
    certify = commands.add_parser(
        "certify-config", help="check pre-GPU config admission"
    )
    certify.add_argument("path", type=Path)
    certify.add_argument("--hw", choices=GPU_ARCH, required=True)
    certify.add_argument("--ptx", type=Path)
    certify.add_argument("--out", type=Path)
    verify = commands.add_parser("verify-receipt", help="check a portable receipt")
    verify.add_argument("path", type=Path)
    verify.add_argument("--ptx", type=Path)
    args = parser.parse_args(argv)
    if args.command == "certify-config":
        try:
            config = json.loads(args.path.read_text(encoding="utf-8"))
            if not isinstance(config, dict):
                raise TypeError("config must be a JSON object")
            if args.ptx is not None:
                config["ptx_path"] = args.ptx
            elif isinstance(config.get("ptx_path"), str) and config["ptx_path"]:
                config["ptx_path"] = args.path.parent / config["ptx_path"]
            receipt = build_config_receipt(config, args.hw)
            content = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
            if args.out is not None:
                inputs = [args.path]
                if "ptx_path" in config:
                    inputs.append(Path(config["ptx_path"]))
                if args.out.resolve() in {path.resolve() for path in inputs}:
                    raise ValueError("receipt output must not overwrite an input file")
                _write_output(args.out, content)
        except (OSError, TypeError, ValueError, OverflowError, RecursionError) as error:
            print(f"certify-config failed: {error}", file=sys.stderr)
            return 2
        print(content, end="")
        return 0 if receipt["verdict"] == "ADMIT" else 2
    if args.command == "verify-receipt":
        try:
            receipt = json.loads(args.path.read_text(encoding="utf-8"))
            result = verify_receipt(receipt, ptx_path=args.ptx)
        except (OSError, ValueError, RecursionError) as error:
            result = {"valid": False, "errors": [str(error)], "summary": {}}
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0 if result["valid"] else 1
    try:
        if args.command == "audit-ptx":
            reports = check_ptx(args.path.read_text(encoding="utf-8"), str(args.path))
            findings = [finding for report in reports for finding in report.findings]
            for finding in findings:
                print(
                    f"{finding.path}:{finding.line}: {finding.severity.value} {finding.code}: "
                    f"{finding.message}"
                )
                if finding.counterexample:
                    print(
                        f"  Witness: {json.dumps(finding.counterexample, sort_keys=True)}"
                    )
            print(f"{len(findings)} findings across {len(reports)} PTX bodies.")
            return 0
        outputs = (args.out_json, args.out_md)
        is_upstream = args.command == "audit-upstream"
        read_only = [WORKTREE_ROOT.resolve()]
        if is_upstream:
            read_only.append(args.repo.resolve())
        resolved = [output.resolve() for output in outputs]
        if len(set(resolved)) != 2 or any(
            output.is_relative_to(root) for output in resolved for root in read_only
        ):
            parser.error(
                "report paths must be distinct and outside the audited worktrees"
            )
        audit = audit_upstream(args.repo) if is_upstream else audit_worktrees()
        for output, content in zip(
            outputs, (audit.to_json() + "\n", _markdown(audit, upstream=is_upstream))
        ):
            _write_output(output, content)
        print(
            f"{len(audit.findings)} findings across {sum(audit.files_scanned.values())} files; "
            f"{len(audit.errors)} scan errors."
        )
        return int(bool(audit.errors))
    except (OSError, ValueError, Inconclusive) as error:
        print(f"audit failed: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
