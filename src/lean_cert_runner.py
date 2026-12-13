"""Build and audit the certificate suite, then write JSON and Markdown reports."""

import hashlib
import json
import re
import subprocess
import sys
from graphlib import TopologicalSorter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TRACKS = {
    "BF16Archive": ["opt-meta"],
    "GroupedGemmBounds": ["opt-gemma", "opt-gpt-oss", "opt-hf", "opt-nemotron"],
    "OnlineSoftmaxGuard": ["opt-inkling", "opt-hf", "opt-nemotron", "opt-gemma"],
    "EPConsensus": ["opt-gemma", "opt-nemotron"],
    "RelativeAttnBounds": ["opt-inkling"],
    "TokenChunkEquiv": ["opt-mistral"],
    "PtxMbarSync": ["SM90", "SM100"],
}
KERNEL_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}
COMPILER_AXIOMS = {
    "Lean.ofReduceBool",
    "Lean.trustCompiler",
    "ofReduceBool",
    "trustCompiler",
}
# Compiler-trusted axioms (`Lean.ofReduceBool`, `Lean.trustCompiler`, and Lean 4.34
# `._native.native_decide.ax*` native reduction axioms) are strictly rejected
# identically to `native_trust_audit.py` and `Audit.lean`.
ALLOWED_AXIOMS = KERNEL_AXIOMS
AXIOM_MESSAGE = re.compile(
    r"'([^']+)' (?:does not depend on any axioms|depends on axioms: \[([^\]]+)\])"
)
BLUEPRINT_ROOT = "certificate_suite"


def run_lean(project, *args):
    result = subprocess.run(
        ["lake", *args], cwd=project, capture_output=True, text=True, check=False
    )
    if result.returncode:
        raise ValueError(
            f"lake {' '.join(args)} failed:\n{result.stdout}{result.stderr}".rstrip()
        )
    return result.stdout


def audit_theorems(project):
    result = subprocess.run(
        ["lake", "env", "lean", "--json", "Audit.lean"],
        cwd=project,
        capture_output=True,
        text=True,
        check=False,
    )
    audit = {}
    diagnostics = []
    for line in result.stdout.splitlines():
        if not line.strip():
            continue
        message = json.loads(line)
        if message["severity"] != "information":
            diagnostics.append(message["data"])
            continue
        match = AXIOM_MESSAGE.fullmatch(message["data"])
        if not match:
            diagnostics.append(f"Unexpected audit output: {message['data']}")
            continue
        name, dependencies = match.groups()
        if name in audit:
            diagnostics.append(f"Duplicate axiom audit for {name}")
            continue
        axioms = (
            sorted(part.strip() for part in dependencies.split(","))
            if dependencies
            else []
        )
        disallowed = sorted(set(axioms) - ALLOWED_AXIOMS)
        compiler = sorted(
            ax
            for ax in axioms
            if ax in COMPILER_AXIOMS or "._native.native_decide.ax" in ax
        )
        audit[name] = {
            "axioms": axioms,
            "disallowed_axioms": disallowed,
            "compiler_axioms": compiler,
            "proof_kind": "rejected" if disallowed else "kernel",
        }
    return dict(sorted(audit.items())), diagnostics, result.returncode, result.stderr


class _BlueprintNode:
    def __init__(self, name, kind, is_target, depends_on, body_source):
        self.name = name
        self.kind = kind
        self.is_target = is_target
        self.depends_on = depends_on
        self.body_source = body_source


def _parse_blueprint_stdlib(source):
    text = (
        source if isinstance(source, str) else Path(source).read_text(encoding="utf-8")
    )
    pattern = re.compile(
        r"@\[blueprint\]\s+(theorem|lemma|def)\s+([\w']+)\s*:.*?(:=\s*.*?/- sorry_using \[([^\]]*)\] -/)",
        re.DOTALL,
    )
    nodes = []
    for match in pattern.finditer(text):
        kind, name, body_source, raw_deps = match.groups()
        deps = [d.strip() for d in raw_deps.split(",") if d.strip()]
        nodes.append(
            _BlueprintNode(
                name=name,
                kind=kind,
                is_target=True,
                depends_on=deps,
                body_source=body_source,
            )
        )
    return None, nodes


def validate_blueprint(source, audit):
    _, nodes = _parse_blueprint_stdlib(source)
    graph = {node.name: node.depends_on for node in nodes}
    if len(graph) != len(nodes) or BLUEPRINT_ROOT not in graph:
        raise ValueError(
            "Blueprint must have unique nodes and a certificate_suite root"
        )
    missing = {dep for deps in graph.values() for dep in deps} - graph.keys()
    if missing:
        raise ValueError(
            f"Unknown blueprint dependencies: {', '.join(sorted(missing))}"
        )
    list(TopologicalSorter(graph).static_order())

    reached = set()
    pending = [BLUEPRINT_ROOT]
    while pending:
        name = pending.pop()
        if name not in reached:
            reached.add(name)
            pending.extend(graph[name])
    if unreachable := graph.keys() - reached:
        raise ValueError(
            f"Unreachable blueprint nodes: {', '.join(sorted(unreachable))}"
        )

    theorems = []
    for node in nodes:
        if not node.is_target or node.kind != "theorem":
            raise ValueError(f"Missing theorem dependency metadata for {node.name}")
        if node.name == BLUEPRINT_ROOT:
            continue
        alias = re.match(r":=\s*@([\w.]+)\s+/\-", node.body_source)
        if (
            not alias
            or alias[1] not in audit
            or alias[1].rsplit(".", 1)[-1] != node.name
        ):
            raise ValueError(
                f"Blueprint node {node.name} does not alias its audited theorem"
            )
        theorems.append(alias[1])
    modules = {name.rsplit(".", 1)[0] for name in theorems}
    if modules != {f"HaloCerts.{module}" for module in TRACKS}:
        raise ValueError(
            "Blueprint does not cover exactly the seven certificate modules"
        )
    return {"status": "passed", "root": BLUEPRINT_ROOT, "dependencies": graph}, sorted(
        theorems
    )


def source_hashes(project):
    paths = [*project.glob("*.lean"), *(project / "HaloCerts").rglob("*.lean")]
    return {
        path.relative_to(project).as_posix(): hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        for path in sorted(paths)
    }


def verify(root=ROOT):
    project = root / "lean_certs"
    report = {
        "status": "failed",
        "build": {"status": "not run"},
        "spec_freeze": {"status": "not run", "file": "FrozenSpecs.lean"},
        "axiom_audit": {"status": "not run", "theorems": {}},
        "blueprint": {"status": "not run"},
        "sha256": {},
        "certificate_theorems": [],
        "tracks": TRACKS,
        "allowed_axioms": sorted(ALLOWED_AXIOMS),
        "compiler_trust_axioms": sorted(COMPILER_AXIOMS),
    }
    phase = "build"
    try:
        report["sha256"] = source_hashes(project)
        report["toolchain"] = (project / "lean-toolchain").read_text().strip()
        report["build"] = {
            "status": "passed",
            # Cold builds print per-file timings before the stable Lake summary.
            "output": run_lean(project, "build").strip().split("\n")[-1],
        }
        phase = "axiom_audit"
        audit, diagnostics, audit_rc, audit_stderr = audit_theorems(project)
        report[phase]["theorems"] = audit
        rejected = [
            f"{name}: {', '.join(entry['disallowed_axioms'])}"
            for name, entry in audit.items()
            if entry["disallowed_axioms"]
        ]
        spec_freeze_errors = [
            diag
            for diag in diagnostics
            if "FrozenSpecs" in diag or "type mismatch" in diag.lower()
        ]
        if spec_freeze_errors:
            report["spec_freeze"]["status"] = "failed"
            raise ValueError(
                "FrozenSpecs verification failed:\n" + "\n".join(spec_freeze_errors)
            )
        if diagnostics:
            raise ValueError("Audit diagnostic:\n" + "\n".join(diagnostics))
        if audit_rc:
            raise ValueError(
                f"lake env lean --json Audit.lean failed:\n{audit_stderr}".rstrip()
            )
        if not audit:
            raise ValueError("Lean did not report any theorem axioms")
        if rejected:
            raise ValueError("Disallowed theorem axioms:\n" + "\n".join(rejected))
        report["spec_freeze"] = {"status": "passed", "file": "FrozenSpecs.lean"}
        report[phase]["status"] = "passed"
        phase = "blueprint"
        run_lean(project, "env", "lean", "-DwarningAsError=true", "blueprint.lean")
        blueprint, theorems = validate_blueprint(
            (project / "blueprint.lean").read_text(), audit
        )
        if source_hashes(project) != report["sha256"]:
            raise ValueError(
                "Lean sources changed during verification; rerun the audit"
            )
        report[phase], report["certificate_theorems"] = blueprint, theorems
        report["status"] = "passed"
    except (OSError, ValueError, ImportError) as exc:
        report[phase]["status"] = "failed"
        report["error"] = str(exc)
    return report


def write_reports(report, destination):
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "lean_certificates.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )

    lines = [
        "# Lean certificates",
        "",
        f"- Toolchain: `{report.get('toolchain', 'unavailable')}`",
        f"- Lake build: **{report['build']['status']}**",
        f"- Spec freeze (`{report['spec_freeze']['file']}`): **{report['spec_freeze']['status']}**",
        f"- Axiom audit: **{report['axiom_audit']['status']}**",
        f"- Blueprint: **{report['blueprint']['status']}**",
    ]
    if "error" in report:
        lines += ["", "## Verification failure", "", "~~~text", report["error"], "~~~"]
    lines += ["", "## SHA-256", "", "| Lean file | SHA-256 |", "| --- | --- |"]
    for path, digest in report["sha256"].items():
        lines.append(f"| `{path}` | `{digest}` |")

    lines += [
        "",
        "## Theorems and axiom audit",
        "",
        (
            "'Kernel' permits only the standard Lean logical axioms "
            "(`propext`, `Classical.choice`, `Quot.sound`). Compiler-trusted axioms "
            "(`Lean.ofReduceBool`, `Lean.trustCompiler`) and custom/sorry axioms are rejected."
        ),
        "",
        "| Theorem | Role | Proof kind | Axioms |",
        "| --- | --- | --- | --- |",
    ]
    certificates = set(report["certificate_theorems"])
    for theorem, entry in report["axiom_audit"]["theorems"].items():
        role = "Certificate" if theorem in certificates else "Additional declaration"
        axioms = ", ".join(f"`{axiom}`" for axiom in entry["axioms"]) or "None"
        lines.append(f"| `{theorem}` | {role} | {entry['proof_kind']} | {axioms} |")
    (destination / "lean_certificates.md").write_text("\n".join(lines) + "\n")


def main():
    report = verify()
    write_reports(report, ROOT / "reports")
    if report["status"] != "passed":
        print(report["error"], file=sys.stderr)
        return 1
    count = len(report["certificate_theorems"])
    audited = len(report["axiom_audit"]["theorems"])
    print(
        f"Verified {count} certificates, audited {audited} theorems, and validated the blueprint."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
