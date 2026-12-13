"""Replay the Lean certificates and inventory the unchanged PTX dumps."""

import argparse
import json
import os
import re
import runpy
import subprocess
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "vendor/TensorLean/lean"
OLEANS = Path("/tmp/halo-deep-lean-patched/oleans")
TARGETS = {"sm90": "sm_90a", "sm100": "sm_100a", "sm103": "sm_103a"}
THEOREMS = {
    arch: f"HaloProofCore.relu_{arch}_structural" for arch in TARGETS
}
KERNEL_AXIOMS = {"propext", "Quot.sound", "Classical.choice"}
INSTRUCTION = re.compile(r"^\s*(?:@!?%\w+\s+)?([a-z][\w.]*)\b(?=[\s;])", re.MULTILINE)


def lean(*args, oleans=OLEANS):
    if not all((oleans / f"{module}.olean").is_file()
               for module in ("Frontend", "PtxSemSemantics")):
        build = runpy.run_path(str(Path(__file__).with_name("build_frontend.py")))["build"]

        # Reuse the out-of-tree builder, replacing its legacy thread count.
        def bounded_run(command, *, check, **kwargs):
            command[command.index("-j") + 1] = "2"
            return subprocess.run(command, check=check, timeout=120, **kwargs)

        build.__globals__["subprocess"] = SimpleNamespace(run=bounded_run)
        build(VENDOR, oleans)
    toolchain = (VENDOR / "lean-toolchain").read_text().strip()
    lean_path = [oleans, *sorted(VENDOR.glob(".lake/packages/*/.lake/build/lib/lean"))]
    result = subprocess.run(
        ["elan", "run", toolchain, "lean", "-j", "2", "-DwarningAsError=true", *args],
        check=False,
        cwd=ROOT,
        env={**os.environ, "LEAN_PATH": os.pathsep.join(map(str, lean_path))},
        text=True,
        capture_output=True,
        timeout=240,
    )
    if result.returncode:
        raise RuntimeError(result.stdout + result.stderr)
    return result.stdout


def decode_output(output):
    axioms, parsed = {}, {}
    for line in output.splitlines():
        if line.startswith("{"):
            row = json.loads(line)
            if row["file"] in parsed:
                raise ValueError("duplicate Lean audit row")
            parsed[row["file"]] = row
            continue
        match = re.fullmatch(
            r"'([^']+)' (?:does not depend on any axioms|depends on axioms: \[([^\]]+)\])",
            line,
        )
        if not match:
            raise ValueError(f"unexpected Lean output: {line}")
        name, deps = match.groups()
        dependencies = deps.split(", ") if deps else []
        if name in axioms or not set(dependencies) <= KERNEL_AXIOMS:
            raise ValueError(f"invalid Lean axiom report: {line}")
        axioms[name] = dependencies
    if axioms.keys() != set(THEOREMS.values()):
        raise ValueError("missing or unexpected Lean theorem")
    return axioms, parsed


def inventory():
    sources = {
        path.relative_to(ROOT).as_posix(): path.read_bytes()
        for arch in TARGETS
        for path in sorted((ROOT / "reports/ptx_dumps" / arch).glob("*.ptx"))
    }
    if len(sources) != 24:
        raise ValueError(f"expected 24 PTX files, found {len(sources)}")
    axioms, parsed = decode_output(lean("--run", "deep_lean/HaloProofCore.lean", *sources))
    if parsed.keys() != sources.keys():
        raise ValueError("Lean did not audit every input")
    rows = []
    for file, content in sources.items():
        if (ROOT / file).read_bytes() != content:
            raise ValueError(f"PTX changed during audit: {file}")
        arch = Path(file).parent.name
        source = re.sub(r"/\*.*?\*/|//[^\n]*", "", content.decode(), flags=re.DOTALL)
        target = re.search(r"^\.target\s+(\S+)", source, re.MULTILINE)[1]
        entry = re.search(r"\.entry\s+(\w+)", source)[1]
        evidence = parsed[file]
        if target != TARGETS[arch] or entry != evidence.get("entry", entry):
            raise ValueError(f"target/entry mismatch: {file}")
        ops = [op.split(".") for op in INSTRUCTION.findall(source)]
        relu = entry == "fused_relu2" and evidence["lift"]
        proof = "proved" if relu else "unknown"
        row = {
            **evidence,
            "sha256": sha256(content).hexdigest(),
            "target": target,
            "entry": entry,
            "counts": {
                "instructions": len(ops),
                "ld": sum(op[0] == "ld" for op in ops),
                "st": sum(op[0] == "st" for op in ops),
                "global_ld": sum(op[0] == "ld" and "global" in op for op in ops),
                "global_st": sum(op[0] == "st" and "global" in op for op in ops),
                "sync": sum(
                    op[0] in {"bar", "barrier", "mbarrier", "fence", "membar"}
                    or bool({"sync", "async", "commit_group", "wait_group"} & set(op))
                    for op in ops
                ),
                "atomic": sum(op[0] in {"atom", "red"} for op in ops),
                "shared": len(re.findall(r"^\s*(?:\.extern\s+)?\.shared\b", source, re.MULTILINE)),
            },
            "launch": {
                "threads_per_cta": evidence.get("threads"),
                "scope": "structural only; no runtime memory assumptions",
            },
            "obligations": {
                "parse": "proved" if evidence["parse"] else "unknown",
                "cfg_lift": "proved" if evidence["lift"] else "unknown",
                "no_sync_instructions": proof,
                "no_shared_declarations": proof,
                "no_strong_memory_ops": proof,
                "typed_global_access_sites": proof,
                "executed_footprint": "unknown",
                "one_writer_byte_coverage": "unknown",
                "cta_deadlock_freedom": "unknown",
                "grid_termination": "unknown",
                "shared_drf": "unknown",
                "global_drf": "unknown",
                "output_tolerance": "unknown",
            },
            "theorems": {THEOREMS[arch]: axioms[THEOREMS[arch]]} if relu else {},
        }
        if relu:
            counts = row["counts"]
            if (counts["global_ld"], counts["global_st"], counts["sync"], counts["shared"]) != (
                16, 16, 0, 0
            ) or evidence["strong"] != 0:
                raise ValueError(f"PTX counts disagree with the certificate: {file}")
        rows.append(row)
    return rows


def write_reports(rows, directory):
    stem = directory / "proofcore_24row_inventory"
    stem.with_suffix(".json").write_text(json.dumps(rows, indent=2) + "\n")
    lines = [
        "# PTX-bound obligation inventory",
        "",
        f"{sum(row['lift'] for row in rows)}/{len(rows)} unchanged files parsed and CFG-lifted.",
        "Parse and lift statuses record executions of TensorLean's frontend.",
        "The three ReLU² theorems check the resulting constructor terms, including eight",
        "predicated and eight unpredicated global sites in each direction (16-bit accesses).",
        "Raw PTX counts include param loads and branches. Frontend counts can reflect expansions.",
        "The no-sync prerequisite is not a deadlock-freedom theorem. The structural proofs do not",
        "prove executed addresses, one-writer coverage, termination, DRF or numerical tolerance.",
        "The JSON includes site, predicate, address register, displacement and byte width for ReLU².",
        "See [the layout audit](spec_layout_audit.md) for a separate bounded Z3 address replay.",
        "",
        "| Target | Entry | SHA-256 | Inst | LD | ST | Sync | Atomic | Shared | Strong | Parse | Lift | Structural |",
        "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |",
    ]
    for row in rows:
        counts = row["counts"]
        obligations = row["obligations"]
        fields = [row["target"], row["entry"], row["sha256"]]
        fields.extend(counts[key] for key in ("instructions", "ld", "st", "sync", "atomic", "shared"))
        fields.extend([row.get("strong", "—"), obligations["parse"], obligations["cfg_lift"],
                       obligations["typed_global_access_sites"]])
        lines.append("| " + " | ".join(map(str, fields)) + " |")
    lines += ["", "## Kernel-checked theorems", ""]
    for row in rows:
        for name, deps in row["theorems"].items():
            lines.append(f"- `{name}`: {', '.join(deps) if deps else 'no axioms'}.")
    stem.with_suffix(".md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "reports")
    write_reports(inventory(), parser.parse_args().output)
