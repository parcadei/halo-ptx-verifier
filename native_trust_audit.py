"""Repository-wide NativeTrust (`arXiv:2611.00373v1`) + Palomar/DeepMind Lean 4 auditor.

Enforces defense-in-depth across all own `.lean` files in
`halo_ptx_verifier/{deep_lean,deepep_lean,lean_certs}`
(with `vendor/` audited separately):

1. Static Lexical, Encoding, & Anti-Cheat Hygiene (Anthropic `generate.py` +
   DeepMind `check_source_options.py` + NativeTrust):
   - Symlink escape rejection
   - UTF-8 BOM, Trojan-Source bidi/HFS+-ignorable Unicode, control-char, CRLF,
     and non-ASCII whitespace rejection
   - Unbalanced block-comment / string-literal rejection
   - Trust-widening escape bans (`native_decide`, `decide +native`, `bv_decide`,
     `sorry`, `admit`, `@[implemented_by]`, `@[extern]`, `unsafe`, custom `axiom`,
     `import all`, `opaque`, `skipKernelTC`, `ofReduceBool`, `trustCompiler`,
     `@[csimp]`, logical-symbol shadow notation)
   - Trusted spec/proof metaprogramming & option-override bans (`set_option`,
     `maxHeartbeats`, `macro`, `syntax`, `elab`, `initialize`, `run_cmd`,
     `run_elab`, `run_tac`, `run_meta`, `by_elab`, `simproc`) outside an
     explicit tiny allowlist of audit/meta/PTX-reification driver files.
2. Strict `MAY_IMPORT` DAG Layer & Zero-Mathlib Fence (Anthropic `layers.py`):
   - Proves `*Spec.lean` and `FrozenSpecs.lean` NEVER import proof/solution modules
   - Enforces `module` firewall headers on all spec & library modules across all
     standalone Lake suites
   - Enforces zero Mathlib / PaperLib / Stacks / Batteries imports.
3. 100% Live Suite-Wide Kernel Axiom & Anti-Vacuity Verification:
   - Auto-discovers 100% of public theorems across `lean_certs` and `deepep_lean`
     and verifies via live Lean 4.34
     `Lean.collectAxioms` that `axioms ⊆ {propext, Classical.choice, Quot.sound}`
     (`0` `ofReduceBool`, `0` `trustCompiler`, `0` `sorryAx`, `0` custom axioms)
   - Runs live Lean `StructurePropField` (0 unconstrained `Prop`/`... → Prop`
     fields in structures/classes) and `UnusedPropHyp` (`pruneDeadLetsAndElims`)
     anti-vacuity gates across all standalone suites.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

HALO_ROOT = Path(__file__).resolve().parent
OWN_LEAN_DIRS: tuple[str, ...] = (
    "deep_lean",
    "deepep_lean",
    "lean_certs",
)
VENDOR_LEAN_DIR = "vendor"

# Standard Lean 4 logical axioms accepted by Mathlib, `lake check`, Comparator, and NativeTrust.
STANDARD_AXIOMS: frozenset[str] = frozenset(
    {"propext", "Classical.choice", "Quot.sound"}
)

# Public theorems exported by `HaloCerts.FuelKernelize` (retained for backward-compat callers).
FUEL_KERNELIZE_THEOREMS: tuple[str, ...] = (
    "HaloCerts.FuelKernelize.fixFuelAux_eq",
    "HaloCerts.FuelKernelize.fix_eq_fixFuel",
    "HaloCerts.FuelKernelize.wfMergeSort_eq_fuel",
    "HaloCerts.FuelKernelize.wfIntervalAllPos_eq_fuel",
    "HaloCerts.FuelKernelize.wfIntervalAllPos_sound",
    "HaloCerts.FuelKernelize.wfMergeSort_benchmark32_certified",
    "HaloCerts.FuelKernelize.wfMergeSort_benchmark32_sorted",
    "HaloCerts.FuelKernelize.shiftedQuad_interval_certified",
    "HaloCerts.FuelKernelize.shiftedQuad_pos_on_0_16",
)

# Explicit tiny allowlist of audit / meta-attribute / PTX-reification driver files
# permitted to invoke Lean metaprogramming (`run_cmd`, `elab`, `macro`, `initialize`, `set_option`).
# EVERY spec (`*Spec.lean`, `FrozenSpecs.lean`) and proof library file is strictly outside this list.
META_ALLOWLIST_PATHS: frozenset[str] = frozenset(
    {
        "lean_certs/Audit.lean",
        "lean_certs/AntiVacuity.lean",
        "lean_certs/blueprint.lean",
        "deepep_lean/Audit.lean",
        "deep_lean/CrossSmEquiv.lean",
        "deep_lean/HaloProofCore.lean",
        "deep_lean/HaloPtxCerts.lean",
        "deep_lean/ProofCoreWitness.lean",
        "deep_lean/PtxLiftAudit.lean",
    }
)

# Standalone zero-Mathlib Lake suites checked live (all pinned to Lean v4.34.0).
STANDALONE_SUITES: tuple[dict[str, object], ...] = (
    {
        "name": "lean_certs",
        "dir": "lean_certs",
        "imports": ("HaloSpec", "HaloCerts", "FrozenSpecs"),
        "prefixes": ("HaloSpec", "HaloCerts"),
        "spec_files": ("lean_certs/HaloSpec.lean", "lean_certs/FrozenSpecs.lean"),
        "forbidden_spec_import_prefixes": ("HaloCerts",),
    },
    {
        "name": "deepep_lean",
        "dir": "deepep_lean",
        "imports": ("DeepEPSpec", "DeepEP", "FrozenSpecs"),
        "prefixes": ("DeepEPSpec", "DeepEP"),
        "spec_files": ("deepep_lean/DeepEPSpec.lean", "deepep_lean/FrozenSpecs.lean"),
        "forbidden_spec_import_prefixes": ("DeepEP",),
    },
)

# Strict per-file MAY_IMPORT prefix table for trusted spec & FrozenSpecs files.
SPEC_MAY_IMPORT_PREFIXES: dict[str, tuple[str, ...]] = {
    "lean_certs/HaloSpec.lean": ("Init", "Std"),
    "lean_certs/FrozenSpecs.lean": ("HaloSpec", "Init", "Std"),
    "deepep_lean/DeepEPSpec.lean": ("Init", "Std"),
    "deepep_lean/FrozenSpecs.lean": ("DeepEPSpec", "Init", "Std"),
}

# Zero-Mathlib fence: external library roots forbidden across all own standalone suites.
FORBIDDEN_EXTERNAL_IMPORT_ROOTS: frozenset[str] = frozenset(
    {
        "Mathlib",
        "PaperLib",
        "Stacks",
        "StacksCore",
        "Batteries",
        "Aesop",
        "Qq",
        "Plausible",
    }
)

LEGACY_UNUSED_PROP_HYP_ALLOWLIST: frozenset[str] = frozenset()

# Regex patterns evaluated on comment- and string-stripped Lean 4 source (all files).
ESCAPE_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "native_decide",
        re.compile(r"\bnative_decide\b"),
        "NativeTrust §1: compiled evaluation native axiom",
    ),
    (
        "decide +native",
        re.compile(r"\bdecide\s+\+native\b"),
        "NativeTrust §1: compiled decide +native axiom",
    ),
    (
        "bv_decide",
        re.compile(r"\bbv_decide\b"),
        "NativeTrust §1/§6: external SAT/LRAT reflection tactic",
    ),
    (
        "sorry",
        re.compile(r"\bsorry\b"),
        "Unsound proof hole (sorryAx)",
    ),
    (
        "admit",
        re.compile(r"\badmit\b"),
        "Unsound proof hole (sorryAx)",
    ),
    (
        "@[implemented_by]",
        re.compile(r"@\[\s*[^\]]*\bimplemented_by\b"),
        "NativeTrust §1: runtime compiler override",
    ),
    (
        "@[extern]",
        re.compile(r"@\[\s*[^\]]*\bextern\b"),
        "NativeTrust §2/§4.3: opaque C/runtime extern primitive",
    ),
    (
        "unsafe",
        re.compile(r"\bunsafe\b"),
        "NativeTrust §4.3: disables kernel termination/type safety",
    ),
    (
        "custom_axiom",
        re.compile(
            r"(?:^|;)\s*(?:(?:private|protected|public|noncomputable|meta)\s+)*axiom\b",
            re.MULTILINE,
        ),
        "Non-standard logical axiom declaration",
    ),
    (
        "import_all",
        re.compile(r"(?:^|;)\s*(?:(?:public|meta)\s+)*import\s+all\b", re.MULTILINE),
        "Anthropic/DeepMind firewall breach: `import all` bypasses `module` privacy",
    ),
    (
        "opaque",
        re.compile(
            r"(?:^|;)\s*(?:(?:private|protected|public|noncomputable|meta)\s+)*opaque\b",
            re.MULTILINE,
        ),
        "DeepMind check_source_options: `opaque` hides body from kernel",
    ),
    (
        "skipKernelTC",
        re.compile(r"\bskipKernelTC\b"),
        "DeepMind check_source_options: kernel typechecker bypass",
    ),
    (
        "compiler_axiom_ref",
        re.compile(r"\b(?:ofReduceBool|trustCompiler)\b"),
        "NativeTrust §1: direct reference to compiler-trust axiom",
    ),
    (
        "@[csimp]",
        re.compile(r"(?:@|attribute\s*)\[\s*[^\]]*\bcsimp\b"),
        "Runtime compiler rewrite attribute (`csimp`)",
    ),
    (
        "logical_shadow_notation",
        re.compile(
            r'\b(?:notation|infixl|infixr|infix|prefix|postfix)\b[^\n]*"\s*'
            r'(?:True|False|Eq|Ne|Not|And|Or|Iff|Exists|Prop|Type|Sort|=|≠|¬|∧|∨|↔|∀|∃)\s*"'
        ),
        "DeepMind check_source_options: notation shadowing core logical symbol",
    ),
)

# Additional strict bans applied to ALL trusted spec & proof files outside `META_ALLOWLIST_PATHS`.
TRUSTED_ONLY_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "set_option",
        re.compile(r"(?:^|;)\s*set_option\b", re.MULTILINE),
        "DeepMind check_source_options: option override (`set_option` / `maxHeartbeats`) in spec/proof file",
    ),
    (
        "meta_injection",
        re.compile(
            r"(?:^|;)\s*(?:(?:private|protected|public|local|scoped|builtin_)\s*)*"
            r"(?:macro(?:_rules)?|syntax(?:_cat)?|declare_syntax_cat|elab(?:_rules)?|"
            r"initialize|builtin_initialize|run_cmd|run_elab|run_tac|run_meta|"
            r"by_elab|d?simproc(?:_decl)?)\b",
            re.MULTILINE,
        ),
        "Anthropic generate.py / DeepMind check_source_options: metaprogramming/elaborator injection in spec/proof file",
    ),
)

RAW_CHAR_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "utf8_bom",
        re.compile(r"\ufeff"),
        "Anthropic generate.py: UTF-8 BOM forbidden in Lean sources",
    ),
    (
        "trojan_source_bidi",
        re.compile(r"[\u061c\u200b-\u200f\u202a-\u202e\u2060-\u2064\u2066-\u206f]"),
        "DeepMind check_source_options: Trojan-Source bidi or HFS+-ignorable Unicode character",
    ),
    (
        "control_char",
        re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]"),
        "DeepMind check_source_options: forbidden control character",
    ),
    (
        "non_ascii_whitespace",
        re.compile(r"[\r\u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000]"),
        "Anthropic generate.py: CRLF or non-ASCII whitespace forbidden",
    ),
)

ALL_STATIC_KINDS: tuple[str, ...] = (
    *(k for k, _, _ in ESCAPE_PATTERNS),
    *(k for k, _, _ in TRUSTED_ONLY_PATTERNS),
    *(k for k, _, _ in RAW_CHAR_PATTERNS),
    "unbalanced_comment_or_string",
    "symlink_escape",
)

DECIDE_KERNEL_RE = re.compile(r"\bdecide\s+\+kernel\b")
IMPORT_LINE_RE = re.compile(
    r"^\s*(?:(?:public|meta)\s+)*import\s+(?:all\s+)?([A-Za-z_][\w.]*)",
    re.MULTILINE,
)
AXIOM_LINE_RE = re.compile(
    r"'([^']+)' (?:does not depend on any axioms|depends on axioms: \[([^\]]+)\])"
)


@dataclass(frozen=True)
class EscapeFinding:
    """Single static occurrence of a forbidden trust-widening escape or hygiene violation."""

    file: str
    line: int
    kind: str
    snippet: str
    taxonomy: str


@dataclass(frozen=True)
class FileAudit:
    """Static audit record for one `.lean` source file."""

    file: str
    sha256: str
    lines: int
    decide_kernel_count: int
    escapes: tuple[EscapeFinding, ...]


@dataclass(frozen=True)
class TheoremAxiomCheck:
    """Live Lean 4 `#print axioms` / `Lean.collectAxioms` verification result for one theorem."""

    theorem: str
    axioms: tuple[str, ...]
    disallowed_axioms: tuple[str, ...]
    passed: bool


def _scan_comments_and_strings_checked(src: str) -> tuple[str, bool]:
    """Strip Lean 4 line comments, nested `/- ... -/` block comments, and string/char literals.

    Preserves all newline characters so 1-based line numbers remain exact, and reports
    whether all block comments and string literals are balanced.
    """
    out: list[str] = []
    n = len(src)
    i = 0
    block_depth = 0
    balanced = True

    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""

        if block_depth > 0:
            if ch == "/" and nxt == "-":
                block_depth += 1
                out.append("  ")
                i += 2
            elif ch == "-" and nxt == "/":
                block_depth -= 1
                out.append("  ")
                i += 2
            elif ch == "\n":
                out.append("\n")
                i += 1
            else:
                out.append(" ")
                i += 1
            continue

        if ch == "/" and nxt == "-":
            block_depth = 1
            out.append("  ")
            i += 2
            continue

        if ch == "-" and nxt == "-":
            while i < n and src[i] != "\n":
                out.append(" ")
                i += 1
            continue

        if ch == '"':
            out.append('"')
            i += 1
            closed = False
            while i < n:
                c = src[i]
                if c == "\\" and i + 1 < n:
                    out.append("  ")
                    i += 2
                    continue
                if c == '"':
                    out.append('"')
                    i += 1
                    closed = True
                    break
                out.append("\n" if c == "\n" else " ")
                i += 1
            if not closed:
                balanced = False
            continue

        if ch == "'" and i + 1 < n:
            if nxt == "\\" and i + 3 < n and src[i + 3] == "'":
                out.append("'  '")
                i += 4
                continue
            if nxt != "'" and nxt != "\n" and i + 2 < n and src[i + 2] == "'":
                prev = src[i - 1] if i > 0 else " "
                if not (prev.isalnum() or prev in "_)'"):
                    out.append("' '")
                    i += 3
                    continue

        out.append(ch)
        i += 1

    if block_depth != 0:
        balanced = False
    return "".join(out), balanced


def strip_lean_comments_and_strings(src: str) -> str:
    """Strip Lean 4 line comments, nested `/- ... -/` block comments, and string/char literals."""
    return _scan_comments_and_strings_checked(src)[0]


def _is_meta_allowlisted(rel_path: str) -> bool:
    norm = rel_path.replace("\\", "/")
    return norm in META_ALLOWLIST_PATHS


def audit_lean_source(
    source: str,
    rel_path: str,
    raw_bytes: bytes | None = None,
    *,
    enforce_trusted_policy: bool = True,
) -> FileAudit:
    """Run static NativeTrust + Anthropic/DeepMind hygiene checks on a single Lean 4 source string."""
    cleaned, balanced = _scan_comments_and_strings_checked(source)
    orig_lines = source.splitlines()
    findings: list[EscapeFinding] = []

    def _snippet(line_no: int) -> str:
        return (
            orig_lines[line_no - 1].strip() if 1 <= line_no <= len(orig_lines) else ""
        )

    # 1. Raw character & encoding hygiene (checked BEFORE comment/string stripping to catch Trojan Source).
    for kind, pattern, taxonomy in RAW_CHAR_PATTERNS:
        for match in pattern.finditer(source):
            line_no = source.count("\n", 0, match.start()) + 1
            codepoint = f"U+{ord(match.group(0)):04X}"
            findings.append(
                EscapeFinding(
                    file=rel_path,
                    line=line_no,
                    kind=kind,
                    snippet=f"{codepoint}: {_snippet(line_no)}",
                    taxonomy=taxonomy,
                )
            )

    if not balanced:
        findings.append(
            EscapeFinding(
                file=rel_path,
                line=1,
                kind="unbalanced_comment_or_string",
                snippet=_snippet(1),
                taxonomy="DeepMind check_source_options: unbalanced block comment or string literal",
            )
        )

    # 2. Core trust-widening escapes (all files).
    for kind, pattern, taxonomy in ESCAPE_PATTERNS:
        # `logical_shadow_notation` needs string literals intact (e.g. `infixl:50 "=" => ...`),
        # while comments stay stripped.
        scan_text = cleaned
        if kind == "logical_shadow_notation":
            # Mask comments only, keep quoted operator tokens.
            scan_text = re.sub(r"--[^\n]*", "", source)
        for match in pattern.finditer(scan_text):
            token_start = match.start()
            while token_start < match.end() and scan_text[token_start] in " \t\r\n;":
                token_start += 1
            line_no = scan_text.count("\n", 0, token_start) + 1
            findings.append(
                EscapeFinding(
                    file=rel_path,
                    line=line_no,
                    kind=kind,
                    snippet=_snippet(line_no),
                    taxonomy=taxonomy,
                )
            )

    # 3. Trusted spec/proof file policy (forbid `set_option`, `macro`, `syntax`, `elab`, `initialize`, `run_cmd`, `simproc`).
    if enforce_trusted_policy and not _is_meta_allowlisted(rel_path):
        for kind, pattern, taxonomy in TRUSTED_ONLY_PATTERNS:
            for match in pattern.finditer(cleaned):
                token_start = match.start()
                while token_start < match.end() and cleaned[token_start] in " \t\r\n;":
                    token_start += 1
                line_no = cleaned.count("\n", 0, token_start) + 1
                findings.append(
                    EscapeFinding(
                        file=rel_path,
                        line=line_no,
                        kind=kind,
                        snippet=_snippet(line_no),
                        taxonomy=taxonomy,
                    )
                )

    findings.sort(key=lambda item: (item.line, item.kind, item.snippet))
    decide_kernel_count = len(DECIDE_KERNEL_RE.findall(cleaned))
    digest_bytes = raw_bytes if raw_bytes is not None else source.encode("utf-8")
    return FileAudit(
        file=rel_path,
        sha256=hashlib.sha256(digest_bytes).hexdigest(),
        lines=len(orig_lines),
        decide_kernel_count=decide_kernel_count,
        escapes=tuple(findings),
    )


def discover_lean_files(root: Path, subdirs: Sequence[str]) -> list[Path]:
    """Deterministically collect all `.lean` files under `subdirs`, excluding `.lake/`."""
    found: list[Path] = []
    for sub in subdirs:
        base = root / sub
        if not base.is_dir():
            continue
        for path in base.rglob("*.lean"):
            if ".lake" in path.parts:
                continue
            found.append(path)
    return sorted(found, key=lambda p: p.relative_to(root).as_posix())


def _has_symlink_component(root: Path, path: Path) -> bool:
    """Return True if `path` or any ancestor strictly below `root` is a symlink or escapes `root`."""
    root_resolved = root.resolve()
    cur = path
    while True:
        if cur.is_symlink():
            return True
        if cur == root or cur.parent == cur:
            break
        cur = cur.parent
    try:
        path.resolve().relative_to(root_resolved)
    except ValueError:
        return True
    return False


def scan_lean_files(
    root: Path,
    paths: Iterable[Path],
    *,
    enforce_trusted_policy: bool = True,
) -> dict[str, object]:
    """Audit a collection of `.lean` files and aggregate deterministic counts."""
    file_audits: list[FileAudit] = []
    counts_by_kind: dict[str, int] = {kind: 0 for kind in ALL_STATIC_KINDS}
    all_findings: list[EscapeFinding] = []
    total_decide_kernel = 0

    for path in sorted(paths, key=lambda p: p.as_posix()):
        try:
            rel = path.relative_to(root).as_posix()
        except ValueError:
            rel = path.as_posix()

        sym_findings: list[EscapeFinding] = []
        if _has_symlink_component(root, path):
            sym_findings.append(
                EscapeFinding(
                    file=rel,
                    line=1,
                    kind="symlink_escape",
                    snippet=rel,
                    taxonomy="Anthropic generate.py: trusted Lean file must not be or lie behind a symlink",
                )
            )

        raw = path.read_bytes()
        text = raw.decode("utf-8", errors="replace")
        fa = audit_lean_source(
            text,
            rel_path=rel,
            raw_bytes=raw,
            enforce_trusted_policy=enforce_trusted_policy,
        )
        if sym_findings:
            merged_escapes = tuple(
                sorted(
                    (*sym_findings, *fa.escapes),
                    key=lambda item: (item.line, item.kind, item.snippet),
                )
            )
            fa = FileAudit(
                file=fa.file,
                sha256=fa.sha256,
                lines=fa.lines,
                decide_kernel_count=fa.decide_kernel_count,
                escapes=merged_escapes,
            )

        file_audits.append(fa)
        total_decide_kernel += fa.decide_kernel_count
        for esc in fa.escapes:
            counts_by_kind[esc.kind] = counts_by_kind.get(esc.kind, 0) + 1
            all_findings.append(esc)

    hard_escape_kinds = {kind for kind in ALL_STATIC_KINDS if kind != "bv_decide"}
    hard_escape_count = sum(
        counts_by_kind[k] for k in hard_escape_kinds if k in counts_by_kind
    )
    return {
        "file_count": len(file_audits),
        "total_lines": sum(fa.lines for fa in file_audits),
        "decide_kernel_count": total_decide_kernel,
        "escape_counts": counts_by_kind,
        "hard_escape_count": hard_escape_count,
        "total_escape_count": len(all_findings),
        "findings": [asdict(f) for f in all_findings],
        "files": [
            {
                "file": fa.file,
                "sha256": fa.sha256,
                "lines": fa.lines,
                "decide_kernel_count": fa.decide_kernel_count,
                "escape_count": len(fa.escapes),
            }
            for fa in file_audits
        ],
    }


def check_layer_dag(halo_root: Path) -> dict[str, object]:
    """Enforce Anthropic-style `MAY_IMPORT` spec-vs-solution DAG, `module` headers, and zero-Mathlib fence."""
    breaches: list[dict[str, str]] = []
    checked_files: list[str] = []

    suite_dirs = {str(s["dir"]) for s in STANDALONE_SUITES}
    for suite_dir in sorted(suite_dirs):
        base = halo_root / suite_dir
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*.lean")):
            if ".lake" in path.parts:
                continue
            rel = path.relative_to(halo_root).as_posix()
            checked_files.append(rel)
            text = path.read_text(encoding="utf-8", errors="replace")
            cleaned = strip_lean_comments_and_strings(text)
            imports = [m.group(1) for m in IMPORT_LINE_RE.finditer(cleaned)]

            # 1. Zero-Mathlib / external-package fence across all standalone suites.
            for imp in imports:
                top = imp.split(".", 1)[0]
                if top in FORBIDDEN_EXTERNAL_IMPORT_ROOTS:
                    breaches.append(
                        {
                            "file": rel,
                            "rule": "zero_mathlib_fence",
                            "detail": f"forbidden external import `{imp}`",
                        }
                    )

            # 2. Strict `MAY_IMPORT` DAG guard for spec & FrozenSpecs files.
            if rel in SPEC_MAY_IMPORT_PREFIXES:
                allowed_prefixes = SPEC_MAY_IMPORT_PREFIXES[rel]
                for imp in imports:
                    if not any(
                        imp == pfx or imp.startswith(f"{pfx}.")
                        for pfx in allowed_prefixes
                    ):
                        breaches.append(
                            {
                                "file": rel,
                                "rule": "spec_may_import_dag",
                                "detail": (
                                    f"spec file imports disallowed module `{imp}` "
                                    f"(allowed prefixes: {list(allowed_prefixes)})"
                                ),
                            }
                        )

            # 3. `module` firewall header required on all non-driver library/spec files.
            if not _is_meta_allowlisted(rel):
                first_nonempty = next(
                    (ln.strip() for ln in cleaned.splitlines() if ln.strip()),
                    "",
                )
                if first_nonempty != "module":
                    breaches.append(
                        {
                            "file": rel,
                            "rule": "module_firewall_header",
                            "detail": f"expected `module` on first code line, got `{first_nonempty[:40]}`",
                        }
                    )

    return {
        "status": "passed" if not breaches else "failed",
        "checked_file_count": len(checked_files),
        "breach_count": len(breaches),
        "breaches": breaches,
    }


def resolve_lake_binary() -> str:
    """Locate the `lake` binary (PATH first, then `~/.elan/bin/lake`)."""
    on_path = shutil.which("lake")
    if on_path:
        return on_path
    elan_lake = Path.home() / ".elan" / "bin" / "lake"
    if elan_lake.is_file():
        return str(elan_lake)
    raise FileNotFoundError("Could not find `lake` on PATH or in ~/.elan/bin/lake")


def _lake_env() -> dict[str, str]:
    env = os.environ.copy()
    elan_bin = str(Path.home() / ".elan" / "bin")
    if elan_bin not in env.get("PATH", ""):
        env["PATH"] = f"{elan_bin}:{env.get('PATH', '')}"
    return env


def verify_live_axioms(
    project_dir: Path,
    imports: Sequence[str],
    theorems: Sequence[str],
    lake_bin: str | None = None,
) -> dict[str, object]:
    """Run live Lean 4 `#print axioms` via `lake env lean --stdin --json` and enforce standard axioms."""
    lake = lake_bin or resolve_lake_binary()
    snippet_lines = [f"import {mod}" for mod in imports]
    snippet_lines.extend(f"#print axioms {thm}" for thm in theorems)
    snippet = "\n".join(snippet_lines) + "\n"

    proc = subprocess.run(
        [lake, "env", "lean", "--stdin", "--json"],
        input=snippet,
        cwd=project_dir,
        env=_lake_env(),
        capture_output=True,
        text=True,
        check=False,
    )

    parsed: dict[str, TheoremAxiomCheck] = {}
    diagnostics: list[str] = []
    for line in proc.stdout.splitlines():
        if not line.strip():
            continue
        msg = json.loads(line)
        if msg.get("severity") != "information":
            diagnostics.append(f"{msg.get('severity')}: {msg.get('data')}")
            continue
        match = AXIOM_LINE_RE.fullmatch(msg.get("data", "").strip())
        if not match:
            diagnostics.append(f"unexpected info: {msg.get('data')}")
            continue
        name, raw_deps = match.groups()
        axioms = (
            tuple(sorted(part.strip() for part in raw_deps.split(",") if part.strip()))
            if raw_deps
            else ()
        )
        disallowed = tuple(sorted(set(axioms) - STANDARD_AXIOMS))
        parsed[name] = TheoremAxiomCheck(
            theorem=name,
            axioms=axioms,
            disallowed_axioms=disallowed,
            passed=(len(disallowed) == 0),
        )

    missing = [thm for thm in theorems if thm not in parsed]
    all_passed = (
        proc.returncode == 0
        and not diagnostics
        and not missing
        and all(entry.passed for entry in parsed.values())
    )
    return {
        "status": "passed" if all_passed else "failed",
        "project_dir": project_dir.as_posix(),
        "returncode": proc.returncode,
        "stderr": proc.stderr.strip(),
        "diagnostics": diagnostics,
        "missing_theorems": missing,
        "allowed_axioms": sorted(STANDARD_AXIOMS),
        "theorems": {
            k: {
                "theorem": v.theorem,
                "axioms": list(v.axioms),
                "disallowed_axioms": list(v.disallowed_axioms),
                "passed": v.passed,
            }
            for k, v in sorted(parsed.items())
        },
    }


def _build_live_suite_probe_lean(
    imports: Sequence[str],
    prefixes: Sequence[str],
    extra_lean_code: str = "",
) -> str:
    """Construct a zero-Mathlib Lean 4.34 live axiom + anti-vacuity probe script."""
    import_block = "\n".join(f"import {mod}" for mod in imports) + "\nimport Lean\n"
    import_specs = ", ".join(
        f"{{ module := `{mod}, importAll := true }}" for mod in imports
    )
    prefix_list = ", ".join(f"`{p}" for p in prefixes)
    return f"""{import_block}
{extra_lean_code}
open Lean Meta Elab Command

private partial def halo_audit_is_unconstrained_prop_or_pred (type : Expr) : MetaM Bool := do
  let t ← whnfR type
  match t with
  | .forallE n d b bi =>
    withLocalDecl n bi d fun x => halo_audit_is_unconstrained_prop_or_pred (b.instantiate1 x)
  | .sort .zero => return true
  | _ => return false

private def halo_audit_is_unfoldable_elim_wrapper (env : Environment) (fnName : Name) : Bool :=
  fnName == ``Exists.elim ||
  fnName == ``Nonempty.elim ||
  match getMatcherInfoCore? env fnName with
  | some mi => mi.numAlts == 1
  | none =>
    match fnName with
    | .str pfx s =>
      if s == "casesOn" || s == "recOn" || s == "ndrec" || s == "ndrecOn" then
        match env.find? pfx with
        | some (.inductInfo ival) => ival.ctors.length == 1
        | _ => false
      else
        false
    | _ => false

private def halo_audit_peel_unused_binders_pure? : List Bool → Expr → Option Expr
  | [], body => some body.headBeta
  | wantLam :: rest, e =>
    match wantLam, e.headBeta with
    | true, .lam _ _ body _ =>
      match halo_audit_peel_unused_binders_pure? rest body with
      | none => none
      | some inner =>
        if inner.hasLooseBVar 0 then none else some (inner.lowerLooseBVars 1 1)
    | false, .forallE _ _ body _ =>
      match halo_audit_peel_unused_binders_pure? rest body with
      | none => none
      | some inner =>
        if inner.hasLooseBVar 0 then none else some (inner.lowerLooseBVars 1 1)
    | _, _ => none

private def halo_audit_strip_unused_lams_pure? : Nat → Expr → Option Expr
  | 0, body => some body.headBeta
  | k + 1, e =>
    match e.headBeta with
    | .lam _ _ body _ =>
      match halo_audit_strip_unused_lams_pure? k body with
      | none => none
      | some inner =>
        if inner.hasLooseBVar 0 then none else some (inner.lowerLooseBVars 1 1)
    | _ => none

private def halo_audit_wrap_dummy_lams : Nat → Expr → Expr
  | 0, body => body
  | k + 1, body =>
    .lam .anonymous (mkConst ``True) (halo_audit_wrap_dummy_lams k (body.liftLooseBVars 0 1)) .default

private def halo_audit_try_collapse_rec_at_aux_depth?
    (numIdxPlusMajor nfields numExtra : Nat)
    (motivePruned minorPruned : Expr) : List Nat → Option Expr
  | [] => none
  | p :: ps =>
    let binderSpec := List.replicate numIdxPlusMajor true ++ List.replicate p false
    if (halo_audit_peel_unused_binders_pure? binderSpec motivePruned).isSome then
      match halo_audit_strip_unused_lams_pure? (nfields + p) minorPruned with
      | some cleanBody => some (halo_audit_wrap_dummy_lams (p - numExtra) cleanBody)
      | none => halo_audit_try_collapse_rec_at_aux_depth? numIdxPlusMajor nfields numExtra motivePruned minorPruned ps
    else
      halo_audit_try_collapse_rec_at_aux_depth? numIdxPlusMajor nfields numExtra motivePruned minorPruned ps

private abbrev HaloAuditPruneCache := Std.HashMap ExprStructEq Expr

private partial def halo_audit_prune_aux
    (env : Environment) (defaultFuel fuel : Nat) (e : Expr) : StateM HaloAuditPruneCache Expr := do
  if fuel == defaultFuel then
    if let some cached := (← get)[({{ val := e }} : ExprStructEq)]? then
      return cached
  let res ← compute e
  if fuel == defaultFuel then
    modify fun cache => cache.insert {{ val := e }} res |>.insert {{ val := res }} res
  return res
where
  compute (cur : Expr) : StateM HaloAuditPruneCache Expr := do
    if !cur.isApp then
      match cur with
      | .lam nm ty body bi =>
        return .lam nm
          (← halo_audit_prune_aux env defaultFuel defaultFuel ty)
          (← halo_audit_prune_aux env defaultFuel defaultFuel body) bi
      | .forallE nm ty body bi =>
        return .forallE nm
          (← halo_audit_prune_aux env defaultFuel defaultFuel ty)
          (← halo_audit_prune_aux env defaultFuel defaultFuel body) bi
      | .letE nm ty val body nonDep =>
        let bodyPruned ← halo_audit_prune_aux env defaultFuel defaultFuel body
        if !bodyPruned.hasLooseBVar 0 then
          return bodyPruned.lowerLooseBVars 1 1
        else
          return .letE nm
            (← halo_audit_prune_aux env defaultFuel defaultFuel ty)
            (← halo_audit_prune_aux env defaultFuel defaultFuel val)
            bodyPruned nonDep
      | .mdata d b =>
        return .mdata d (← halo_audit_prune_aux env defaultFuel defaultFuel b)
      | .proj t i s =>
        return .proj t i (← halo_audit_prune_aux env defaultFuel defaultFuel s)
      | _ => return cur
    else
      cur.withApp fun fn args => do
        if fn.isConstOf ``Function.const && args.size >= 4 then
          let kept := args[2]!
          let rest := args.extract 4 args.size
          if rest.isEmpty then
            return ← halo_audit_prune_aux env defaultFuel fuel kept
          else if fuel > 0 then
            return ← halo_audit_prune_aux env defaultFuel (fuel - 1) (mkAppN kept rest)
        let fn' ← halo_audit_prune_aux env defaultFuel defaultFuel fn
        let args' ← args.mapM (halo_audit_prune_aux env defaultFuel defaultFuel)
        if fn'.isLambda && !args'.isEmpty && fuel > 0 then
          return ← halo_audit_prune_aux env defaultFuel (fuel - 1) (fn'.beta args')
        if fuel > 0 then
          if let .const fnName lvls := fn' then
            if halo_audit_is_unfoldable_elim_wrapper env fnName then
              if let some cinfo := env.find? fnName then
                if cinfo.hasValue then
                  let val := cinfo.instantiateValueLevelParams! lvls
                  return ← halo_audit_prune_aux env defaultFuel (fuel - 1) (val.beta args')
            if let some (.recInfo rval) := env.find? fnName then
              if _h : rval.rules.length = 1 then
                if rval.numMotives == 1 then
                  let rule := rval.rules[0]
                  let motiveIdx := rval.numParams
                  let minorIdx := rval.numParams + 1
                  let majorIdx := rval.getMajorIdx
                  if args'.size > majorIdx && minorIdx < args'.size then
                    let numExtra := args'.size - (majorIdx + 1)
                    let motivePruned := args'[motiveIdx]!
                    let minorPruned := args'[minorIdx]!
                    let candidates := [numExtra, numExtra + 1, numExtra + 2, numExtra + 3, numExtra + 4]
                    if let some collapsed := halo_audit_try_collapse_rec_at_aux_depth?
                        (rval.numIndices + 1) rule.nfields numExtra motivePruned minorPruned candidates then
                      return ← halo_audit_prune_aux env defaultFuel (fuel - 1) collapsed
        return mkAppN fn' args'

private def halo_audit_is_auto_decl (env : Environment) (declName : Name) : Bool :=
  declName.isInternal ||
  isPrivateName declName ||
  isAuxRecursor env declName ||
  isNoConfusion env declName ||
  match declName with
  | .str _ s =>
    s.startsWith "eq_" || s.startsWith "match_" || s.endsWith "_eq_1" ||
    s == "noConfusion" || s == "noConfusionType" || s == "inj" || s == "injEq" ||
    s == "sizeOf_spec" || s == "ctorIdx" || s == "toCtorIdx" || s == "elim"
  | _ => false

private def halo_audit_check_unused_hyps_in_env (targetEnv : Environment) (cinfo : ConstantInfo) (tval : TheoremVal) :
    IO (List String) := do
  let coreCtx : Core.Context := {{ fileName := "<halo-audit>", fileMap := default }}
  let (res, _) ← (MetaM.run' do
    let lvls := tval.levelParams.map Level.param
    let ty := cinfo.instantiateTypeLevelParams lvls
    let val := tval.value.instantiateLevelParams tval.levelParams lvls
    forallTelescope ty fun xs concl => do
      let mut propHyps : Array (FVarId × String) := #[]
      for x in xs do
        let xDecl ← x.fvarId!.getDecl
        if xDecl.binderInfo.isExplicit then
          let xType ← inferType x
          if ← isProp xType then
            let usedInSig ← xs.anyM fun y => do
              if y == x then return false
              return (← inferType y).containsFVar x.fvarId!
            let conclUsed := concl.containsFVar x.fvarId!
            if !usedInSig && !conclUsed then
              let lbl := if xDecl.userName.isInternal then "_" else toString xDecl.userName
              propHyps := propHyps.push (x.fvarId!, lbl)
      if propHyps.isEmpty then return ([] : List String)
      let applied ← Core.betaReduce (mkAppN val xs)
      let pruned := (halo_audit_prune_aux targetEnv 32 32 applied).run' {{}}
      let unused := propHyps.filter fun (fid, _) => !pruned.containsFVar fid
      return unused.map Prod.snd |>.toList
  ).toIO coreCtx {{ env := targetEnv }}
  return res

run_cmd do
  let env ← getEnv
  let fullEnv ← Lean.importModules #[{import_specs}] {{}} (loadExts := false)
  let privEnv := fullEnv.setExporting false
  let prefixes : List Name := [{prefix_list}]
  let inScope (name : Name) : Bool :=
    let fromImported := (env.getModuleIdxFor? name).any fun idx =>
      let mod := env.header.moduleNames[idx]!
      prefixes.any (·.isPrefixOf mod)
    let fromLocal := env.constants.map₂.contains name &&
      prefixes.any (·.isPrefixOf name)
    fromImported || fromLocal
  let mut thmEntries : Array Json := #[]
  let mut customAxioms : Array Json := #[]
  let mut structViolations : Array Json := #[]
  let mut unusedHyps : Array Json := #[]
  for (name, info) in env.constants.toList do
    if inScope name && !isPrivateName name then
      match info with
      | .axiomInfo _ =>
        customAxioms := customAxioms.push (toJson name.toString)
      | .thmInfo localTval =>
        let axioms ← Lean.collectAxioms name
        let axJson := Json.arr (axioms.map fun a => toJson a.toString)
        thmEntries := thmEntries.push <| Json.mkObj [
          ("theorem", toJson name.toString),
          ("axioms", axJson)
        ]
        if !halo_audit_is_auto_decl env name then
          let unusedLabels ←
            if env.constants.map₂.contains name then
              liftIO <| halo_audit_check_unused_hyps_in_env env info localTval
            else if let some privInfo@(.thmInfo privTval) := privEnv.find? name then
              liftIO <| halo_audit_check_unused_hyps_in_env privEnv privInfo privTval
            else
              pure []
          if !unusedLabels.isEmpty then
            unusedHyps := unusedHyps.push <| Json.mkObj [
              ("theorem", toJson name.toString),
              ("unused_hyps", Json.arr (unusedLabels.toArray.map toJson))
            ]
      | _ => pure ()
      if !halo_audit_is_auto_decl env name then
        if let some structInfo := getStructureInfo? env name then
          let mut badFields : Array Json := #[]
          for fieldInfo in structInfo.fieldInfo do
            if fieldInfo.subobject?.isNone then
              if let some constInfo := env.find? fieldInfo.projFn then
                let isBad ← liftTermElabM (halo_audit_is_unconstrained_prop_or_pred constInfo.type)
                if isBad then
                  badFields := badFields.push (toJson fieldInfo.fieldName.toString)
          if !badFields.isEmpty then
            structViolations := structViolations.push <| Json.mkObj [
              ("structure", toJson name.toString),
              ("fields", Json.arr badFields)
            ]
  let payload := Json.mkObj [
    ("theorems", Json.arr thmEntries),
    ("custom_axioms", Json.arr customAxioms),
    ("structure_prop_field_violations", Json.arr structViolations),
    ("unused_prop_hyp_findings", Json.arr unusedHyps)
  ]
  logInfo m!"HALO_SUITE_AUDIT_JSON:{{payload.compress}}"
"""


def verify_suite_live(
    project_dir: Path,
    imports: Sequence[str],
    prefixes: Sequence[str],
    *,
    lake_bin: str | None = None,
    unused_hyp_allowlist: frozenset[str] = LEGACY_UNUSED_PROP_HYP_ALLOWLIST,
    extra_lean_code: str = "",
) -> dict[str, object]:
    """Run live 100%-theorem axiom audit + `StructurePropField` + `UnusedPropHyp` on one Lake suite."""
    lake = lake_bin or resolve_lake_binary()
    probe = _build_live_suite_probe_lean(
        imports=imports,
        prefixes=prefixes,
        extra_lean_code=extra_lean_code,
    )
    proc = subprocess.run(
        [lake, "env", "lean", "--stdin", "--json"],
        input=probe,
        cwd=project_dir,
        env=_lake_env(),
        capture_output=True,
        text=True,
        check=False,
    )

    diagnostics: list[str] = []
    raw_payload: dict[str, object] | None = None
    for line in proc.stdout.splitlines():
        if not line.strip():
            continue
        msg = json.loads(line)
        data = str(msg.get("data", ""))
        if msg.get("severity") == "information" and data.startswith(
            "HALO_SUITE_AUDIT_JSON:"
        ):
            raw_payload = json.loads(data.removeprefix("HALO_SUITE_AUDIT_JSON:"))
        elif msg.get("severity") != "information":
            diagnostics.append(f"{msg.get('severity')}: {data}")

    if raw_payload is None:
        return {
            "status": "failed",
            "project_dir": project_dir.as_posix(),
            "returncode": proc.returncode,
            "stderr": proc.stderr.strip(),
            "diagnostics": diagnostics or ["missing HALO_SUITE_AUDIT_JSON output"],
            "theorem_count": 0,
            "disallowed_theorem_count": 0,
            "custom_axioms": [],
            "structure_prop_field_violations": [],
            "unused_prop_hyp_violations": [],
            "legacy_allowlisted_unused_prop_hyps": [],
            "theorems": {},
        }

    theorems_map: dict[str, dict[str, object]] = {}
    disallowed_theorems: list[str] = []
    for item in raw_payload.get("theorems", []):  # type: ignore[union-attr]
        name = str(item["theorem"])
        axioms = sorted(str(a) for a in item["axioms"])
        disallowed = sorted(set(axioms) - STANDARD_AXIOMS)
        ok = len(disallowed) == 0
        if not ok:
            disallowed_theorems.append(name)
        theorems_map[name] = {
            "axioms": axioms,
            "disallowed_axioms": disallowed,
            "passed": ok,
        }

    custom_axioms = sorted(str(a) for a in raw_payload.get("custom_axioms", []))  # type: ignore[union-attr]
    struct_violations = sorted(
        raw_payload.get("structure_prop_field_violations", []),  # type: ignore[union-attr]
        key=lambda x: str(x.get("structure", "")),
    )

    unused_all = sorted(
        raw_payload.get("unused_prop_hyp_findings", []),  # type: ignore[union-attr]
        key=lambda x: str(x.get("theorem", "")),
    )
    unused_violations = [
        entry
        for entry in unused_all
        if str(entry["theorem"]) not in unused_hyp_allowlist
    ]
    unused_legacy = [
        entry for entry in unused_all if str(entry["theorem"]) in unused_hyp_allowlist
    ]

    passed = (
        proc.returncode == 0
        and not diagnostics
        and len(theorems_map) > 0
        and len(disallowed_theorems) == 0
        and len(custom_axioms) == 0
        and len(struct_violations) == 0
        and len(unused_violations) == 0
    )
    return {
        "status": "passed" if passed else "failed",
        "project_dir": project_dir.as_posix(),
        "returncode": proc.returncode,
        "stderr": proc.stderr.strip(),
        "diagnostics": diagnostics,
        "theorem_count": len(theorems_map),
        "disallowed_theorem_count": len(disallowed_theorems),
        "disallowed_theorems": sorted(disallowed_theorems),
        "custom_axioms": custom_axioms,
        "structure_prop_field_violations": struct_violations,
        "unused_prop_hyp_violations": unused_violations,
        "legacy_allowlisted_unused_prop_hyps": unused_legacy,
        "theorems": dict(sorted(theorems_map.items())),
    }


def run_repository_audit(
    halo_root: Path = HALO_ROOT,
    include_vendor: bool = True,
    run_live_lean: bool = True,
) -> dict[str, object]:
    """Execute the complete static + DAG + 100% live-kernel & anti-vacuity repository audit."""
    own_paths = discover_lean_files(halo_root, OWN_LEAN_DIRS)
    own_report = scan_lean_files(halo_root, own_paths, enforce_trusted_policy=True)

    vendor_report: dict[str, object] | None = None
    if include_vendor:
        vendor_paths = discover_lean_files(halo_root, (VENDOR_LEAN_DIR,))
        vendor_report = scan_lean_files(
            halo_root, vendor_paths, enforce_trusted_policy=False
        )

    layer_dag = check_layer_dag(halo_root)

    live_suites: dict[str, object] | None = None
    live_fuel_axioms: dict[str, object] | None = None
    live_bv_decide_axioms: dict[str, object] | None = None
    total_live_theorems = 0

    if run_live_lean:
        lake_bin = resolve_lake_binary()
        live_suites = {}
        for suite in STANDALONE_SUITES:
            suite_name = str(suite["name"])
            suite_dir = halo_root / str(suite["dir"])
            if not (suite_dir / "lakefile.toml").is_file():
                live_suites[suite_name] = {
                    "status": "skipped",
                    "reason": "no lakefile.toml",
                }
                continue
            res = verify_suite_live(
                project_dir=suite_dir,
                imports=tuple(suite["imports"]),  # type: ignore[arg-type]
                prefixes=tuple(suite["prefixes"]),  # type: ignore[arg-type]
                lake_bin=lake_bin,
            )
            live_suites[suite_name] = res
            total_live_theorems += int(res["theorem_count"])

        # Honestly record `deep_lean` boundary (depends on vendor TensorLean, verified via pytest).
        live_suites["deep_lean"] = {
            "status": "external_vendor_driver",
            "note": "No standalone lakefile.toml; compiled against vendor/TensorLean via tests/test_deep_lean.py",
        }

        # Preserve focused sub-views for backward-compat consumers.
        lean_certs_live = live_suites.get("lean_certs")
        if isinstance(lean_certs_live, Mapping) and isinstance(
            lean_certs_live.get("theorems"), Mapping
        ):
            all_lc: Mapping[str, Mapping[str, object]] = lean_certs_live["theorems"]  # type: ignore[assignment]
            fuel_subset = {
                t: {"theorem": t, **all_lc[t]}
                for t in FUEL_KERNELIZE_THEOREMS
                if t in all_lc
            }
            fuel_missing = [t for t in FUEL_KERNELIZE_THEOREMS if t not in all_lc]
            live_fuel_axioms = {
                "status": "passed"
                if (not fuel_missing and all(v["passed"] for v in fuel_subset.values()))
                else "failed",
                "missing_theorems": fuel_missing,
                "theorems": fuel_subset,
            }
            bv_targets = (
                "HaloCerts.BF16Archive.unpack_pack_exact",
                "HaloCerts.BF16Archive.pack_unpack_exact",
            )
            bv_subset = {
                t: {"theorem": t, **all_lc[t]} for t in bv_targets if t in all_lc
            }
            bv_missing = [t for t in bv_targets if t not in all_lc]
            live_bv_decide_axioms = {
                "status": "passed"
                if (not bv_missing and all(v["passed"] for v in bv_subset.values()))
                else "failed",
                "missing_theorems": bv_missing,
                "theorems": bv_subset,
            }

    own_hard_ok = own_report["hard_escape_count"] == 0
    layer_dag_ok = layer_dag["status"] == "passed"
    live_all_suites_ok = (
        True
        if live_suites is None
        else all(
            entry["status"] in ("passed", "external_vendor_driver")
            for entry in live_suites.values()  # type: ignore[union-attr]
        )
    )
    live_struct_prop_ok = (
        True
        if live_suites is None
        else all(
            len(entry.get("structure_prop_field_violations", [])) == 0
            for entry in live_suites.values()  # type: ignore[union-attr]
            if isinstance(entry, Mapping)
        )
    )
    live_unused_hyp_ok = (
        True
        if live_suites is None
        else all(
            len(entry.get("unused_prop_hyp_violations", [])) == 0
            for entry in live_suites.values()  # type: ignore[union-attr]
            if isinstance(entry, Mapping)
        )
    )
    live_fuel_ok = (
        True if live_fuel_axioms is None else live_fuel_axioms["status"] == "passed"
    )
    live_bv_ok = (
        True
        if live_bv_decide_axioms is None
        else live_bv_decide_axioms["status"] == "passed"
    )

    gates = {
        "own_zero_hard_escapes": own_hard_ok,
        "spec_layer_dag_and_zero_mathlib": layer_dag_ok,
        "live_all_suites_standard_axioms_only": live_all_suites_ok,
        "live_zero_structure_prop_field_violations": live_struct_prop_ok,
        "live_zero_unexpected_unused_prop_hyps": live_unused_hyp_ok,
        "live_fuel_kernelize_standard_axioms_only": live_fuel_ok,
        "live_bf16_zero_native_axioms": live_bv_ok,
    }
    payload: dict[str, object] = {
        "schema_version": "native_trust_audit.v2",
        "reference": "arXiv:2611.00373v1 (NativeTrust) + Anthropic Palomar + DeepMind PaperLib",
        "halo_root": halo_root.as_posix(),
        "own_dirs": list(OWN_LEAN_DIRS),
        "own": own_report,
        "vendor": vendor_report,
        "layer_dag": layer_dag,
        "live_total_theorems_verified": total_live_theorems,
        "live_suites": live_suites,
        "live_fuel_kernelize_axioms": live_fuel_axioms,
        "live_bf16_bv_decide_axioms": live_bv_decide_axioms,
        "gates": gates,
        "status": "passed" if all(gates.values()) else "failed",
    }
    return payload


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="NativeTrust + Palomar/DeepMind static & 100%-live-kernel Lean 4 auditor."
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=HALO_ROOT,
        help="Path to halo_ptx_verifier directory.",
    )
    parser.add_argument(
        "--no-vendor",
        action="store_true",
        help="Skip scanning halo_ptx_verifier/vendor.",
    )
    parser.add_argument(
        "--no-live-lean",
        action="store_true",
        help="Skip live `lake env lean` theorem/axiom/anti-vacuity checks.",
    )
    parser.add_argument(
        "--fail-on-bv-decide",
        action="store_true",
        help="Treat syntactic `bv_decide` as a hard failure even when zero native axioms are emitted.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write the JSON audit report.",
    )
    args = parser.parse_args(argv)

    report = run_repository_audit(
        halo_root=args.root.resolve(),
        include_vendor=not args.no_vendor,
        run_live_lean=not args.no_live_lean,
    )
    if args.fail_on_bv_decide and report["own"]["escape_counts"]["bv_decide"] > 0:
        report["status"] = "failed"

    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    else:
        sys.stdout.write(rendered)

    return 0 if report["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
