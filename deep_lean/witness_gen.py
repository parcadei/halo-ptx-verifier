"""Generate and kernel-check Dice 2 witnesses for the unchanged Halo PTX."""

import argparse
import fcntl
import json
import os
import re
import subprocess
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENDOR = ROOT / "vendor/TensorLean/lean"
OLEANS = Path("/tmp/halo-proofcore-oleans")
FRONTEND_CACHE = Path("/tmp/halo-deep-lean-patched/oleans")
TOOLCHAIN = "leanprover/lean4:v4.34.1"
MODULES = (
    "Frontend.Kernel",
    "PtxSem.Semantics.Structured.Accesses",
    "Reconstruct.DlfDrf.Summary",
    "Reconstruct.FootprintCert",
)


def lean(*args, cwd=ROOT, memory=1600):
    packages = sorted(VENDOR.glob(".lake/packages/*/.lake/build/lib/lean"))
    env = {
        **os.environ,
        "LEAN_PATH": os.pathsep.join(map(str, (OLEANS, *packages))),
        "LEAN_SRC_PATH": os.pathsep.join(
            map(str, (VENDOR, *sorted((VENDOR / ".lake/packages").iterdir())))
        ),
    }
    result = subprocess.run(
        [
            "elan",
            "run",
            TOOLCHAIN,
            "lean",
            "-j",
            "1",
            "-DElab.async=false",
            "-M",
            str(memory),
            "-DautoImplicit=false",
            *args,
        ],
        check=False,
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )
    if result.returncode:
        raise RuntimeError(
            f"Lean exited {result.returncode} for {' '.join(map(str, args))}:\n"
            + result.stdout
            + result.stderr
        )
    return result.stdout


def build(modules):
    latest = {}

    def visit(module):
        if module in latest:
            return latest[module]
        relative = Path(*module.split("."))
        source = VENDOR / relative.with_suffix(".lean")
        if not source.is_file():
            return 0
        stamp = source.stat().st_mtime_ns
        for dep in lean("--src-deps", source, cwd=VENDOR).splitlines():
            path = Path(dep)
            if path.is_relative_to(VENDOR) and not path.is_relative_to(
                VENDOR / ".lake"
            ):
                stamp = max(
                    stamp,
                    visit(".".join(path.relative_to(VENDOR).with_suffix("").parts)),
                )
        output = OLEANS / relative.with_suffix(".olean")
        cached = FRONTEND_CACHE / relative.with_suffix(".olean")
        if not output.is_file() or output.stat().st_mtime_ns < stamp:
            output.parent.mkdir(parents=True, exist_ok=True)
            companions = (
                output,
                *output.parent.glob(f"{source.stem}.olean.*"),
                *output.parent.glob(f"{source.stem}.ir*"),
            )
            for artifact in companions:
                if artifact.is_symlink():
                    artifact.unlink()
            if cached.is_file() and cached.stat().st_mtime_ns >= stamp:
                for artifact in (
                    cached,
                    *cached.parent.glob(f"{source.stem}.olean.*"),
                    *cached.parent.glob(f"{source.stem}.ir*"),
                ):
                    (output.parent / artifact.name).symlink_to(artifact)
            else:
                print(f"Building {module}", flush=True)
                memory = 1600
                if module.startswith(
                    ("PtxSem.Symbolic.MetaTheory.StepSound", "Reconstruct.")
                ):
                    memory = 6144
                elif module == "PtxSem.Symbolic.MetaTheory.GridSoundVal":
                    memory = 3072
                options = (
                    ("-DmaxHeartbeats=800000",)
                    if module == "Reconstruct.PureCert"
                    else ()
                )
                lean(*options, "-o", output, source, cwd=VENDOR, memory=memory)
        latest[module] = output.stat().st_mtime_ns
        return latest[module]

    OLEANS.mkdir(parents=True, exist_ok=True)
    with (OLEANS / ".build.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for module in modules:
            visit(module)


FULL_PREAMBLE = """\
import Frontend.Kernel
import PtxSem.Semantics.Structured.Accesses
import Reconstruct.DlfDrf.Summary
import Reconstruct.FootprintCert
import Lean

open Lean PtxSem.Semantics PtxSem.Symbolic Spec.Lowering
open PtxSem.Symbolic.Reconstruct.DlfDrf
open PtxSem.Symbolic.Reconstruct.FootprintCert
open PtxSem.Symbolic.GridSoundVal

"""

STRUCTURAL_PREAMBLE = """\
module
public import Lean.ToExpr
public import PtxSem.Semantics.Structured.Syntax
public import Frontend.Kernel
meta import Frontend.Kernel
meta import Lean.Elab.Deriving.ToExpr
meta import Lean.Elab.Tactic.Decide

open Lean PtxSem.Semantics

"""

STRUCTURE = """\
namespace ProofCoreWitness
@PUBLIC_SECTION@
@META_SECTION@
deriving instance ToExpr for Width
deriving instance ToExpr for Ty
deriving instance ToExpr for Basic
deriving instance ToExpr for ITy
deriving instance ToExpr for Reg
private instance (ty : Ty) : ToExpr ty.Imm :=
  match ty with
  | .pred => inferInstanceAs (ToExpr Bool)
  | .bits _ => inferInstanceAs (ToExpr Int)

deriving instance ToExpr for Operand
deriving instance ToExpr for Address
deriving instance ToExpr for SReg
deriving instance ToExpr for Space
deriving instance ToExpr for Cmp
deriving instance ToExpr for IBin
deriving instance ToExpr for IUn
deriving instance ToExpr for PBin
deriving instance ToExpr for FBin
deriving instance ToExpr for FUn
deriving instance ToExpr for FRnd
deriving instance ToExpr for FMods
deriving instance ToExpr for FTy
deriving instance ToExpr for AtomTy
deriving instance ToExpr for CTy
deriving instance ToExpr for IRnd
deriving instance ToExpr for ShflMode
deriving instance ToExpr for VoteMode
deriving instance ToExpr for ReduxOp
deriving instance ToExpr for F8
deriving instance ToExpr for PackTy
deriving instance ToExpr for WgElem
deriving instance ToExpr for WgAcc
deriving instance ToExpr for WgTypes
deriving instance ToExpr for TcKind
deriving instance ToExpr for TcShape
deriving instance ToExpr for TcCpShape
deriving instance ToExpr for WgShape
deriving instance ToExpr for MmaShape
deriving instance ToExpr for TcA
deriving instance ToExpr for AtomOp
deriving instance ToExpr for WgA
deriving instance ToExpr for Instr
deriving instance ToExpr for Guard
deriving instance ToExpr for GInstr
deriving instance ToExpr for Stmt

deriving instance ToExpr for Frontend.Param
@END_META_SECTION@
structure Input where
  body : Stmt
  flat : List GInstr
  threads : Nat
  params : List (Nat × Width)
  abi : List Frontend.Param
  noSharedOrStrong : Bool

@META_SECTION@
deriving instance ToExpr for Input
@END_META_SECTION@
private @META@def paramWidth (p : Frontend.Param) : Except String (Nat × Width) :=
  match p.size with
  | 4 => .ok (p.offset, .w32)
  | 8 => .ok (p.offset, .w64)
  | _ => .error s!"unsupported parameter width: {p.size}"

-- The parser/lifter run at elaboration. Lean checks proofs about their reified data.
elab "haloPTX% " file:str " target " target:str " sha256 " digest:str : term => do
  let bytes ← IO.FS.readBinFile file.getString
  let some source := String.fromUTF8? bytes
    | throwError "{file.getString}: invalid UTF-8"
  let hash ← IO.Process.output { cmd := "shasum", args := #["-a", "256"] } (some source)
  unless hash.exitCode == 0 && (hash.stdout.splitOn " ").head? == some digest.getString do
    throwError "{file.getString}: SHA-256 mismatch or shasum failed"
  match (do
    let (arch, _) ← Frontend.tokens source
    unless arch == target.getString do throw s!"unexpected target {arch}"
    let m ← Frontend.parseModule source
    let [k] := m.kernels | throw "expected exactly one entry"
    unless k.name == "fused_relu2" && k.shape == some (128, 1, 1) &&
        k.prog.size == k.origSize do throw "unexpected entry, CTA shape, or rotated copies"
    let body ← k.translatedE
    let some threads := k.ntid | throw "missing CTA size"
    let params ← k.params.mapM paramWidth
    let flat := k.prog.toList.zipIdx.map fun (p : GInstr × Nat) => { p.1 with site := p.2 }
    return Input.mk body flat threads params k.params (k.shared.isEmpty && k.strong.isEmpty)) with
  | .ok data => return toExpr data
  | .error err => throwError "{file.getString}: {err}"

-- Classify only known ordinary instructions. The inner Option is a global site.
def instructionShape : Instr → Option (Option (Bool × Width × Address B64))
  | .ld .global t _ _ a => some (some (false, t.width, a))
  | .st .global t _ a _ => some (some (true, t.width, a))
  | .ld .param .. | .mov .. | .movSReg .. | .cvt .. | .ibin .. | .shl .. |
    .mulWide .. | .setp .. | .fsetp .. | .selp .. | .fbin .. | .ret => some none
  | _ => none

def leaves : Stmt → List GInstr
  | .skip => []
  | .instr g => [g]
  | .seq a b | .ite _ a b => leaves a ++ leaves b
  | .doWhile a _ => leaves a

def straight : Stmt → Bool
  | .seq a b | .ite _ a b => straight a && straight b
  | .doWhile .. => false
  | _ => true

def ordinary (g : GInstr) : Bool :=
  !g.strong && g.strongScope.isNone && (instructionShape g.instr).isSome

def globalSites (gs : List GInstr) : List (Nat × Option (Nat × Bool) × Bool × Nat × Nat × Int) :=
  gs.filterMap fun g => do
    let some (write, width, .reg r off) ← instructionShape g.instr | none
    return (g.site, g.guard.map (fun p => (p.pred.idx, p.neg)), write, width.bytes, r.idx, off)

def checkStructure (k : Input) : Bool :=
  let flat := k.flat.filter fun g => !(g.instr matches .bra _)
  let lifted := leaves k.body
  let sites := globalSites lifted
  let count := fun (write guarded : Bool) =>
    (sites.filter fun (_, pred, wr, _, _, _) => wr == write && pred.isSome == guarded).length
  k.noSharedOrStrong && k.threads == 128 &&
    k.params == [(0, .w64), (8, .w64), (16, .w32), (24, .w64), (32, .w64)] &&
    straight k.body && flat.all ordinary && lifted.all ordinary &&
    lifted.length == flat.length &&
    ((lifted.map (·.site)).foldl List.erase (flat.map (·.site))).isEmpty &&
    (lifted.filter fun g => ((instructionShape g.instr).getD none).isSome).length == sites.length &&
    (globalSites flat).length == sites.length &&
    (globalSites flat).all (fun site => sites.contains site) &&
    sites.all (fun (_, _, _, bytes, _, off) => bytes == 2 && off == 0) &&
    count false false == 8 && count false true == 8 &&
    count true false == 8 && count true true == 8

"""

SEMANTICS = """\
def syncSummary (k : Input) (_ : (leaves k.body).all ordinary = true) : DlfSummary :=
  { ntid := k.threads, params := k.params, objects := [],
    groups := [{ threads := List.range k.threads, items := [] }] }

variable {κ : Type}

-- These are TensorLean's access events, in the state before a guarded instruction steps.
def modeledAccesses (L : Launch κ) (tid : Nat) (th : Thread κ) :
    Option (Bool × Width × Address B64) → List MemAccess
  | none => []
  | some (write, width, addr) =>
    MemAccess.elems .global ((th.addrIn? .global addr).bind
      (L.placeOf tid .global · width.bytes)) width 1 write

theorem instruction_accesses (L : Launch κ) (tid : Nat) (th : Thread κ) (i : Instr)
    (access : Option (Bool × Width × Address B64))
    (h : instructionShape i = some access) :
    i.memAccesses L tid th = modeledAccesses L tid th access := by
  cases i <;> try (simp [instructionShape] at h; done)
  case ld sp ty width dst addr =>
    cases sp <;> simp [instructionShape] at h <;>
      (subst access; rfl)
  case st sp ty width addr val =>
    (cases sp <;> simp [instructionShape] at h); subst access; rfl
  all_goals simp [instructionShape] at h; subst access; rfl

def AccessSound (s : Stmt) : Prop :=
  ∀ (L : Launch κ) (tid : Nat) (th : Thread κ) (g : GInstr), g ∈ leaves s →
    ∃ access, instructionShape g.instr = some access ∧
      (if g.guard.all (·.holds th.regs) then g.instr.memAccesses L tid th else []) =
      (if g.guard.all (·.holds th.regs) then modeledAccesses L tid th access else [])

theorem accessSound_of_ordinary {s : Stmt} (h : (leaves s).all ordinary = true) :
    AccessSound (κ := κ) s := by
  intro L tid th g hg
  have hok := List.all_eq_true.mp h g hg
  have hsome : (instructionShape g.instr).isSome = true :=
    (Bool.and_eq_true_iff.mp hok).2
  cases heq : instructionShape g.instr with
  | none => simp [heq] at hsome
  | some access =>
    exact ⟨access, rfl, by rw [instruction_accesses L tid th _ _ heq]⟩

variable [Field κ] [LinearOrder κ] [IsStrictOrderedRing κ] [FloorRing κ]
  [Spec.Transcendental κ]

"""

INSTANCE = """\

def {arch} : Input :=
  haloPTX% "{file}" target "{target}" sha256 "{digest}"

theorem {arch}_structure : checkStructure {arch} = true := by decide +kernel
"""

ARCHITECTURE = """\

omit [Field κ] [LinearOrder κ] [IsStrictOrderedRing κ] [FloorRing κ] [Spec.Transcendental κ] in
theorem {arch}_accesses : AccessSound (κ := κ) {arch}.body :=
  accessSound_of_ordinary (by decide +kernel)

def {arch}Sync : DlfSummary := syncSummary {arch} (by decide +kernel)

theorem {arch}_deadlock (ms : MemSpec κ) (binding : Binding) :
    {arch}Sync.AllCtasDeadlockFree ms {arch}.abi binding :=
  DlfSummary.allCtasDeadlockFree_of_empty (by decide +kernel) ms {arch}.abi binding

def {arch}Footprint : Option FpExecOut :=
  fpExecStmt (stmtAsyncDsts {arch}.body) [] [] [] {arch}.body

theorem {arch}_footprint_computed : {arch}Footprint.isSome = true := by decide +kernel

def {arch}FootprintOut : FpExecOut := {arch}Footprint.get {arch}_footprint_computed

theorem {arch}_footprint
    {{m n : Nat}} {{L : Launch κ}} {{regs : Fin m → Fin n → RegFile κ}} {{M₀ : Mem κ}}
    {{AW AR : Addr → Width → Prop}} {{a : Addr}} {{g : SGridConfig κ m n}}
    (hframe : FrameMemInv M₀ AW a M₀)
    (henv : ∀ (c : Fin m) (i : Fin n), ∃ env : Var → Option Int,
      FpEnvOk (L.cta c.val) i.val env ∧
      (∀ op ∈ {arch}FootprintOut.ops, op.Valid env (L.cta c.val) AW AR) ∧
      (∀ vc ∈ {arch}FootprintOut.loops, vc.Valid env (L.cta c.val) AW AR))
    (hsteps : Relation.ReflTransGen (SGridStep L) (SGridConfig.init {arch}.body L regs M₀) g) :
    GridFootprintInv L M₀ AW AR (stmtAsyncDsts {arch}.body) a g := by
  have hb32 := stmtAsyncDsts_all_b32 {arch}.body
  have hfp : {arch}Footprint = some {arch}FootprintOut :=
    (Option.some_get {arch}_footprint_computed).symm
  refine sgrid_footprint_and_frame_sound hb32 hframe (fun c i => ?_) g hsteps
  obtain ⟨env, hok, hops, hloops⟩ := henv c i
  have hs := fpExecStmt_sound hb32 {arch}.body hok (FpRegs.disjoint_nil _) (fun _ h => h)
    hfp hops hloops
  exact .conseq (fun _ _ _ h => h) (fun _ _ _ h => h)
    (fun rf _ => ⟨pcHolds_nil env, FpRegs.Describes.nil env rf⟩) hs (fun _ _ => trivial)
"""

TARGETS = {"sm90": "sm_90a", "sm100": "sm_100a", "sm103": "sm_103a"}
THEOREM_SUFFIXES = (
    "structure",
    "accesses",
    "deadlock",
    "footprint_computed",
    "footprint",
)
KERNEL_AXIOMS = {"propext", "Quot.sound", "Classical.choice"}
UPSTREAM = (
    "PtxSem.Symbolic.Reconstruct.DlfDrf.DlfSummary",
    "PtxSem.Symbolic.Reconstruct.DlfDrf.SyncGroupSummary",
    "PtxSem.Symbolic.Reconstruct.DlfDrf.DlfSummary.allCtasDeadlockFree_of_empty",
    "PtxSem.Symbolic.Reconstruct.FootprintCert.FpExecOut",
    "PtxSem.Symbolic.Reconstruct.FootprintCert.GridFootprintInv",
    "PtxSem.Symbolic.Reconstruct.FootprintCert.fpExecStmt_sound",
    "PtxSem.Symbolic.Reconstruct.FootprintCert.sgrid_footprint_and_frame_sound",
    "PtxSem.Semantics.Instr.memAccesses",
)
SCOPE = {
    "proved": (
        (
            "The three lifted bodies are loop-free and use only the checked ordinary instruction "
            "subset. There are no barrier, shared-memory, async or strong operations. Each body has "
            "16 scalar two-byte global load sites and 16 store sites, eight predicated in each direction."
        ),
        (
            "The guarded instruction access model agrees with TensorLean's Instr.memAccesses for "
            "each lifted leaf, using its concrete address resolution, placement, width and direction."
        ),
        (
            "The checked empty synchronization summary satisfies AllCtasDeadlockFree under its "
            "launch/spec premises; the operational CTA conclusion requires a SyncBridge."
        ),
        (
            "The footprint executor produces a witness for each body. The grid theorem proves its "
            "frame and in-flight invariant for all reachable states under the stated initial-frame "
            "and per-thread footprint-validity premises."
        ),
    ),
    "remaining": (
        "No SyncBridge instance for the concrete initialized CTA is constructed.",
        (
            "No host buffer bounds, alignment, disjointness, one-writer/global race freedom, or "
            "numerical ReLU² equivalence is proved. Footprint address validity is a premise, not a pass."
        ),
        (
            "Frontend parsing and CFG lifting run at elaboration and are trusted to supply the "
            "constructor data; the proofs do not verify the implementation of either translation."
        ),
        (
            "GridBridge is a transitive dependency, not an instantiated MemSpec.post proof. "
            "No GPU execution or hardware validation is performed."
        ),
    ),
}


def check_axioms(output, theorems):
    actual = {}
    for line in output.splitlines():
        match = re.fullmatch(
            r"'([^']+)' (?:does not depend on any axioms|depends on axioms: \[([^\]]+)\])",
            line,
        )
        if not match:
            raise ValueError(f"unexpected Lean output: {line}")
        name, deps = match.groups()
        dependencies = deps.split(", ") if deps else []
        if name in actual or not set(dependencies) <= KERNEL_AXIOMS:
            raise ValueError(f"invalid Lean axiom report: {line}")
        actual[name] = dependencies
    if actual.keys() != set(theorems):
        raise ValueError(
            f"unexpected theorem inventory: {actual.keys() ^ set(theorems)}"
        )
    return actual


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--structure-only",
        action="store_true",
        help="verify and report the structural subset without building Reconstruct",
    )
    structural = parser.parse_args().structure_only
    build(("Frontend.Kernel",) if structural else MODULES)
    suffixes = ("structure",) if structural else THEOREM_SUFFIXES
    inputs = []
    sources = {}
    witnesses = []
    for arch, target in TARGETS.items():
        path = Path("reports/ptx_dumps") / arch / "track06__fused_relu2.ptx"
        source = (ROOT / path).read_bytes()
        digest = sha256(source).hexdigest()
        sources[path] = source
        theorems = [f"ProofCoreWitness.{arch}_{suffix}" for suffix in suffixes]
        inputs.append(
            {"target": target, "ptx": str(path), "sha256": digest, "theorems": theorems}
        )
        witnesses.append(
            INSTANCE.format(arch=arch, target=target, file=path, digest=digest)
        )
        if not structural:
            witnesses.append(ARCHITECTURE.format(arch=arch))

    helpers = () if structural else ("instruction_accesses", "accessSound_of_ordinary")
    names = [f"ProofCoreWitness.{name}" for name in helpers]
    names.extend(name for entry in inputs for name in entry["theorems"])
    header = (STRUCTURAL_PREAMBLE if structural else FULL_PREAMBLE) + STRUCTURE
    for marker, content in (
        ("@PUBLIC_SECTION@", "public section"),
        ("@META_SECTION@", "meta section"),
        ("@END_META_SECTION@", "end"),
        ("@META@", "meta "),
    ):
        header = header.replace(marker, content if structural else "")
    if not structural:
        header += SEMANTICS
    source = ROOT / "deep_lean/ProofCoreWitness.lean"
    previous = source.read_bytes() if source.exists() else None
    source.write_text(
        header
        + "\nset_option maxRecDepth 8192\nset_option maxHeartbeats 6000000\n"
        + "".join(witnesses)
        + ("\nend\n" if structural else "")
        + "\nend ProofCoreWitness\n\n"
        + "".join(f"#print axioms {name}\n" for name in names),
        encoding="utf-8",
    )
    try:
        memory = 1750 if structural else 3840
        axioms = check_axioms(
            lean("-DwarningAsError=true", source, memory=memory), names
        )
        for path, original in sources.items():
            if (ROOT / path).read_bytes() != original:
                raise RuntimeError(f"PTX changed during verification: {path}")
    except (RuntimeError, ValueError, subprocess.TimeoutExpired):
        if previous is not None:
            source.write_bytes(previous)
        raise

    status = "structural_only" if structural else "verified"
    scope = (
        SCOPE
        if not structural
        else {
            "proved": SCOPE["proved"][:1],
            "remaining": (
                (
                    "This replay did not compile the Reconstruct chain. The checked declaration set "
                    "does not include an operational access, deadlock or grid footprint theorem."
                ),
                *SCOPE["remaining"][1:],
            ),
        }
    )
    upstream = (
        ("Frontend.parseModule", "Frontend.Kernel.translatedE")
        if structural
        else UPSTREAM
    )
    report = {
        "status": status,
        "toolchain": TOOLCHAIN,
        "kernel": "fused_relu2",
        "architectures": inputs,
        "upstream": upstream,
        "axioms": axioms,
        "scope": scope,
    }
    if structural:
        report["unverified_targets"] = UPSTREAM
    stem = ROOT / "reports/dice2_proofcore_witness"
    stem.with_suffix(".json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    status_label = (
        "structural subset only" if structural else "FULL OPERATIONAL REPLAY VERIFIED"
    )
    rows = [
        "# Dice 2 ProofCore witness",
        "",
        (
            f"Status: {status_label}. "
            f"Checked with `{TOOLCHAIN}`. No SMT solver was used."
        ),
        "",
        "| Target | PTX | SHA-256 |",
        "| --- | --- | --- |",
    ]
    rows.extend(
        f"| `{entry['target']}` | `{entry['ptx']}` | `{entry['sha256']}` |"
        for entry in inputs
    )
    rows.extend(
        ["", "## Lean theorem axioms", "", "| Theorem | Axioms |", "| --- | --- |"]
    )
    rows.extend(
        f"| `{name}` | {', '.join(f'`{dep}`' for dep in deps) or 'None'} |"
        for name, deps in axioms.items()
    )
    rows.extend(
        ["", "## TensorLean interfaces", "", *(f"- `{name}`" for name in upstream)]
    )
    if structural:
        rows.extend(
            [
                "",
                "## Unverified targets for full replay",
                "",
                *(f"- `{name}`" for name in UPSTREAM),
            ]
        )
    for title, points in scope.items():
        rows.extend(
            ["", f"## {title.capitalize()}", "", *(f"- {point}" for point in points)]
        )
    stem.with_suffix(".md").write_text("\n".join(rows) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
