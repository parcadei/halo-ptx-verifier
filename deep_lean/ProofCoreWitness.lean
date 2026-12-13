import Frontend.Kernel
import PtxSem.Semantics.Structured.Accesses
import Reconstruct.DlfDrf.Summary
import Reconstruct.FootprintCert
import Lean

open Lean PtxSem.Semantics PtxSem.Symbolic Spec.Lowering
open PtxSem.Symbolic.Reconstruct.DlfDrf
open PtxSem.Symbolic.Reconstruct.FootprintCert
open PtxSem.Symbolic.GridSoundVal

namespace ProofCoreWitness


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

structure Input where
  body : Stmt
  flat : List GInstr
  threads : Nat
  params : List (Nat × Width)
  abi : List Frontend.Param
  noSharedOrStrong : Bool


deriving instance ToExpr for Input

private def paramWidth (p : Frontend.Param) : Except String (Nat × Width) :=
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


set_option maxRecDepth 8192
set_option maxHeartbeats 6000000

def sm90 : Input :=
  haloPTX% "reports/ptx_dumps/sm90/track06__fused_relu2.ptx" target "sm_90a" sha256 "300ea3564a77c88149e633a89a8b01bdf517e210f9db9078c6971255ea479516"

theorem sm90_structure : checkStructure sm90 = true := by decide +kernel

omit [Field κ] [LinearOrder κ] [IsStrictOrderedRing κ] [FloorRing κ] [Spec.Transcendental κ] in
theorem sm90_accesses : AccessSound (κ := κ) sm90.body :=
  accessSound_of_ordinary (by decide +kernel)

def sm90Sync : DlfSummary := syncSummary sm90 (by decide +kernel)

theorem sm90_deadlock (ms : MemSpec κ) (binding : Binding) :
    sm90Sync.AllCtasDeadlockFree ms sm90.abi binding :=
  DlfSummary.allCtasDeadlockFree_of_empty (by decide +kernel) ms sm90.abi binding

def sm90Footprint : Option FpExecOut :=
  fpExecStmt (stmtAsyncDsts sm90.body) [] [] [] sm90.body

theorem sm90_footprint_computed : sm90Footprint.isSome = true := by decide +kernel

def sm90FootprintOut : FpExecOut := sm90Footprint.get sm90_footprint_computed

theorem sm90_footprint
    {m n : Nat} {L : Launch κ} {regs : Fin m → Fin n → RegFile κ} {M₀ : Mem κ}
    {AW AR : Addr → Width → Prop} {a : Addr} {g : SGridConfig κ m n}
    (hframe : FrameMemInv M₀ AW a M₀)
    (henv : ∀ (c : Fin m) (i : Fin n), ∃ env : Var → Option Int,
      FpEnvOk (L.cta c.val) i.val env ∧
      (∀ op ∈ sm90FootprintOut.ops, op.Valid env (L.cta c.val) AW AR) ∧
      (∀ vc ∈ sm90FootprintOut.loops, vc.Valid env (L.cta c.val) AW AR))
    (hsteps : Relation.ReflTransGen (SGridStep L) (SGridConfig.init sm90.body L regs M₀) g) :
    GridFootprintInv L M₀ AW AR (stmtAsyncDsts sm90.body) a g := by
  have hb32 := stmtAsyncDsts_all_b32 sm90.body
  have hfp : sm90Footprint = some sm90FootprintOut :=
    (Option.some_get sm90_footprint_computed).symm
  refine sgrid_footprint_and_frame_sound hb32 hframe (fun c i => ?_) g hsteps
  obtain ⟨env, hok, hops, hloops⟩ := henv c i
  have hs := fpExecStmt_sound hb32 sm90.body hok (FpRegs.disjoint_nil _) (fun _ h => h)
    hfp hops hloops
  exact .conseq (fun _ _ _ h => h) (fun _ _ _ h => h)
    (fun rf _ => ⟨pcHolds_nil env, FpRegs.Describes.nil env rf⟩) hs (fun _ _ => trivial)

def sm100 : Input :=
  haloPTX% "reports/ptx_dumps/sm100/track06__fused_relu2.ptx" target "sm_100a" sha256 "71306553b36b7a61f2d4196e2c0bac91f7da9391507f6cb4df2b56be9320dd4a"

theorem sm100_structure : checkStructure sm100 = true := by decide +kernel

omit [Field κ] [LinearOrder κ] [IsStrictOrderedRing κ] [FloorRing κ] [Spec.Transcendental κ] in
theorem sm100_accesses : AccessSound (κ := κ) sm100.body :=
  accessSound_of_ordinary (by decide +kernel)

def sm100Sync : DlfSummary := syncSummary sm100 (by decide +kernel)

theorem sm100_deadlock (ms : MemSpec κ) (binding : Binding) :
    sm100Sync.AllCtasDeadlockFree ms sm100.abi binding :=
  DlfSummary.allCtasDeadlockFree_of_empty (by decide +kernel) ms sm100.abi binding

def sm100Footprint : Option FpExecOut :=
  fpExecStmt (stmtAsyncDsts sm100.body) [] [] [] sm100.body

theorem sm100_footprint_computed : sm100Footprint.isSome = true := by decide +kernel

def sm100FootprintOut : FpExecOut := sm100Footprint.get sm100_footprint_computed

theorem sm100_footprint
    {m n : Nat} {L : Launch κ} {regs : Fin m → Fin n → RegFile κ} {M₀ : Mem κ}
    {AW AR : Addr → Width → Prop} {a : Addr} {g : SGridConfig κ m n}
    (hframe : FrameMemInv M₀ AW a M₀)
    (henv : ∀ (c : Fin m) (i : Fin n), ∃ env : Var → Option Int,
      FpEnvOk (L.cta c.val) i.val env ∧
      (∀ op ∈ sm100FootprintOut.ops, op.Valid env (L.cta c.val) AW AR) ∧
      (∀ vc ∈ sm100FootprintOut.loops, vc.Valid env (L.cta c.val) AW AR))
    (hsteps : Relation.ReflTransGen (SGridStep L) (SGridConfig.init sm100.body L regs M₀) g) :
    GridFootprintInv L M₀ AW AR (stmtAsyncDsts sm100.body) a g := by
  have hb32 := stmtAsyncDsts_all_b32 sm100.body
  have hfp : sm100Footprint = some sm100FootprintOut :=
    (Option.some_get sm100_footprint_computed).symm
  refine sgrid_footprint_and_frame_sound hb32 hframe (fun c i => ?_) g hsteps
  obtain ⟨env, hok, hops, hloops⟩ := henv c i
  have hs := fpExecStmt_sound hb32 sm100.body hok (FpRegs.disjoint_nil _) (fun _ h => h)
    hfp hops hloops
  exact .conseq (fun _ _ _ h => h) (fun _ _ _ h => h)
    (fun rf _ => ⟨pcHolds_nil env, FpRegs.Describes.nil env rf⟩) hs (fun _ _ => trivial)

def sm103 : Input :=
  haloPTX% "reports/ptx_dumps/sm103/track06__fused_relu2.ptx" target "sm_103a" sha256 "0768427f5596d2666161e0997b070f5179716f6adfdf474cb3f3aaae1d04a871"

theorem sm103_structure : checkStructure sm103 = true := by decide +kernel

omit [Field κ] [LinearOrder κ] [IsStrictOrderedRing κ] [FloorRing κ] [Spec.Transcendental κ] in
theorem sm103_accesses : AccessSound (κ := κ) sm103.body :=
  accessSound_of_ordinary (by decide +kernel)

def sm103Sync : DlfSummary := syncSummary sm103 (by decide +kernel)

theorem sm103_deadlock (ms : MemSpec κ) (binding : Binding) :
    sm103Sync.AllCtasDeadlockFree ms sm103.abi binding :=
  DlfSummary.allCtasDeadlockFree_of_empty (by decide +kernel) ms sm103.abi binding

def sm103Footprint : Option FpExecOut :=
  fpExecStmt (stmtAsyncDsts sm103.body) [] [] [] sm103.body

theorem sm103_footprint_computed : sm103Footprint.isSome = true := by decide +kernel

def sm103FootprintOut : FpExecOut := sm103Footprint.get sm103_footprint_computed

theorem sm103_footprint
    {m n : Nat} {L : Launch κ} {regs : Fin m → Fin n → RegFile κ} {M₀ : Mem κ}
    {AW AR : Addr → Width → Prop} {a : Addr} {g : SGridConfig κ m n}
    (hframe : FrameMemInv M₀ AW a M₀)
    (henv : ∀ (c : Fin m) (i : Fin n), ∃ env : Var → Option Int,
      FpEnvOk (L.cta c.val) i.val env ∧
      (∀ op ∈ sm103FootprintOut.ops, op.Valid env (L.cta c.val) AW AR) ∧
      (∀ vc ∈ sm103FootprintOut.loops, vc.Valid env (L.cta c.val) AW AR))
    (hsteps : Relation.ReflTransGen (SGridStep L) (SGridConfig.init sm103.body L regs M₀) g) :
    GridFootprintInv L M₀ AW AR (stmtAsyncDsts sm103.body) a g := by
  have hb32 := stmtAsyncDsts_all_b32 sm103.body
  have hfp : sm103Footprint = some sm103FootprintOut :=
    (Option.some_get sm103_footprint_computed).symm
  refine sgrid_footprint_and_frame_sound hb32 hframe (fun c i => ?_) g hsteps
  obtain ⟨env, hok, hops, hloops⟩ := henv c i
  have hs := fpExecStmt_sound hb32 sm103.body hok (FpRegs.disjoint_nil _) (fun _ h => h)
    hfp hops hloops
  exact .conseq (fun _ _ _ h => h) (fun _ _ _ h => h)
    (fun rf _ => ⟨pcHolds_nil env, FpRegs.Describes.nil env rf⟩) hs (fun _ _ => trivial)

end ProofCoreWitness

#print axioms ProofCoreWitness.instruction_accesses
#print axioms ProofCoreWitness.accessSound_of_ordinary
#print axioms ProofCoreWitness.sm90_structure
#print axioms ProofCoreWitness.sm90_accesses
#print axioms ProofCoreWitness.sm90_deadlock
#print axioms ProofCoreWitness.sm90_footprint_computed
#print axioms ProofCoreWitness.sm90_footprint
#print axioms ProofCoreWitness.sm100_structure
#print axioms ProofCoreWitness.sm100_accesses
#print axioms ProofCoreWitness.sm100_deadlock
#print axioms ProofCoreWitness.sm100_footprint_computed
#print axioms ProofCoreWitness.sm100_footprint
#print axioms ProofCoreWitness.sm103_structure
#print axioms ProofCoreWitness.sm103_accesses
#print axioms ProofCoreWitness.sm103_deadlock
#print axioms ProofCoreWitness.sm103_footprint_computed
#print axioms ProofCoreWitness.sm103_footprint
