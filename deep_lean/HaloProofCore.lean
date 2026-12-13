import Frontend
import PtxSemSemantics
import Lean

open Lean PtxSem.Semantics

namespace HaloProofCore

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
deriving instance ToExpr for Dim3
deriving instance ToExpr for Frontend.Param
deriving instance ToExpr for Frontend.GlobalVar
deriving instance ToExpr for Frontend.RegDecl
deriving instance ToExpr for Frontend.Kernel
deriving instance ToExpr for Frontend.GlobalVar
deriving instance ToExpr for Frontend.RegDecl

-- Bind the unchanged inputs to the actual parser and lifter outputs. The
-- kernel checks the resulting constructor data, not the implementation of the parser.
elab "liftedPTX% " file:str " target " target:str : term => do
  let source ← IO.FS.readFile ("reports/ptx_dumps/" ++ file.getString)
  match (do
    let (arch, _) ← Frontend.tokens source
    unless arch == target.getString do throw s!"unexpected target {arch}"
    let m ← Frontend.parseModule source
    let [k] := m.kernels | throw "expected one entry"
    return (k, ← k.translatedE)) with
  | .ok pair => return toExpr pair
  | .error err => throwError "{file.getString}: {err}"

def reluSm90 : Frontend.Kernel × Stmt :=
  liftedPTX% "sm90/track06__fused_relu2.ptx" target "sm_90a"

def reluSm100 : Frontend.Kernel × Stmt :=
  liftedPTX% "sm100/track06__fused_relu2.ptx" target "sm_100a"

def reluSm103 : Frontend.Kernel × Stmt :=
  liftedPTX% "sm103/track06__fused_relu2.ptx" target "sm_103a"

-- Fail closed: no unlisted constructor can satisfy this no-sync slice.
private def ordinary : Instr → Bool
  | .ld .param .. | .ld .global .. | .st .global .. |
    .mov .. | .movSReg .. | .cvt .. | .ibin .. | .shl .. | .mulWide .. |
    .setp .. | .fsetp .. | .selp .. | .fbin .. | .bra .. | .ret => true
  | _ => false

private def addressOK (k : Frontend.Kernel) : Address B64 → Bool
  | .reg r off => off == 0 &&
      k.regs.any (fun d => d.cls == B64 && d.base ≤ r.idx && r.idx < d.base + d.count)
  | _ => false

private def typedSite (k : Frontend.Kernel) : Instr → Bool
  | .ld .global t w _ a | .st .global t w a _ =>
    t.basic == .b && t.width == .w16 && w == .w16 && addressOK k a
  | i => ordinary i

private def liftedInstrs : Stmt → List GInstr
  | .skip => []
  | .instr gi => [gi]
  | .seq a b | .ite _ a b => liftedInstrs a ++ liftedInstrs b
  | .doWhile body _ => liftedInstrs body

structure GlobalSite where
  site : Nat
  pred : Option (Nat × Bool)
  addressReg : Nat
  immediate : Int
  widthBytes : Nat
  deriving BEq, ToJson

private def numbered (k : Frontend.Kernel) : List GInstr :=
  k.prog.toList.zipIdx.map fun (gi, i) => { gi with site := i }

private def footprint (isStore : Bool) (instructions : List GInstr) : List GlobalSite :=
  instructions.filterMap fun gi =>
    let make (width : Width) (addr : Address B64) :=
      match addr with
      | .reg r off =>
        some { site := gi.site, pred := gi.guard.map fun g => (g.pred.idx, g.neg)
               addressReg := r.idx, immediate := off, widthBytes := width.bytes }
      | _ => none
    match isStore, gi.instr with
    | false, .ld .global t _ _ a | true, .st .global t _ a _ => make t.width a
    | _, _ => none

-- Both branches have eight read and eight write sites. The tail branch's
-- predicates are present in the lifted program; evaluated addresses are checked separately.
def StructuralObligations (artifact : Frontend.Kernel × Stmt) : Prop :=
  let (k, s) := artifact
  let original := numbered k
  let lifted := liftedInstrs s
  let sites := (original.filter fun gi => !(gi.instr matches .bra _)).map (·.site)
  let valid := fun (gi : GInstr) =>
    !gi.strong && gi.strongScope.isNone && typedSite k gi.instr
  let counts := fun (accesses : List GlobalSite) =>
    (accesses.filter (·.pred.isSome)).length == 8 && (accesses.filter (·.pred.isNone)).length == 8
  (k.name == "fused_relu2" && k.ntid == some 128 &&
    k.params.map Frontend.Param.size == [8, 8, 4, 8, 8] &&
    k.shared.isEmpty && k.strong.isEmpty && k.prog.size == k.origSize &&
    original.all valid && lifted.all valid &&
    lifted.length == sites.length && ((lifted.map (·.site)).foldl List.erase sites).isEmpty &&
    counts (footprint false original) && counts (footprint true original) &&
    (footprint false original).all (footprint false lifted).contains &&
    (footprint true original).all (footprint true lifted).contains) = true

set_option maxRecDepth 8192
set_option maxHeartbeats 4000000

theorem relu_sm90_structural : StructuralObligations reluSm90 := by
  unfold StructuralObligations
  decide +kernel

theorem relu_sm100_structural : StructuralObligations reluSm100 := by
  unfold StructuralObligations
  decide +kernel

theorem relu_sm103_structural : StructuralObligations reluSm103 := by
  unfold StructuralObligations
  decide +kernel

#print axioms relu_sm90_structural
#print axioms relu_sm100_structural
#print axioms relu_sm103_structural

def audit (file : String) : IO Json := do
  let source ← IO.FS.readFile file
  let base := [("file", toJson file)]
  let make := fun parsed lifted fields =>
    Json.mkObj (base ++ [("parse", toJson (parsed : Bool)), ("lift", toJson (lifted : Bool))] ++ fields)
  match Frontend.parseModule source with
  | .error err => return make false false [("diagnostic", toJson err)]
  | .ok m =>
    let [k] := m.kernels
      | return make true false [("diagnostic", toJson "expected one entry")]
    let fields :=
      [("entry", toJson k.name), ("threads", toJson k.ntid), ("frontend_instructions", toJson k.origSize),
       ("frontend_shared", toJson k.shared.length),
       ("strong", toJson ((k.strong.filter fun site => site.1 < k.origSize).length))]
    let fields := if k.name == "fused_relu2" then
      fields ++ [("global_load_sites", toJson (footprint false (numbered k))),
                 ("global_store_sites", toJson (footprint true (numbered k)))]
      else fields
    match k.translatedE with
    | .error err => return make true false (fields ++ [("diagnostic", toJson err)])
    | .ok _ => return make true true fields

end HaloProofCore

run_elab
  for (name, info) in (← getEnv).constants.map₂.toList do
    if let .axiomInfo _ := info then
      throwError "unexpected local axiom {name}"

def main (files : List String) : IO Unit := do
  for file in files do
    IO.println (← HaloProofCore.audit file).compress
