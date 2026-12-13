import Frontend
import PtxSemSemantics
import Lean

open Lean PtxSem.Semantics

namespace HaloPtxCerts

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

-- The lexer uses partial definitions. Elaborate the real parser and lifter outputs as
-- constructor terms, then check the properties of those terms in the kernel by reduction.
-- Successful elaboration is the file-to-AST check, not a theorem about parsing text.
elab "liftedPTX% " file:str : term => do
  let path := s!"reports/ptx_dumps/{file.getString}"
  let source ← IO.FS.readFile path
  match (do let k ← Frontend.parse source; return (k, ← k.translatedE)) with
  | .ok pair => return toExpr pair
  | .error err => throwError "{path}: {err}"

def reluSm90 : Frontend.Kernel × Stmt := liftedPTX% "sm90/track06__fused_relu2.ptx"
def reluSm100 : Frontend.Kernel × Stmt := liftedPTX% "sm100/track06__fused_relu2.ptx"

private def hasNoBarrierOrStrong (gi : GInstr) : Bool :=
  !gi.strong && gi.strongScope.isNone &&
    !(gi.instr matches .mbarInit .. | .mbarArrive .. | .mbarExpectTx .. |
      .mbarInval .. | .mbarTryWaitParity ..)

private def originalSites (prog : Program) : List Nat :=
  (prog.toList.zipIdx).filterMap fun (gi, site) =>
    if gi.instr matches .bra _ then none else some site

private def liftedSites : Stmt → List Nat
  | .skip => []
  | .instr gi => [gi.site]
  | .seq a b | .ite _ a b => liftedSites a ++ liftedSites b
  | .doWhile body _ => liftedSites body

/-- The exact original non-branch sites appear once each in the structured statement.
The flat code has no mbarrier or strong-memory instruction, even under a predicate. -/
def ReluLayout (k : Frontend.Kernel) (s : Stmt) : Prop :=
  let original := originalSites k.prog
  let lifted := liftedSites s
  (k.name == "fused_relu2" && k.ntid == some 128 && k.params.length == 5 &&
    k.origSize == 219 && k.prog.size == k.origSize && k.shared.isEmpty && k.strong.isEmpty &&
    k.regs.all (fun d => d.base + d.count ≤ 66) &&
    k.prog.toList.all hasNoBarrierOrStrong &&
    lifted.length == original.length && (lifted.foldl List.erase original).isEmpty) = true

set_option maxRecDepth 8192
set_option maxHeartbeats 4000000

theorem fused_relu2_sm90_layout : ReluLayout reluSm90.1 reluSm90.2 := by
  unfold ReluLayout
  decide +kernel

theorem fused_relu2_sm100_layout : ReluLayout reluSm100.1 reluSm100.2 := by
  unfold ReluLayout
  decide +kernel

#print axioms fused_relu2_sm90_layout
#print axioms fused_relu2_sm100_layout

end HaloPtxCerts

run_elab
  for (name, info) in (← getEnv).constants.map₂.toList do
    if let .axiomInfo _ := info then
      throwError "unexpected local axiom {name}"
