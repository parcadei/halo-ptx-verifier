import Frontend.Kernel
import PtxSem.Semantics.Structured.CTAStep
import Lean

open Lean PtxSem.Semantics

namespace CrossSmEquiv

-- Quote the frontend's constructor data, including instruction sites, for kernel checking.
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

private def load (file target entry : String) : IO (Frontend.Kernel × Stmt) := do
  let source ← IO.FS.readFile file
  let result := do
    let (arch, _) ← Frontend.tokens source
    unless arch == target do throw s!"unexpected target {arch}"
    let [k] := (← Frontend.parseModule source).kernels | throw "expected one entry"
    unless k.name == entry do throw s!"unexpected entry {k.name}"
    return (k, ← k.translatedE)
  match result with
  | .ok pair => pure pair
  | .error (err : String) => throw (IO.userError s!"{file}: {err}")

elab "reluBody% " file:str " target " target:str : term => do
  let path := "reports/ptx_dumps/" ++ file.getString ++ "/track06__fused_relu2.ptx"
  let (_, body) ← load path target.getString "fused_relu2"
  return toExpr body

def reluSm90 : Stmt := reluBody% "sm90" target "sm_90a"
def reluSm100 : Stmt := reluBody% "sm100" target "sm_100a"
def reluSm103 : Stmt := reluBody% "sm103" target "sm_103a"

set_option maxRecDepth 8192

theorem relu_sm90_eq_sm100 : reluSm90 = reluSm100 := rfl
theorem relu_sm90_eq_sm103 : reluSm90 = reluSm103 := rfl
theorem relu_sm100_eq_sm103 : reluSm100 = reluSm103 :=
  relu_sm90_eq_sm100.symm.trans relu_sm90_eq_sm103

private def selp {α : Type} (a b : α) (p : Bool) : α :=
  if p then a else b

theorem selp_neg_equiv {α : Type} (a b : α) (p : Bool) :
    selp a b p = selp b a (!p) := by
  cases p <;> rfl

section
variable {κ : Type} [Field κ] [LinearOrder κ] [IsStrictOrderedRing κ] [FloorRing κ]
  [Spec.Transcendental κ] {n : Nat} (L : Launch κ) (regs : Fin n → RegFile κ) (gm : Mem κ)

-- Same initialization, identity on every subsequent state, and equal terminal observations.
theorem scta_step_bisim_of_eq {s1 s2 : Stmt} (h : s1 = s2) :
    SCTAConfig.init s1 L regs gm = SCTAConfig.init s2 L regs gm ∧
    (∀ a b a' b' : SCTAConfig κ n, a = a' → b = b' →
      (SCTAStep L a b ↔ SCTAStep L a' b')) ∧
    (∀ a b : SCTAConfig κ n, a = b →
      ((∀ i, a.exited i) ↔ (∀ i, b.exited i)) ∧
      (SCTAGoesWrong L a ↔ SCTAGoesWrong L b) ∧ (SCTAStuck L a ↔ SCTAStuck L b)) := by
  subst s2
  refine ⟨rfl, ?_, ?_⟩
  · intro a b a' b' ha hb
    subst a'
    subst b'
    exact Iff.rfl
  · intro a b hab
    subst b
    exact ⟨Iff.rfl, Iff.rfl, Iff.rfl⟩

theorem scta_terminal_trace_iff_of_eq {s1 s2 : Stmt} (h : s1 = s2)
    (terminal : SCTAConfig κ n) :
    (Relation.ReflTransGen (SCTAStep L) (SCTAConfig.init s1 L regs gm) terminal ∧
      (∀ i, terminal.exited i)) ↔
    (Relation.ReflTransGen (SCTAStep L) (SCTAConfig.init s2 L regs gm) terminal ∧
      (∀ i, terminal.exited i)) := by
  subst s2
  exact Iff.rfl

end

#print axioms scta_step_bisim_of_eq
#print axioms scta_terminal_trace_iff_of_eq
#print axioms selp_neg_equiv
#print axioms relu_sm90_eq_sm100
#print axioms relu_sm90_eq_sm103
#print axioms relu_sm100_eq_sm103

end CrossSmEquiv

-- Compare quoted constructor data for each triad without trusting pretty-printed terms.
-- Only the ReLU² equalities above are named kernel-checked theorems.
def main : List String → IO Unit
  | [] => pure ()
  | entry :: sm90 :: sm100 :: sm103 :: rest => do
    let hub := toExpr (← CrossSmEquiv.load sm90 "sm_90a" entry)
    let a := toExpr (← CrossSmEquiv.load sm100 "sm_100a" entry)
    let b := toExpr (← CrossSmEquiv.load sm103 "sm_103a" entry)
    unless hub == a && hub == b do
      throw (IO.userError s!"constructor mismatch: {entry}")
    IO.println s!"constructor matches: {entry}"
    main rest
  | _ => throw (IO.userError "expected groups of entry and three PTX paths")
