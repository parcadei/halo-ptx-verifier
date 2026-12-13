import HaloCerts
import Lean

/-!
# Zero-Mathlib Anti-Vacuity Gate (`StructurePropField` + `UnusedPropHyp`)

Adapted from Google DeepMind `PaperLib/Meta/Linter/{StructurePropField,UnusedPropHyp}.lean`
(Apache-2.0) for zero-Mathlib / zero-Batteries Lean 4.34:

1. `isUnconstrainedPropOrPred`: detects any `structure`/`class` field whose type
   reduces under `whnfR` past `∀`/`→` binders to `Prop` (`.sort .zero`), blocking
   unconstrained proposition/predicate smuggling inside data records.
2. `pruneDeadLetsAndElims`: prunes dead `let` bindings, `Function.const` dummy
   wrappers, and vacuous single-constructor eliminators from beta-reduced kernel
   proof terms, then flags any explicit propositional hypothesis `(h : P)` unused
   in subsequent binder types, the conclusion, and the pruned kernel proof term.
-/

open Lean Meta Elab Command

namespace HaloCerts.AntiVacuity

private partial def isUnconstrainedPropOrPred (type : Expr) : MetaM Bool := do
  let t ← whnfR type
  match t with
  | .forallE n d b bi =>
    withLocalDecl n bi d fun x => isUnconstrainedPropOrPred (b.instantiate1 x)
  | .sort .zero => return true
  | _ => return false

private def isUnfoldableElimWrapper (env : Environment) (fnName : Name) : Bool :=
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

private def peelUnusedBindersPure? : List Bool → Expr → Option Expr
  | [], body => some body.headBeta
  | wantLam :: rest, e =>
    match wantLam, e.headBeta with
    | true, .lam _ _ body _ =>
      match peelUnusedBindersPure? rest body with
      | none => none
      | some inner =>
        if inner.hasLooseBVar 0 then none else some (inner.lowerLooseBVars 1 1)
    | false, .forallE _ _ body _ =>
      match peelUnusedBindersPure? rest body with
      | none => none
      | some inner =>
        if inner.hasLooseBVar 0 then none else some (inner.lowerLooseBVars 1 1)
    | _, _ => none

private def stripUnusedLamsPure? : Nat → Expr → Option Expr
  | 0, body => some body.headBeta
  | k + 1, e =>
    match e.headBeta with
    | .lam _ _ body _ =>
      match stripUnusedLamsPure? k body with
      | none => none
      | some inner =>
        if inner.hasLooseBVar 0 then none else some (inner.lowerLooseBVars 1 1)
    | _ => none

private def wrapDummyLams : Nat → Expr → Expr
  | 0, body => body
  | k + 1, body =>
    .lam .anonymous (mkConst ``True) (wrapDummyLams k (body.liftLooseBVars 0 1)) .default

private def tryCollapseRecAtAuxDepth?
    (numIdxPlusMajor nfields numExtra : Nat)
    (motivePruned minorPruned : Expr) : List Nat → Option Expr
  | [] => none
  | p :: ps =>
    let binderSpec := List.replicate numIdxPlusMajor true ++ List.replicate p false
    if (peelUnusedBindersPure? binderSpec motivePruned).isSome then
      match stripUnusedLamsPure? (nfields + p) minorPruned with
      | some cleanBody => some (wrapDummyLams (p - numExtra) cleanBody)
      | none => tryCollapseRecAtAuxDepth? numIdxPlusMajor nfields numExtra motivePruned minorPruned ps
    else
      tryCollapseRecAtAuxDepth? numIdxPlusMajor nfields numExtra motivePruned minorPruned ps

private abbrev PruneCache := Std.HashMap ExprStructEq Expr

private partial def pruneDeadLetsAndElimsAux
    (env : Environment) (defaultFuel fuel : Nat) (e : Expr) : StateM PruneCache Expr := do
  if fuel == defaultFuel then
    if let some cached := (← get)[({ val := e } : ExprStructEq)]? then
      return cached
  let res ← compute e
  if fuel == defaultFuel then
    modify fun cache => cache.insert { val := e } res |>.insert { val := res } res
  return res
where
  compute (cur : Expr) : StateM PruneCache Expr := do
    if !cur.isApp then
      match cur with
      | .lam nm ty body bi =>
        return .lam nm
          (← pruneDeadLetsAndElimsAux env defaultFuel defaultFuel ty)
          (← pruneDeadLetsAndElimsAux env defaultFuel defaultFuel body) bi
      | .forallE nm ty body bi =>
        return .forallE nm
          (← pruneDeadLetsAndElimsAux env defaultFuel defaultFuel ty)
          (← pruneDeadLetsAndElimsAux env defaultFuel defaultFuel body) bi
      | .letE nm ty val body nonDep =>
        let bodyPruned ← pruneDeadLetsAndElimsAux env defaultFuel defaultFuel body
        if !bodyPruned.hasLooseBVar 0 then
          return bodyPruned.lowerLooseBVars 1 1
        else
          return .letE nm
            (← pruneDeadLetsAndElimsAux env defaultFuel defaultFuel ty)
            (← pruneDeadLetsAndElimsAux env defaultFuel defaultFuel val)
            bodyPruned nonDep
      | .mdata d b =>
        return .mdata d (← pruneDeadLetsAndElimsAux env defaultFuel defaultFuel b)
      | .proj t i s =>
        return .proj t i (← pruneDeadLetsAndElimsAux env defaultFuel defaultFuel s)
      | _ => return cur
    else
      cur.withApp fun fn args => do
        if fn.isConstOf ``Function.const && args.size >= 4 then
          let kept := args[2]!
          let rest := args.extract 4 args.size
          if rest.isEmpty then
            return ← pruneDeadLetsAndElimsAux env defaultFuel fuel kept
          else if fuel > 0 then
            return ← pruneDeadLetsAndElimsAux env defaultFuel (fuel - 1) (mkAppN kept rest)
        let fn' ← pruneDeadLetsAndElimsAux env defaultFuel defaultFuel fn
        let args' ← args.mapM (pruneDeadLetsAndElimsAux env defaultFuel defaultFuel)
        if fn'.isLambda && !args'.isEmpty && fuel > 0 then
          return ← pruneDeadLetsAndElimsAux env defaultFuel (fuel - 1) (fn'.beta args')
        if fuel > 0 then
          if let .const fnName lvls := fn' then
            if isUnfoldableElimWrapper env fnName then
              if let some cinfo := env.find? fnName then
                if cinfo.hasValue then
                  let val := cinfo.instantiateValueLevelParams! lvls
                  return ← pruneDeadLetsAndElimsAux env defaultFuel (fuel - 1) (val.beta args')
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
                    if let some collapsed := tryCollapseRecAtAuxDepth?
                        (rval.numIndices + 1) rule.nfields numExtra motivePruned minorPruned candidates then
                      return ← pruneDeadLetsAndElimsAux env defaultFuel (fuel - 1) collapsed
        return mkAppN fn' args'

def pruneDeadLetsAndElims (env : Environment) (e : Expr) (unfoldFuel : Nat := 32) : Expr :=
  (pruneDeadLetsAndElimsAux env unfoldFuel unfoldFuel e).run' {}

private def isAutoGenerated (env : Environment) (declName : Name) : Bool :=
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

/-- Check `StructurePropField` across all target suite prefixes; throws on any violation. -/
def runStructurePropFieldGate (prefixes : List Name) : CommandElabM Unit := do
  let env ← getEnv
  let inScope (name : Name) : Bool :=
    (env.getModuleIdxFor? name).any fun idx =>
      let mod := env.header.moduleNames[idx]!
      prefixes.any (·.isPrefixOf mod)
  let mut violations : Array String := #[]
  for (name, _) in env.constants.toList do
    if inScope name && !isAutoGenerated env name then
      if let some structInfo := getStructureInfo? env name then
        let mut badFields : Array Name := #[]
        for fieldInfo in structInfo.fieldInfo do
          if fieldInfo.subobject?.isNone then
            if let some constInfo := env.find? fieldInfo.projFn then
              let isBad ← liftTermElabM (isUnconstrainedPropOrPred constInfo.type)
              if isBad then
                badFields := badFields.push fieldInfo.fieldName
        if !badFields.isEmpty then
          violations := violations.push s!"{name}: {badFields.toList}"
  if !violations.isEmpty then
    throwError "StructurePropField violations detected: {violations.toList}"

/-- Collect all unused explicit `Prop` hypotheses in target suite theorems by loading
full private `.olean.private` proof terms via `importModules (importAll := true)` + `setExporting false`. -/
def collectUnusedPropHyps (rootMods : Array Name) (prefixes : List Name) :
    CommandElabM (Array (Name × List String)) := do
  let specs := rootMods.map fun m => ({ module := m, importAll := true } : Import)
  let fullEnv ← Lean.importModules specs {} (loadExts := false)
  let privEnv := fullEnv.setExporting false
  let inScope (name : Name) : Bool :=
    (privEnv.getModuleIdxFor? name).any fun idx =>
      let mod := privEnv.header.moduleNames[idx]!
      prefixes.any (·.isPrefixOf mod)
  let coreCtx : Core.Context := { fileName := "<anti-vacuity>", fileMap := default }
  let mut findings : Array (Name × List String) := #[]
  for (name, cinfo) in privEnv.constants.toList do
    if inScope name && !isAutoGenerated privEnv name then
      if let .thmInfo tval := cinfo then
        let (unusedLabels, _) ← liftIO <| (MetaM.run' do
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
            let pruned := pruneDeadLetsAndElims privEnv applied
            let unused := propHyps.filter fun (fid, _) => !pruned.containsFVar fid
            return unused.map Prod.snd |>.toList
        ).toIO coreCtx { env := privEnv }
        if !unusedLabels.isEmpty then
          findings := findings.push (name, unusedLabels)
  return findings

end HaloCerts.AntiVacuity

-- Reject every finding in the Halo suite.
run_cmd do
  HaloCerts.AntiVacuity.runStructurePropFieldGate [`HaloSpec, `HaloCerts]
  let findings ← HaloCerts.AntiVacuity.collectUnusedPropHyps #[`HaloSpec, `HaloCerts] [`HaloSpec, `HaloCerts]
  if !findings.isEmpty then
    throwError "Unexpected UnusedPropHyp violations: {findings.toList}"
