module

public import Std

/-!
# Proof-independent specification core for `HaloCerts` (`HaloSpec`)

Contains ONLY pure specification types, structures, inductive relations, and
computable/specification predicates for all `HaloCerts.*` tracks — ZERO target
theorem proofs and ZERO imports of `HaloCerts.*` proof modules. Both
`FrozenSpecs` and every `HaloCerts.*` proof module import `HaloSpec`, so proof
files cannot silently mutate specification predicates.
-/

@[expose] public section

namespace HaloCerts.BF16Archive

def pack (sign : BitVec 1) (exp : BitVec 8) (mantissa : BitVec 7) : BitVec 16 :=
  (sign ++ exp) ++ mantissa

def unpack (bits : BitVec 16) : BitVec 1 × BitVec 8 × BitVec 7 :=
  (bits.extractLsb' 15 1, bits.extractLsb' 7 8, bits.extractLsb' 0 7)

end HaloCerts.BF16Archive

namespace HaloCerts.OnlineSoftmaxGuard

inductive Delta where
  | nan
  | negInf
  | posInf
  | finite (value : Int)
  deriving DecidableEq

def extendedMax : Option Int → Option Int → Option Int
  | none, y => y
  | some x, none => some x
  | some x, some y => some (max x y)

def subtract : Option Int → Option Int → Delta
  | none, none => .nan
  | none, some _ => .negInf
  | some _, none => .posInf
  | some x, some y => .finite (x - y)

def guardedDelta (old next : Option Int) : Delta :=
  if next = none then .finite 0 else subtract old next

def run (old : Option Int) : List (Option Int) → Option Int × List Delta
  | [] => (old, [])
  | block :: rest =>
    let next := extendedMax old block
    let (final, deltas) := run next rest
    (final, guardedDelta old next :: deltas)

end HaloCerts.OnlineSoftmaxGuard

namespace HaloCerts.EPConsensus

-- A nonempty maximum uses its first rank as the seed, not zero.
def maxRanks (head : Int) (tail : List Int) : Int :=
  tail.foldl max head

def reducePair : List Int → Int × Int
  | [] => (0, 0)
  | head :: tail => (maxRanks head tail, maxRanks (-head) (tail.map Int.neg))

end HaloCerts.EPConsensus

namespace HaloCerts.RelativeAttnBounds

structure WindowPlan (seqLen : Nat) where
  docStart : Fin seqLen → Nat
  monotone : ∀ p q, p ≤ q → docStart p ≤ docStart q
  start_le_query : ∀ q, docStart q ≤ q.val

def windowKeys {seqLen : Nat} (plan : WindowPlan seqLen) (q : Fin seqLen) : List Nat :=
  List.range' (plan.docStart q) (q.val + 1 - plan.docStart q)

structure CachedPlan (seqLen : Nat) where
  version : Nat
  plan : WindowPlan seqLen

def lookup {seqLen : Nat} (cached : CachedPlan seqLen) (currentVersion : Nat) :
    Option (WindowPlan seqLen) :=
  if cached.version = currentVersion then some cached.plan else none

end HaloCerts.RelativeAttnBounds

namespace HaloCerts.TokenChunkEquiv

universe u v

def encodeDocuments {Doc : Type u} {Token : Type v}
    (encode : Doc → List Token) (docs : List Doc) : List Token :=
  docs.flatMap encode

end HaloCerts.TokenChunkEquiv

namespace HaloCerts.PtxMbarSync

abbrev Lane := Fin 32

def elected : Lane := 0

def phase : Nat → Bool
  | 0 => false
  | w + 1 => !(phase w)

inductive Stage where
  | waiting
  | loaded
  | flipped
  deriving DecidableEq

structure State where
  tile : Nat
  stage : Stage
  passed : Lane → Bool

def start (w : Nat) : State :=
  ⟨w, .waiting, fun _ => false⟩

def allPassed (s : State) : Prop :=
  ∀ lane : Lane, s.passed lane = true

def consumerTile (s : State) : Nat :=
  if s.stage = .flipped then s.tile + 1 else s.tile

def barPhase (s : State) : Bool :=
  phase (consumerTile s)

def passWait (s : State) (lane : Lane) : State :=
  { s with passed := fun t => if t = lane then true else s.passed t }

inductive Step (syncwarp : Bool) : State → State → Prop where
  | wait {s : State} (lane : Lane) :
      barPhase s = phase s.tile → s.passed lane = false →
      Step syncwarp s (passWait s lane)
  | tmaLoad {s : State} :
      s.stage = .waiting → s.passed elected = true → (syncwarp = true → allPassed s) →
      Step syncwarp s { s with stage := .loaded }
  | consumerFlip {s : State} :
      s.stage = .loaded → Step syncwarp s { s with stage := .flipped }
  | nextTile {s : State} :
      s.stage = .flipped → allPassed s → Step syncwarp s (start (s.tile + 1))

inductive Reachable (syncwarp : Bool) (w : Nat) : State → Prop where
  | initial : Reachable syncwarp w (start w)
  | step {s t : State} : Reachable syncwarp w s → Step syncwarp s t → Reachable syncwarp w t

def deadlocked (syncwarp : Bool) (s : State) : Prop :=
  ¬ ∃ t, Step syncwarp s t

end HaloCerts.PtxMbarSync

namespace HaloCerts.TreeRoundoff

def bf16RN (x : Nat) : Nat :=
  let hi := x / 65536
  let lo := x % 65536
  if lo > 32768 ∨ (lo = 32768 ∧ hi % 2 = 1) then (hi + 1) * 65536
  else hi * 65536

structure Dyadic where
  significand : Int
  exponent : Int

def Dyadic.mul (a b : Dyadic) : Dyadic :=
  ⟨a.significand * b.significand, a.exponent + b.exponent⟩

def Dyadic.scale (a : Dyadic) (blockExponent : Int) : Dyadic :=
  ⟨a.significand, a.exponent + blockExponent⟩

inductive RoundedSum (q : Nat) : Nat → Int → Int → Nat → Prop where
  | leaf (d : Nat) (x : Int) : RoundedSum q d x x x.natAbs
  | add {d a b : Nat} {x y xHat yHat z : Int}
      (left : RoundedSum q d x xHat a) (right : RoundedSum q d y yHat b)
      (rn : q * (z - (xHat + yHat)).natAbs ≤ (xHat + yHat).natAbs) :
      RoundedSum q (d + 1) (x + y) z (a + b)

end HaloCerts.TreeRoundoff

namespace HaloCerts.PipelineCompose

structure Span where
  lo : Nat
  hi : Nat

def Span.contains (span : Span) (addr : Nat) : Prop :=
  span.lo ≤ addr ∧ addr < span.hi

def DisjointSpan (a b : Span) : Prop :=
  ∀ addr : Nat, a.contains addr → ¬ b.contains addr

abbrev Memory := Nat → UInt8

def WritesOnly (write : Span) (before after : Memory) : Prop :=
  ∀ addr : Nat, before addr ≠ after addr → write.contains addr

inductive FramedSteps (live : Span) : Memory → Memory → Prop where
  | done (memory : Memory) : FramedSteps live memory memory
  | step {before middle after : Memory} {write : Span}
      (writes : WritesOnly write before middle) (frame : DisjointSpan live write)
      (rest : FramedSteps live middle after) : FramedSteps live before after

abbrev Stream := Nat
abbrev EventGeneration := Nat

inductive Command where
  | kernel (stream : Stream)
  | recordEvent (stream : Stream) (generation : EventGeneration)
  | waitEvent (stream : Stream) (generation : EventGeneration)

def Command.stream : Command → Stream
  | .kernel s | .recordEvent s _ | .waitEvent s _ => s

inductive StreamEventOrdered (commands : Nat → Command) : Nat → Nat → Prop where
  | sameStream {a b : Nat} (submitted : a < b)
      (same : (commands a).stream = (commands b).stream) : StreamEventOrdered commands a b
  | event {record wait : Nat} {src dst : Stream} {generation : EventGeneration}
      (submitted : record < wait)
      (recorded : commands record = .recordEvent src generation)
      (waited : commands wait = .waitEvent dst generation) : StreamEventOrdered commands record wait
  | trans {a b c : Nat} : StreamEventOrdered commands a b → StreamEventOrdered commands b c →
      StreamEventOrdered commands a c

structure Schedule (commands : Nat → Command) where
  start : Nat → Nat
  finish : Nat → Nat
  duration : ∀ i, start i ≤ finish i
  fifo : ∀ {a b}, a < b → (commands a).stream = (commands b).stream → finish a < start b
  event : ∀ {record wait src dst generation}, record < wait →
    commands record = .recordEvent src generation →
    commands wait = .waitEvent dst generation → finish record < start wait

end HaloCerts.PipelineCompose

namespace HaloCerts.TapedAutograd

inductive Chain where
  | param
  | forward
  | reverse
  deriving DecidableEq, Repr

def Chain.rank : Chain → Nat
  | .param => 0
  | .forward => 1
  | .reverse => 2

def chainLe (s t : Chain) : Prop :=
  s.rank ≤ t.rank

inductive StorageTier where
  | vram
  | hostOffload
  | recompute
  deriving DecidableEq, Repr

structure Slot where
  uid : Nat
  bytes : Nat
  tier : StorageTier
  deriving DecidableEq, Repr

abbrev Tape := List Slot

def tapePush (t : Tape) (s : Slot) : Tape :=
  s :: t

def tapePop : Tape → Option (Slot × Tape)
  | [] => none
  | s :: rest => some (s, rest)

def tapePushMany (t : Tape) : List Slot → Tape
  | [] => t
  | s :: rest => tapePushMany (tapePush t s) rest

def tapePopManyAux (acc : List Slot) : Tape → Nat → Option (List Slot × Tape)
  | t, 0 => some (acc.reverse, t)
  | t, n + 1 =>
    match tapePop t with
    | none => none
    | some (s, rest) => tapePopManyAux (s :: acc) rest n

def tapePopMany (t : Tape) (n : Nat) : Option (List Slot × Tape) :=
  tapePopManyAux [] t n

abbrev ShardId := Nat

structure ShardLease where
  shard : ShardId
  acquireStep : Nat
  lastUseStep : Nat
  deriving DecidableEq, Repr

def ShardLive (freedAt : Nat → ShardId → Prop) (k : Nat) (shard : ShardId) : Prop :=
  ¬ freedAt k shard

def GrabSafe (freedAt : Nat → ShardId → Prop) (lease : ShardLease) : Prop :=
  lease.acquireStep ≤ lease.lastUseStep ∧
    ∀ k : Nat, lease.acquireStep ≤ k → k ≤ lease.lastUseStep →
      ShardLive freedAt k lease.shard

structure TapedBlock where
  grabs : List ShardLease
  drops : List Slot
  popCount : Nat
  deriving DecidableEq, Repr

def TapedBlock.depth (b : TapedBlock) : Nat :=
  b.drops.length

def TapedBlock.execForward (b : TapedBlock) (t : Tape) : Tape :=
  tapePushMany t b.drops

def TapedBlock.execBackward (b : TapedBlock) (t : Tape) : Option (List Slot × Tape) :=
  tapePopMany t b.popCount

def BalancedBlock (b : TapedBlock) : Prop :=
  b.depth = b.popCount

def glue (a b : TapedBlock) : TapedBlock :=
  { grabs := a.grabs ++ b.grabs
    drops := a.drops ++ b.drops
    popCount := a.popCount + b.popCount }

structure RecomputeThunk where
  deps : List Nat
  recompute : (Nat → Option Nat) → Option Nat

def TapeLive (env : Nat → Option Nat) (t : Tape) : Prop :=
  ∀ s ∈ t, ∃ v : Nat, env s.uid = some v

def DepsOnTape (deps : List Nat) (t : Tape) : Prop :=
  ∀ uid ∈ deps, ∃ s ∈ t, s.uid = uid

def ThunkFaithful (thunk : RecomputeThunk) (refEnv : Nat → Nat) (expected : Nat) : Prop :=
  ∀ env : Nat → Option Nat,
    (∀ uid ∈ thunk.deps, env uid = some (refEnv uid)) →
    thunk.recompute env = some expected

end HaloCerts.TapedAutograd

namespace HaloCerts.CostRefinement

structure CostVec where
  hbmBytes : Nat
  wgmmaOps : Nat
  ffmaOps : Nat
  l2MissBytes : Nat
  hostSyncs : Nat
  regsPerThread : Nat
  spillBytes : Nat
  deriving DecidableEq, Repr

def CostVec.zero : CostVec :=
  { hbmBytes := 0
    wgmmaOps := 0
    ffmaOps := 0
    l2MissBytes := 0
    hostSyncs := 0
    regsPerThread := 0
    spillBytes := 0 }

def CostVec.seq (a b : CostVec) : CostVec :=
  { hbmBytes := a.hbmBytes + b.hbmBytes
    wgmmaOps := a.wgmmaOps + b.wgmmaOps
    ffmaOps := a.ffmaOps + b.ffmaOps
    l2MissBytes := a.l2MissBytes + b.l2MissBytes
    hostSyncs := a.hostSyncs + b.hostSyncs
    regsPerThread := max a.regsPerThread b.regsPerThread
    spillBytes := a.spillBytes + b.spillBytes }

def CostVec.par (a b : CostVec) : CostVec :=
  { hbmBytes := max a.hbmBytes b.hbmBytes
    wgmmaOps := max a.wgmmaOps b.wgmmaOps
    ffmaOps := max a.ffmaOps b.ffmaOps
    l2MissBytes := max a.l2MissBytes b.l2MissBytes
    hostSyncs := max a.hostSyncs b.hostSyncs
    regsPerThread := max a.regsPerThread b.regsPerThread
    spillBytes := max a.spillBytes b.spillBytes }

def CostVec.scale (k : Nat) (c : CostVec) : CostVec :=
  { hbmBytes := k * c.hbmBytes
    wgmmaOps := k * c.wgmmaOps
    ffmaOps := k * c.ffmaOps
    l2MissBytes := k * c.l2MissBytes
    hostSyncs := k * c.hostSyncs
    regsPerThread := if k = 0 then 0 else c.regsPerThread
    spillBytes := k * c.spillBytes }

structure CostM (c : CostVec) (α : Type) where
  val : α
  deriving DecidableEq, Repr

def CostM.pure {α : Type} (a : α) : CostM CostVec.zero α :=
  ⟨a⟩

def CostM.seq {c₁ c₂ : CostVec} {α β : Type}
    (m : CostM c₁ α) (f : α → CostM c₂ β) : CostM (CostVec.seq c₁ c₂) β :=
  ⟨(f m.val).val⟩

def CostM.par {c₁ c₂ : CostVec} {α β : Type}
    (m₁ : CostM c₁ α) (m₂ : CostM c₂ β) : CostM (CostVec.par c₁ c₂) (α × β) :=
  ⟨(m₁.val, m₂.val)⟩

structure HwProfile where
  hbmBps : Nat
  wgmmaOpsPerSec : Nat
  ffmaOpsPerSec : Nat
  l2CapBytes : Nat
  maxRegsPerThread : Nat
  hostSyncCost : Nat
  deriving DecidableEq, Repr

def pipeTime (hw : HwProfile) (c : CostVec) : Nat :=
  max ((c.hbmBytes + c.l2MissBytes) / hw.hbmBps)
    (max (c.wgmmaOps / hw.wgmmaOpsPerSec)
         (c.ffmaOps / hw.ffmaOpsPerSec))

def evalTime (hw : HwProfile) (c : CostVec) : Nat :=
  pipeTime hw c + c.hostSyncs * hw.hostSyncCost

def CostLe (a b : CostVec) : Prop :=
  a.hbmBytes ≤ b.hbmBytes ∧
  a.wgmmaOps ≤ b.wgmmaOps ∧
  a.ffmaOps ≤ b.ffmaOps ∧
  a.l2MissBytes ≤ b.l2MissBytes ∧
  a.hostSyncs ≤ b.hostSyncs ∧
  a.regsPerThread ≤ b.regsPerThread ∧
  a.spillBytes ≤ b.spillBytes

def CostRefines (hw : HwProfile) (cand base : CostVec) : Prop :=
  evalTime hw cand ≤ evalTime hw base ∧
  cand.spillBytes ≤ base.spillBytes ∧
  (base.regsPerThread ≤ hw.maxRegsPerThread → cand.regsPerThread ≤ hw.maxRegsPerThread)

def WgmmaEligible (tileM numWarps innerScalarGathers : Nat) : Prop :=
  64 ≤ tileM ∧ 4 ≤ numWarps ∧ innerScalarGathers = 0

def l2CapacityMiss (l2CapBytes workingSetBytes streamBytes : Nat) : Nat :=
  if workingSetBytes ≤ l2CapBytes then 0 else streamBytes

def amdahlTime (fixedTime alpha branchTime : Nat) : Nat :=
  fixedTime + alpha * branchTime

inductive LayerTier where
  | keep
  | offload
  | recompute
  deriving DecidableEq, Repr

structure LayerSpec where
  bytes : Nat
  offloadCost : Nat
  recomputeCost : Nat
  deriving DecidableEq, Repr

def tierCost (spec : LayerSpec) : LayerTier → Nat
  | .keep => 0
  | .offload => spec.offloadCost
  | .recompute => spec.recomputeCost

def planCost : List (LayerSpec × LayerTier) → Nat
  | [] => 0
  | (spec, tier) :: rest => tierCost spec tier + planCost rest

def countTier (t : LayerTier) : List LayerTier → Nat
  | [] => 0
  | x :: xs => (if x = t then 1 else 0) + countTier t xs

def effectiveFp8OpsPerSec (hw : HwProfile) (useFastAccum : Bool) : Nat :=
  if useFastAccum then 2 * hw.wgmmaOpsPerSec else hw.wgmmaOpsPerSec

def fp8HwProfile (hw : HwProfile) (useFastAccum : Bool) : HwProfile :=
  { hw with wgmmaOpsPerSec := effectiveFp8OpsPerSec hw useFastAccum }

def waveActiveSMs (mTiles nTiles smCount : Nat) : Nat :=
  min (mTiles * nTiles) smCount

end HaloCerts.CostRefinement

namespace HaloCerts.KernelDyadicBound

def denominator : Nat := 1048576

def halfScale : Nat := 1024

structure DyadicInterval where
  positivePart : Nat
  negativePart : Nat
  radius : Nat

def DyadicInterval.neg (a : DyadicInterval) : DyadicInterval :=
  ⟨a.negativePart, a.positivePart, a.radius⟩

def DyadicInterval.add (a b : DyadicInterval) : DyadicInterval :=
  ⟨Nat.add a.positivePart b.positivePart,
   Nat.add a.negativePart b.negativePart,
   Nat.add a.radius b.radius⟩

def DyadicInterval.mulRaw (a b : DyadicInterval) : DyadicInterval :=
  let p := Nat.add (Nat.mul a.positivePart b.positivePart) (Nat.mul a.negativePart b.negativePart)
  let n := Nat.add (Nat.mul a.positivePart b.negativePart) (Nat.mul a.negativePart b.positivePart)
  let r := Nat.add (Nat.mul (Nat.add a.positivePart a.negativePart) b.radius)
    (Nat.mul a.radius (Nat.add (Nat.add b.positivePart b.negativePart) b.radius))
  ⟨Nat.div p denominator, Nat.div n denominator, Nat.add (Nat.div r denominator) 2⟩

def DyadicInterval.bound (a : DyadicInterval) : Nat :=
  Nat.add (Nat.add (Nat.sub a.positivePart a.negativePart) (Nat.sub a.negativePart a.positivePart)) a.radius

noncomputable def DyadicInterval.isFactorAligned (a : DyadicInterval) : Bool :=
  Bool.rec false
    (Nat.beq (Nat.mod a.negativePart halfScale) 0)
    (Nat.beq (Nat.mod a.positivePart halfScale) 0)

inductive Form where
  | nil
  | cons (i j : Nat) (c : DyadicInterval) (tail : Form)

namespace Form

def key (i j : Nat) : Nat :=
  Nat.add (Nat.mul i 64) j

noncomputable def neg : Form → Form :=
  Form.rec (motive := fun _ => Form) .nil fun i j c _ rest => .cons i j c.neg rest

noncomputable def addHead (i j : Nat) (c : DyadicInterval) (t : Form) (step : Form → Form) :
    Form → Form :=
  Form.rec (motive := fun _ => Form) (.cons i j c t) fun k l d s rest =>
    Bool.rec (.cons k l d rest)
      (Bool.rec (.cons i j c (step (.cons k l d s)))
        (.cons i j (c.add d) (step s))
        (Bool.rec false (Nat.beq j l) (Nat.beq i k)))
      (Nat.ble (key i j) (key k l))

noncomputable def add : Form → Form → Form :=
  Form.rec (motive := fun _ => Form → Form) (fun f => f) addHead

noncomputable def cross (i : Nat) (c : DyadicInterval) : Form → Form :=
  Form.rec (motive := fun _ => Form) .nil fun k _ d _ rest =>
    let m := c.mulRaw d
    let twoM := m.add m
    Bool.rec (.cons k i twoM rest) (.cons i k twoM rest) (Nat.ble i k)

noncomputable def sq : Form → Form :=
  Form.rec (motive := fun _ => Form) .nil fun i _ c t ih =>
    (Form.cons i i (c.mulRaw c) (cross i c t)).add ih

noncomputable def bound : Form → Nat :=
  Form.rec (motive := fun _ => Nat) 0 fun _ _ c _ acc => Nat.add c.bound acc

noncomputable def isAligned : Form → Bool :=
  Form.rec (motive := fun _ => Bool) true fun _ _ c _ acc =>
    Bool.rec false acc c.isFactorAligned

end Form

noncomputable def residual (p : Form) (witness : List Form) : Form :=
  List.rec (motive := fun _ => Form) p (fun q _ acc => q.sq.neg.add acc) witness

noncomputable def allAligned : List Form → Bool :=
  List.rec (motive := fun _ => Bool) true fun q _ rest =>
    Bool.rec false rest q.isAligned

noncomputable def checkForm (slackScale : Nat) (p : Form) (witness : List Form) : Bool :=
  Bool.rec false
    (Nat.ble (Nat.mul slackScale (residual p witness).bound) denominator)
    (allAligned witness)

def DyadicInterval.CoversInt (a : DyadicInterval) (x : Int) : Prop :=
  (x - ((a.positivePart : Int) - (a.negativePart : Int))).natAbs ≤ a.radius

inductive Eval (v : Nat → Int) : Form → Int → Prop where
  | nil : Eval v .nil 0
  | cons {i j : Nat} {c : DyadicInterval} {t : Form} {a s : Int}
      (hc : c.CoversInt a) (ht : Eval v t s) :
      Eval v (.cons i j c t) (a * (v i * v j) + s)

inductive LinearEval (v : Nat → Int) : Form → Int → Prop where
  | nil : LinearEval v .nil 0
  | cons {i j : Nat} {c : DyadicInterval} {t : Form} {k s : Int}
      (hc : c.CoversInt (k * (halfScale : Int))) (ht : LinearEval v t s) :
      LinearEval v (.cons i j c t) (k * v i + s)

def sumSq3 (v : Nat → Int) : Int :=
  v 0 * v 0 + v 1 * v 1 + v 2 * v 2

def psd3Quad (v : Nat → Int) : Int :=
  5 * (v 0 * v 0) + 6 * (v 1 * v 1) + 5 * (v 2 * v 2) -
  4 * (v 0 * v 1) + 2 * (v 0 * v 2) - 4 * (v 1 * v 2)

def psd3ShiftedForm : Form :=
  .cons 0 0 ⟨1048576, 0, 0⟩
  (.cons 0 1 ⟨0, 1048576, 0⟩
  (.cons 0 2 ⟨524288, 0, 0⟩
  (.cons 1 1 ⟨1310720, 0, 0⟩
  (.cons 1 2 ⟨0, 1048576, 0⟩
  (.cons 2 2 ⟨1048576, 0, 0⟩ .nil)))))

def sumSq4 (v : Nat → Int) : Int :=
  v 0 * v 0 + v 1 * v 1 + v 2 * v 2 + v 3 * v 3

def lyapStep4 (v : Nat → Int) : Nat → Int
  | 0 => 2 * v 0 + v 1
  | 1 => 2 * v 1 + v 2
  | 2 => 2 * v 2 + v 3
  | 3 => 2 * v 3
  | _ => 0

def lyap4ShiftedForm : Form :=
  .cons 0 0 ⟨393216, 0, 0⟩
  (.cons 0 1 ⟨0, 262144, 0⟩
  (.cons 1 1 ⟨327680, 0, 0⟩
  (.cons 1 2 ⟨0, 262144, 0⟩
  (.cons 2 2 ⟨327680, 0, 0⟩
  (.cons 2 3 ⟨0, 262144, 0⟩
  (.cons 3 3 ⟨327680, 0, 0⟩ .nil))))))

end HaloCerts.KernelDyadicBound

namespace HaloCerts.FuelKernelize

universe u v

def defaultFuel : Nat := 18446744073709551616

def fixFuelAux {α : Sort u} {r : α → α → Prop} {C : α → Sort v}
    (hwf : WellFounded r) (F : ∀ x, (∀ y, r y x → C y) → C x)
    (n : Nat) : ∀ x, C x :=
  Nat.rec (fun x => WellFounded.fix hwf F x)
    (fun _ ih x => F x (fun y _ => ih y)) n

def fixFuel {α : Sort u} {r : α → α → Prop} {C : α → Sort v}
    (hwf : WellFounded r) (F : ∀ x, (∀ y, r y x → C y) → C x) (x : α) : C x :=
  fixFuelAux hwf F defaultFuel x

def splitAlt : List Nat → List Nat × List Nat
  | [] => ([], [])
  | [x] => ([x], [])
  | x :: y :: rest =>
      let (l, r) := splitAlt rest
      (x :: l, y :: r)

def mergeNatAux : Nat → List Nat → List Nat → List Nat
  | 0, xs, ys => xs ++ ys
  | _, [], ys => ys
  | _, xs, [] => xs
  | fuel + 1, x :: xs, y :: ys =>
      if Nat.ble x y then
        x :: mergeNatAux fuel xs (y :: ys)
      else
        y :: mergeNatAux fuel (x :: xs) ys

def mergeNat (xs ys : List Nat) : List Nat :=
  mergeNatAux (xs.length + ys.length) xs ys

private theorem splitAlt_lengths_aux :
    ∀ n (xs : List Nat), xs.length ≤ n →
      (splitAlt xs).1.length + (splitAlt xs).2.length = xs.length := by
  intro n
  induction n with
  | zero =>
    intro xs hlen
    cases xs with
    | nil => rfl
    | cons _ _ => simp at hlen
  | succ k ih =>
    intro xs hlen
    match xs with
    | [] => rfl
    | [_] => rfl
    | _ :: _ :: rest =>
      have hsub : rest.length ≤ k := by simp at hlen; omega
      have hrest := ih rest hsub
      simp [splitAlt] at hrest ⊢
      omega

theorem splitAlt_fst_lt (x y : Nat) (rest : List Nat) :
    (splitAlt (x :: y :: rest)).1.length < (x :: y :: rest).length := by
  have hsum := splitAlt_lengths_aux rest.length rest (Nat.le_refl _)
  simp [splitAlt]
  omega

theorem splitAlt_snd_lt (x y : Nat) (rest : List Nat) :
    (splitAlt (x :: y :: rest)).2.length < (x :: y :: rest).length := by
  have hsum := splitAlt_lengths_aux rest.length rest (Nat.le_refl _)
  simp [splitAlt]
  omega

def lenLt (a b : List Nat) : Prop := a.length < b.length

theorem lenLt_wf : WellFounded lenLt :=
  InvImage.wf List.length Nat.lt_wfRel.wf

def mergeSortF (xs : List Nat) (rec : ∀ ys, lenLt ys xs → List Nat) : List Nat :=
  match xs with
  | [] => []
  | [x] => [x]
  | x :: y :: rest =>
      let l := (splitAlt (x :: y :: rest)).1
      let r := (splitAlt (x :: y :: rest)).2
      mergeNat (rec l (splitAlt_fst_lt x y rest)) (rec r (splitAlt_snd_lt x y rest))

def wfMergeSort (xs : List Nat) : List Nat :=
  WellFounded.fix lenLt_wf mergeSortF xs

def fuelMergeSort (xs : List Nat) : List Nat :=
  fixFuel lenLt_wf mergeSortF xs

def isSortedNat : List Nat → Bool
  | [] => true
  | [_] => true
  | x :: y :: rest => Nat.ble x y && isSortedNat (y :: rest)

structure QuadPoly where
  a : Int
  b : Int
  c : Int

def QuadPoly.eval (p : QuadPoly) (x : Int) : Int :=
  p.a * (x * x) + p.b * x + p.c

structure IntBox where
  lo : Int
  hi : Int

def IntBox.width (box : IntBox) : Nat :=
  (box.hi - box.lo).toNat

def linMin (coeff lo hi : Int) : Int :=
  min (coeff * lo) (coeff * hi)

def sqMin (lo hi : Int) : Int :=
  if 0 ≤ lo then lo * lo
  else if hi ≤ 0 then hi * hi
  else 0

def sqMax (lo hi : Int) : Int :=
  max (lo * lo) (hi * hi)

def QuadPoly.boxLower (p : QuadPoly) (box : IntBox) : Int :=
  (if 0 ≤ p.a then p.a * sqMin box.lo box.hi else p.a * sqMax box.lo box.hi)
    + linMin p.b box.lo box.hi + p.c

def boxLt (a b : IntBox) : Prop := a.width < b.width

theorem boxLt_wf : WellFounded boxLt :=
  InvImage.wf IntBox.width Nat.lt_wfRel.wf

def boxMid (lo hi : Int) : Int := (lo + hi) / 2

theorem boxLeft_lt (lo hi : Int) (hlt : lo < hi) :
    boxLt ⟨lo, boxMid lo hi⟩ ⟨lo, hi⟩ := by
  unfold boxLt IntBox.width boxMid
  dsimp only
  omega

theorem boxRight_lt (lo hi : Int) (hlt : lo < hi) :
    boxLt ⟨boxMid lo hi + 1, hi⟩ ⟨lo, hi⟩ := by
  unfold boxLt IntBox.width boxMid
  dsimp only
  omega

def intervalPosF (p : QuadPoly) (box : IntBox)
    (rec : ∀ sub, boxLt sub box → Bool) : Bool :=
  if 0 < p.boxLower box then
    true
  else if hlt : box.lo < box.hi then
    rec ⟨box.lo, boxMid box.lo box.hi⟩ (boxLeft_lt box.lo box.hi hlt) &&
    rec ⟨boxMid box.lo box.hi + 1, box.hi⟩ (boxRight_lt box.lo box.hi hlt)
  else
    decide (0 < p.eval box.lo)

def wfIntervalAllPos (p : QuadPoly) (box : IntBox) : Bool :=
  WellFounded.fix boxLt_wf (intervalPosF p) box

def fuelIntervalAllPos (p : QuadPoly) (box : IntBox) : Bool :=
  fixFuel boxLt_wf (intervalPosF p) box

def shiftedQuadPoly : QuadPoly := ⟨1, -14, 50⟩

def benchmarkList32 : List Nat :=
  [31, 14, 27, 2, 19, 8, 25, 0, 17, 30, 5, 22, 11, 28, 3, 16,
   29, 6, 21, 12, 24, 1, 18, 9, 26, 4, 15, 20, 7, 23, 10, 13]

end HaloCerts.FuelKernelize

namespace HaloCerts.APrioriGates

structure TensorLayout2D where
  rows : Nat
  cols : Nat
  stride0 : Nat
  stride1 : Nat
  elemBits : Nat

def TensorLayout2D.transpose (t : TensorLayout2D) : TensorLayout2D :=
  ⟨t.cols, t.rows, t.stride1, t.stride0, t.elemBits⟩

def TensorLayout2D.offset (t : TensorLayout2D) (row col : Nat) : Nat :=
  row * t.stride0 + col * t.stride1

def isRowMajor (t : TensorLayout2D) : Bool :=
  t.stride1 == 1 && t.cols ≤ t.stride0

def isColMajor (t : TensorLayout2D) : Bool :=
  t.stride0 == 1 && t.rows ≤ t.stride1

-- The base address and the leading stride (in bits) must both be aligned.
def is16BAligned (baseBytes leadingStride elemBits : Nat) : Bool :=
  baseBytes % 16 == 0 && leadingStride * elemBits % 128 == 0

def isSm90CublasLtTNValid (matB : TensorLayout2D) (baseBytes : Nat) : Bool :=
  isColMajor matB && is16BAligned baseBytes matB.stride1 matB.elemBits &&
    0 < matB.rows && 0 < matB.cols && 0 < matB.elemBits

def contiguousRows (rows cols elemBits : Nat) : TensorLayout2D :=
  ⟨rows, cols, cols, 1, elemBits⟩

-- (M, BF16 backward µs, FP8 backward plus transpose µs), at N=4096, K=14336.
def metaH200BlockwiseBackwardUs : List (Nat × Nat × Nat) :=
  [(4096, 602, 701), (8192, 1352, 1146), (16384, 2782, 1974)]

-- BlockWise1x128 A and BlockWise128x128 B scales in transposed FP32 storage.
def blockwiseScaleA (m k : Nat) : TensorLayout2D :=
  (contiguousRows (k / 128) m 32).transpose

def blockwiseScaleB (n k : Nat) : TensorLayout2D :=
  (contiguousRows (k / 128) (n / 128) 32).transpose

def hasPackedColMajorStrides (scales : TensorLayout2D) (leading : Nat) : Bool :=
  isColMajor scales && scales.stride1 == leading

-- Rounded 16K H200 grouped-FP8 speedup for opt-inkling's E=128 experts: 172/100.
def inklingGroupedFp8SpeedupHundredths : Nat := 172

structure VramBudget where
  paramCount : Nat
  masterBpp : Nat
  shadowBpp : Nat
  optStateBpp : Nat
  actBytes : Nat
  hbmCapBytes : Nat

def VramBudget.totalBytes (b : VramBudget) : Nat :=
  b.paramCount * (b.masterBpp + b.shadowBpp + b.optStateBpp) + b.actBytes

def VramBudget.dualFp8 (b : VramBudget) : VramBudget :=
  { b with masterBpp := 2, shadowBpp := 2 }

-- This counts weight payload; account for block scales and scratch in actBytes.
def VramBudget.singleCopy128x128 (b : VramBudget) : VramBudget :=
  { b with masterBpp := 0, shadowBpp := 1 }

-- Approximate 22B interior weights; keep the non-weight budget of the 117 GiB BF16 run.
def metaH200Budget : VramBudget :=
  ⟨22_000_000_000, 2, 0, 0, 117 * 2^30 - 44_000_000_000, 141 * 2^30⟩

def ceilDiv (n d : Nat) : Nat := (n + d - 1) / d

def ctaTiles2D (m n tileM tileN experts : Nat) : Nat :=
  ceilDiv m tileM * ceilDiv n tileN * experts

def waveTail (tiles sms : Nat) : Nat := tiles % sms

def waveSlots (tiles sms : Nat) : Nat := ceilDiv tiles sms * sms

structure Projection where
  layer : Int
  isFc1 : Bool

def projectionTotal (value : Projection → Int) (take : Projection → Bool) :
    List Projection → Int
  | [] => 0
  | p :: ps => (if take p then value p else 0) + projectionTotal value take ps

def verifyKktPartition (items : List Projection) (take : Projection → Bool)
    (savings cost : Projection → Int) (num den : Int) : Bool :=
  decide (0 ≤ num) && decide (0 < den) &&
    items.all (fun p => if take p then decide (num * cost p ≤ den * savings p)
                        else decide (den * savings p ≤ num * cost p))

def gptOssProjections : List Projection :=
  (List.range 24).flatMap fun layer => [⟨Int.ofNat layer, true⟩, ⟨Int.ofNat layer, false⟩]

def gptOssFlops (p : Projection) : Int := if p.isFc1 then 2 else 1

-- Illustrative integer cost model: boundary layers cost more, with a wider fc2 penalty band.
-- Replace these coefficients with measurements before applying optimality to hardware.
def gptOssModelCost (p : Projection) : Int :=
  let depth := min p.layer (23 - p.layer)
  gptOssFlops p * (if depth < (if p.isFc1 then 2 else 6) then 3 else 1)

def gptOssAsymmetric (p : Projection) : Bool :=
  if p.isFc1 then decide (2 ≤ p.layer ∧ p.layer ≤ 21)
  else decide (6 ≤ p.layer ∧ p.layer ≤ 17)

def gptOssSymmetric (lo hi : Int) (p : Projection) : Bool :=
  decide (lo ≤ p.layer ∧ p.layer ≤ hi)

def selectionTotal {α : Type} (value : α → Int) (take : α → Bool) (items : List α) : Int :=
  (items.map fun p => if take p then value p else 0).sum

def verifyThresholdSelection {α : Type} (items : List α) (take : α → Bool)
    (savings cost : α → Int) (num den : Int) : Bool :=
  decide (0 ≤ num) && decide (0 < den) &&
    items.all (fun p => if take p then decide (num * cost p ≤ den * savings p)
                        else decide (den * savings p ≤ num * cost p))

end HaloCerts.APrioriGates

namespace HaloCerts.SoftmaxBwdConservation

/-- Dot product against an indexed vector, starting at index zero. -/
def sumDot : List Int → (Nat → Int) → Int
  | [], _ => 0
  | x :: xs, f => x * f 0 + sumDot xs (fun i => f (i + 1))

/-- Entries missing from the right-hand vector are zero. -/
def dot : List Int → List Int → Int
  | [], _ => 0
  | x :: xs, ys => x * ys.headD 0 + dot xs ys.tail

def l1Norm (xs : List Int) : Nat :=
  (xs.map Int.natAbs).sum

/-- Sum over all probability entries, with the same zero extension as `dot`. -/
def scoreGradSum (scale correction : Int) : List Int → List Int → Int
  | [], _ => 0
  | p :: ps, dp => p * (scale * dp.headD 0 - correction) + scoreGradSum scale correction ps dp.tail

end HaloCerts.SoftmaxBwdConservation

namespace HaloCerts.SwizzleBijection

def swizzle {w : Nat} (mask row col : BitVec w) : BitVec w :=
  col ^^^ (row &&& mask)

end HaloCerts.SwizzleBijection

namespace HaloCerts.RoutingDescent

/-- Discrete tie-equivalence kernel of a routing map `q : α → β`. -/
def kerEq {α β : Type} (q : α → β) (x y : α) : Prop :=
  q x = q y

/-- Split-product RoPE schedule (`mul.rn` followed by `add.rn`) under an arbitrary rounding operator. -/
def ropeSplitRounded (round : Int → Int) (x1 c1 x2 s1 : Int) : Int :=
  round (round (x1 * c1) + round ((-x2) * s1))

/-- FMA-contracted RoPE schedule (absorbing intermediate product rounding before the final sum). -/
def ropeFmaContracted (round : Int → Int) (x1 c1 x2 s1 : Int) : Int :=
  round (x1 * c1 + (-x2) * s1)

/-- Coarse scale-4 truncation model illustrating 1-ULP FMA contraction divergence. -/
def trunc4 (n : Int) : Int :=
  (n / 4) * 4

end HaloCerts.RoutingDescent

end
