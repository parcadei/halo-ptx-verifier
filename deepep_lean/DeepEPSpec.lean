module

public import Init.Data.List.Perm

/-!
# Zero-Solution-Import Specification Core for `DeepEP`

Contains ONLY pure specification types, inductive trace relations, and protocol
predicates — ZERO target theorem proofs and ZERO imports of `DeepEP.*` proof
modules. Both `FrozenSpecs` and `DeepEP.*` import this layer so proof files
cannot mutate specification predicates.
-/

@[expose] public section

namespace DeepEP

structure CollectiveKey where
  commId : Nat
  participants : List Nat
  ordinal : Nat
  opKind : Nat
  generation : Nat
  dtype : Nat
  count : Nat
  deriving DecidableEq

structure RankState where
  rank : Nat
  key : CollectiveKey
  capacityOk : Bool

def maxVote (v : Int) (vs : List Int) : Int :=
  vs.foldr max v

def maxNegAgrees (v : Int) (vs : List Int) : Prop :=
  maxVote v vs = v ∧ maxVote (-v) (vs.map fun x => -x) = -v

def capacityVote (r : RankState) : Int :=
  if r.capacityOk then 1 else 0

def agreesOn (f : RankState → Nat) (ref : RankState) (ranks : List RankState) : Prop :=
  maxNegAgrees (f ref : Int) (ranks.map fun r => (f r : Int))

-- The vote group is known before dispatch; every rank receives the same vote result.
-- Scalar fields use separate MAX pairs, and the canonical roster is compared exactly.
def all_agree (ref : RankState) (ranks : List RankState) : Prop :=
  ref.key.participants = ranks.map RankState.rank ∧
  ref.key.participants.Nodup ∧
  (ranks.all fun r => decide (r.key.participants = ref.key.participants)) = true ∧
  agreesOn (·.key.commId) ref ranks ∧
  agreesOn (·.key.ordinal) ref ranks ∧
  agreesOn (·.key.opKind) ref ranks ∧
  agreesOn (·.key.generation) ref ranks ∧
  agreesOn (·.key.dtype) ref ranks ∧
  agreesOn (·.key.count) ref ranks ∧
  maxNegAgrees 1 (ranks.map capacityVote)

instance (ref : RankState) (ranks : List RankState) : Decidable (all_agree ref ranks) := by
  unfold all_agree agreesOn maxNegAgrees
  infer_instance

def enterDispatch (ref : RankState) (ranks : List RankState) (r : RankState) :
    Option CollectiveKey :=
  if all_agree ref ranks then some r.key else none

inductive Rank where
  | zero | one

def Rank.peer : Rank → Rank
  | .zero => .one
  | .one => .zero

inductive Backend where
  | gin | nvlink

structure Channel where
  backend : Backend
  commId : Nat
  sender : Rank
  slot : Nat
  capacity : Nat
  entries : Nat → Nat

inductive Phase where
  | idle | reserved | published | signaled | observed | combined | retired

structure Event where
  commId : Nat
  actor : Rank
  slot : Nat
  generation : Nat
  phase : Phase

def Channel.event (c : Channel) (g : Nat) (p : Phase) : Event :=
  let actor := match p with
    | .observed | .combined | .retired => c.sender.peer
    | _ => c.sender
  ⟨c.commId, actor, c.slot, g, p⟩

-- Newest event first. Observe includes the receiver's matching acquire and read.
-- Each backend must supply the publish-to-acquire visibility edge.
inductive Trace (c : Channel) : List Event → Nat → Phase → Prop where
  | idle : Trace c [] 0 .idle
  | reserve : Trace c [] 0 .idle → c.entries 0 ≤ c.capacity →
      Trace c [c.event 0 .reserved] 0 .reserved
  | publish {t : List Event} {g : Nat} : Trace c t g .reserved →
      Trace c (c.event g .published :: t) g .published
  | signal {t : List Event} {g : Nat} : Trace c t g .published →
      Trace c (c.event g .signaled :: t) g .signaled
  | observe {t : List Event} {g : Nat} : Trace c t g .signaled →
      Trace c (c.event g .observed :: t) g .observed
  | combine {t : List Event} {g : Nat} : Trace c t g .observed →
      Trace c (c.event g .combined :: t) g .combined
  | retire {t : List Event} {g : Nat} : Trace c t g .combined →
      Trace c (c.event g .retired :: t) g .retired
  | reuse {t : List Event} {g : Nat} : Trace c t g .retired → c.entries (g + 1) ≤ c.capacity →
      Trace c (c.event (g + 1) .reserved :: t) (g + 1) .reserved

structure Occurrence where
  origin : Rank
  token : Nat
  expert : Nat
  weight : Int

-- None is explicit padding. Joining the rank batches also permits empty ranks.
def valid {α : Type} (batches : List (List (Option α))) : List α :=
  batches.flatten.filterMap id

structure Handle (Wire : Type) where
  dispatch : Occurrence → Wire
  inverse : Wire → Occurrence

-- A put can be locally consumed while its destination still holds the old value.
structure FlushState where
  visible : Nat
  pending : Option Nat
  locallyFlushed : Bool

inductive WeakEvent where
  | put (payload : Nat)
  | localFlush
  | remoteDelivery
  | read (payload : Nat)

inductive WeakStep : FlushState → WeakEvent → FlushState → Prop where
  | put {old fresh : Nat} :
      WeakStep ⟨old, none, false⟩ (.put fresh) ⟨old, some fresh, false⟩
  | flush {old fresh : Nat} :
      WeakStep ⟨old, some fresh, false⟩ .localFlush ⟨old, some fresh, true⟩
  | deliver {old fresh : Nat} {flushed : Bool} :
      WeakStep ⟨old, some fresh, flushed⟩ .remoteDelivery ⟨fresh, none, flushed⟩
  | uncheckedRead {s : FlushState} : WeakStep s (.read s.visible) s

end DeepEP

end
