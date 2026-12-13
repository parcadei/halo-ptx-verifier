module

public import DeepEPSpec
public import Init.Data.List.Perm

/-!
# Immutable Specification Freeze for `DeepEP`

Zero-solution-import specification freeze: imports ONLY `DeepEPSpec` (never the
proof library `DeepEP`). Freezes exact `Prop` signatures for all 7 DeepEP
transport and collective agreement theorems without any `sorry` declarations.
-/

@[expose] public section

namespace FrozenSpecs

def max_neg_consensus_iff_all_equal_spec : Prop :=
  ∀ (v : Int) (vs : List Int),
    DeepEP.maxNegAgrees v vs ↔ ∀ x ∈ vs, x = v

def coordinated_refusal_no_hang_spec : Prop :=
  ∀ (ref : DeepEP.RankState) (rest : List DeepEP.RankState),
    (∀ r ∈ ref :: rest, DeepEP.enterDispatch ref (ref :: rest) r = some ref.key ∧
      r.capacityOk = true) ∨
    (∀ r ∈ ref :: rest, DeepEP.enterDispatch ref (ref :: rest) r = none)

def no_read_before_publish_spec : Prop :=
  ∀ {c : DeepEP.Channel} {t : List DeepEP.Event} {g : Nat},
    DeepEP.Trace c t g .observed →
    ∃ prior, t = c.event g .observed :: c.event g .signaled ::
      c.event g .published :: prior ∧ DeepEP.Trace c prior g .reserved

def no_overwrite_before_retire_spec : Prop :=
  ∀ {c : DeepEP.Channel} {t : List DeepEP.Event} {g : Nat},
    DeepEP.Trace c t (g + 1) .reserved →
    ∃ prior, t = c.event (g + 1) .reserved :: c.event g .retired :: prior ∧
      DeepEP.Trace c prior g .combined

def reservation_within_capacity_spec : Prop :=
  ∀ {c : DeepEP.Channel} {t : List DeepEP.Event} {g : Nat},
    DeepEP.Trace c t g .reserved →
    c.entries g ≤ c.capacity

def token_conservation_spec : Prop :=
  ∀ {Wire : Type} (h : DeepEP.Handle Wire)
    (sent : List (List (Option DeepEP.Occurrence)))
    (received : List (List (Option Wire))),
    (DeepEP.valid received).Perm ((DeepEP.valid sent).map h.dispatch) →
    (∀ x ∈ DeepEP.valid sent, h.inverse (h.dispatch x) = x) →
    ((DeepEP.valid received).map h.inverse).Perm (DeepEP.valid sent) ∧
      (DeepEP.valid received).length = (DeepEP.valid sent).length

def local_flush_insufficient_spec : Prop :=
  ∃ (issued flushed : DeepEP.FlushState) (fresh readBack : Nat),
    DeepEP.WeakStep ⟨0, none, false⟩ (.put fresh) issued ∧
    DeepEP.WeakStep issued .localFlush flushed ∧
    DeepEP.WeakStep flushed (.read readBack) flushed ∧
    readBack ≠ fresh

end FrozenSpecs

end
