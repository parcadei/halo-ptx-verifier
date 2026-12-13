module

public import DeepEPSpec
public import Init.Data.List.Perm
import Init.Data.List.Lemmas

@[expose] public section

namespace DeepEP

theorem no_read_before_publish {c : Channel} {t : List Event} {g : Nat}
    (h : Trace c t g .observed) :
    ∃ prior, t = c.event g .observed :: c.event g .signaled ::
      c.event g .published :: prior ∧ Trace c prior g .reserved := by
  cases h with
  | observe h =>
    cases h with
    | signal h =>
      cases h with
      | publish h => exact ⟨_, rfl, h⟩

theorem no_overwrite_before_retire {c : Channel} {t : List Event} {g : Nat}
    (h : Trace c t (g + 1) .reserved) :
    ∃ prior, t = c.event (g + 1) .reserved :: c.event g .retired :: prior ∧
      Trace c prior g .combined := by
  cases h with
  | reuse h _ =>
    cases h with
    | retire h => exact ⟨_, rfl, h⟩

theorem reservation_within_capacity {c : Channel} {t : List Event} {g : Nat}
    (h : Trace c t g .reserved) :
    c.entries g ≤ c.capacity := by
  cases h with
  | reserve _ fits => exact fits
  | reuse _ fits => exact fits

-- Wire delivery may reorder valid entries, but may not lose or duplicate them.
-- The left inverse is required only on dispatched occurrences; it preserves weights too.
theorem token_conservation {Wire : Type} (h : Handle Wire)
    (sent : List (List (Option Occurrence))) (received : List (List (Option Wire)))
    (delivery : (valid received).Perm ((valid sent).map h.dispatch))
    (inverse : ∀ x ∈ valid sent, h.inverse (h.dispatch x) = x) :
    ((valid received).map h.inverse).Perm (valid sent) ∧
      (valid received).length = (valid sent).length := by
  have recovered := delivery.map h.inverse
  rw [List.map_map] at recovered
  have exactPayload : (valid sent).map (h.inverse ∘ h.dispatch) = valid sent := by
    conv => rhs; rw [← List.map_id (valid sent)]
    exact List.map_congr_left inverse
  rw [exactPayload] at recovered
  exact ⟨recovered, by simpa using recovered.length_eq⟩

theorem local_flush_insufficient :
    ∃ (issued flushed : FlushState) (fresh readBack : Nat),
      WeakStep ⟨0, none, false⟩ (.put fresh) issued ∧
      WeakStep issued .localFlush flushed ∧
      WeakStep flushed (.read readBack) flushed ∧
      readBack ≠ fresh := by
  exact ⟨_, _, 1, 0, .put, .flush, .uncheckedRead, by decide⟩

end DeepEP

end
