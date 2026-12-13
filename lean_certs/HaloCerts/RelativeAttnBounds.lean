module

public import HaloSpec

@[expose] public section

namespace HaloCerts.RelativeAttnBounds

theorem causal_window_exact {seqLen : Nat} (plan : WindowPlan seqLen) (q : Fin seqLen) (k : Nat) :
    k ∈ windowKeys plan q ↔ plan.docStart q ≤ k ∧ k ≤ q.val := by
  have bound := plan.start_le_query q
  simp only [windowKeys, List.mem_range'_1]
  omega

theorem accessed_key_in_bounds {seqLen : Nat} (plan : WindowPlan seqLen) (q : Fin seqLen)
    (k : Nat) (hk : k ∈ windowKeys plan q) :
    0 ≤ k ∧ plan.docStart q ≤ k ∧ k ≤ q.val ∧ q.val < seqLen := by
  obtain ⟨doc, causal⟩ := (causal_window_exact plan q k).mp hk
  exact ⟨Nat.zero_le _, doc, causal, q.isLt⟩

theorem stale_version_invalidates {seqLen : Nat} (cached : CachedPlan seqLen)
    (currentVersion : Nat) (mismatch : cached.version ≠ currentVersion) :
    lookup cached currentVersion = none := by
  simp [lookup, mismatch]

end HaloCerts.RelativeAttnBounds

end
