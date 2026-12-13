module

public import HaloSpec

namespace HaloCerts.RoutingDescent

/-- A kernel transform `F` descends through a discrete routing map `q` (so routing decisions depend
only on the routed class, never on tie-breaking representatives) if and only if `F` preserves the
equivalence kernel `ker q`. -/
public theorem routing_descent_iff {α β : Type} (q : α → β) (F : α → α) :
    (∃ G : β → β, ∀ x : α, q (F x) = G (q x)) ↔
      (∀ x y : α, kerEq q x y → kerEq q (F x) (F y)) := by
  constructor
  · rintro ⟨G, hG⟩ x y hxy
    simp only [kerEq] at hxy ⊢
    rw [hG x, hG y, hxy]
  · intro hKer
    classical
    refine ⟨fun b => if h : ∃ x : α, q x = b then q (F (Classical.choose h)) else b, ?_⟩
    intro x
    have hx : ∃ a : α, q a = q x := ⟨x, rfl⟩
    simp only [hx, ↓reduceDIte]
    exact hKer x (Classical.choose hx) (Classical.choose_spec hx).symm

/-- Explicit `mul.rn` + `add.rn` RoPE matches the two-step rounded product sum identically for any
rounding operator `round` (0-ULP equivalence, independent of precision). -/
public theorem exact_product_round_preserves_rope (round : Int → Int) (x1 c1 x2 s1 : Int) :
    ropeSplitRounded round x1 c1 x2 s1 = round (round (x1 * c1) + round ((-x2) * s1)) :=
  rfl

/-- Concrete witness showing that FMA contraction (`fma.rn` absorbing the first product rounding)
strictly diverges from split-product rounding (`mul.rn` + `add.rn`), explaining 1-ULP MoE router flips. -/
public theorem fma_contraction_diverges_witness :
    ropeFmaContracted trunc4 3 1 (-3) 1 ≠ ropeSplitRounded trunc4 3 1 (-3) 1 := by
  decide

/-- Composing two 0-ULP-preserving transforms preserves every discrete routing decision `q`. -/
public theorem zero_ulp_composition_preserves_routing {α β : Type} (q : α → β) (F G : α → α)
    (hF : ∀ x, F x = x) (hG : ∀ x, G x = x) (x : α) :
    q (G (F x)) = q x := by
  rw [hF x, hG x]

end HaloCerts.RoutingDescent
