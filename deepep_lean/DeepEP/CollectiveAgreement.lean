module

public import DeepEPSpec
import Init.Data.Int.Order
import Init.Data.List.Lemmas

@[expose] public section

namespace DeepEP

private theorem maxVote_le (v limit : Int) (vs : List Int) :
    maxVote v vs ≤ limit ↔ v ≤ limit ∧ ∀ x ∈ vs, x ≤ limit := by
  induction vs with
  | nil => simp [maxVote]
  | cons x xs ih =>
    change max x (maxVote v xs) ≤ limit ↔ v ≤ limit ∧ ∀ y ∈ x :: xs, y ≤ limit
    simp only [Int.max_le, ih, List.forall_mem_cons]
    exact ⟨fun ⟨hx, hv, hs⟩ => ⟨hv, hx, hs⟩, fun ⟨hv, hx, hs⟩ => ⟨hx, hv, hs⟩⟩

theorem max_neg_consensus_iff_all_equal (v : Int) (vs : List Int) :
    maxNegAgrees v vs ↔ ∀ x ∈ vs, x = v := by
  constructor
  · intro ⟨hi, lo⟩ x hx
    have hu := ((maxVote_le v v vs).mp (Int.le_of_eq hi)).2 x hx
    have hl := ((maxVote_le (-v) (-v) _).mp (Int.le_of_eq lo)).2 (-x)
      (List.mem_map.mpr ⟨x, hx, rfl⟩)
    exact Int.le_antisymm hu (Int.neg_le_neg_iff.mp hl)
  · intro h
    have bounds (base : Int) (xs : List Int) (same : ∀ x ∈ xs, x = base) :
        maxVote base xs = base := by
      induction xs with
      | nil => rfl
      | cons x xs ih =>
        change max x (maxVote base xs) = base
        rw [same x (by simp), ih (fun y hy => same y (List.mem_cons_of_mem x hy))]
        simp
    exact ⟨bounds v vs h, bounds (-v) _ (by
      intro y hy
      obtain ⟨x, hx, rfl⟩ := List.mem_map.mp hy
      rw [h x hx])⟩

private theorem agreesOn_exact {f : RankState → Nat} {ref : RankState} {ranks : List RankState}
    (h : agreesOn f ref ranks) {r : RankState} (hr : r ∈ ranks) : f r = f ref := by
  have he := (max_neg_consensus_iff_all_equal _ _).mp h _ (List.mem_map.mpr ⟨r, hr, rfl⟩)
  exact Int.ofNat_inj.mp he

theorem coordinated_refusal_no_hang (ref : RankState) (rest : List RankState) :
    (∀ r ∈ ref :: rest, enterDispatch ref (ref :: rest) r = some ref.key ∧
      r.capacityOk = true) ∨
    (∀ r ∈ ref :: rest, enterDispatch ref (ref :: rest) r = none) := by
  by_cases h : all_agree ref (ref :: rest)
  · left
    intro r hr
    have fields := h
    obtain ⟨_, _, roster, comm, ordinal, kind, generation, dtype, count, cap⟩ := fields
    have key : r.key = ref.key := by
      have hc := agreesOn_exact comm hr
      have ho := agreesOn_exact ordinal hr
      have hk := agreesOn_exact kind hr
      have hg := agreesOn_exact generation hr
      have hd := agreesOn_exact dtype hr
      have hn := agreesOn_exact count hr
      have hp : r.key.participants = ref.key.participants :=
        of_decide_eq_true (List.all_eq_true.mp roster r hr)
      have same (a b : CollectiveKey) :
          a.commId = b.commId ∧ a.participants = b.participants ∧ a.ordinal = b.ordinal ∧
          a.opKind = b.opKind ∧ a.generation = b.generation ∧ a.dtype = b.dtype ∧
          a.count = b.count → a = b := by
        cases a
        cases b
        exact (CollectiveKey.mk.injEq ..).mpr
      exact same _ _ ⟨hc, hp, ho, hk, hg, hd, hn⟩
    have vote := (max_neg_consensus_iff_all_equal _ _).mp cap _ (List.mem_map.mpr ⟨r, hr, rfl⟩)
    constructor
    · simp [enterDispatch, h, key]
    · simpa [capacityVote] using vote

  · exact Or.inr fun r _ => by simp [enterDispatch, h]

end DeepEP

end
