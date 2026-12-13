module

public import HaloSpec

@[expose] public section

namespace HaloCerts.EPConsensus

theorem rank_le_max (head x : Int) (tail : List Int) (hx : x ∈ head :: tail) :
    x ≤ maxRanks head tail := by
  induction tail generalizing head x with
  | nil =>
    have eq : x = head := by simpa using hx
    simp [maxRanks, eq]
  | cons rank rest ih =>
    change x ≤ maxRanks (max head rank) rest
    rcases List.mem_cons.mp hx with rfl | hx
    · exact Int.le_trans (Int.le_max_left ..) (ih (max x rank) (max x rank) (by simp))
    · rcases List.mem_cons.mp hx with rfl | hx
      · exact Int.le_trans (Int.le_max_right ..) (ih (max head x) (max head x) (by simp))
      · exact ih _ x (List.mem_cons_of_mem _ hx)

theorem max_of_equal_ranks (head : Int) (tail : List Int) (h : ∀ x ∈ tail, x = head) :
    maxRanks head tail = head := by
  induction tail with
  | nil => rfl
  | cons rank rest ih =>
    change maxRanks (max head rank) rest = head
    rw [h rank (by simp), Int.max_self]
    exact ih (fun x hx => h x (List.mem_cons_of_mem _ hx))

theorem max_neg_consensus_iff_all_equal (vs : List Int) :
    (reducePair vs).1 + (reducePair vs).2 = 0 ↔ ∀ x ∈ vs, ∀ y ∈ vs, x = y := by
  cases vs with
  | nil => simp [reducePair]
  | cons head tail =>
    change maxRanks head tail + maxRanks (-head) (tail.map Int.neg) = 0 ↔ _
    constructor
    · intro h x hx y hy
      have upperX := rank_le_max head x tail hx
      have upperY := rank_le_max head y tail hy
      have lowerX := rank_le_max (-head) (-x) (tail.map Int.neg)
        (List.mem_map_of_mem hx)
      have lowerY := rank_le_max (-head) (-y) (tail.map Int.neg)
        (List.mem_map_of_mem hy)
      omega
    · intro h
      have same (x : Int) (hx : x ∈ tail) : x = head :=
        h x (List.mem_cons_of_mem _ hx) head (by simp)
      rw [max_of_equal_ranks head tail same, max_of_equal_ranks]
      · omega
      · intro x hx
        obtain ⟨y, hy, rfl⟩ := List.mem_map.mp hx
        change -y = -head
        rw [same y hy]

end HaloCerts.EPConsensus

end
