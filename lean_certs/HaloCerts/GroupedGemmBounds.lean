module

public section

namespace HaloCerts.GroupedGemmBounds

theorem clamped_3d_tile_in_bounds (g M blockM x r : Nat)
    (h : x * blockM + r < M) :
    g * M + (x * blockM + r) < (g + 1) * M := by
  rw [Nat.add_mul, Nat.one_mul]
  omega

-- Row r is the first padding row of the last tile started in expert 0.
theorem unclamped_2d_tma_overwrites_next_expert (M blockM : Nat)
    (remainder : M % blockM ≠ 0) (nonempty : 0 < M) (width : 0 < blockM) :
    ∃ x r : Nat, x * blockM < M ∧ M ≤ (x + 1) * blockM ∧
      r < blockM ∧ M ≤ x * blockM + r ∧ x * blockM + r < 2 * M := by
  have split := Nat.div_add_mod' M blockM
  have bound := Nat.mod_lt M width
  refine ⟨M / blockM, M % blockM, ?_, ?_, bound, ?_, ?_⟩
  · omega
  · rw [Nat.add_mul, Nat.one_mul]
    omega
  · omega
  · omega

end HaloCerts.GroupedGemmBounds

end
