module

public import HaloSpec

@[expose] public section

namespace HaloCerts.OnlineSoftmaxGuard

theorem unguarded_masked_subtraction_is_nan : subtract none none = .nan := rfl

theorem guarded_delta_ne_nan (old next : Option Int) : guardedDelta old next ≠ .nan := by
  cases old <;> cases next <;> simp [guardedDelta, subtract]

theorem guarded_run_invariant (old : Option Int) (blocks : List (Option Int)) :
    (run old blocks).1 = blocks.foldl extendedMax old ∧ .nan ∉ (run old blocks).2 := by
  induction blocks generalizing old with
  | nil => simp [run]
  | cons block rest ih =>
    have ⟨maxExact, noNaN⟩ := ih (extendedMax old block)
    simp [run, maxExact, noNaN, Ne.symm (guarded_delta_ne_nan old (extendedMax old block))]

end HaloCerts.OnlineSoftmaxGuard

end
