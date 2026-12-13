module

public import HaloSpec

namespace HaloCerts.SwizzleBijection

public theorem xor_swizzle_involutive {w : Nat} (mask row col : BitVec w) :
    swizzle mask row (swizzle mask row col) = col := by
  simp only [swizzle, BitVec.xor_assoc, BitVec.xor_self, BitVec.xor_zero]

public theorem xor_swizzle_injective {w : Nat} (mask row c₁ c₂ : BitVec w)
    (h : swizzle mask row c₁ = swizzle mask row c₂) : c₁ = c₂ := by
  simpa only [xor_swizzle_involutive] using congrArg (swizzle mask row) h

public theorem xor_swizzle_surjective {w : Nat} (mask row : BitVec w) (y : BitVec w) :
    ∃ x, swizzle mask row x = y :=
  ⟨swizzle mask row y, xor_swizzle_involutive mask row y⟩

/-- For a fixed column, distinct masked rows produce distinct bank indices. -/
public theorem swizzle_bank_conflict_free {w : Nat} (mask r₁ r₂ col : BitVec w)
    (hRows : (r₁ &&& mask) ≠ (r₂ &&& mask)) : swizzle mask r₁ col ≠ swizzle mask r₂ col :=
  fun h => hRows ((BitVec.xor_right_inj col).mp h)

end HaloCerts.SwizzleBijection
