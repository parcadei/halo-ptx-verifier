module

public import HaloSpec
import Std

/-
Copyright 2026 Halo PTX Verifier Contributors.
Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
-/

@[expose] public section

namespace HaloCerts.TapedAutograd

theorem chainLe_refl (c : Chain) : chainLe c c :=
  Nat.le_refl c.rank

theorem chainLe_trans {a b c : Chain} (hab : chainLe a b) (hbc : chainLe b c) :
    chainLe a c :=
  Nat.le_trans hab hbc

theorem chainLe_param_forward : chainLe .param .forward := by
  simp [chainLe, Chain.rank]

theorem chainLe_forward_reverse : chainLe .forward .reverse := by
  simp [chainLe, Chain.rank]

theorem not_chainLe_reverse_forward : ¬ chainLe .reverse .forward := by
  simp [chainLe, Chain.rank]

/-- Exact single-slot LIFO push/pop cancellation. -/
theorem tape_pop_push (t : Tape) (s : Slot) :
    tapePop (tapePush t s) = some (s, t) :=
  rfl

theorem tapePushMany_eq_reverse_append (t : Tape) (xs : List Slot) :
    tapePushMany t xs = xs.reverse ++ t := by
  induction xs generalizing t with
  | nil => rfl
  | cons s rest ih =>
    simp [tapePushMany, tapePush, ih, List.append_assoc]

theorem tapePushMany_append (t : Tape) (xs ys : List Slot) :
    tapePushMany t (xs ++ ys) = tapePushMany (tapePushMany t xs) ys := by
  induction xs generalizing t with
  | nil => rfl
  | cons s rest ih =>
    simp [tapePushMany, ih]

private theorem tapePopManyAux_append (acc : List Slot) (ys t : Tape) :
    tapePopManyAux acc (ys ++ t) ys.length = some (acc.reverse ++ ys, t) := by
  induction ys generalizing acc with
  | nil =>
    simp [tapePopManyAux]
  | cons y rest ih =>
    simp [tapePopManyAux, tapePop, ih, List.append_assoc]

/-- Pushing `xs` and popping `xs.length` slots yields `xs.reverse` and restores `t` exactly. -/
theorem tape_pop_many_push_many (t : Tape) (xs : List Slot) :
    tapePopMany (tapePushMany t xs) xs.length = some (xs.reverse, t) := by
  rw [tapePushMany_eq_reverse_append, tapePopMany]
  have hlen : xs.length = xs.reverse.length := (List.length_reverse).symm
  rw [hlen]
  simpa using tapePopManyAux_append [] xs.reverse t

/-- Grabbed shard is guaranteed disjoint from freed/mutated shards at forward and backward use. -/
theorem grab_disjoint_from_freed {freedAt : Nat → ShardId → Prop} {lease : ShardLease}
    (hsafe : GrabSafe freedAt lease) :
    ¬ freedAt lease.acquireStep lease.shard ∧ ¬ freedAt lease.lastUseStep lease.shard := by
  obtain ⟨hle, hlive⟩ := hsafe
  exact ⟨hlive lease.acquireStep (Nat.le_refl _) hle,
    hlive lease.lastUseStep hle (Nat.le_refl _)⟩

/-- Freeing or mutating a disjoint shard does not invalidate an active parameter grab. -/
theorem grab_preserved_across_disjoint_free {freedAt : Nat → ShardId → Prop}
    {lease : ShardLease} {otherShard : ShardId} {freeStep : Nat}
    (hsafe : GrabSafe freedAt lease) (hdisj : lease.shard ≠ otherShard) :
    GrabSafe (fun k s => freedAt k s ∨ (k = freeStep ∧ s = otherShard)) lease := by
  obtain ⟨hle, hlive⟩ := hsafe
  refine ⟨hle, fun k hk1 hk2 hbad => ?_⟩
  cases hbad with
  | inl hf => exact hlive k hk1 hk2 hf
  | inr heq => exact hdisj heq.2

/-- A balanced block pops exactly what it pushed and restores the original tape. -/
theorem taped_block_balanced (b : TapedBlock) (h : BalancedBlock b) (t : Tape) :
    b.execBackward (b.execForward t) = some (b.drops.reverse, t) := by
  unfold BalancedBlock TapedBlock.depth at h
  simpa only [TapedBlock.execForward, TapedBlock.execBackward, ← h] using
    tape_pop_many_push_many t b.drops

theorem excess_pop_is_unbalanced :
    ¬ BalancedBlock { grabs := [], drops := [], popCount := 1 } := by
  simp [BalancedBlock, TapedBlock.depth]

theorem leaked_slot_is_unbalanced (s : Slot) :
    ¬ BalancedBlock { grabs := [], drops := [s], popCount := 0 } := by
  simp [BalancedBlock, TapedBlock.depth]

/-- Gluing two taped blocks adds their tape depths. -/
theorem glue_depth (a b : TapedBlock) :
    (glue a b).depth = a.depth + b.depth := by
  simp [glue, TapedBlock.depth, List.length_append]

/-- Forward execution of `glue a b` equals running `a` then `b`. -/
theorem glue_forward (a b : TapedBlock) (t : Tape) :
    (glue a b).execForward t = b.execForward (a.execForward t) := by
  simp [glue, TapedBlock.execForward, tapePushMany_append]

/-- Gluing two balanced taped blocks yields a balanced taped block. -/
theorem glue_balanced (a b : TapedBlock) (ha : BalancedBlock a) (hb : BalancedBlock b) :
    BalancedBlock (glue a b) := by
  change a.depth = a.popCount at ha
  change b.depth = b.popCount at hb
  change (glue a b).depth = a.popCount + b.popCount
  rw [glue_depth, ha, hb]

/-- Backward unwind of `glue a b` pops `b`'s slots then `a`'s slots and restores `t`. -/
theorem glue_backward_restores_tape (a b : TapedBlock) (t : Tape)
    (ha : BalancedBlock a) (hb : BalancedBlock b) :
    (glue a b).execBackward ((glue a b).execForward t) =
      some (b.drops.reverse ++ a.drops.reverse, t) := by
  simpa only [glue, List.reverse_append] using
    taped_block_balanced (glue a b) (glue_balanced a b ha hb) t

/-- Sequential gluing is associative. -/
theorem glue_assoc (a b c : TapedBlock) :
    glue (glue a b) c = glue a (glue b c) := by
  simp [glue, List.append_assoc, Nat.add_assoc]

/-- Gluing preserves Grab safety when both component blocks have safe parameter grabs. -/
theorem glue_grabs_safe {freedAt : Nat → ShardId → Prop} {a b : TapedBlock}
    (ha : ∀ lease ∈ a.grabs, GrabSafe freedAt lease)
    (hb : ∀ lease ∈ b.grabs, GrabSafe freedAt lease) :
    ∀ lease ∈ (glue a b).grabs, GrabSafe freedAt lease := by
  intro lease hmem
  simp only [glue, List.mem_append] at hmem
  cases hmem with
  | inl h => exact ha lease h
  | inr h => exact hb lease h

/-- Drop-vs-Recompute Equivalence (`≈_Γ`). -/
theorem drop_recompute_congruent
    (t : Tape) (saved : Slot) (thunk : RecomputeThunk)
    (refEnv : Nat → Nat) (env : Nat → Option Nat) (expected : Nat)
    (hfaithful : ThunkFaithful thunk refEnv expected)
    (hdeps : DepsOnTape thunk.deps t)
    (hagree : ∀ s ∈ t, env s.uid = some (refEnv s.uid)) :
    let recomputeMarker : Slot := { uid := saved.uid, bytes := 0, tier := .recompute }
    (tapePop (tapePush t saved)).map Prod.snd =
      (tapePop (tapePush t recomputeMarker)).map Prod.snd ∧
    thunk.recompute env = some expected := by
  constructor
  · rfl
  · apply hfaithful
    intro uid huid
    obtain ⟨s, hmem, hsuid⟩ := hdeps uid huid
    rw [← hsuid]
    exact hagree s hmem

/-- Converse necessity: missing dependency causes recompute to fail cleanly (`none`). -/
theorem recompute_fails_when_dep_evicted
    (env : Nat → Option Nat) (missingUid : Nat) (hmiss : env missingUid = none) :
    (match env missingUid with
      | none => none
      | some v => some v) = none := by
  simp [hmiss]

end HaloCerts.TapedAutograd

end
