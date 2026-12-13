import DeepEP
import FrozenSpecs
import Lean

-- 1. Compile-time definitional type equality against immutable FrozenSpecs.
example : FrozenSpecs.max_neg_consensus_iff_all_equal_spec :=
  @DeepEP.max_neg_consensus_iff_all_equal
example : FrozenSpecs.coordinated_refusal_no_hang_spec :=
  @DeepEP.coordinated_refusal_no_hang
example : FrozenSpecs.no_read_before_publish_spec :=
  @DeepEP.no_read_before_publish
example : FrozenSpecs.no_overwrite_before_retire_spec :=
  @DeepEP.no_overwrite_before_retire
example : FrozenSpecs.reservation_within_capacity_spec :=
  @DeepEP.reservation_within_capacity
example : FrozenSpecs.token_conservation_spec :=
  @DeepEP.token_conservation
example : FrozenSpecs.local_flush_insufficient_spec :=
  @DeepEP.local_flush_insufficient

-- 2. Programmatic axiom allowlist gate (zero stdout when passing).
open Lean Elab Command in
run_cmd do
  let allowed : NameSet :=
    [``propext, ``Classical.choice, ``Quot.sound].foldl (·.insert ·) {}
  let targets : List Name :=
    [``DeepEP.max_neg_consensus_iff_all_equal,
     ``DeepEP.coordinated_refusal_no_hang,
     ``DeepEP.no_read_before_publish,
     ``DeepEP.no_overwrite_before_retire,
     ``DeepEP.reservation_within_capacity,
     ``DeepEP.token_conservation,
     ``DeepEP.local_flush_insufficient]
  for decl in targets do
    let axioms ← Lean.collectAxioms decl
    let bad := axioms.filter fun ax => !allowed.contains ax
    if !bad.isEmpty then
      throwError "Forbidden axioms in {decl}: {bad.toList}"

#print axioms DeepEP.max_neg_consensus_iff_all_equal
#print axioms DeepEP.coordinated_refusal_no_hang
#print axioms DeepEP.no_read_before_publish
#print axioms DeepEP.no_overwrite_before_retire
#print axioms DeepEP.reservation_within_capacity
#print axioms DeepEP.token_conservation
#print axioms DeepEP.local_flush_insufficient

namespace DeepEP

private def exampleKey : CollectiveKey := ⟨7, [0, 1, 2], 3, 0, 1, 2, 4⟩
private def rank0 : RankState := ⟨0, exampleKey, true⟩
private def rank1 : RankState := ⟨1, exampleKey, true⟩
private def rank2 : RankState := ⟨2, exampleKey, true⟩

#guard decide (all_agree rank0 [rank0, rank1, rank2])
#guard !decide (all_agree rank0 [rank0, rank1])
#guard !decide (all_agree rank0 [rank0, rank1, { rank2 with capacityOk := false }])
#guard !decide (all_agree rank0 [rank0, rank1, { rank2 with key := { exampleKey with count := 3 } }])

end DeepEP
