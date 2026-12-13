# Dice 2 ProofCore witness

Status: FULL OPERATIONAL REPLAY VERIFIED. Checked with `leanprover/lean4:v4.34.1`. No SMT solver was used.

| Target | PTX | SHA-256 |
| --- | --- | --- |
| `sm_90a` | `reports/ptx_dumps/sm90/track06__fused_relu2.ptx` | `300ea3564a77c88149e633a89a8b01bdf517e210f9db9078c6971255ea479516` |
| `sm_100a` | `reports/ptx_dumps/sm100/track06__fused_relu2.ptx` | `71306553b36b7a61f2d4196e2c0bac91f7da9391507f6cb4df2b56be9320dd4a` |
| `sm_103a` | `reports/ptx_dumps/sm103/track06__fused_relu2.ptx` | `0768427f5596d2666161e0997b070f5179716f6adfdf474cb3f3aaae1d04a871` |

## Lean theorem axioms

| Theorem | Axioms |
| --- | --- |
| `ProofCoreWitness.instruction_accesses` | `propext`, `Classical.choice`, `Quot.sound` |
| `ProofCoreWitness.accessSound_of_ordinary` | `propext`, `Classical.choice`, `Quot.sound` |
| `ProofCoreWitness.sm90_structure` | `propext` |
| `ProofCoreWitness.sm90_accesses` | `propext`, `Classical.choice`, `Quot.sound` |
| `ProofCoreWitness.sm90_deadlock` | `propext`, `Classical.choice`, `Quot.sound` |
| `ProofCoreWitness.sm90_footprint_computed` | `propext` |
| `ProofCoreWitness.sm90_footprint` | `propext`, `Classical.choice`, `Quot.sound` |
| `ProofCoreWitness.sm100_structure` | `propext` |
| `ProofCoreWitness.sm100_accesses` | `propext`, `Classical.choice`, `Quot.sound` |
| `ProofCoreWitness.sm100_deadlock` | `propext`, `Classical.choice`, `Quot.sound` |
| `ProofCoreWitness.sm100_footprint_computed` | `propext` |
| `ProofCoreWitness.sm100_footprint` | `propext`, `Classical.choice`, `Quot.sound` |
| `ProofCoreWitness.sm103_structure` | `propext` |
| `ProofCoreWitness.sm103_accesses` | `propext`, `Classical.choice`, `Quot.sound` |
| `ProofCoreWitness.sm103_deadlock` | `propext`, `Classical.choice`, `Quot.sound` |
| `ProofCoreWitness.sm103_footprint_computed` | `propext` |
| `ProofCoreWitness.sm103_footprint` | `propext`, `Classical.choice`, `Quot.sound` |

## TensorLean interfaces

- `PtxSem.Symbolic.Reconstruct.DlfDrf.DlfSummary`
- `PtxSem.Symbolic.Reconstruct.DlfDrf.SyncGroupSummary`
- `PtxSem.Symbolic.Reconstruct.DlfDrf.DlfSummary.allCtasDeadlockFree_of_empty`
- `PtxSem.Symbolic.Reconstruct.FootprintCert.FpExecOut`
- `PtxSem.Symbolic.Reconstruct.FootprintCert.GridFootprintInv`
- `PtxSem.Symbolic.Reconstruct.FootprintCert.fpExecStmt_sound`
- `PtxSem.Symbolic.Reconstruct.FootprintCert.sgrid_footprint_and_frame_sound`
- `PtxSem.Semantics.Instr.memAccesses`

## Proved

- The three lifted bodies are loop-free and use only the checked ordinary instruction subset. There are no barrier, shared-memory, async or strong operations. Each body has 16 scalar two-byte global load sites and 16 store sites, eight predicated in each direction.
- The guarded instruction access model agrees with TensorLean's Instr.memAccesses for each lifted leaf, using its concrete address resolution, placement, width and direction.
- The checked empty synchronization summary satisfies AllCtasDeadlockFree under its launch/spec premises; the operational CTA conclusion requires a SyncBridge.
- The footprint executor produces a witness for each body. The grid theorem proves its frame and in-flight invariant for all reachable states under the stated initial-frame and per-thread footprint-validity premises.

## Remaining

- No SyncBridge instance for the concrete initialized CTA is constructed.
- No host buffer bounds, alignment, disjointness, one-writer/global race freedom, or numerical ReLU² equivalence is proved. Footprint address validity is a premise, not a pass.
- Frontend parsing and CFG lifting run at elaboration and are trusted to supply the constructor data; the proofs do not verify the implementation of either translation.
- GridBridge is a transitive dependency, not an instantiated MemSpec.post proof. No GPU execution or hardware validation is performed.
