# Grab, Drop, Glue — Taped Autograd & Play #5 Admission Audit

Clean-room Lean 4 + Z3 verification prototype inspired by Abbott & Zardini (Dec 2, 2026),
*"Grab, Drop, Glue: Formalizing Deep Learning's Data Flows"* (`arXiv:2612.04311v1`).

## 1. Lean 4 Certificate (`HaloCerts.TapedAutograd`)

- **Public theorems audited:** `22`
- **`sorryAx` count:** `0`
- **Custom axioms:** `0`

| Theorem | Axioms |
|---|---|
| `HaloCerts.TapedAutograd.chainLe_forward_reverse` | `propext` |
| `HaloCerts.TapedAutograd.chainLe_param_forward` | `propext` |
| `HaloCerts.TapedAutograd.chainLe_refl` | `(none — pure kernel)` |
| `HaloCerts.TapedAutograd.chainLe_trans` | `(none — pure kernel)` |
| `HaloCerts.TapedAutograd.drop_recompute_congruent` | `(none — pure kernel)` |
| `HaloCerts.TapedAutograd.excess_pop_is_unbalanced` | `propext` |
| `HaloCerts.TapedAutograd.glue_assoc` | `propext` |
| `HaloCerts.TapedAutograd.glue_backward_restores_tape` | `propext` |
| `HaloCerts.TapedAutograd.glue_balanced` | `propext` |
| `HaloCerts.TapedAutograd.glue_depth` | `propext` |
| `HaloCerts.TapedAutograd.glue_forward` | `propext` |
| `HaloCerts.TapedAutograd.glue_grabs_safe` | `propext` |
| `HaloCerts.TapedAutograd.grab_disjoint_from_freed` | `(none — pure kernel)` |
| `HaloCerts.TapedAutograd.grab_preserved_across_disjoint_free` | `(none — pure kernel)` |
| `HaloCerts.TapedAutograd.leaked_slot_is_unbalanced` | `propext` |
| `HaloCerts.TapedAutograd.not_chainLe_reverse_forward` | `propext` |
| `HaloCerts.TapedAutograd.recompute_fails_when_dep_evicted` | `propext` |
| `HaloCerts.TapedAutograd.tapePushMany_append` | `propext` |
| `HaloCerts.TapedAutograd.tapePushMany_eq_reverse_append` | `propext` |
| `HaloCerts.TapedAutograd.tape_pop_many_push_many` | `propext` |
| `HaloCerts.TapedAutograd.tape_pop_push` | `(none — pure kernel)` |
| `HaloCerts.TapedAutograd.taped_block_balanced` | `propext` |

## 2. Z3 Taped Dataflow & Play #5 Admission Results

- **Z3 caps:** `memory_max_size=512 MB`, `timeout=2000 ms`
- **Safe schedules proved `UNSAT`:** `3`
- **Mutants caught (`SAT` with witness):** `4`

| Schedule | Verdict | Tape Depth | Peak VRAM (MiB) | Peak Host Pinned (MiB) | Violation Code(s) |
|---|---|---:|---:|---:|---|
| `gemma4_tiled_tapesac` | **UNSAT** | 3 | 960 | 0 | `none (safe)` |
| `meta_raw_offload` | **UNSAT** | 3 | 1152 | 1536 | `none (safe)` |
| `gpt_oss_aligned_expert` | **UNSAT** | 3 | 1568 | 0 | `none (safe)` |
| `mutant_premature_free_grab` | **SAT** | 3 | 1568 | 0 | `premature_free_grab` |
| `mutant_lifo_slot_overwrite` | **SAT** | 3 | 960 | 0 | `lifo_slot_overwrite` |
| `mutant_phase_peak_oom_32k` | **SAT** | 3 | 28672 | 4096 | `phase_peak_oom` |
| `mutant_split_rank_refusal` | **SAT** | 3 | 1152 | 1536 | `split_rank_refusal` |

## 3. Counterexample Witnesses (SAT Mutants)

### `mutant_premature_free_grab`
- **Code:** `premature_free_grab`
- **Detail:** Shard 'ep_expert_lane0' freed at step 5 before backward consumer at step 8 (grabbed at 1).
- **Witness:** `{"bwd_use_step": 8, "free_step": 5, "grab_step": 1, "shard_id": "ep_expert_lane0"}`

### `mutant_lifo_slot_overwrite`
- **Code:** `lifo_slot_overwrite`
- **Detail:** Pool write 'cuda_graph_premature_reuse_slot0' overwrites pool slot 0 at step 5 while taped slot 'attn_qkv_tile' is live (1..9).
- **Witness:** `{"bwd_pop_step": 9, "fwd_push_step": 1, "pool_slot_id": 0, "slot_uid": "attn_qkv_tile", "write_step": 5, "writer_label": "cuda_graph_premature_reuse_slot0"}`

### `mutant_phase_peak_oom_32k`
- **Code:** `phase_peak_oom`
- **Detail:** Phase 'long_context_32768x1' (32768x1) exceeds memory budget at step 3: VRAM 28672 MiB / 24576 MiB, Host 4096 MiB / 8192 MiB.
- **Witness:** `{"live_host_pinned_bytes": 4294967296, "live_vram_bytes": 30064771072, "max_host_pinned_bytes": 8589934592, "max_vram_bytes": 25769803776, "micro_batch": 1, "phase_name": "long_context_32768x1", "seq_len": 32768, "step": 3}`

### `mutant_split_rank_refusal`
- **Code:** `split_rank_refusal`
- **Detail:** Play #5 split-rank admission deadlock: rank 0 admitted fast path while rank 1 refused.
- **Witness:** `{"admit_free_vram_bytes": 4294967296, "admit_rank": 0, "refuse_free_vram_bytes": 1073741824, "refuse_rank": 1, "required_vram_bytes": 2147483648}`

## 4. Taped-Category Grab-Drop-Glue Optimizer Receipts

### 4.1 Exact Laminar LIFO Tree-Knapsack DP (`optimize_laminar_tape`)

- **Schedule:** `laminar_dp_32k_branching`
- **Feasible / Z3 Certified UNSAT:** `True` / `True`
- **Optimal Total Overhead:** `2.2 ms`
- **Peak VRAM / Budget:** `20480 MiB` / `20480 MiB`
- **Peak Host / Budget:** `4096 MiB` / `6144 MiB`
- **Pareto States Evaluated:** `128`
- **Assignments:** `{"layer0_attn_qkv": "offload_host", "layer0_attn_scores": "keep_vram", "layer0_attn_softmax": "keep_vram", "layer0_mlp_gate": "keep_vram", "layer0_mlp_norm": "keep_vram", "layer0_mlp_swiglu": "keep_vram"}`

### 4.2 Glue Deforestation Pass (`deforest_immediate_pops`)

- **Schedule:** `sm90_deforestation_bench` -> `sm90_deforestation_bench_deforested`
- **SM90 Register Cap:** `64 base + slot <= 128 regs/thread`
- **Fused Slots:** `['imm_rmsnorm_scale', 'imm_swiglu_gate']`
- **Rejected Slots:** `{"imm_heavy_mma_tile": "exceeds_sm90_register_cap", "outer_qkv": "not_immediate_push_pop"}`
- **Tape Storage Eliminated:** `192 MiB` (`201326592 bytes`)
- **HBM Round-Trip Traffic Eliminated:** `384 MiB` (`402653184 bytes`)
- **Z3 Certified UNSAT:** `True`

### 4.3 Setup-Epoch Consensus Planner (`plan_setup_epoch`)

- **Epoch:** `epoch0_8rank_32k` (`8` heterogeneous ranks)
- **Consensus Min Budget:** VRAM `16384 MiB`, Host `4096 MiB`
- **Syncs:** `setup_boundary_syncs=1`, `host_syncs_per_step=0`
- **Admitted / Split-Rank Verdict / Z3 Certified UNSAT:** `True` / **UNSAT** / `True`
- **Optimal Overhead:** `0.0 ms`
- **Assignments:** `{"blk0_attn": "keep_vram", "blk0_ffn": "keep_vram", "blk0_qkv": "keep_vram"}`
