# Speedup opportunity leaderboard

16 entries across 16 PTX files. Static triage score, not a measured speedup or occupancy estimate.

| Rank | Kernel | PTX | Bottleneck impact score | Findings |
| ---: | --- | --- | ---: | --- |
| 1 | `softcap_cross_entropy` | [track02__softcap_cross_entropy.ptx](ptx_dumps/sm90/track02__softcap_cross_entropy.ptx) | 55 | `SCALAR_BF16_IO`, `HOT_LOOP_DIV_SFU`, `BARRIER_AND_REG_PRESSURE`, `UNKNOWN_OPCODE_DISCOVERY` |
| 2 | `forked_norm` | [forked_norm.ptx](ptx_dumps_hot/sm90/forked_norm.ptx) | 44 | `SCALAR_BF16_IO`, `REDUNDANT_BF16_CVT`, `BARRIER_AND_REG_PRESSURE`, `UNKNOWN_OPCODE_DISCOVERY` |
| 3 | `gated_mix_norm` | [gated_mix_norm.ptx](ptx_dumps_hot/sm90/gated_mix_norm.ptx) | 30 | `SCALAR_BF16_IO`, `BARRIER_AND_REG_PRESSURE`, `UNKNOWN_OPCODE_DISCOVERY` |
| 4 | `packed_mask_scale_add` | [packed_mask_scale_add.ptx](ptx_dumps_hot/sm90/packed_mask_scale_add.ptx) | 29 | `SCALAR_BF16_IO`, `BARRIER_AND_REG_PRESSURE` |
| 5 | `softcapped_swiglu` | [softcapped_swiglu.ptx](ptx_dumps_hot/sm90/softcapped_swiglu.ptx) | 29 | `SCALAR_BF16_IO`, `BARRIER_AND_REG_PRESSURE` |
| 6 | `fused_add_rmsnorm` | [track04__fused_add_rmsnorm.ptx](ptx_dumps/sm90/track04__fused_add_rmsnorm.ptx) | 21 | `SCALAR_BF16_IO`, `UNKNOWN_OPCODE_DISCOVERY` |
| 7 | `zero_centered_rmsnorm` | [track05__zero_centered_rmsnorm.ptx](ptx_dumps/sm90/track05__zero_centered_rmsnorm.ptx) | 21 | `SCALAR_BF16_IO`, `UNKNOWN_OPCODE_DISCOVERY` |
| 8 | `gradient_norm_sq` | [gradient_norm_sq.ptx](ptx_dumps_hot/sm90/gradient_norm_sq.ptx) | 21 | `SCALAR_BF16_IO`, `UNKNOWN_OPCODE_DISCOVERY` |
| 9 | `residual_centered_norm` | [residual_centered_norm.ptx](ptx_dumps_hot/sm90/residual_centered_norm.ptx) | 21 | `SCALAR_BF16_IO`, `UNKNOWN_OPCODE_DISCOVERY` |
| 10 | `moe_gather_reduce` | [track03__moe_gather_reduce.ptx](ptx_dumps/sm90/track03__moe_gather_reduce.ptx) | 20 | `SCALAR_BF16_IO` |
| 11 | `half_rope_qk` | [track04__half_rope_qk.ptx](ptx_dumps/sm90/track04__half_rope_qk.ptx) | 20 | `SCALAR_BF16_IO` |
| 12 | `fused_relu2` | [track06__fused_relu2.ptx](ptx_dumps/sm90/track06__fused_relu2.ptx) | 20 | `SCALAR_BF16_IO` |
| 13 | `half_rope_qk_backward` | [half_rope_qk_backward.ptx](ptx_dumps_hot/sm90/half_rope_qk_backward.ptx) | 20 | `SCALAR_BF16_IO` |
| 14 | `chunk_state_passing` | [chunk_state_passing.ptx](ptx_dumps_hot/sm90/chunk_state_passing.ptx) | 18 | `SCALAR_BF16_IO`, `HOT_LOOP_DIV_SFU` |
| 15 | `masked_softmax_backward` | [track01__masked_softmax_backward.ptx](ptx_dumps/sm90/track01__masked_softmax_backward.ptx) | 15 | `SCALAR_BF16_IO` |
| 16 | `moe_route_histogram` | [track06__moe_route_histogram.ptx](ptx_dumps/sm90/track06__moe_route_histogram.ptx) | 9 | `BARRIER_AND_REG_PRESSURE` |

### 1. `softcap_cross_entropy`

- `SCALAR_BF16_IO` (P1_HIGH, +20): Check alignment and masks for 128-bit I/O. Eight scalar 16-bit instructions move the same bytes as one 128-bit instruction; PTX types alone do not prove BF16.
- `HOT_LOOP_DIV_SFU` (P1_HIGH, +22): Check for invariant operands to hoist. For div.rn.f32, consider a precomputed reciprocal only if shared denominators and the numerical contract allow changed rounding.
- `BARRIER_AND_REG_PRESSURE` (P1_HIGH, +12): Check physical registers and occupancy after ptxas, and review repeated block barriers.
- `UNKNOWN_OPCODE_DISCOVERY` (P2_REVIEW, +1): Inspect unmodeled instructions or malformed control flow before interpreting the score.
  - `shfl.sync.bfly.b32`: unmodeled opcode family (24 occurrences; first at line 291).

### 2. `forked_norm`

- `SCALAR_BF16_IO` (P1_HIGH, +20): Check alignment and masks for 128-bit I/O. Eight scalar 16-bit instructions move the same bytes as one 128-bit instruction; PTX types alone do not prove BF16.
- `REDUNDANT_BF16_CVT` (P2_REVIEW, +14): Check whether data can stay in one type. FP32 → BF16 → FP32 rounds; do not remove it if that rounding is required.
- `BARRIER_AND_REG_PRESSURE` (P1_HIGH, +9): Check physical registers and occupancy after ptxas, and review repeated block barriers.
- `UNKNOWN_OPCODE_DISCOVERY` (P2_REVIEW, +1): Inspect unmodeled instructions or malformed control flow before interpreting the score.
  - `shfl.sync.bfly.b32`: unmodeled opcode family (14 occurrences; first at line 353).

### 3. `gated_mix_norm`

- `SCALAR_BF16_IO` (P1_HIGH, +20): Check alignment and masks for 128-bit I/O. Eight scalar 16-bit instructions move the same bytes as one 128-bit instruction; PTX types alone do not prove BF16.
- `BARRIER_AND_REG_PRESSURE` (P1_HIGH, +9): Check physical registers and occupancy after ptxas, and review repeated block barriers.
- `UNKNOWN_OPCODE_DISCOVERY` (P2_REVIEW, +1): Inspect unmodeled instructions or malformed control flow before interpreting the score.
  - `shfl.sync.bfly.b32`: unmodeled opcode family (7 occurrences; first at line 916).

### 4. `packed_mask_scale_add`

- `SCALAR_BF16_IO` (P1_HIGH, +20): Check alignment and masks for 128-bit I/O. Eight scalar 16-bit instructions move the same bytes as one 128-bit instruction; PTX types alone do not prove BF16.
- `BARRIER_AND_REG_PRESSURE` (P1_HIGH, +9): Check physical registers and occupancy after ptxas, and review repeated block barriers.

### 5. `softcapped_swiglu`

- `SCALAR_BF16_IO` (P1_HIGH, +20): Check alignment and masks for 128-bit I/O. Eight scalar 16-bit instructions move the same bytes as one 128-bit instruction; PTX types alone do not prove BF16.
- `BARRIER_AND_REG_PRESSURE` (P1_HIGH, +9): Check physical registers and occupancy after ptxas, and review repeated block barriers.

### 6. `fused_add_rmsnorm`

- `SCALAR_BF16_IO` (P1_HIGH, +20): Check alignment and masks for 128-bit I/O. Eight scalar 16-bit instructions move the same bytes as one 128-bit instruction; PTX types alone do not prove BF16.
- `UNKNOWN_OPCODE_DISCOVERY` (P2_REVIEW, +1): Inspect unmodeled instructions or malformed control flow before interpreting the score.
  - `shfl.sync.bfly.b32`: unmodeled opcode family (13 occurrences; first at line 597).

### 7. `zero_centered_rmsnorm`

- `SCALAR_BF16_IO` (P1_HIGH, +20): Check alignment and masks for 128-bit I/O. Eight scalar 16-bit instructions move the same bytes as one 128-bit instruction; PTX types alone do not prove BF16.
- `UNKNOWN_OPCODE_DISCOVERY` (P2_REVIEW, +1): Inspect unmodeled instructions or malformed control flow before interpreting the score.
  - `shfl.sync.bfly.b32`: unmodeled opcode family (13 occurrences; first at line 233).

### 8. `gradient_norm_sq`

- `SCALAR_BF16_IO` (P1_HIGH, +20): Check alignment and masks for 128-bit I/O. Eight scalar 16-bit instructions move the same bytes as one 128-bit instruction; PTX types alone do not prove BF16.
- `UNKNOWN_OPCODE_DISCOVERY` (P2_REVIEW, +1): Inspect unmodeled instructions or malformed control flow before interpreting the score.
  - `shfl.sync.bfly.b32`: unmodeled opcode family (7 occurrences; first at line 483).

### 9. `residual_centered_norm`

- `SCALAR_BF16_IO` (P1_HIGH, +20): Check alignment and masks for 128-bit I/O. Eight scalar 16-bit instructions move the same bytes as one 128-bit instruction; PTX types alone do not prove BF16.
- `UNKNOWN_OPCODE_DISCOVERY` (P2_REVIEW, +1): Inspect unmodeled instructions or malformed control flow before interpreting the score.
  - `shfl.sync.bfly.b32`: unmodeled opcode family (7 occurrences; first at line 145).

### 10. `moe_gather_reduce`

- `SCALAR_BF16_IO` (P1_HIGH, +20): Check alignment and masks for 128-bit I/O. Eight scalar 16-bit instructions move the same bytes as one 128-bit instruction; PTX types alone do not prove BF16.

### 11. `half_rope_qk`

- `SCALAR_BF16_IO` (P1_HIGH, +20): Check alignment and masks for 128-bit I/O. Eight scalar 16-bit instructions move the same bytes as one 128-bit instruction; PTX types alone do not prove BF16.

### 12. `fused_relu2`

- `SCALAR_BF16_IO` (P1_HIGH, +20): Check alignment and masks for 128-bit I/O. Eight scalar 16-bit instructions move the same bytes as one 128-bit instruction; PTX types alone do not prove BF16.

### 13. `half_rope_qk_backward`

- `SCALAR_BF16_IO` (P1_HIGH, +20): Check alignment and masks for 128-bit I/O. Eight scalar 16-bit instructions move the same bytes as one 128-bit instruction; PTX types alone do not prove BF16.

### 14. `chunk_state_passing`

- `SCALAR_BF16_IO` (P1_HIGH, +8): Check alignment and masks for 128-bit I/O. Eight scalar 16-bit instructions move the same bytes as one 128-bit instruction; PTX types alone do not prove BF16.
- `HOT_LOOP_DIV_SFU` (P1_HIGH, +10): Check for invariant operands to hoist. For div.rn.f32, consider a precomputed reciprocal only if shared denominators and the numerical contract allow changed rounding.

### 15. `masked_softmax_backward`

- `SCALAR_BF16_IO` (P1_HIGH, +15): Check alignment and masks for 128-bit I/O. Eight scalar 16-bit instructions move the same bytes as one 128-bit instruction; PTX types alone do not prove BF16.

### 16. `moe_route_histogram`

- `BARRIER_AND_REG_PRESSURE` (P1_HIGH, +9): Check physical registers and occupancy after ptxas, and review repeated block barriers.
