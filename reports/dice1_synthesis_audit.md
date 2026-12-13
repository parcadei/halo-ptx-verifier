# Dice 1 synthesis audit

Offline symbolic models and static resource rules. Does not certify compiled GPU instructions, actual register allocation, or performance.

Z3 limits: 512 MB and 2000 ms per query.

## Relational equivalence

| Model | Variant | Real violation | FP gamma (reference / fused) | Witness |
|---|---|---|---|---|
| fused_relu2 | correct | unsat | 1/16777215 / 1/16777215 | - |
| fused_relu2 | missing_clamp | sat | - | {"x": "-1"} |
| fused_add_rmsnorm | correct | unsat | 11/16777205 / 5/8388603 | - |
| fused_add_rmsnorm | wrong_scale | sat | - | {"x_0": "0", "x_1": "0", "x_2": "0", "x_3": "0", "r_0": "0", "r_1": "0", "r_2": "0", "r_3": "1", "eps": "3/4"} |

FP bounds assume normal round-to-nearest arithmetic with exact inputs and constants, not approximate reciprocal square root, flush-to-zero or storage casts.

## Triton repair

Final receipt: `unsat`. Remaining P0/P1 findings: 0.

- Pass 0: 3 findings; edits: TRITON_INT32_OFFSET_OVERFLOW, TRITON_MASKED_LOAD_MISSING_OTHER, TRITON_ONLINE_SOFTMAX_NAN.
- Pass 1: 0 findings; edits: none.

```diff
--- original.py
+++ repaired.py
@@ -1,17 +1,17 @@
 @triton.jit
 def offset(src, out, stride):
     row = tl.program_id(0)
-    offset = row * stride
+    offset = row.to(tl.int64) * stride
     tl.store(out + row, tl.load(src + offset))
 
 @triton.jit
 def masked_max(src, n):
     lanes = tl.arange(0, 32)
-    values = tl.load(src + lanes, mask=lanes < n)
+    values = tl.load(src + lanes, mask=lanes < n, other=-float("inf"))
     return tl.max(values, axis=0)
 
 @triton.jit
 def softmax_scale(block_max):
     m_i = -float("inf")
     m_new = tl.maximum(m_i, block_max)
-    return tl.exp(m_i - m_new)
+    return tl.where(m_i == -float("inf"), 0.0, tl.exp(tl.where(m_i != -float("inf"), m_i - m_new, -float("inf"))))
```

## Autotuning

### H200 (`sm_90a`)

1 certified; 3 rejected.

- (64, 64, 128, 8, 4, 2): SMEM_OVERFLOW. SMEM 262144 B; TMA K/N 256/128 B; registers 128 B/thread.
- (64, 62, 30, 2, 4, 2): TMA_K_UNALIGNED, TMA_N_UNALIGNED, BLOCK_N_NOT_POWER_OF_TWO_OR_BELOW_16, BLOCK_K_NOT_POWER_OF_TWO_OR_BELOW_16. SMEM 15120 B; TMA K/N 60/124 B; registers 124 B/thread.
- (256, 256, 16, 1, 4, 2): REGISTER_PRESSURE. SMEM 16384 B; TMA K/N 32/512 B; registers 2048 B/thread.

### B200 (`sm_100a`)

1 certified; 3 rejected.

- (64, 64, 128, 8, 4, 2): SMEM_OVERFLOW. SMEM 262144 B; TMA K/N 256/128 B; registers 128 B/thread.
- (64, 62, 30, 2, 4, 2): TMA_K_UNALIGNED, TMA_N_UNALIGNED, BLOCK_N_NOT_POWER_OF_TWO_OR_BELOW_16, BLOCK_K_NOT_POWER_OF_TWO_OR_BELOW_16. SMEM 15120 B; TMA K/N 60/124 B; registers 124 B/thread.
- (256, 256, 16, 1, 4, 2): REGISTER_PRESSURE. SMEM 16384 B; TMA K/N 32/512 B; registers 2048 B/thread.

### B300 (`sm_103a`)

1 certified; 3 rejected.

- (64, 64, 128, 8, 4, 2): SMEM_OVERFLOW. SMEM 262144 B; TMA K/N 256/128 B; registers 128 B/thread.
- (64, 62, 30, 2, 4, 2): TMA_K_UNALIGNED, TMA_N_UNALIGNED, BLOCK_N_NOT_POWER_OF_TWO_OR_BELOW_16, BLOCK_K_NOT_POWER_OF_TWO_OR_BELOW_16. SMEM 15120 B; TMA K/N 60/124 B; registers 124 B/thread.
- (256, 256, 16, 1, 4, 2): REGISTER_PRESSURE. SMEM 16384 B; TMA K/N 32/512 B; registers 2048 B/thread.

See [the JSON receipt](dice1_synthesis_audit.json) for full witnesses.
