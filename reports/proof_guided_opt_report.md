# Proof-guided vectorization

Gate: **PASS**. Triton 3.6.0 compiled 12 PTX files on Modal CPUs.

The address proof covers all positive integer lengths with 16-byte-aligned BF16 bases and correct CTA dispatch. The compiled ReLU2 ABI takes signed i32 lengths. RMSNorm vectorizes complete rows at D=1024 and retains its row mask. The reciprocal 1/1024 is exactly representable; the proof covers byte addresses, not floating-point values or runtime speed. Autotune receipts apply the shared static resource rules to proxy M/K tiles, not actual register allocation.

Counts are static PTX instructions. Cached and uncached global opcodes are counted together. Wide counts include packed vector opcodes and 64/128-bit global accesses. See the JSON report for exact opcode counts.

| Target | Kernel | Scalar loads | Wide loads | Scalar stores | Wide stores | div.rn.f32 | div.full.f32 | Instructions | Saved | New findings |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| sm_90a | [fused_relu2](ptx_vectorize_ab/sm_90a__fused_relu2__before.ptx) → [after](ptx_vectorize_ab/sm_90a__fused_relu2__after.ptx) | 16 → 1 | 0 → 1 | 16 → 1 | 0 → 1 | 0 → 0 | 0 → 0 | 219 → 93 | 126 | 0 |
| sm_90a | [fused_add_rmsnorm](ptx_vectorize_ab/sm_90a__fused_add_rmsnorm__before.ptx) → [after](ptx_vectorize_ab/sm_90a__fused_add_rmsnorm__after.ptx) | 40 → 0 | 0 → 5 | 32 → 0 | 0 → 4 | 0 → 0 | 2 → 0 | 515 → 244 | 271 | 0 |
| sm_100a | [fused_relu2](ptx_vectorize_ab/sm_100a__fused_relu2__before.ptx) → [after](ptx_vectorize_ab/sm_100a__fused_relu2__after.ptx) | 16 → 1 | 0 → 1 | 16 → 1 | 0 → 1 | 0 → 0 | 0 → 0 | 219 → 97 | 122 | 0 |
| sm_100a | [fused_add_rmsnorm](ptx_vectorize_ab/sm_100a__fused_add_rmsnorm__before.ptx) → [after](ptx_vectorize_ab/sm_100a__fused_add_rmsnorm__after.ptx) | 40 → 0 | 0 → 5 | 32 → 0 | 0 → 4 | 0 → 0 | 2 → 0 | 515 → 244 | 271 | 0 |
| sm_103a | [fused_relu2](ptx_vectorize_ab/sm_103a__fused_relu2__before.ptx) → [after](ptx_vectorize_ab/sm_103a__fused_relu2__after.ptx) | 16 → 1 | 0 → 1 | 16 → 1 | 0 → 1 | 0 → 0 | 0 → 0 | 219 → 97 | 122 | 0 |
| sm_103a | [fused_add_rmsnorm](ptx_vectorize_ab/sm_103a__fused_add_rmsnorm__before.ptx) → [after](ptx_vectorize_ab/sm_103a__fused_add_rmsnorm__after.ptx) | 40 → 0 | 0 → 5 | 32 → 0 | 0 → 4 | 0 → 0 | 2 → 0 | 515 → 244 | 271 | 0 |

The unmodified RMSNorm baseline emits div.full.f32, not div.rn.f32.

## Z3 receipts

Limits: 512 MB and 2000 ms per query.

- RMSNorm, complete BF16 rows with arbitrary positive row count: **UNSAT**.
- Block 1024, valid mask, any N > 0: **UNSAT**.
- Block 1024, valid mask, 1: **UNSAT**.
- Block 1024, valid mask, 7: **UNSAT**.
- Block 1024, valid mask, 15: **UNSAT**.
- Block 1024, valid mask, 1031: **UNSAT**.
- Block 1024, broken mask, 1031: **SAT**; witness: {"n_elements": 1031, "byte": 2062, "element": 1031, "vector_end": 1024, "output_base": 0}.

| Target | Kernel | Static gate certified / rejected | Selected tile |
| --- | --- | ---: | --- |
| sm_90a | fused_relu2 | 3 / 1 | (1024, 4, 3) |
| sm_90a | fused_add_rmsnorm | 3 / 1 | (1024, 4, 3) |
| sm_100a | fused_relu2 | 3 / 1 | (1024, 4, 3) |
| sm_100a | fused_add_rmsnorm | 3 / 1 | (1024, 4, 3) |
| sm_103a | fused_relu2 | 3 / 1 | (1024, 4, 3) |
| sm_103a | fused_add_rmsnorm | 3 / 1 | (1024, 4, 3) |

See the [JSON report](proof_guided_opt_report.json) for full receipts and SHA-256 digests.
