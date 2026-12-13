# PTX audit

Triton 3.6.0 compiled 24 real PTX files on Modal CPUs in 3.88 s (compiler time). The local checker audited 24 files.

PASS means the existing PTX rules reported no findings for this specialization. It is not a proof of kernel correctness. Z3 is capped at 512 MB and 2,000 ms per query.

| Architecture | Compiled this run | Audited | PASS | Inconclusive | Findings |
| --- | ---: | ---: | ---: | ---: | ---: |
| sm90 | 8 | 8 | 7 | 0 | 1 |
| sm100 | 8 | 8 | 7 | 0 | 1 |
| sm103 | 8 | 8 | 7 | 0 | 1 |

## Results by file

| File | PTX target | Bytes | Result |
| --- | --- | ---: | --- |
| [track01__masked_softmax_backward.ptx](ptx_dumps/sm100/track01__masked_softmax_backward.ptx) | sm_100a | 11370 | PASS |
| [track02__softcap_cross_entropy.ptx](ptx_dumps/sm100/track02__softcap_cross_entropy.ptx) | sm_100a | 84123 | FINDINGS |
| [track03__moe_gather_reduce.ptx](ptx_dumps/sm100/track03__moe_gather_reduce.ptx) | sm_100a | 18557 | PASS |
| [track04__fused_add_rmsnorm.ptx](ptx_dumps/sm100/track04__fused_add_rmsnorm.ptx) | sm_100a | 39548 | PASS |
| [track04__half_rope_qk.ptx](ptx_dumps/sm100/track04__half_rope_qk.ptx) | sm_100a | 30921 | PASS |
| [track05__zero_centered_rmsnorm.ptx](ptx_dumps/sm100/track05__zero_centered_rmsnorm.ptx) | sm_100a | 25111 | PASS |
| [track06__fused_relu2.ptx](ptx_dumps/sm100/track06__fused_relu2.ptx) | sm_100a | 12816 | PASS |
| [track06__moe_route_histogram.ptx](ptx_dumps/sm100/track06__moe_route_histogram.ptx) | sm_100a | 26597 | PASS |
| [track01__masked_softmax_backward.ptx](ptx_dumps/sm103/track01__masked_softmax_backward.ptx) | sm_103a | 11370 | PASS |
| [track02__softcap_cross_entropy.ptx](ptx_dumps/sm103/track02__softcap_cross_entropy.ptx) | sm_103a | 84123 | FINDINGS |
| [track03__moe_gather_reduce.ptx](ptx_dumps/sm103/track03__moe_gather_reduce.ptx) | sm_103a | 18557 | PASS |
| [track04__fused_add_rmsnorm.ptx](ptx_dumps/sm103/track04__fused_add_rmsnorm.ptx) | sm_103a | 39548 | PASS |
| [track04__half_rope_qk.ptx](ptx_dumps/sm103/track04__half_rope_qk.ptx) | sm_103a | 30921 | PASS |
| [track05__zero_centered_rmsnorm.ptx](ptx_dumps/sm103/track05__zero_centered_rmsnorm.ptx) | sm_103a | 25111 | PASS |
| [track06__fused_relu2.ptx](ptx_dumps/sm103/track06__fused_relu2.ptx) | sm_103a | 12816 | PASS |
| [track06__moe_route_histogram.ptx](ptx_dumps/sm103/track06__moe_route_histogram.ptx) | sm_103a | 26597 | PASS |
| [track01__masked_softmax_backward.ptx](ptx_dumps/sm90/track01__masked_softmax_backward.ptx) | sm_90a | 11369 | PASS |
| [track02__softcap_cross_entropy.ptx](ptx_dumps/sm90/track02__softcap_cross_entropy.ptx) | sm_90a | 84122 | FINDINGS |
| [track03__moe_gather_reduce.ptx](ptx_dumps/sm90/track03__moe_gather_reduce.ptx) | sm_90a | 18556 | PASS |
| [track04__fused_add_rmsnorm.ptx](ptx_dumps/sm90/track04__fused_add_rmsnorm.ptx) | sm_90a | 39547 | PASS |
| [track04__half_rope_qk.ptx](ptx_dumps/sm90/track04__half_rope_qk.ptx) | sm_90a | 30920 | PASS |
| [track05__zero_centered_rmsnorm.ptx](ptx_dumps/sm90/track05__zero_centered_rmsnorm.ptx) | sm_90a | 25110 | PASS |
| [track06__fused_relu2.ptx](ptx_dumps/sm90/track06__fused_relu2.ptx) | sm_90a | 12815 | PASS |
| [track06__moe_route_histogram.ptx](ptx_dumps/sm90/track06__moe_route_histogram.ptx) | sm_90a | 26596 | PASS |

### ptx_dumps/sm100/track02__softcap_cross_entropy.ptx

- **Severity.P1_HIGH ONLINE_SOFTMAX_NEG_INF_NAN** at line 486 in softcap_cross_entropy: An all-negative-infinity tile can feed NaN to exp2. Witness: {"block_max": "-oo", "difference": "NaN", "previous_max": "-oo", "updated_max": "-oo"}.

### ptx_dumps/sm103/track02__softcap_cross_entropy.ptx

- **Severity.P1_HIGH ONLINE_SOFTMAX_NEG_INF_NAN** at line 486 in softcap_cross_entropy: An all-negative-infinity tile can feed NaN to exp2. Witness: {"block_max": "-oo", "difference": "NaN", "previous_max": "-oo", "updated_max": "-oo"}.

### ptx_dumps/sm90/track02__softcap_cross_entropy.ptx

- **Severity.P1_HIGH ONLINE_SOFTMAX_NEG_INF_NAN** at line 486 in softcap_cross_entropy: An all-negative-infinity tile can feed NaN to exp2. Witness: {"block_max": "-oo", "difference": "NaN", "previous_max": "-oo", "updated_max": "-oo"}.
