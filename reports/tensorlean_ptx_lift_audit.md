# TensorLean PTX lift audit

Processed 24 original PTX files. Parsed 24; lifted 24.

The runner passes unchanged file contents to `Frontend.parseModule`. On success, `Kernel.translatedE` calls the real CFG lifter. On failure, `Frontend.problems` supplies diagnostics and no lift is attempted.

The target and entry come from lexing the dump header. Counts are for original instruction sites, excluding copies and synthetic sites. A dash means no parsed kernel metric; JSON uses null. `translate_ok: false` also covers cases that could not reach the lifter.

| Target | File | Kernel | Parsed | NTID | Params | Instructions | Strong ops | Shared vars | Lifted | Diagnostics |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| sm_90a | reports/ptx_dumps/sm90/track01__masked_softmax_backward.ptx | masked_softmax_backward | yes | 128 | 13 | 138 | 0 | 0 | yes |  |
| sm_90a | reports/ptx_dumps/sm90/track02__softcap_cross_entropy.ptx | softcap_cross_entropy | yes | 256 | 14 | 1104 | 0 | 1 | yes |  |
| sm_90a | reports/ptx_dumps/sm90/track03__moe_gather_reduce.ptx | moe_gather_reduce | yes | 128 | 8 | 298 | 0 | 0 | yes |  |
| sm_90a | reports/ptx_dumps/sm90/track04__fused_add_rmsnorm.ptx | fused_add_rmsnorm | yes | 128 | 10 | 515 | 0 | 1 | yes |  |
| sm_90a | reports/ptx_dumps/sm90/track04__half_rope_qk.ptx | half_rope_qk | yes | 128 | 20 | 590 | 0 | 0 | yes |  |
| sm_90a | reports/ptx_dumps/sm90/track05__zero_centered_rmsnorm.ptx | zero_centered_rmsnorm | yes | 128 | 9 | 296 | 0 | 1 | yes |  |
| sm_90a | reports/ptx_dumps/sm90/track06__fused_relu2.ptx | fused_relu2 | yes | 128 | 5 | 219 | 0 | 0 | yes |  |
| sm_90a | reports/ptx_dumps/sm90/track06__moe_route_histogram.ptx | moe_route_histogram | yes | 128 | 6 | 592 | 2 | 1 | yes |  |
| sm_100a | reports/ptx_dumps/sm100/track01__masked_softmax_backward.ptx | masked_softmax_backward | yes | 128 | 13 | 138 | 0 | 0 | yes |  |
| sm_100a | reports/ptx_dumps/sm100/track02__softcap_cross_entropy.ptx | softcap_cross_entropy | yes | 256 | 14 | 1104 | 0 | 1 | yes |  |
| sm_100a | reports/ptx_dumps/sm100/track03__moe_gather_reduce.ptx | moe_gather_reduce | yes | 128 | 8 | 298 | 0 | 0 | yes |  |
| sm_100a | reports/ptx_dumps/sm100/track04__fused_add_rmsnorm.ptx | fused_add_rmsnorm | yes | 128 | 10 | 515 | 0 | 1 | yes |  |
| sm_100a | reports/ptx_dumps/sm100/track04__half_rope_qk.ptx | half_rope_qk | yes | 128 | 20 | 590 | 0 | 0 | yes |  |
| sm_100a | reports/ptx_dumps/sm100/track05__zero_centered_rmsnorm.ptx | zero_centered_rmsnorm | yes | 128 | 9 | 296 | 0 | 1 | yes |  |
| sm_100a | reports/ptx_dumps/sm100/track06__fused_relu2.ptx | fused_relu2 | yes | 128 | 5 | 219 | 0 | 0 | yes |  |
| sm_100a | reports/ptx_dumps/sm100/track06__moe_route_histogram.ptx | moe_route_histogram | yes | 128 | 6 | 592 | 2 | 1 | yes |  |
| sm_103a | reports/ptx_dumps/sm103/track01__masked_softmax_backward.ptx | masked_softmax_backward | yes | 128 | 13 | 138 | 0 | 0 | yes |  |
| sm_103a | reports/ptx_dumps/sm103/track02__softcap_cross_entropy.ptx | softcap_cross_entropy | yes | 256 | 14 | 1104 | 0 | 1 | yes |  |
| sm_103a | reports/ptx_dumps/sm103/track03__moe_gather_reduce.ptx | moe_gather_reduce | yes | 128 | 8 | 298 | 0 | 0 | yes |  |
| sm_103a | reports/ptx_dumps/sm103/track04__fused_add_rmsnorm.ptx | fused_add_rmsnorm | yes | 128 | 10 | 515 | 0 | 1 | yes |  |
| sm_103a | reports/ptx_dumps/sm103/track04__half_rope_qk.ptx | half_rope_qk | yes | 128 | 20 | 590 | 0 | 0 | yes |  |
| sm_103a | reports/ptx_dumps/sm103/track05__zero_centered_rmsnorm.ptx | zero_centered_rmsnorm | yes | 128 | 9 | 296 | 0 | 1 | yes |  |
| sm_103a | reports/ptx_dumps/sm103/track06__fused_relu2.ptx | fused_relu2 | yes | 128 | 5 | 219 | 0 | 0 | yes |  |
| sm_103a | reports/ptx_dumps/sm103/track06__moe_route_histogram.ptx | moe_route_histogram | yes | 128 | 6 | 592 | 2 | 1 | yes |  |
