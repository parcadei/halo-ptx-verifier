# Seven-track kernel audit

Base: `db5cca3f2f529557a50dc9c76d116469dfbbdb32`

Scope: Changed production Python and PTX. Native source is counted but not analyzed. Python is parsed, not imported. Findings are conditional on the modeled paths and unconstrained dimensions; this is not a GPU test.

Unique findings: **148** (P0_CRITICAL: 0, P1_HIGH: 3, P2_INFO: 145).

| Track | Files scanned | Native files not analyzed |
| --- | ---: | ---: |
| mistral | 17 | 0 |
| inkling | 17 | 0 |
| meta | 10 | 0 |
| gemma | 12 | 0 |
| gpt-oss | 39 | 0 |
| hf | 21 | 0 |
| nemotron | 18 | 0 |

## P1_HIGH

- **TRITON_INT32_OFFSET_OVERFLOW** at `halo/kernels/nemotron_gated_norm.py:263`, `_gated_rms_norm_bwd_dw_partial_kernel` (nemotron): An index-times-stride product can wrap before pointer addition. Witness: `rows=2147483648, row=1305762399, stride=1073741825, offset=1402051701318638175`.
- **TRITON_INT32_OFFSET_OVERFLOW** at `halo/kernels/nemotron_gated_norm.py:264`, `_gated_rms_norm_bwd_dw_partial_kernel` (nemotron): An index-times-stride product can wrap before pointer addition. Witness: `rows=2147483648, row=268435457, stride=536870913, offset=144115188881162241`.
- **TRITON_INT32_OFFSET_OVERFLOW** at `halo/kernels/nemotron_gated_norm.py:266`, `_gated_rms_norm_bwd_dw_partial_kernel` (nemotron): An index-times-stride product can wrap before pointer addition. Witness: `rows=2147483648, row=17301504, stride=1025, offset=17734041600`.

## P2_INFO

- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/causal_wide_attention.py:263`, `_bwd_preprocess_delta_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/causal_wide_attention.py:264`, `_bwd_preprocess_delta_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/fused_grad_norm.py:182`, `_fused_grad_norm_sq_kernel` (gpt-oss): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/fused_grad_norm.py:191`, `_fused_grad_norm_sq_kernel` (gemma, hf, nemotron): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/fused_grad_norm.py:260`, `_fused_direct_norm_sq_accum_kernel` (gpt-oss): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/fused_relu2.py:48`, `_relu2_fwd_kernel` (nemotron): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/fused_relu2.py:50`, `_relu2_fwd_kernel` (nemotron): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/fused_relu2.py:70`, `_relu2_bwd_kernel` (nemotron): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/fused_relu2.py:71`, `_relu2_bwd_kernel` (nemotron): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/fused_relu2.py:73`, `_relu2_bwd_kernel` (nemotron): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/gated_delta_backward.py:186`, `_hopper_safe_chunk_bwd_ds_kernel` (hf): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/gated_delta_backward.py:285`, `_hopper_safe_chunk_bwd_dq_kernel` (hf): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/gated_delta_backward.py:423`, `_hopper_safe_chunk_bwd_dk_dg_kernel` (hf): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/gemma4_ops.py:1100`, `_qk_norm_rope_bwd_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/gemma4_ops.py:1101`, `_qk_norm_rope_bwd_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/gemma4_ops.py:1128`, `_qk_norm_rope_bwd_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/gemma4_ops.py:1131`, `_qk_norm_rope_bwd_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/gemma4_ops.py:1134`, `_qk_norm_rope_bwd_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/gemma4_ops.py:1136`, `_qk_norm_rope_bwd_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/gemma4_ops.py:1138`, `_qk_norm_rope_bwd_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/gemma4_ops.py:1140`, `_qk_norm_rope_bwd_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/gemma4_ops.py:1142`, `_qk_norm_rope_bwd_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/gemma4_ops.py:1145`, `_qk_norm_rope_bwd_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/gemma4_ops.py:1148`, `_qk_norm_rope_bwd_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/gemma4_ops.py:1203`, `_qk_norm_rope_bwd_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/gemma4_ops.py:1208`, `_qk_norm_rope_bwd_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/gemma4_ops.py:1229`, `_qk_norm_rope_bwd_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/gemma4_ops.py:1230`, `_qk_norm_rope_bwd_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/gemma4_ops.py:1253`, `_qk_norm_rope_bwd_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/gemma4_ops.py:1254`, `_qk_norm_rope_bwd_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/gemma4_ops.py:1262`, `_qk_norm_rope_bwd_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/gemma4_ops.py:1263`, `_qk_norm_rope_bwd_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/gemma4_ops.py:1294`, `_qk_norm_rope_bwd_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/gemma4_ops.py:1297`, `_qk_norm_rope_bwd_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/gemma4_ops.py:1301`, `_qk_norm_rope_bwd_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/gemma4_ops.py:1303`, `_qk_norm_rope_bwd_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/gemma4_ops.py:1305`, `_qk_norm_rope_bwd_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/gemma4_ops.py:1307`, `_qk_norm_rope_bwd_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/gemma4_ops.py:1351`, `_qk_norm_rope_bwd_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/gemma4_ops.py:1354`, `_qk_norm_rope_bwd_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/gemma4_ops.py:1358`, `_qk_norm_rope_bwd_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/gemma4_ops.py:1360`, `_qk_norm_rope_bwd_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/gemma4_ops.py:1362`, `_qk_norm_rope_bwd_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/gemma4_ops.py:1364`, `_qk_norm_rope_bwd_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/gemma4_ops.py:1397`, `_qk_norm_rope_bwd_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/gemma4_ops.py:1400`, `_qk_norm_rope_bwd_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/gemma4_ops.py:1403`, `_qk_norm_rope_bwd_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/gemma4_ops.py:1435`, `_qk_norm_rope_bwd_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/gemma4_ops.py:1439`, `_qk_norm_rope_bwd_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/gemma4_ops.py:1462`, `_qk_norm_rope_bwd_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/gemma4_ops.py:1467`, `_qk_norm_rope_bwd_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/gemma4_ops.py:1490`, `_qk_norm_rope_bwd_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/gemma4_ops.py:1491`, `_qk_norm_rope_bwd_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/gemma4_ops.py:1515`, `_qk_norm_rope_bwd_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/gemma4_ops.py:1518`, `_qk_norm_rope_bwd_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/gemma4_ops.py:1522`, `_qk_norm_rope_bwd_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/gemma4_ops.py:1525`, `_qk_norm_rope_bwd_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/gemma4_ops.py:1529`, `_qk_norm_rope_bwd_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/gemma4_ops.py:1562`, `_qk_norm_rope_bwd_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/gemma4_ops.py:1567`, `_qk_norm_rope_bwd_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/gemma4_ops.py:1588`, `_qk_norm_rope_bwd_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/gemma4_ops.py:1591`, `_qk_norm_rope_bwd_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/gemma4_sonic_moe.py:403`, `_gemma4_route_hist_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/gemma4_sonic_moe.py:724`, `_sonic_gather_reduce_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/gemma4_sonic_moe.py:735`, `_sonic_gather_reduce_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/gptoss_linear_ce.py:151`, `_inplace_scale_by_fp32_scalar_kernel` (gpt-oss): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/gptoss_linear_ce.py:152`, `_inplace_scale_by_fp32_scalar_kernel` (gpt-oss): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/inkling2_relative_attn.py:1617`, `_rel_attn_fwd_kernel` (inkling): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/inkling2_relative_attn.py:1637`, `_rel_attn_fwd_kernel` (inkling): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/inkling2_relative_attn.py:1660`, `_rel_attn_fwd_kernel` (inkling): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/inkling2_relative_attn.py:1661`, `_rel_attn_fwd_kernel` (inkling): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/inkling2_relative_attn.py:1662`, `_rel_attn_fwd_kernel` (inkling): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/inkling2_relative_attn.py:2037`, `_rel_attn_bwd_dq_kernel` (inkling): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/inkling2_relative_attn.py:2045`, `_rel_attn_bwd_dq_kernel` (inkling): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/inkling2_relative_attn.py:2058`, `_rel_attn_bwd_dq_kernel` (inkling): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/inkling2_relative_attn.py:2059`, `_rel_attn_bwd_dq_kernel` (inkling): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/inkling2_relative_attn.py:2060`, `_rel_attn_bwd_dq_kernel` (inkling): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/inkling2_relative_attn.py:2068`, `_rel_attn_bwd_dq_kernel` (inkling): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/inkling2_relative_attn.py:2370`, `_rel_attn_bwd_dk_dv_kernel` (inkling): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/inkling2_relative_attn.py:2371`, `_rel_attn_bwd_dk_dv_kernel` (inkling): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/inkling2_relative_attn.py:2372`, `_rel_attn_bwd_dk_dv_kernel` (inkling): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/inkling2_relative_attn.py:2373`, `_rel_attn_bwd_dk_dv_kernel` (inkling): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/inkling2_relative_attn.py:2374`, `_rel_attn_bwd_dk_dv_kernel` (inkling): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/inkling2_relative_attn.py:2392`, `_rel_attn_bwd_dk_dv_kernel` (inkling): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/inkling2_relative_attn.py:2393`, `_rel_attn_bwd_dk_dv_kernel` (inkling): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/inkling2_relative_attn.py:2394`, `_rel_attn_bwd_dk_dv_kernel` (inkling): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/inkling2_relative_attn.py:2395`, `_rel_attn_bwd_dk_dv_kernel` (inkling): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/inkling2_relative_attn.py:2407`, `_rel_attn_bwd_dk_dv_kernel` (inkling): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/inkling2_relative_attn.py:2762`, `_rel_attn_bwd_dk_dv_split_q_kernel` (inkling): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/inkling2_relative_attn.py:2763`, `_rel_attn_bwd_dk_dv_split_q_kernel` (inkling): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/inkling2_relative_attn.py:2764`, `_rel_attn_bwd_dk_dv_split_q_kernel` (inkling): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/inkling2_relative_attn.py:2788`, `_rel_attn_bwd_dk_dv_split_q_kernel` (inkling): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/inkling2_relative_attn.py:2789`, `_rel_attn_bwd_dk_dv_split_q_kernel` (inkling): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/inkling2_relative_attn.py:2790`, `_rel_attn_bwd_dk_dv_split_q_kernel` (inkling): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/inkling2_relative_attn.py:2791`, `_rel_attn_bwd_dk_dv_split_q_kernel` (inkling): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/inkling2_relative_attn.py:2792`, `_rel_attn_bwd_dk_dv_split_q_kernel` (inkling): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/inkling2_relative_attn.py:2816`, `_rel_attn_bwd_dk_dv_split_q_kernel` (inkling): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/inkling2_relative_attn.py:2817`, `_rel_attn_bwd_dk_dv_split_q_kernel` (inkling): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/inkling2_relative_attn.py:2818`, `_rel_attn_bwd_dk_dv_split_q_kernel` (inkling): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/inkling2_relative_attn.py:2819`, `_rel_attn_bwd_dk_dv_split_q_kernel` (inkling): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/inkling2_relative_attn.py:2831`, `_rel_attn_bwd_dk_dv_split_q_kernel` (inkling): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/moe_route_sort.py:54`, `_histogram_kernel` (gpt-oss): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/nemotron_sonic_moe.py:2885`, `_shared_relu2_bwd_kernel` (nemotron): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/nemotron_sonic_moe.py:2888`, `_shared_relu2_bwd_kernel` (nemotron): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/nemotron_sonic_moe.py:2890`, `_shared_relu2_bwd_kernel` (nemotron): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/nemotron_sonic_moe.py:2891`, `_shared_relu2_bwd_kernel` (nemotron): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/softcap_cross_entropy.py:102`, `_softcap_ce_chunk_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/softcap_cross_entropy.py:113`, `_softcap_ce_chunk_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/softcap_cross_entropy.py:167`, `_softcap_ce_chunk_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/softcap_cross_entropy.py:180`, `_softcap_ce_chunk_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/optimizers/adamw_bf16.py:469`, `_adam_bf16_sr_streaming_kernel` (nemotron): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/optimizers/adamw_bf16.py:470`, `_adam_bf16_sr_streaming_kernel` (nemotron): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/optimizers/adamw_bf16.py:475`, `_adam_bf16_sr_streaming_kernel` (nemotron): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/optimizers/adamw_bf16.py:476`, `_adam_bf16_sr_streaming_kernel` (nemotron): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/optimizers/adamw_bf16.py:494`, `_adam_bf16_sr_streaming_kernel` (nemotron): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/optimizers/adamw_bf16.py:504`, `_adam_bf16_sr_streaming_kernel` (nemotron): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/optimizers/adamw_bf16.py:517`, `_adam_bf16_sr_streaming_kernel` (nemotron): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/optimizers/adamw_bf16.py:664`, `_adam_bf16_sr_streaming_kernel` (gpt-oss): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/optimizers/adamw_bf16.py:665`, `_adam_bf16_sr_streaming_kernel` (gpt-oss): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/optimizers/adamw_bf16.py:670`, `_adam_bf16_sr_streaming_kernel` (gpt-oss): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/optimizers/adamw_bf16.py:671`, `_adam_bf16_sr_streaming_kernel` (gpt-oss): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/optimizers/adamw_bf16.py:676`, `_adam_bf16_sr_streaming_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/optimizers/adamw_bf16.py:677`, `_adam_bf16_sr_streaming_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/optimizers/adamw_bf16.py:682`, `_adam_bf16_sr_streaming_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/optimizers/adamw_bf16.py:683`, `_adam_bf16_sr_streaming_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/optimizers/adamw_bf16.py:689`, `_adam_bf16_sr_streaming_kernel` (gpt-oss): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/optimizers/adamw_bf16.py:699`, `_adam_bf16_sr_streaming_kernel` (gpt-oss): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/optimizers/adamw_bf16.py:701`, `_adam_bf16_sr_streaming_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/optimizers/adamw_bf16.py:711`, `_adam_bf16_sr_streaming_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/optimizers/adamw_bf16.py:712`, `_adam_bf16_sr_streaming_kernel` (gpt-oss): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/optimizers/adamw_bf16.py:724`, `_adam_bf16_sr_streaming_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/optimizers/adamw_bf16.py:857`, `_adam_bf16_sr_streaming_capped_kernel` (gpt-oss): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/optimizers/adamw_bf16.py:858`, `_adam_bf16_sr_streaming_capped_kernel` (gpt-oss): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/optimizers/adamw_bf16.py:863`, `_adam_bf16_sr_streaming_capped_kernel` (gpt-oss): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/optimizers/adamw_bf16.py:864`, `_adam_bf16_sr_streaming_capped_kernel` (gpt-oss): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/optimizers/adamw_bf16.py:869`, `_adam_bf16_sr_streaming_capped_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/optimizers/adamw_bf16.py:870`, `_adam_bf16_sr_streaming_capped_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/optimizers/adamw_bf16.py:875`, `_adam_bf16_sr_streaming_capped_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/optimizers/adamw_bf16.py:876`, `_adam_bf16_sr_streaming_capped_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/optimizers/adamw_bf16.py:882`, `_adam_bf16_sr_streaming_capped_kernel` (gpt-oss): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/optimizers/adamw_bf16.py:892`, `_adam_bf16_sr_streaming_capped_kernel` (gpt-oss): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/optimizers/adamw_bf16.py:894`, `_adam_bf16_sr_streaming_capped_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/optimizers/adamw_bf16.py:904`, `_adam_bf16_sr_streaming_capped_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/optimizers/adamw_bf16.py:907`, `_adam_bf16_sr_streaming_capped_kernel` (gpt-oss): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/optimizers/adamw_bf16.py:919`, `_adam_bf16_sr_streaming_capped_kernel` (gemma): Unmasked vector I/O has no proved full-tile extent.
