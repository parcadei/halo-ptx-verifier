# Silicon-Faithful Pre-GPU Cost-Refinement Audit

- **Target Profile:** `H200_SXM` (`989 TFLOPS` BF16 WGMMA, `67 TFLOPS` FP32 CUDA, `4.8 TB/s` HBM3e, `50 MiB` L2, `128` regs/thread cliff, `141 GiB` HBM)
- **Retrospective Accuracy:** `10/10` (`precision=100.0%`, `recall=100.0%`, `gpu_cost=$0.00`)
- **Z3 Query Limits:** `memory_max_size=512 MB`, `timeout=2000 ms`

## 1. Retrospective 10-Case H200 Pre-GPU Gate Benchmark

Gate B checks GEMM grid geometry and memory budget. N/A means no grid was supplied.
Throughput changes compare the listed runs, not competition scores.

| Case | Gate 1 (Pipe/Reg) | Gate 2 (L2 Reuse) | Gate 3 (Regime) | Gate 4 (Pareto) | Gate B | Pre-GPU Verdict | H200 comparison |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `On-chip Toeplitz bias` | **FAIL** | **PASS** | **PASS** | **FAIL** | N/A | **REJECT** | 2.6-2.8x slower (4K: 10,185 -> 3,936 tok/s; 8K: 11,197 -> 3,974 tok/s) |
| `Head-first dKV grid` | **PASS** | **FAIL** | **PASS** | **FAIL** | N/A | **REJECT** | -1.06% slower @ 8K (11,260 -> 11,141 tok/s), neutral @ 4K |
| `Laminar checkpoint scheduling` | **PASS** | **PASS** | **FAIL** | **FAIL** | N/A | **REJECT** | 0.0% live gain (4K: 4,869 vs 4,852; 16K: 4,073 vs 4,072; 32K: 3,410 vs 3,404 tok/s) |
| `Unfused rowwise FP8 (slow accumulation)` | **FAIL** | **PASS** | **PASS** | **FAIL** | N/A | **REJECT** | -15.4% @ 4kx6 (19,697 -> 16,667 tok/s), -26.4% @ 4kx1 (16,865 -> 12,417 tok/s), -30.5 GiB |
| `Pingpong EVT @ T=4096 (4kx1)` | **PASS** | **PASS** | **PASS** | **FAIL** | REJECT: 128-row pingpong EVT needs at least 64 M-tiles | **REJECT** | -3.3% slower @ 4kx1 (17,063 -> 16,498 tok/s) with only 32 M-tiles to amortize the EVT prologue |
| `Causal target metadata seal` | **PASS** | **PASS** | **PASS** | **PASS** | N/A | **ADMIT** | +5.0% warm @ 1024x1, +2.8% @ 4096x1 |
| `Hot-path dispatch` | **PASS** | **PASS** | **PASS** | **PASS** | N/A | **ADMIT** | +47.6% @ 1024x1, +7.0% and -17.1 GiB @ 1024x8 |
| `Pingpong EVT @ T=24576 (4kx6)` | **PASS** | **PASS** | **PASS** | **PASS** | PASS | **ADMIT** | +4.0% @ 4kx6 (19,167 -> 19,939 tok/s), -33.5 GiB VRAM |
| `Fused FP8 (fast accumulation)` | **PASS** | **PASS** | **PASS** | **PASS** | PASS | **ADMIT** | 4kx6 throughput: 16,667 (unfused) -> 22,053 (fused) tok/s (+32.3%); modeled hot-path gain: +13.8%; 7/7 checks PASS |
| `Frozen-base FP8 LoRA` | **PASS** | **PASS** | **PASS** | **PASS** | PASS | **ADMIT** | End-to-end throughput: 11,326 (baseline) -> 11,392 (FP8 LoRA) tok/s (1.0058x, +0.6%); 100% PASS |

## 2. Z3 Cost-Observer CEGAR (SAT Alias Witnesses -> Min-Cost UNSAT Refinement)

| Universe | Naive Observation (Aliased) | Witness `x` (Accept) | Witness `y` (Reject) | Min-Cost Separating Probe | Post-Refinement |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `hbm_observer_vs_pipe_demotion` | `{'hbm_bytes': 16}` | `{'hbm_bytes': 16, 'pipe_class': 1, 'spill_bytes': 0, 'policy': 'accept'}` | `{'hbm_bytes': 16, 'pipe_class': 0, 'spill_bytes': 64, 'policy': 'reject'}` | `pipe_class_and_spill_bytes` (cost `2`) | **`UNSAT`** |
| `cta_bijection_observer_vs_l2_thrash` | `{'total_ctas': 256, 'outer_kv_mib': 1}` | `{'total_ctas': 256, 'outer_kv_mib': 1, 'inner_qdo_mib': 8, 'concurrent_heads': 1, 'l2_working_set_mib': 9, 'policy': 'accept'}` | `{'total_ctas': 256, 'outer_kv_mib': 1, 'inner_qdo_mib': 4, 'concurrent_heads': 16, 'l2_working_set_mib': 65, 'policy': 'reject'}` | `l2_working_set_and_cap` (cost `2`) | **`UNSAT`** |
| `synthetic_dp_observer_vs_regime_reachability` | `{'synthetic_dp_gain_pct': 1}` | `{'synthetic_dp_gain_pct': 1, 'live_vram_gib': 150, 'layer_variance_bps': 250, 'tier_reachable': 1, 'policy': 'accept'}` | `{'synthetic_dp_gain_pct': 1, 'live_vram_gib': 102, 'layer_variance_bps': 0, 'tier_reachable': 0, 'policy': 'reject'}` | `regime_reachability_and_variance` (cost `2`) | **`UNSAT`** |
| `fp8_tflops_observer_vs_cast_and_fast_accum` | `{'peak_fp8_tflops': 989}` | `{'peak_fp8_tflops': 989, 'use_fast_accum': 1, 'extra_cast_hbm_mib': 0, 'policy': 'accept'}` | `{'peak_fp8_tflops': 989, 'use_fast_accum': 0, 'extra_cast_hbm_mib': 128, 'policy': 'reject'}` | `fast_accum_and_cast_bytes` (cost `2`) | **`UNSAT`** |

## 3. Real SM90 PTX Static Calibration (`reports/ptx_dumps/sm90/`)

| PTX File | Target | `wgmma_ops` | `ffma_ops` | `ldg_ops` | `local_spills` | `scalar_b16_io` | `regs_per_thread` | `virtual_regs` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- | ---: |
| `track01__masked_softmax_backward.ptx` | `sm_90a` | 0 | 4 | 14 | 0 | 8 | `None` (uncalibrated_ptx_only) | 119 |
| `track02__softcap_cross_entropy.ptx` | `sm_90a` | 0 | 131 | 18 | 0 | 33 | `None` (uncalibrated_ptx_only) | 965 |
| `track03__moe_gather_reduce.ptx` | `sm_90a` | 0 | 32 | 40 | 0 | 40 | `None` (uncalibrated_ptx_only) | 253 |
| `track04__fused_add_rmsnorm.ptx` | `sm_90a` | 0 | 14 | 40 | 0 | 72 | `None` (uncalibrated_ptx_only) | 376 |
| `track04__half_rope_qk.ptx` | `sm_90a` | 0 | 32 | 48 | 0 | 64 | `None` (uncalibrated_ptx_only) | 511 |
| `track05__zero_centered_rmsnorm.ptx` | `sm_90a` | 0 | 14 | 24 | 0 | 40 | `None` (uncalibrated_ptx_only) | 253 |
| `track06__fused_relu2.ptx` | `sm_90a` | 0 | 0 | 16 | 0 | 32 | `None` (uncalibrated_ptx_only) | 187 |
| `track06__moe_route_histogram.ptx` | `sm_90a` | 0 | 0 | 8 | 0 | 0 | `None` (uncalibrated_ptx_only) | 583 |
