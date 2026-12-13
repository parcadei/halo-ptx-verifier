# Round-off and launch pipeline audit

Declared launch contracts and offline stage bounds, not a GPU run or ABI proof.

## Reduction bounds

Each gamma multiplies the same sum of absolute stage inputs. The formula assumes normal round-to-nearest adds without underflow or overflow and requires steps × unit roundoff < 1. See [Higham, §4.6](https://doi.org/10.1137/1.9780898718027).

| Kernel | Terms | Tree depth | Linear steps | Tree gamma | Linear gamma | Linear / tree |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `fused_relu2` | 1 | 0 | 0 | 0 | 0 | N/A |
| `fused_add_rmsnorm` | 128 | 7 | 127 | 7/16777209 | 127/16777089 | 710235181/39146541 |

- `fused_relu2`: No summation. FP32 select and square followed by a BF16 RN-even store. The store cast contributes at most 32768 FP32 significand ULP in the finite lattice model; there is no reduction improvement factor.
- `fused_add_rmsnorm`: SM90 sum of 128 already-rounded lane partials per row. The local [SM90 PTX](ptx_dumps/sm90/track04__fused_add_rmsnorm.ptx) has 5 warp adds and 2 cross-warp adds per leaf path. The preceding lane-local square and seven serial FMAs add a separate gamma_8 = 1/2097151 times the sum of exact squares of the rounded residuals, under the same normal-RN assumptions. Residual addition, normalization and output cast are outside these bounds. A positive exact denominator does not rule out FTZ; the rsqrt approximation and a lower bound on the rounded denominator must be checked separately.
- FP8 proofs cover the [E4M3 and E5M2 bit budgets](https://arxiv.org/abs/2209.05433) and exact dyadic block-exponent scaling, not hardware quantization.

## Launch contracts

The examples use synthetic byte spans. An event wait binds to a prior record of the same event; submitting kernels in order on different streams does not order execution. See the [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html).

| Example | Result | Z3 witness |
| --- | --- | --- |
| `same_stream` | Accepted | None |
| `cross_stream_event` | Accepted | None |
| `cross_stream_no_event` | Rejected: `unordered_producer` | `producer_start=1, producer_finish=3, consumer_start=0, consumer_finish=2, produced_at=2, read_at=1` |
| `aliased_workspace` | Rejected: `workspace_clobber` | `byte=4224, produced_at=1, write_at=8, read_at=11` |
