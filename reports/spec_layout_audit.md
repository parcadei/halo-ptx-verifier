# Triton spec_layout audit

Checks cover the listed fixed launches with disjoint allocations. The ABI and launch specialization come from the compile and caller contracts; address and mask expressions come from the Triton AST. Z3 checks address arithmetic, not numerical results. CE target values are signed 32-bit integers stored as i64; its gather uses the extracted guard. Only ReLU² has PTX replay.

| Kernel | Source checks | PTX address and mask |
| --- | --- | --- |
| fused_relu2 | legal_launch: proved, bounds: proved, alignment: proved, address_equivalence: proved, tail_mask: proved, no_int32_or_int64_wrap: proved, no_write_overlap: proved, destination_coverage: proved, typed_width: proved | sm_90a: proved, sm_100a: proved, sm_103a: proved |
| softcap_cross_entropy | legal_launch: proved, bounds: proved, alignment: proved, address_equivalence: proved, tail_mask: proved, no_int32_or_int64_wrap: proved, no_write_overlap: proved, destination_coverage: proved, typed_width: proved | sm_90a: unknown, sm_100a: unknown, sm_103a: unknown |
| fused_add_rmsnorm | legal_launch: proved, bounds: proved, alignment: proved, address_equivalence: proved, tail_mask: proved, no_int32_or_int64_wrap: proved, no_write_overlap: proved, destination_coverage: proved, typed_width: proved | sm_90a: unknown, sm_100a: unknown, sm_103a: unknown |

## Negative mutations

- `wrong_stride`: rejected by `address_equivalence` (pid=1, target=-100).
- `bad_tail_mask`: rejected by `tail_mask` (pid=1, lane=7).
- `int32_wrap`: rejected by `no_int32_or_int64_wrap` (pid=2, target=-101).

## fused_relu2

Legal launch: `{'n_elements': 1031, 'x_ptr': 4096, 'y_ptr': 6208, 'pid': 0}`.

| Access | Buffer | Element offset | Mask | Path |
| --- | --- | --- | --- | --- |
| load | x_ptr | `offs` | `True` | `base + BLOCK_SIZE <= n_i64` |
| store | y_ptr | `offs` | `True` | `base + BLOCK_SIZE <= n_i64` |
| load | x_ptr | `offs` | `mask` | `not (base + BLOCK_SIZE <= n_i64)` |
| store | y_ptr | `offs` | `mask` | `not (base + BLOCK_SIZE <= n_i64)` |

```lean
import Spec.SpecDefinition

open Spec

structure fused_relu2_Inputs (α : Type) where
  x_ptr : Tensor α [1031]
  n_elements : ℤ

structure fused_relu2_Outputs (α : Type) where
  y_ptr : Tensor α [1031]

-- Specialization: BLOCK_SIZE = 1024
def fused_relu2_spec {α : Type}
    (math : Unit → fused_relu2_Inputs α → fused_relu2_Outputs α) :
    KernelSpec (fused_relu2_Inputs α) (fused_relu2_Outputs α) where
  Pre _ input := input.n_elements = 1031
  f_math := math
  Layout := with (x_ptr, y_ptr, n_elements)
    { inputs := [
        { tensor := input.x_ptr[i]  var := x_ptr  layout := i },
        { tensor := input.n_elements  var := n_elements },
        { grid := (2, 1, 1) },
        { block := (128, 1, 1) },
        { holds := x_ptr % 2 = 0 },
        { holds := y_ptr % 2 = 0 },
        { holds := n_elements = 1031 }
      ]
      outputs := [
        { tensor := output.y_ptr[i]  var := y_ptr  layout := i }
      ] }
```

## softcap_cross_entropy

Legal launch: `{'n_rows': 3, 'vocab_size': 1537, 'stride_logits': 1552, 'ignore_index': -100, 'mult': 2.0, 'softcap': 4.0, 'mult_over_cap': 0.5, 'targets_ptr': 4096, 'row_losses_ptr': 4160, 'row_correct_ptr': 4224, 'row_valid_ptr': 4288, 'logits_ptr': 4352, 'pid': 0}`.

| Access | Buffer | Element offset | Mask | Path |
| --- | --- | --- | --- | --- |
| load | targets_ptr | `row_id` | `True` | `row_id < n_rows` |
| store | row_losses_ptr | `row_id` | `True` | `row_id < n_rows; target == ignore_index` |
| store | row_correct_ptr | `row_id` | `True` | `row_id < n_rows; target == ignore_index` |
| store | row_valid_ptr | `row_id` | `True` | `row_id < n_rows; target == ignore_index` |
| store | logits_ptr | `row_offset + cols.to(tl.int64)` | `cols < vocab_size` | `row_id < n_rows; target == ignore_index; range(0, vocab_size, BLOCK_V)` |
| load | logits_ptr | `row_offset + cols.to(tl.int64)` | `mask` | `row_id < n_rows; not (target == ignore_index); range(0, vocab_size, BLOCK_V)` |
| load | logits_ptr | `row_offset + target` | `valid_target` | `row_id < n_rows; not (target == ignore_index)` |
| store | row_losses_ptr | `row_id` | `True` | `row_id < n_rows; not (target == ignore_index)` |
| store | row_correct_ptr | `row_id` | `True` | `row_id < n_rows; not (target == ignore_index)` |
| store | row_valid_ptr | `row_id` | `True` | `row_id < n_rows; not (target == ignore_index)` |
| load | logits_ptr | `row_offset + cols.to(tl.int64)` | `mask` | `row_id < n_rows; not (target == ignore_index); range(0, vocab_size, BLOCK_V)` |
| store | logits_ptr | `row_offset + cols.to(tl.int64)` | `mask` | `row_id < n_rows; not (target == ignore_index); range(0, vocab_size, BLOCK_V)` |

```lean
import Spec.SpecDefinition

open Spec

structure softcap_cross_entropy_Inputs (α : Type) where
  targets_ptr : Tensor ℤ [3]
  logits_ptr : Tensor α [3, 1537]
  n_rows : ℤ
  vocab_size : ℤ
  stride_logits : ℤ
  mult : α
  softcap : α
  mult_over_cap : α
  ignore_index : ℤ

structure softcap_cross_entropy_Outputs (α : Type) where
  row_losses_ptr : Tensor α [3]
  row_correct_ptr : Tensor ℤ [3]
  row_valid_ptr : Tensor ℤ [3]
  logits_ptr : Tensor α [3, 1537]

-- Specialization: HAS_SCALE = True, HAS_SOFTCAP = True, WRITE_GRAD = True, BLOCK_V = 2048
def softcap_cross_entropy_spec {α : Type}
    (math : Unit → softcap_cross_entropy_Inputs α → softcap_cross_entropy_Outputs α) :
    KernelSpec (softcap_cross_entropy_Inputs α) (softcap_cross_entropy_Outputs α) where
  Pre _ input := input.n_rows = 3 ∧
    input.vocab_size = 1537 ∧
    input.stride_logits = 1552 ∧
    input.ignore_index = -100 ∧
    (∀ i : Fin 3, (-2147483648 : ℤ) ≤ input.targets_ptr[i] ∧ input.targets_ptr[i] < 2147483648)
  f_math := math
  Layout := with (logits_ptr, targets_ptr, row_losses_ptr, row_correct_ptr, row_valid_ptr, n_rows, vocab_size, stride_logits, mult, softcap, mult_over_cap, ignore_index)
    { inputs := [
        { tensor := input.targets_ptr[i]  var := targets_ptr  layout := i },
        { tensor := input.logits_ptr[i, j]  var := logits_ptr  layout := i * 1552 + j },
        { tensor := input.n_rows  var := n_rows },
        { tensor := input.vocab_size  var := vocab_size },
        { tensor := input.stride_logits  var := stride_logits },
        { tensor := input.mult  var := mult },
        { tensor := input.softcap  var := softcap },
        { tensor := input.mult_over_cap  var := mult_over_cap },
        { tensor := input.ignore_index  var := ignore_index },
        { grid := (3, 1, 1) },
        { block := (256, 1, 1) },
        { holds := targets_ptr % 8 = 0 },
        { holds := row_losses_ptr % 4 = 0 },
        { holds := row_correct_ptr % 4 = 0 },
        { holds := row_valid_ptr % 4 = 0 },
        { holds := logits_ptr % 2 = 0 },
        { holds := n_rows = 3 },
        { holds := vocab_size = 1537 },
        { holds := stride_logits = 1552 },
        { holds := ignore_index = (Layout.Expr.lit (-100)) }
      ]
      outputs := [
        { tensor := output.row_losses_ptr[i]  var := row_losses_ptr  layout := i },
        { tensor := output.row_correct_ptr[i]  var := row_correct_ptr  layout := i },
        { tensor := output.row_valid_ptr[i]  var := row_valid_ptr  layout := i },
        { tensor := output.logits_ptr[i, j]  var := logits_ptr  layout := i * 1552 + j }
      ] }
```

## fused_add_rmsnorm

Legal launch: `{'n_rows': 3, 'eps': 1e-06, 'res_ptr': 4096, 'delta_ptr': 10240, 'h_out_ptr': 16384, 'y_ptr': 22528, 'w_ptr': 28672, 'rstd_ptr': 30720, 'pid': 0}`.

| Access | Buffer | Element offset | Mask | Path |
| --- | --- | --- | --- | --- |
| load | res_ptr | `offs` | `mask` | `always` |
| load | delta_ptr | `offs` | `mask` | `always` |
| store | h_out_ptr | `offs` | `mask` | `always` |
| load | w_ptr | `cols64` | `col_mask` | `always` |
| store | y_ptr | `offs` | `mask` | `always` |
| store | rstd_ptr | `rows` | `row_mask` | `always` |

```lean
import Spec.SpecDefinition

open Spec

structure fused_add_rmsnorm_Inputs (α : Type) where
  res_ptr : Tensor α [3, 1024]
  delta_ptr : Tensor α [3, 1024]
  w_ptr : Tensor α [1024]
  n_rows : ℤ
  eps : α

structure fused_add_rmsnorm_Outputs (α : Type) where
  h_out_ptr : Tensor α [3, 1024]
  y_ptr : Tensor α [3, 1024]
  rstd_ptr : Tensor α [3]

-- Specialization: D = 1024, BLOCK_N = 1024, ROWS = 2
def fused_add_rmsnorm_spec {α : Type}
    (math : Unit → fused_add_rmsnorm_Inputs α → fused_add_rmsnorm_Outputs α) :
    KernelSpec (fused_add_rmsnorm_Inputs α) (fused_add_rmsnorm_Outputs α) where
  Pre _ input := input.n_rows = 3
  f_math := math
  Layout := with (res_ptr, delta_ptr, w_ptr, h_out_ptr, y_ptr, rstd_ptr, n_rows, eps)
    { inputs := [
        { tensor := input.res_ptr[i, j]  var := res_ptr  layout := i * 1024 + j },
        { tensor := input.delta_ptr[i, j]  var := delta_ptr  layout := i * 1024 + j },
        { tensor := input.w_ptr[i]  var := w_ptr  layout := i },
        { tensor := input.n_rows  var := n_rows },
        { tensor := input.eps  var := eps },
        { grid := (2, 1, 1) },
        { block := (128, 1, 1) },
        { holds := res_ptr % 2 = 0 },
        { holds := delta_ptr % 2 = 0 },
        { holds := h_out_ptr % 2 = 0 },
        { holds := y_ptr % 2 = 0 },
        { holds := w_ptr % 2 = 0 },
        { holds := rstd_ptr % 4 = 0 },
        { holds := n_rows = 3 }
      ]
      outputs := [
        { tensor := output.h_out_ptr[i, j]  var := h_out_ptr  layout := i * 1024 + j },
        { tensor := output.y_ptr[i, j]  var := y_ptr  layout := i * 1024 + j },
        { tensor := output.rstd_ptr[i]  var := rstd_ptr  layout := i }
      ] }
```
