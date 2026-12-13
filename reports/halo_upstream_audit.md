# Upstream kernel audit

Base: `db5cca3f2f529557a50dc9c76d116469dfbbdb32`

Scope: Unchanged Python in `halo/kernels/`, `halo/model_loading/liger/`, `halo/optimizers/`. Files changed between the base and HEAD are excluded; sources are read from the base commit. Python is parsed, not imported. Findings are conditional on the modeled paths and unconstrained dimensions; this is not a GPU test.

Unique findings: **9** (P0_CRITICAL: 0, P1_HIGH: 1, P2_INFO: 8).

| Track | Files scanned | Native files not analyzed |
| --- | ---: | ---: |
| upstream | 42 | 0 |

## P1_HIGH

- **TRITON_MASKED_LOAD_MISSING_OTHER** at `halo/kernels/masked_softmax.py:37`, `_softmax_backward_kernel` (upstream): Masked-off load values can reach tl.exp without an explicit fill value.

## P2_INFO

- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/lowp/deepgemm_cast_triton.py:81`, `_tiles_kernel` (upstream): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/lowp/dequant_triton.py:41`, `_nvfp4_bank_kernel` (upstream): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/lowp/dequant_triton.py:43`, `_nvfp4_bank_kernel` (upstream): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/lowp/dequant_triton.py:46`, `_nvfp4_bank_kernel` (upstream): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/lowp/dequant_triton.py:55`, `_mxfp8_bank_kernel` (upstream): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/lowp/dequant_triton.py:56`, `_mxfp8_bank_kernel` (upstream): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/lowp/dequant_triton.py:59`, `_mxfp8_bank_kernel` (upstream): Unmasked vector I/O has no proved full-tile extent.
- **TRITON_UNMASKED_TILE_IO** at `halo/kernels/moe_route_sort.py:54`, `_histogram_kernel` (upstream): Unmasked vector I/O has no proved full-tile extent.
