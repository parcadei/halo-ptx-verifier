# PTX continuous performance audit

## Static inventory

Counts are raw instruction sites, not dynamic issues. Full SHA-256 digests are in the JSON.

| Source | Track | SHA-256 prefix | Scalar b16 load/store | All global load/store | div.full.f32 |
|---|---|---|---:|---:|---:|
| masked_softmax_backward | Gemma | `88948d923169` | 0 / 8 | 14 / 8 | 0 |
| softcap_cross_entropy | Meta | `f23f55236fdb` | 17 / 16 | 18 / 22 | 0 |
| moe_gather_reduce | Inkling | `c8f040042048` | 32 / 8 | 40 / 8 | 0 |
| fused_add_rmsnorm | GPT-OSS | `378a158cc0f0` | 40 / 32 | 40 / 33 | 2 |
| half_rope_qk | GPT-OSS | `0a3732852c13` | 32 / 32 | 48 / 32 | 0 |
| zero_centered_rmsnorm | HF | `b04251d651ce` | 24 / 16 | 24 / 17 | 2 |
| fused_relu2 | Nemotron | `300ea3564a77` | 16 / 16 | 16 / 16 | 0 |
| moe_route_histogram | Nemotron | `b6686db4f587` | 0 / 0 | 8 / 1 | 0 |
| **Total** | | | **161 / 128** | **208 / 137** | **4** |

Vector global load/store: 0 / 0. `div.rn.f32`: 0. Tensor opcodes: 0. Shared atomics: 2. Opaque sites: 50.

PTX launch directives constrain legal launches; they do not measure a runtime launch.

- Coverage gap: Mistral (no PTX dump).

## Detector

No hardware timing, stall counters, or rank-complete traces were supplied.

Observation receipts compared: 0. Timeline replays: 0. Unknown buckets: 4.

`fused_add_rmsnorm`: 515 lexed sites, 387 archived original sites, 515 archived frontend sites. Without a per-site mapping, the difference cannot be attributed to expansion or copies.

The line-lexer replay accounts for the gap: 64 `createpolicy.fractional.L2::evict_first.b64`, 32 `ld.global.L1::evict_first.L2::cache_hint.b16`, 32 `st.global.L1::evict_first.L2::cache_hint.b16`.

| Sealed synthetic case | Detected | Result |
|---|---|---|
| misaligned_tail | extra_sector | Pass |
| register_cliff | register_cliff | Pass |
| atomic_skew | atomic_contention | Pass |
| inserted_rank_gap | exposed_rank_gap | Pass |
| harmless_register_rename | None | Pass |
| padding | None | Pass |

Synthetic recall and false-alert rates do not estimate hardware alert rates.

## Proof-guided search

- `fused_add_rmsnorm` site 373: constant 1024.0; no admitted rewrite in this audit; baseline retained.
- `fused_add_rmsnorm` site 374: constant 1024.0; no admitted rewrite in this audit; baseline retained.
- `zero_centered_rmsnorm` site 175: constant 1024.0; no admitted rewrite in this audit; baseline retained.
- `zero_centered_rmsnorm` site 176: constant 1024.0; no admitted rewrite in this audit; baseline retained.
- `fused_relu2`: exact slice recipes at vector widths 4, 2, with scalar fallback. The proof covers the specified pointwise map, not regenerated PTX.

No candidate was assembled, measured, or promoted. A faster kernel or training step is not claimed.
