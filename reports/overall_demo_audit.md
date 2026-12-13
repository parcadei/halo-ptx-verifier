# Reject the fast patch

| Verdict | Replayed evidence |
| --- | --- |
| **ACCEPT** | SM90 ReLU2 v2/v4 PCKR slice receipt matches the archived PTX. |
| **REJECT** | Rehashing the tampered receipt does not fix its PTX digest. Z3 finds both a wrong source lane and an out-of-bounds tail access in the mutant. |
| **UNKNOWN** | The two-rank gap receipt has no rank-1 events. Rank 0 alone cannot justify a cross-rank conclusion. |
| **OBSERVER_CEGAR** | Three SAT aliases. The cheapest sufficient probe rules out all aliases in each of the three models. |

## Accept: scoped SM90 ReLU2 receipt

- PTX: `reports/ptx_dumps/sm90/track06__fused_relu2.ptx`
- PTX SHA-256: `300ea3564a77c88149e633a89a8b01bdf517e210f9db9078c6971255ea479516`
- Capsule root: `5850c396efda1ea2d2f452061b10d79c54979ce3ca4e01c11ab49f8c152bf138`

Exact vector recipes under the capsule's pointwise BF16 slice contract.
Replay does not re-lift the pointwise contract or establish whole-kernel correctness, deployability, or speedup.

## Reject: digest and vector plan controls

- Digest check: baseline PTX digest mismatch.
- Swapped source lanes (SAT): `extent=4`, `input_base=8`, `output_base=16`, `group=0`, `component=0`, `scalar_index=0`, `read_index=1`, `write_index=0`.
- Inclusive tail mask (SAT): `extent=3`, `input_base=2`, `output_base=10`, `group=0`, `component=3`, `scalar_index=3`, `read_index=3`, `write_index=3`.

## Unknown: incomplete two-rank gap receipt

Timeline replay returned `unknown`: rank coverage incomplete. Promotion refused; no gap exposure or makespan was inferred.

## Observer-CEGAR

Z3 uses a 512 MB memory cap and a 2,000 ms timeout per query. Probe costs are catalog units, not timings.
A post-probe query checks for any pair with the same refined observation and different policy decisions.

### Equal norm different update

Nonzero integer slots d and e in [-4, 4]; the dense slot stays positive. Either slot can own the expert update. The reference direction is (+1, +1).

Naive observation (SAT): `l2_squared=20`.

| Execution | Witness | Selected probe reading |
| --- | --- | --- |
| x | `d=2`, `e=4`, `expert_bucket=0`, `policy=accept` | `expert_bucket=0`, `d_direction=1`, `e_direction=1` |
| y | `d=-2`, `e=4`, `expert_bucket=0`, `policy=reject` | `expert_bucket=0`, `d_direction=-1`, `e_direction=1` |

Catalog checks in cost order: `owner_only` (cost 1): SAT, `owned_bucket_directions` (cost 2): UNSAT. The UNSAT check proves separation within the stated bounds.

### Equal top30 different critical path

Two parallel producers take 5, 10, 15 or 20 ms. A consumer takes 1–20 ms and waits for both. Only total self-time and makespan are observed initially.

Naive observation (SAT): `total_self_ms=31`, `makespan_ms=21`.

| Execution | Witness | Selected probe reading |
| --- | --- | --- |
| x | `p1_ms=10`, `p2_ms=10`, `consumer_ms=11`, `policy=critical` | `makespan_shift_ms=5` |
| y | `p1_ms=10`, `p2_ms=20`, `consumer_ms=1`, `policy=slack` | `makespan_shift_ms=0` |

Catalog checks in cost order: `consumer_duration` (cost 1): SAT, `causal_delay_p1_5ms` (cost 2): UNSAT. The UNSAT check proves separation within the stated bounds.

### Equal first store broken second store

Two one-byte stores in increasing address order share an odd extent of 3–15 bytes. The last store may hit the first byte past the end.

Naive observation (SAT): `addr0=0`, `val0=0`.

| Execution | Witness | Selected probe reading |
| --- | --- | --- |
| x | `extent_bytes=3`, `addr0=0`, `val0=0`, `addr1=1`, `val1=0`, `policy=accept` | `start_byte=0`, `end_byte_exclusive=2`, `extent_bytes=3` |
| y | `extent_bytes=3`, `addr0=0`, `val0=0`, `addr1=3`, `val1=0`, `policy=reject` | `start_byte=0`, `end_byte_exclusive=4`, `extent_bytes=3` |

Catalog checks in cost order: `second_store_value` (cost 1): SAT, `whole_footprint_bounds` (cost 2): UNSAT. The UNSAT check proves separation within the stated bounds.
