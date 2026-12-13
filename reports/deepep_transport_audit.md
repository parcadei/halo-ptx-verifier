# DeepEP transport audit

`lake build` passed with `leanprover/lean4:v4.34.0`. The `#print axioms`
results contain no `sorryAx` or custom axioms.

| Lean theorem | Axioms |
| --- | --- |
| `max_neg_consensus_iff_all_equal` | propext, Quot.sound |
| `coordinated_refusal_no_hang` | propext, Quot.sound |
| `no_read_before_publish` | propext |
| `no_overwrite_before_retire` | propext |
| `reservation_within_capacity` | propext |
| `token_conservation` | propext, Quot.sound |
| `local_flush_insufficient` | None |

## Bounded Z3 checks

Rank 0 sends to rank 1 on slot 0 for generations 0 and 1. Ticks range from 0 to
23; a value of -1 marks a missing event or padding. SAT means a concrete
violation exists. UNSAT rules out the violation within this scenario's constraints.

| Scenario | Missing signal | Early reuse | Split refusal | Token mismatch |
| --- | --- | --- | --- | --- |
| `synchronized` | UNSAT | UNSAT | UNSAT | UNSAT |
| `coordinated_refusal` | UNSAT | UNSAT | UNSAT | UNSAT |
| `DEEPEP_MISSING_SIGNAL` | SAT | UNSAT | UNSAT | UNSAT |
| `DEEPEP_EARLY_SLOT_REUSE` | UNSAT | SAT | UNSAT | UNSAT |
| `DEEPEP_SPLIT_BRAIN_CAPACITY_REFUSAL` | UNSAT | UNSAT | SAT | UNSAT |
| `DEEPEP_TOKEN_CONSERVATION_MISMATCH` | UNSAT | UNSAT | UNSAT | SAT |

Concrete event times and handle indices are in the [JSON audit](deepep_transport_audit.json).
The generation-0 batch routes one weighted token to two experts and includes padding.
Generation 1 has no valid tokens. The token mutation duplicates one inverse handle
entry and drops the other without changing the count.

## Scope

The model targets DeepEP revision `af9a040` and NCCL `2.31.2` as API references.
An acquire must match the signal for this payload and generation. An attached GIN
signal covers its put; the model does not assume that it covers unrelated puts.
A local put flush only establishes local consumption, not remote completion
([NCCL 2.31.2 GIN API](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2312/user-guide/docs/api/device_gin.html)).

The Lean transport assumes that each backend implements the modeled ordering edge
and delivers each valid wire entry once. The collective assumes a known roster and
a completed pre-dispatch vote. Neither proof establishes process-failure tolerance,
backend progress, PTX scope/proxy correctness, or behavior on physical GPUs.
