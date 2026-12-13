# Cross-SM PTX translation audit

All 24 raw SHA-256 digests match the ProofCore and compiler inventories.
Only the checked PTX version and target values were normalized. Everything else
matches byte for byte within each triad.

TensorLean parsed and lifted the originals. The 16 direct checks compare quoted
constructor data, including ABI and instruction sites. Eight SM100-to-SM103
relations follow by transitivity through SM90.

| Entry | SM90 to SM100 | SM90 to SM103 | SM100 to SM103 |
| --- | --- | --- | --- |
| masked_softmax_backward | Direct | Direct | Composed via SM90 |
| softcap_cross_entropy | Direct | Direct | Composed via SM90 |
| moe_gather_reduce | Direct | Direct | Composed via SM90 |
| fused_add_rmsnorm | Direct | Direct | Composed via SM90 |
| half_rope_qk | Direct | Direct | Composed via SM90 |
| zero_centered_rmsnorm | Direct | Direct | Composed via SM90 |
| fused_relu2 | Direct | Direct | Composed via SM90 |
| moe_route_histogram | Direct | Direct | Composed via SM90 |

## ReLU² first full-tile store

The audited store is unpredicated at pid 0, lane 0. The miter checks store
enablement, modeled definedness, the address itself, and all 16 output
bits. The domain includes both signed zeros and BF16 normals with unbiased
exponents from -63 through 63. Multiply and conversion both use IEEE RNE.

- Swapped selp arms with an explicit not.pred: **UNSAT**.
- Missing zero clamp: **SAT** at input 0xb035; original 0x0000, mutant 0x2100.

## Lean replay

- CrossSmEquiv.relu_sm100_eq_sm103: no axioms.
- CrossSmEquiv.relu_sm90_eq_sm100: no axioms.
- CrossSmEquiv.relu_sm90_eq_sm103: no axioms.
- CrossSmEquiv.scta_step_bisim_of_eq: propext, Classical.choice, Quot.sound.
- CrossSmEquiv.scta_terminal_trace_iff_of_eq: propext, Classical.choice, Quot.sound.
- CrossSmEquiv.selp_neg_equiv: no axioms.

The model uses one common launch, register binding and memory. The replay
does not establish GPU target legality, deadlock freedom, or equivalence of
arbitrary different bodies. The store control does not cover the tail tile.
