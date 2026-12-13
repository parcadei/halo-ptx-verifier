# Halo PTX Verifier

A GPU kernel can pass every unit test on three hand-picked tensor shapes and still corrupt training on an H200 cluster. Those three shapes rarely trigger an `int32` pointer wrap at 2 GiB, an unmasked `tl.load` pulling `NaN` into a reduction, a 1-ULP `fma.rn` rounding flip in a fused epilogue, or a register spill that makes an "optimization" 25% slower on real silicon.

Halo PTX Verifier catches those failures before a kernel ever touches a GPU. It pairs two standalone, Zero-Mathlib **Lean 4.34** proof suites with a **Z3 SMT** bit-blasting and pre-GPU admission engine, then seals the result behind a live trust audit and tamper-evident receipts.

---

## 1. What a GPU Kernel Can Silently Get Wrong

Most kernel bugs do not crash on a small smoke test; instead, they hide in edge shapes, bit-level rounding, or hardware resource cliffs. Halo targets four failure classes that slip past standard unit tests:

- **1-ULP `fma.rn` and BF16 packing flips:** Fusing a multiply-add or truncating FP32 accumulators to BF16 can shift the least-significant bit on specific mantissa boundaries, silently breaking numerical equivalence or round-to-nearest-even (`rn`) invariants.
- **Missing `other=` on masked `tl.load`:** When a Triton block extends past the end of a row and omits an explicit `other=0.0` fallback, out-of-bounds lanes load uninitialized memory or `NaN` directly into a subsequent softmax or RMSNorm reduction.
- **`int32` pointer offset wraparound:** Stride arithmetic that looks harmless at sequence length `4096` can overflow signed 32-bit offsets on larger batches or hidden dimensions, aliasing writes onto live tensor data.
- **Launch races and pre-GPU performance cliffs:** Submitting a producer and consumer on separate CUDA streams without an event wait creates a silent data race, while shipping an unfused FP8 cast or an under-tiled 128-row Pingpong epilogue onto an H200 can lose 15–26% throughput before a single step finishes.

Because each of these failures lives in either an infinite family of shapes or a specific machine-level bit pattern, testing a handful of inputs cannot rule them out.

---

## 2. The Two-Engine Architecture

No single verification tool handles both universal mathematical laws and concrete GPU assembly well. Proving that a swizzle bijection holds for *all* tile indices or that an MoE collective conserves tokens for *any* routing table requires a theorem prover; checking whether a specific PTX instruction sequence, Triton mask, or H200 hardware configuration admits a counterexample requires an automated solver. Halo splits the work across two engines:

```mermaid
flowchart LR
    K["PTX / Triton Kernel & Config JSON"] --> Z3["Z3 SMT Engine (src/halo_verifier/)"]
    S["Math & Protocol Specs (Zero-Mathlib)"] --> L4["Lean 4.34 Suites (lean_certs/ & deepep_lean/)"]
    L4 --> TA["Live Trust Audit (native_trust_audit.py, 7/7 gates)"]
    Z3 --> RC["Tamper-Evident Receipt (halo-verifier)"]
    TA --> RC
```

*Boundary of the diagram:* the two engines verify the **specified mathematical models, PTX/Triton checks, and hardware cost profiles**, not physical silicon microarchitecture (see [Scope and Limits](#6-scope-and-limits)).

- **Engine 1 — Zero-Mathlib Lean 4.34 (`lean_certs/` and `deepep_lean/`):** Proves universal invariants once over clean, self-contained specifications with zero Mathlib dependency. [`lean_certs/`](lean_certs/) (404 live-audited declarations) covers BF16 packing, GEMM bounds, XOR swizzle bijections, PTX `mbarrier` synchronization, online softmax guards, tree roundoff, MoE routing, taped autograd, and cost-based admission. [`deepep_lean/`](deepep_lean/) (59 live-audited declarations) covers distributed MoE collective consensus, refusal safety, transport ordering, and token conservation.
- **Engine 2 — Z3 SMT (`src/halo_verifier/`):** Bit-blasts concrete PTX and Triton checks ([`ptx_checker.py`](src/halo_verifier/ptx_checker.py), [`triton_checker.py`](src/halo_verifier/triton_checker.py), [`ptx_relational.py`](src/halo_verifier/ptx_relational.py)), validates launch-stream ordering and workspace aliasing ([`fp_and_pipeline.py`](src/halo_verifier/fp_and_pipeline.py)), checks taped autograd schedules ([`taped_flow.py`](src/halo_verifier/taped_flow.py)), and screens proposed H200 configurations against pipe, L2 reuse, regime, and Pareto gates ([`cost_refinement.py`](src/halo_verifier/cost_refinement.py)) before issuing a verifiable JSON receipt ([`receipt_v1.py`](src/halo_verifier/receipt_v1.py)).

---

## 3. How We Know the Proofs Are Not Faked

A green `lake build` alone is not enough to trust a Lean repository. A file can compile cleanly while hiding an unfinished `sorry`, delegating trust to an unverified external oracle via `native_decide` or `bv_decide`, declaring a custom `axiom`, or proving a theorem whose hypotheses contradict each other (**vacuity**).

To close those loopholes, [`native_trust_audit.py`](native_trust_audit.py) inspects both standalone suites live against **7/7 trust gates**:

1. **`own_zero_hard_escapes`** — `0` occurrences of `sorry`, `native_decide`, `bv_decide` (with `--fail-on-bv-decide`), or custom `axiom` declarations in own Lean directories.
2. **`spec_layer_dag_and_zero_mathlib`** — enforces the specification import firewall (`FrozenSpecs` / `HaloSpec` / `DeepEPSpec`) and verifies zero Mathlib imports.
3. **`live_all_suites_standard_axioms_only`** — queries the live Lean environment across all **463** theorem declarations to confirm only standard Lean axioms are used.
4. **`live_zero_structure_prop_field_violations`** — anti-vacuity linter confirming no `Prop` fields sneak unsatisfiable assumptions into specification structures.
5. **`live_zero_unexpected_unused_prop_hyps`** — anti-vacuity linter confirming theorems do not carry dead or contradictory `Prop` hypotheses.
6. **`live_fuel_kernelize_standard_axioms_only`** — verifies the fuel-bounded kernelization theorems depend solely on standard axioms.
7. **`live_bf16_zero_native_axioms`** — confirms BF16 bit-level proofs use zero native/compiler-trusted axioms.

---

## 4. Concrete Bugs Caught Before Silicon & Component Inventory

### Examples of Pre-Silicon Failures Caught

| Layer | Failure Mode | How Halo Catches It | Evidence in Repo |
| :--- | :--- | :--- | :--- |
| **Triton / PTX** | Missing `other=` on masked `tl.load`, `int32` offset wrap, BF16 / `fma.rn` mismatch | Z3 bit-vector counterexample witness before launch | [`src/halo_verifier/triton_checker.py`](src/halo_verifier/triton_checker.py), [`src/halo_verifier/ptx_checker.py`](src/halo_verifier/ptx_checker.py) |
| **Launch Pipeline** | Cross-stream launch without event wait; aliased workspace clobber | Z3 schedule witness (e.g., `produced_at=2, read_at=1`; clobber at `byte=4224`) | [`reports/fp_pipeline_audit.md`](reports/fp_pipeline_audit.md) |
| **H200 Pre-GPU Gates** | Unfused rowwise FP8 (`-15.4%` to `-26.4%`), on-chip Toeplitz bias (`2.6–2.8×` slower), under-tiled Pingpong EVT at `T=4096` (`-3.3%`) | Z3 pre-GPU cost-refinement gates reject before GPU allocation while admitting fused fast-accum FP8 (`+32.3%` over unfused) | [`reports/cost_refinement_audit.md`](reports/cost_refinement_audit.md) |
| **Distributed MoE** | Collective split-brain, transport reordering, token drop/duplication | Lean 4.34 protocol theorems + Z3 transport refinement checks | [`deepep_lean/`](deepep_lean/), [`reports/deepep_transport_audit.md`](reports/deepep_transport_audit.md) |

### Verified Component Inventory

| Component | Path | Role |
| :--- | :--- | :--- |
| **Halo Lean 4.34 Suite** | [`lean_certs/`](lean_certs/) | 404 live-audited declarations (Zero-Mathlib): BF16, GEMM bounds, swizzles, `mbarrier`, softmax, roundoff, MoE routing, taped autograd, cost refinement |
| **DeepEP Lean 4.34 Suite** | [`deepep_lean/`](deepep_lean/) | 59 live-audited declarations (Zero-Mathlib): collective agreement, refusal safety, transport refinement, token conservation |
| **Live Trust & Anti-Vacuity Audit** | [`native_trust_audit.py`](native_trust_audit.py), [`lean_certs/AntiVacuity.lean`](lean_certs/AntiVacuity.lean) | 7/7 live trust gates across both standalone Lean suites |
| **Z3 PTX & Triton Verifiers** | [`src/halo_verifier/ptx_checker.py`](src/halo_verifier/ptx_checker.py), [`src/halo_verifier/triton_checker.py`](src/halo_verifier/triton_checker.py), [`src/halo_verifier/ptx_relational.py`](src/halo_verifier/ptx_relational.py) | Concrete PTX/Triton bit-blasting and relational equivalence checks |
| **Pre-GPU Cost Refinement & CLI** | [`src/halo_verifier/cost_refinement.py`](src/halo_verifier/cost_refinement.py), [`src/halo_verifier/cli.py`](src/halo_verifier/cli.py), [`src/halo_verifier/receipt_v1.py`](src/halo_verifier/receipt_v1.py) | Hardware-profile screening (`H200_SXM`, etc.), Z3 CEGAR observer refinement, tamper-evident receipts |
| **Taped Autograd & FP Pipeline** | [`src/halo_verifier/taped_flow.py`](src/halo_verifier/taped_flow.py), [`src/halo_verifier/fp_and_pipeline.py`](src/halo_verifier/fp_and_pipeline.py) | Taped-category autograd schedule checks, tree vs. linear roundoff bounds, stream/workspace contracts |
| **Offline PTX Registry (PCKR)** | [`src/halo_verifier/pckr.py`](src/halo_verifier/pckr.py), [`reports/pckr_audit.md`](reports/pckr_audit.md) | Merkle-root hash and Lean-receipt link verification for 24 bundled PTX entries |
| **Optional TensorLean Bridge** | [`deep_lean/`](deep_lean/) | Optional bridge to the upstream TensorLean frontend (separate from the two standalone suites) |
| **Optional Modal H200 Runner** | [`scripts/modal_halo_runner.py`](scripts/modal_halo_runner.py) | Optional cloud runner for external H200 scripts (not a standalone reproduction command) |

---

## 5. Quickstart

### Install and Certify a Hardware Config (No GPU Required)

From the repository root, in a Python 3.10+ virtual environment:

```bash
pip install -r requirements.txt && pip install -e .
halo-verifier certify-config examples/h200_lora.json --hw h200 --out /tmp/receipt.json
halo-verifier verify-receipt /tmp/receipt.json
```

The [H200 LoRA example](examples/h200_lora.json) models a 2× local speedup over half the step with 64 GiB of baseline VRAM. Expect `"verdict": "ADMIT"` and `"valid": true`. Because this command screens the supplied configuration model rather than running a GPU—and supplies no PTX file—`"ptx_verified": false` is expected.

### Full Standalone Verification (Lean 4.34.0 + Trust Audit + Pytest)

With Lean `4.34.0` and `lake` installed, build both Zero-Mathlib suites, run all 7 live trust gates, and run the Python test suite:

```bash
(cd lean_certs && LEAN_NUM_THREADS=1 lake build)
(cd deepep_lean && LEAN_NUM_THREADS=1 lake build)
python3 native_trust_audit.py --no-vendor --fail-on-bv-decide
pytest -q
```

### Offline PTX Registry Verification

Verify the 24 bundled PTX entries against the [registry audit](reports/pckr_audit.md) and the original 404-declaration Halo receipt:

```bash
python3 -m halo_verifier.pckr verify --root 51ceb2ac194d5d95892846aa99dcafb1f82ba83a83e0dd11d70a2eba63094017 \
  --lean-receipt reports/lean_certificates.json reports/pckr_bundle
```

This command checks SHA-256 Merkle hashes and receipt links; it does not rerun Lean or Z3 and does not by itself prove the correctness of every bundled kernel.

---

## 6. Scope and Limits

Formal verification is only as strong as the boundary between its model and the machine. Keep these exact boundaries in mind:

- **Proofs hold over specified models:** For example, the swizzle proof models XOR addressing, and the contraction witness uses integer rounding with scale-four truncation. These theorems do **not** establish full TMA hardware behavior or full IEEE-754 / PTX `fma.rn` silicon semantics.
- **Verified counts:** The standalone repository contains **463 live-audited Lean theorem declarations** across [`lean_certs/`](lean_certs/) (**404**) and [`deepep_lean/`](deepep_lean/) (**59**), including compiler-generated declarations such as constructor injectivity lemmas. On the Python/Z3 side, [`tests/test_cost_refinement.py`](tests/test_cost_refinement.py) checks **21/21 matched Z3 admission backtest verdicts** (including the 10-case H200 retrospective gate benchmark in [`reports/cost_refinement_audit.md`](reports/cost_refinement_audit.md)).
- **Optional test skips:** Integration tests skip cleanly when optional external dependencies (such as TensorLean or a sibling `../halo_wt/` archive used by layout replay tests) are not present.

### Optional TensorLean Bridge (`deep_lean/`)

[`deep_lean/`](deep_lean/) integrates with the optional upstream TensorLean frontend from Qiang et al. ([`arXiv:2612.05654`](https://arxiv.org/abs/2612.05654)). It is separate from the two standalone Zero-Mathlib suites (`lean_certs/` and `deepep_lean/`), which build and pass `native_trust_audit.py` with no external Lean dependencies.

### Optional Cloud Runner (`scripts/modal_halo_runner.py`)

[`scripts/modal_halo_runner.py`](scripts/modal_halo_runner.py) runs an external script on 1, 2, or 8 H200 GPUs on Modal. It is **not a standalone reproduction command**: it requires the optional `modal` package, a configured Modal account, and a prepopulated `/runs` volume containing the script and inputs. The default `/runs/verify_h200.sh` is not bundled in this repository; pass `--script` for another mounted path, and inspect the printed remote `returncode` directly because a nonzero remote exit does not set the local exit status.

---

## Attribution and License

- Qiang et al., [*TensorLean: Formal Verification of Production GPU Kernels*](https://arxiv.org/abs/2612.05654) (`arXiv:2612.05654`), provide the optional upstream frontend used by [`deep_lean/`](deep_lean/).
- Abbott & Zardini, [*Grab, Drop, Glue: Formalizing Deep Learning's Data Flows*](https://arxiv.org/abs/2612.04311) (`arXiv:2612.04311`), provide the taped-category algebra underlying the [autograd schedule checks](src/halo_verifier/taped_flow.py).
- [`src/read_lean.py`](src/read_lean.py) adapts Google DeepMind's `formal-papers` Lean source readers, and [`lean_certs/AntiVacuity.lean`](lean_certs/AntiVacuity.lean) adapts its PaperLib `StructurePropField` and `UnusedPropHyp` linters. Both files retain their Apache-2.0 adaptation notices.

Licensed under [Apache-2.0](LICENSE).
