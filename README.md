# Halo PTX Verifier

Halo checks GPU training kernels and distributed MoE collectives with Lean 4 and Z3. The Python CLI can also screen a proposed configuration against a hardware profile and issue a tamper-evident receipt without running a GPU.

## Quick start

From the repository root, in a Python 3.10+ virtual environment:

```bash
pip install -r requirements.txt && pip install -e .
halo-verifier certify-config examples/h200_lora.json --hw h200 --out /tmp/receipt.json
halo-verifier verify-receipt /tmp/receipt.json
```

The [H200 LoRA example](examples/h200_lora.json) assumes a 2× local speedup for half the step and 64 GiB of baseline VRAM. Expect `"verdict": "ADMIT"` and `"valid": true`. This checks the supplied model, not measured performance. No PTX file is supplied, so `"ptx_verified": false` is expected.

## Standalone verification

With Lean 4.34.0 and Lake available, build both suites, run the live trust audit, and run the Python tests:

```bash
(cd lean_certs && LEAN_NUM_THREADS=1 lake build)
(cd deepep_lean && LEAN_NUM_THREADS=1 lake build)
python3 native_trust_audit.py --no-vendor --fail-on-bv-decide
pytest -q
```

There are **463 live-audited Lean theorem declarations across two standalone suites**, including generated declarations such as constructor injectivity lemmas. Neither suite requires Mathlib.

- [`lean_certs/`](lean_certs/) (404) covers BF16 packing, GEMM bounds, swizzles, synchronization, softmax, roundoff, MoE routing, taped autograd and cost-based admission.
- [`deepep_lean/`](deepep_lean/) (59) covers collective consensus and refusal, transport ordering and token conservation.

The proofs hold over the specified models. For example, the swizzle proof models XOR addressing, and the contraction witness uses integer rounding and scale-four truncation. They do not establish full TMA hardware behavior or IEEE/PTX `fma.rn` semantics.

The [trust audit](native_trust_audit.py) checks for `sorry`, `native_decide`, `bv_decide`, custom axioms, specification import violations and vacuous hypotheses. Optional integration tests skip when TensorLean or external Halo worktrees are unavailable. The layout replay tests use a sibling `../halo_wt/` archive.

### Offline registry

Check the 24 bundled PTX entries against the [registry audit](reports/pckr_audit.md) and the original 404-declaration Halo receipt:

```bash
python3 -m halo_verifier.pckr verify --root 51ceb2ac194d5d95892846aa99dcafb1f82ba83a83e0dd11d70a2eba63094017 \
  --lean-receipt reports/lean_certificates.json reports/pckr_bundle
```

This verifies hashes and receipt links, not the correctness of every kernel. It does not rerun Lean or Z3.

## Optional competition infrastructure

[`scripts/modal_halo_runner.py`](scripts/modal_halo_runner.py) runs a competition script on 1, 2 or 8 H200 GPUs. It is **not a standalone reproduction command**. It requires the optional `modal` package, a configured Modal account and a prepopulated `/runs` volume with the script and inputs. The default `/runs/verify_h200.sh` is not included; pass `--script` for another mounted path. Check the printed remote `returncode`: a nonzero script result does not set the local exit status.

## Attribution and license

- Qiang et al., [*TensorLean: Formal Verification of Production GPU Kernels*](https://arxiv.org/abs/2612.05654) (arXiv:2612.05654), provide the optional upstream frontend used by [`deep_lean/`](deep_lean/). It is separate from the two standalone suites.
- Abbott & Zardini, [*Grab, Drop, Glue: Formalizing Deep Learning's Data Flows*](https://arxiv.org/abs/2612.04311) (arXiv:2612.04311), provide the taped-category algebra underlying the [autograd schedule checks](src/halo_verifier/taped_flow.py).
- [`src/read_lean.py`](src/read_lean.py) adapts Google DeepMind's `formal-papers` Lean source readers. [`lean_certs/AntiVacuity.lean`](lean_certs/AntiVacuity.lean) adapts its PaperLib `StructurePropField` and `UnusedPropHyp` linters. Both retain their Apache-2.0 adaptation notices.

Licensed under [Apache-2.0](LICENSE).
