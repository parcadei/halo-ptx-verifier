# Proof-carrying kernel registry audit

- Root SHA-256: `51ceb2ac194d5d95892846aa99dcafb1f82ba83a83e0dd11d70a2eba63094017`
- Verified rows: 24 (eight per architecture)
- Verification time: 5.022 ms
- PTX audit results: FINDINGS: 3, PASS: 21
- Rows covered by the concrete proof witness: 3

Verification checks the artifact bytes and their receipt links. It does not rerun
Z3 or Lean. The pure-kernel certificate receipt applies to its theorem suite,
not to every compiled entry. The bundle omits the certificate's track labels
and commits to the exact original receipt; pass `--lean-receipt` to check the
original bytes as well. The audit build checked both.
