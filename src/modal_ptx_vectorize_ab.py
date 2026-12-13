"""Compile original and vectorized Triton kernels on Modal CPUs."""

import re
import runpy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import modal

from halo_verifier.proof_guided_opt import (
    DUMPS,
    KERNELS,
    ROW_WIDTH,
    TARGETS,
    TILES,
    VECTOR_ELEMENTS,
    certify_tiles,
    prove_rmsnorm_alignment,
    prove_write_equivalence,
    write_report,
)
from modal_ptx_dump import SELECTIONS, TRITON_VERSION, extract

app = modal.App("cpu-ptx-vectorize-ab")
image = modal.Image.debian_slim(python_version="3.12").pip_install(
    f"triton=={TRITON_VERSION}"
)


def vectorize(original):
    spec = {**original, "constants": dict(original["constants"])}
    # Triton encodes the aligned-pointer specialization as tt.divisibility in bytes.
    spec["attrs"] = {
        (i,): [["tt.divisibility", 16]]
        for i, dtype in enumerate(spec["signature"].values())
        if dtype == "*bf16"
    }
    source = spec["source"]
    if spec["kernel"] == KERNELS[0]:
        header, body = source.split("    pid = ", 1)
        original_fast, original_tail = body.split("    else:\n", 1)
        lhs, _ = original_fast.split("    offs = ", 1)
        _, masked = original_tail.split("        mask = offs < n_i64\n", 1)
        fast = "    " + masked.removeprefix("        ").replace("\n        ", "\n    ")
        tail = re.sub(r"\b(offs|mask|x|r)\b(?![=])", r"tail_\1", masked)
        source = (
            header
            + "    pid = "
            + lhs
            + f"    bulk = tl.multiple_of(n_i64 - n_i64 % {VECTOR_ELEMENTS}, {VECTOR_ELEMENTS})\n"
            + "    offs = tl.multiple_of(base, BLOCK_SIZE) + "
            "tl.max_contiguous(tl.arange(0, BLOCK_SIZE), BLOCK_SIZE).to(tl.int64)\n"
            "    mask = offs < bulk\n"
            + fast
            + "    if (bulk < n_i64) & (base <= bulk) & (bulk < base + BLOCK_SIZE):\n"
            + f"        tail_offs = bulk + tl.arange(0, {VECTOR_ELEMENTS}).to(tl.int64)\n"
            "        tail_mask = tail_offs < n_i64\n" + tail
        )
    else:
        if (
            spec["constants"]["D"] != ROW_WIDTH
            or spec["constants"]["BLOCK_N"] != ROW_WIDTH
        ):
            raise ValueError("RMSNorm vectorization requires D == BLOCK_N == 1024")
        source = (
            source.replace(
                "ROWS: tl.constexpr):", "ROWS: tl.constexpr, inv_D: tl.constexpr):"
            )
            .replace(
                "tl.arange(0, BLOCK_N)",
                "tl.max_contiguous(tl.arange(0, BLOCK_N), BLOCK_N)",
            )
            .replace("rows[:, None] * D", "tl.multiple_of(rows * D, D)[:, None]")
            .replace("axis=1) / D", "axis=1) * inv_D")
        )
        spec["constants"]["inv_D"] = 1.0 / spec["constants"]["D"]
    spec["source"] = source
    return spec


@app.function(
    image=image, gpu=None, cpu=4, timeout=180, serialized=True, include_source=False
)
def compile_ab(jobs):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    output = []
    with TemporaryDirectory() as directory:
        for target, variant, spec in jobs:
            arch = int(target[3:-1])
            kernel = spec["kernel"]
            path = Path(directory) / f"{target}__{kernel}__{variant}.py"
            path.write_text(spec["source"])
            fn = runpy.run_path(str(path))[kernel]
            compiled = triton.compile(
                ASTSource(
                    fn, spec["signature"], spec["constants"], attrs=spec.get("attrs")
                ),
                target=GPUTarget("cuda", arch, 32),
                options={
                    "num_warps": spec["num_warps"],
                    "num_stages": spec["num_stages"],
                },
            )
            ptx = compiled.asm["ptx"]
            if not re.search(rf"^\.target\s+{target}\b", ptx, re.MULTILINE):
                raise ValueError(f"{kernel} {variant}: compiler did not emit {target}")
            output.append((path.with_suffix(".ptx").name, ptx))
    return triton.__version__, output


@app.local_entrypoint()
def main():
    originals = {s.kernel: extract(s) for s in SELECTIONS if s.kernel in KERNELS}
    jobs, autotune = [], []
    for target in TARGETS.values():
        for kernel in KERNELS:
            receipt = certify_tiles(target, kernel)
            approved = {
                (cfg["BLOCK_N"], cfg["num_warps"], cfg["num_stages"])
                for entry in receipt["certified_configs"]
                if entry["applicable"]
                for cfg in [entry["config"]]
            }
            if not approved:
                raise SystemExit(f"No certified tile for {target}/{kernel}")
            tile = next(candidate for candidate in TILES if candidate in approved)
            block, warps, stages = tile
            autotune.append({"kernel": kernel, "selected": tile, "receipt": receipt})
            before = {**originals[kernel], "num_stages": TILES[0][2]}
            after = vectorize(before)
            after["constants"]["BLOCK_SIZE" if kernel == KERNELS[0] else "BLOCK_N"] = (
                block
            )
            after.update(num_warps=warps, num_stages=stages)
            jobs.extend(((target, "before", before), (target, "after", after)))

    proofs = []
    for block in sorted(
        {entry["selected"][0] for entry in autotune if entry["kernel"] == KERNELS[0]}
    ):
        valid = [
            prove_write_equivalence(block, n_elements=n) for n in (None, 1, 7, 15, 1031)
        ]
        mutant = prove_write_equivalence(block, n_elements=1031, broken_tail_mask=True)
        if (
            any(proof["status"] != "unsat" for proof in valid)
            or mutant["status"] != "sat"
        ):
            raise SystemExit("Address-equivalence gate failed")
        proofs.extend([*valid, mutant])

    rmsnorm_proof = prove_rmsnorm_alignment()
    if rmsnorm_proof["status"] != "unsat":
        raise SystemExit("RMSNorm address-equivalence gate failed")
    version, artifacts = compile_ab.remote(jobs)
    expected = {
        f"{target}__{spec['kernel']}__{variant}.ptx" for target, variant, spec in jobs
    }
    if len(artifacts) != len(expected) or {name for name, _ in artifacts} != expected:
        raise SystemExit("Compiler returned an incomplete PTX manifest")
    DUMPS.mkdir(parents=True, exist_ok=True)
    for name, ptx in artifacts:
        (DUMPS / name).write_text(ptx)

    compilation = {
        "triton_version": version,
        "modal": {"gpu": None, "cpu": 4, "timeout": 180},
        "specializations": [
            {
                "target": target,
                "variant": variant,
                **{
                    key: value
                    for key, value in spec.items()
                    if key not in {"source", "track", "attrs"}
                },
                "source_sha256": sha256(spec["source"].encode()).hexdigest(),
                "aligned_bf16_args": [
                    name
                    for i, name in enumerate(spec["signature"])
                    if (i,) in spec.get("attrs", {})
                ],
            }
            for target, variant, spec in jobs
        ],
    }
    if not write_report(compilation, autotune, proofs, rmsnorm_proof):
        raise SystemExit("PTX gate failed; see proof_guided_opt_report.md")
    print(f"Compiled and audited {len(artifacts)} PTX files on Modal CPUs.")
