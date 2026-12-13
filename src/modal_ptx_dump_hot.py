"""Compile selected Triton ASTs to SM90 PTX without a CUDA device.

Run from the repository root: PYTHONPATH=src .venv/bin/modal run src/modal_ptx_dump_hot.py
"""

import re
import runpy
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import modal

from modal_ptx_dump import REPORTS, TARGET, TRACKS, Selection, extract, image

OUTPUT = REPORTS / "ptx_dumps_hot" / "sm90"
TANH = "from triton.language.extra.libdevice import tanh as _tl_tanh"
SELECTIONS = (
    Selection(
        TRACKS[0],
        "gemma4_ops",
        "_post_attn_fork_norm_fwd_kernel",
        "forked_norm",
        "*bf16 " * 10 + "*fp32 *fp32 i32 i32 fp32 fp32 fp32",
        {"SAVE_RSTD": True, "DIM_ALIGNED": True, "BLOCK_D": 1024},
    ),
    Selection(
        TRACKS[1],
        "muse_ops",
        "_centered_rms_norm_fwd_kernel",
        "residual_centered_norm",
        "*bf16 *bf16 *bf16 *bf16 *fp32 i32 i32 fp32",
        {"ADD_IN_WEIGHT_DTYPE": True, "HAS_RESIDUAL": True, "BLOCK_H": 1024},
    ),
    Selection(
        TRACKS[2],
        "inkling2_norms_gates",
        "_message_gate_mix_rmsnorm_single_pass_fwd_kernel",
        "gated_mix_norm",
        "*bf16 " * 6 + "*fp32 " + "i32 " * 5 + "fp32",
        {"BLOCK_H": 1024},
        imports=TANH,
    ),
    Selection(
        TRACKS[2],
        "inkling2_swiglu",
        "_softcapped_swiglu_fwd_kernel",
        "softcapped_swiglu",
        "*bf16 *bf16 *bf16 " + "i32 " * 4 + "fp32 " * 4,
        {"BLOCK_M": 256, "ROWS": 4},
        imports=TANH,
    ),
    Selection(
        TRACKS[0],
        "fused_grad_norm",
        "_fused_grad_norm_sq_kernel",
        "gradient_norm_sq",
        "*bf16 *i64 *fp32 i32",
        {
            "TABLE_SIZE": 64,
            "NUM_HALVINGS": 6,
            "BLOCKS_PER_PROGRAM": 4,
            "BLOCK_SIZE": 1024,
            "VEC_ALIGNED": True,
            "ALIGN_ELEMS": 8,
        },
    ),
    Selection(
        TRACKS[3],
        "gptoss_rope",
        "_gptoss_half_rope_qk_kernel",
        "half_rope_qk_backward",
        "*bf16 *bf16 *fp32 *fp32 *bf16 *bf16 " + "i32 " * 12,
        {"BACKWARD": True, "BLOCK_HALF_D": 64, "ROWS": 16},
    ),
    Selection(
        TRACKS[4],
        "packed_lora",
        "_multi_branch_masked_scale_add_1bit_kernel",
        "packed_mask_scale_add",
        "*bf16 *bf16 *u8 i32 i32 " + "fp32 " * 4,
        {"N_BRANCHES": 3, "NUMEL_DIV8": True, "BLOCK_LANES": 128},
    ),
    Selection(
        TRACKS[5],
        "mamba2_ssd",
        "_ssd_state_passing_fwd_kernel",
        "chunk_state_passing",
        "*fp32 *fp32 *i32 *bf16 i32 i32",
        {"H": 32, "L": 64, "PN": 4096, "BLOCK_PN": 128, "HAS_SEQ_IDX": True},
        helpers=("_safe_exp",),
    ),
)

app = modal.App("cpu-ptx-dump-hot")


@app.function(
    image=image, gpu=None, cpu=4, timeout=180, serialized=True, include_source=False
)
def compile_sm90(kernels):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    started = perf_counter()
    results = {}
    failures = {}
    with TemporaryDirectory() as temp:
        for spec in kernels:
            name = spec["kernel"]
            try:
                source = Path(temp) / f"{name}.py"
                source.write_text(spec["source"], encoding="utf-8")
                kernel = runpy.run_path(str(source))[name]
                compiled = triton.compile(
                    ASTSource(kernel, spec["signature"], spec["constants"]),
                    target=GPUTarget("cuda", 90, 32),
                    options={"num_warps": spec["num_warps"]},
                )
                ptx = compiled.asm["ptx"]
                target = TARGET.search(ptx)
                if (
                    not target
                    or target[1] != "90"
                    or not re.search(rf"\.entry\s+{re.escape(name)}\s*\(", ptx)
                ):
                    raise ValueError("Compiler did not emit the expected SM90 entry")
                results[name] = ptx.replace(f'"{source}"', f'"{name}.py"')
            except Exception as exc:  # noqa: BLE001 - retain other compilations.
                failures[name] = f"{type(exc).__name__}: {exc}"
    return triton.__version__, perf_counter() - started, results, failures


@app.local_entrypoint()
def main():
    from halo_verifier.ptx_perf_scanner import write_leaderboard

    specs = []
    failures = {}
    for selection in SELECTIONS:
        try:
            specs.append(extract(selection))
        except (OSError, KeyError, ValueError, SyntaxError) as exc:
            failures[selection.kernel] = f"Extraction failed: {type(exc).__name__}"

    version, elapsed, results, compile_failures = compile_sm90.remote(specs)
    failures.update(compile_failures)
    for name, error in failures.items():
        print(f"{name}: {error}")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for name, ptx in results.items():
        (OUTPUT / f"{name}.ptx").write_text(ptx, encoding="utf-8")
    print(f"Triton {version} compiled {len(results)} SM90 kernels in {elapsed:.2f} s.")

    report = write_leaderboard(REPORTS)
    print(
        f"Ranked {len(report['leaderboard'])} entries from {len(report['files'])} PTX files."
    )
    if len(results) < 6:
        raise SystemExit("Fewer than six new kernels compiled.")
