"""Compile worktree Triton kernels on Modal CPUs, then audit the PTX locally."""

import ast
import json
import re
import runpy
from dataclasses import asdict, dataclass
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import modal

ROOT = Path(__file__).resolve().parents[1]
WORKTREES = ROOT.parent / "halo_wt"
REPORTS = ROOT / "reports"
DUMPS = REPORTS / "ptx_dumps"
ARCHES = (90, 100, 103)
TRITON_VERSION = "3.6.0"
TARGET = re.compile(r"^\.target\s+sm_(\d+)([af]?)\b", re.MULTILINE)
app = modal.App("cpu-ptx-dump")
image = modal.Image.debian_slim(python_version="3.12").pip_install(
    f"triton=={TRITON_VERSION}"
)


@dataclass(frozen=True)
class Selection:
    worktree: str
    module: str
    symbol: str
    kernel: str
    types: str
    constants: dict
    helpers: tuple[str, ...] = ()
    imports: str = ""
    warps: int = 4


# These worktree selectors stay local; output names use neutral track IDs.
TRACKS = (
    "opt-gemma",
    "opt-meta",
    "opt-inkling",
    "opt-gpt-oss",
    "opt-hf",
    "opt-nemotron",
)
SELECTIONS = (
    Selection(
        TRACKS[0],
        "masked_softmax",
        "_softmax_backward_kernel",
        "masked_softmax_backward",
        "*fp32 *u8 *fp32 *fp32 *fp32 *bf16 *bf16 i32 i32 i32 fp32",
        {"BLOCK_KEYS": 512},
    ),
    Selection(
        TRACKS[1],
        "softcap_cross_entropy",
        "_chunk_softcap_ce_kernel",
        "softcap_cross_entropy",
        "*bf16 *i64 *fp32 *i32 *i32 i32 i32 i32 fp32 fp32 fp32 i32",
        {"HAS_SCALE": True, "HAS_SOFTCAP": True, "WRITE_GRAD": True, "BLOCK_V": 2048},
        imports="from triton.language.extra.libdevice import tanh as tl_tanh",
        warps=8,
    ),
    Selection(
        TRACKS[2],
        "moe_permute",
        "_gather_reduce_kernel",
        "moe_gather_reduce",
        "*bf16 *fp32 *i64 *bf16 i32 i32",
        {"TOP_K": 4, "HAS_WEIGHT": True, "BLOCK_H": 1024},
    ),
    Selection(
        TRACKS[3],
        "fused_add_rmsnorm",
        "_fused_add_rmsnorm_fwd_kernel",
        "fused_add_rmsnorm",
        "*bf16 *bf16 *bf16 *bf16 *bf16 *fp32 i32 fp32",
        {"D": 1024, "BLOCK_N": 1024, "ROWS": 2},
    ),
    Selection(
        TRACKS[3],
        "gptoss_rope",
        "_gptoss_half_rope_qk_kernel",
        "half_rope_qk",
        "*bf16 *bf16 *fp32 *fp32 *bf16 *bf16 " + "i32 " * 12,
        {"BACKWARD": False, "BLOCK_HALF_D": 64, "ROWS": 16},
    ),
    Selection(
        TRACKS[4],
        "zero_centered_rmsnorm",
        "_zero_centered_rmsnorm_fwd_kernel",
        "zero_centered_rmsnorm",
        "*bf16 *bf16 *bf16 *fp32 i32 i32 fp32",
        {"D": 1024, "STRIDE_X_SCALE": 1, "BLOCK_N": 1024, "ROWS": 2},
    ),
    Selection(
        TRACKS[5],
        "fused_relu2",
        "_relu2_fwd_kernel",
        "fused_relu2",
        "*bf16 *bf16 i32",
        {"BLOCK_SIZE": 1024},
    ),
    Selection(
        TRACKS[5],
        "moe_route_sort",
        "_histogram_kernel",
        "moe_route_histogram",
        "*i64 *i32 i32 i32",
        {"TOP_K": 4, "K_PAD": 4, "ROWS": 256, "E_PAD": 64},
        helpers=("_block_slots",),
    ),
)


def extract(selection):
    path = (
        WORKTREES / selection.worktree / "halo" / "kernels" / f"{selection.module}.py"
    )
    definitions = {
        node.name: node
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.FunctionDef)
        and any(
            ast.unparse(dec.func if isinstance(dec, ast.Call) else dec) == "triton.jit"
            for dec in node.decorator_list
        )
    }
    nodes = [definitions[name] for name in (*selection.helpers, selection.symbol)]
    entry = nodes[-1]
    runtime = []
    constexpr = set()
    for arg in entry.args.args:
        if arg.annotation and ast.unparse(arg.annotation) == "tl.constexpr":
            constexpr.add(arg.arg)
        else:
            runtime.append(arg.arg)
    if constexpr != selection.constants.keys():
        raise ValueError(f"constexpr arguments changed for {selection.kernel}")
    signature = dict(zip(runtime, selection.types.split(), strict=True))
    entry.name = selection.kernel
    for node in nodes:
        if ast.get_docstring(node) is not None:
            node.body.pop(0)
    source = (
        "\n\n".join(
            [
                "import triton\nimport triton.language as tl\n" + selection.imports,
                *(ast.unparse(node) for node in nodes),
            ]
        )
        + "\n"
    )
    return {
        "track": f"track{TRACKS.index(selection.worktree) + 1:02}",
        "kernel": selection.kernel,
        "source": source,
        "signature": signature,
        "constants": selection.constants,
        "num_warps": selection.warps,
    }


@app.function(
    image=image, gpu=None, cpu=4, timeout=180, serialized=True, include_source=False
)
def compile_ptx(kernels):
    import triton
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    def compile_one(spec, arch, directory):
        path = directory / f"{spec['kernel']}.py"
        path.write_text(spec["source"], encoding="utf-8")
        fn = runpy.run_path(str(path))[spec["kernel"]]
        compiled = triton.compile(
            ASTSource(fn, spec["signature"], spec["constants"]),
            target=GPUTarget("cuda", arch, 32),
            options={"num_warps": spec["num_warps"]},
        )
        ptx = compiled.asm["ptx"]
        target = TARGET.search(ptx)
        if not target or int(target[1]) != arch:
            raise ValueError(f"Unexpected PTX target for SM{arch}")
        if not re.search(rf"\.entry\s+{re.escape(spec['kernel'])}\s*\(", ptx):
            raise ValueError("Missing Triton entry point in emitted PTX")
        return ptx, f"sm_{target[1]}{target[2]}"

    probe = {
        "kernel": "target_probe",
        "signature": {"out": "*i32"},
        "constants": {},
        "num_warps": 1,
        "source": "import triton\nimport triton.language as tl\n\n"
        "@triton.jit\ndef target_probe(out):\n    tl.store(out, 0)\n",
    }
    rows = []
    arch_errors = {}
    started = perf_counter()
    with TemporaryDirectory() as temp:
        directory = Path(temp)
        arches = ARCHES
        try:
            compile_one(probe, 103, directory)
        except Exception as exc:  # noqa: BLE001 - record compiler failures per target
            arch_errors[103] = f"{type(exc).__name__}: {exc}"
            print(
                f"SM103 probe failed; trying SM120 instead: {arch_errors[103]}",
                flush=True,
            )
            arches += (120,)
        for spec in kernels:
            for arch in arches:
                row = {"track": spec["track"], "kernel": spec["kernel"], "arch": arch}
                if arch in arch_errors:
                    row.update(status="TARGET_ERROR", error=arch_errors[arch])
                else:
                    try:
                        ptx, target = compile_one(spec, arch, directory)
                        row.update(status="COMPILED", ptx=ptx, target=target)
                    except Exception as exc:  # noqa: BLE001 - record compiler failures per target
                        row.update(
                            status="COMPILE_ERROR", error=f"{type(exc).__name__}: {exc}"
                        )
                rows.append(row)
    return triton.__version__, perf_counter() - started, rows


def write_audit(version, elapsed, manifest, specs):
    from halo_verifier._smt import Inconclusive
    from halo_verifier.ptx_checker import check_ptx

    compiled_paths = {row["path"] for row in manifest if "path" in row}
    audited = []
    for path in sorted(DUMPS.rglob("*.ptx")):
        relative = path.relative_to(REPORTS).as_posix()
        content = path.read_bytes()
        ptx = content.decode("utf-8")
        target = TARGET.search(ptx)
        row = {
            "path": relative,
            "arch": int(target[1]) if target else None,
            "target": f"sm_{target[1]}{target[2]}" if target else None,
            "ptx_bytes": len(content),
            "sha256": sha256(content).hexdigest(),
            "compiled_this_run": relative in compiled_paths,
        }
        try:
            results = check_ptx(ptx, path=relative)
            row["kernels"] = [asdict(result) for result in results]
            row["status"] = (
                "FINDINGS" if any(result.findings for result in results) else "PASS"
            )
        except (Inconclusive, ValueError, RecursionError) as exc:
            row.update(
                status="INCONCLUSIVE", error=f"{type(exc).__name__}: {exc}", kernels=[]
            )
        audited.append(row)

    total_arches = {
        row["arch"] for row in manifest + audited if row["arch"] is not None
    }
    totals = {}
    for arch in sorted(total_arches):
        files = [row for row in audited if row["arch"] == arch]
        totals[f"sm{arch}"] = {
            "compiled": sum(row["compiled_this_run"] for row in files),
            "audited": len(files),
            "pass": sum(row["status"] == "PASS" for row in files),
            "inconclusive": sum(row["status"] == "INCONCLUSIVE" for row in files),
            "findings": sum(
                len(k["findings"]) for row in files for k in row["kernels"]
            ),
        }
    if compiled_paths - {row["path"] for row in audited}:
        raise RuntimeError("A newly compiled PTX file was not audited")
    compiled = len(compiled_paths)
    report = {
        "triton_version": version,
        "compile_seconds": round(elapsed, 3),
        "compiled": compiled,
        "audited": len(audited),
        "architectures": totals,
        "compile_manifest": manifest,
        "files": audited,
        "specializations": [
            {
                **{key: value for key, value in spec.items() if key != "source"},
                "source_sha256": sha256(spec["source"].encode()).hexdigest(),
            }
            for spec in specs
        ],
    }
    (REPORTS / "halo_ptx_audit.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )

    lines = [
        "# PTX audit",
        "",
        (
            f"Triton {version} compiled {compiled} real PTX files on Modal CPUs in {elapsed:.2f} s "
            f"(compiler time). The local checker audited {len(audited)} files."
        ),
        "",
        (
            "PASS means the existing PTX rules reported no findings for this specialization. "
            "It is not a proof of kernel correctness. Z3 is capped at 512 MB and 2,000 ms per query."
        ),
        "",
        "| Architecture | Compiled this run | Audited | PASS | Inconclusive | Findings |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        *(
            f"| {arch} | {t['compiled']} | {t['audited']} | {t['pass']} | "
            f"{t['inconclusive']} | {t['findings']} |"
            for arch, t in totals.items()
        ),
        "",
        "## Results by file",
        "",
        "| File | PTX target | Bytes | Result |",
        "| --- | --- | ---: | --- |",
        *(
            f"| [{Path(r['path']).name}]({r['path']}) | {r['target']} | "
            f"{r['ptx_bytes']} | {r['status']} |"
            for r in audited
        ),
    ]
    for row in audited:
        details = []
        if "error" in row:
            details.append(f"- {row['error']}")
        for kernel in row["kernels"]:
            for finding in kernel["findings"]:
                details.append(
                    f"- **{finding['severity']} {finding['code']}** at line {finding['line']} "
                    f"in {kernel['kernel']}: {finding['message']} "
                    f"Witness: {json.dumps(finding['counterexample'], sort_keys=True)}."
                )
        if details:
            lines.extend(["", f"### {row['path']}", "", *details])
    failures = [r for r in manifest if "error" in r]
    if failures:
        lines.extend(["", "## Compilation failures", ""])
        for row in failures:
            lines.extend(
                [
                    f"- {row['track']} / {row['kernel']} / SM{row['arch']}: {row['status']}",
                    "",
                    "    " + row["error"].strip().replace("\n", "\n    "),
                    "",
                ]
            )
    (REPORTS / "halo_ptx_audit.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(f"Compiled {compiled} PTX files; audited {len(audited)}. Reports: {REPORTS}")


@app.local_entrypoint()
def main():
    kernels = [extract(selection) for selection in SELECTIONS]
    version, elapsed, manifest = compile_ptx.remote(kernels)
    print(f"Triton {version}, compiler time {elapsed:.2f} s")
    print("track     kernel                       arch    ptx_bytes  status")
    for row in manifest:
        arch, track, kernel = row["arch"], row["track"], row["kernel"]
        if "ptx" in row:
            ptx = row.pop("ptx").encode("utf-8")
            path = DUMPS / f"sm{arch}" / f"{track}__{kernel}.ptx"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(ptx)
            row.update(path=path.relative_to(REPORTS).as_posix(), ptx_bytes=len(ptx))
        else:
            row["ptx_bytes"] = 0
        print(
            f"{track:<9} {kernel:<28} sm{arch:<5} {row['ptx_bytes']:>9}  {row['status']}"
        )
    write_audit(version, elapsed, manifest, kernels)
    if any(row["status"] == "COMPILE_ERROR" for row in manifest):
        raise SystemExit(
            "One or more kernel compilations failed; see the audit reports."
        )
