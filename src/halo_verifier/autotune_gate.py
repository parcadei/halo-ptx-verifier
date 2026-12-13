"""Certify static autotune constraints before considering a GPU timing run."""

import argparse
import json
from pathlib import Path

import z3

from ._smt import Inconclusive, witness
from .cegis_synth import cegis_repair_triton_source, check_relational_equiv

_TARGETS = {"H200": "sm_90a", "B200": "sm_100a", "B300": "sm_103a"}
_SMEM_LIMIT = 228 * 1024
_FIELDS = ("BLOCK_M", "BLOCK_N", "BLOCK_K", "num_stages", "num_warps", "dtype_bytes")


def filter_autotune_configs(candidates, problem_bounds, *, target="H200") -> dict:
    """Check six-integer candidates over inclusive M/N/K bounds.

    Bounds map each of M, N, K to an exact size or a (min, max) pair. These
    resource rules do not depend on shape; no tail, launch, or layout proof
    is implied. Neither SAT nor UNKNOWN is admitted to certified_configs.
    """
    aliases = {arch: name for name, arch in _TARGETS.items()}
    target = aliases.get(target, target)
    if target not in _TARGETS:
        raise ValueError(f"unsupported target: {target}")
    if problem_bounds.keys() != {"M", "N", "K"}:
        raise ValueError("problem_bounds must provide M, N, and K")

    sizes = {axis: z3.Int(axis) for axis in ("M", "N", "K")}
    domain = []
    for axis, size in sizes.items():
        bounds = problem_bounds[axis]
        lo, hi = (bounds, bounds) if type(bounds) is int else bounds
        if type(lo) is not int or type(hi) is not int or not 1 <= lo <= hi:
            raise ValueError(f"invalid inclusive bounds for {axis}")
        domain.extend((size >= lo, size <= hi))

    params = {name: z3.Int(name) for name in _FIELDS}
    m, n, k, stages, warps, dtype = params.values()
    smem = stages * (m * k + k * n) * dtype
    k_bytes, n_bytes = k * dtype, n * dtype
    regs = z3.If(warps > 0, (m * n * 4) / (warps * 32), 0)
    certified, rejected = [], []
    for candidate in candidates:
        values = tuple(candidate)
        if len(values) != len(_FIELDS) or any(
            type(value) is not int for value in values
        ):
            raise ValueError("each config must contain six integers")
        config = dict(zip(_FIELDS, values))
        concrete = [param == config[name] for name, param in params.items()]
        # Constrain each tile to the highest power of two not exceeding it.
        tiles = [
            z3.And(param >= 16, param == 1 << max(value.bit_length() - 1, 0))
            for param, value in zip((m, n, k), values)
        ]
        rules = {
            "NONPOSITIVE_STAGES_OR_DTYPE": z3.And(stages > 0, dtype > 0),
            "SMEM_OVERFLOW": smem <= _SMEM_LIMIT,
            "TMA_K_UNALIGNED": k_bytes % 16 == 0,
            "TMA_N_UNALIGNED": n_bytes % 16 == 0,
            "BLOCK_M_NOT_POWER_OF_TWO_OR_BELOW_16": tiles[0],
            "BLOCK_N_NOT_POWER_OF_TWO_OR_BELOW_16": tiles[1],
            "BLOCK_K_NOT_POWER_OF_TWO_OR_BELOW_16": tiles[2],
            "UNSUPPORTED_NUM_WARPS": z3.Or(warps == 4, warps == 8),
            "REGISTER_PRESSURE": regs <= 255 * 4,
        }
        flags = {name: z3.If(ok, 0, 1) for name, ok in rules.items()}
        try:
            model = witness(
                [*domain, *concrete, z3.Not(z3.And(*rules.values()))],
                **sizes,
                **params,
                smem_bytes=smem,
                smem_limit_bytes=_SMEM_LIMIT,
                tma_k_bytes=k_bytes,
                tma_n_bytes=n_bytes,
                tma_k_remainder=k_bytes % 16,
                tma_n_remainder=n_bytes % 16,
                register_bytes_per_thread=regs,
                register_limit_bytes_per_thread=255 * 4,
                **flags,
            )
        except Inconclusive as error:
            rejected.append(
                {"config": config, "status": "unknown", "reason": str(error)}
            )
            continue
        if model is None:
            certified.append(
                {"config": config, "status": "unsat", "rules": list(rules)}
            )
        else:
            violations = [name for name in rules if model.pop(name)]
            rejected.append(
                {
                    "config": config,
                    "status": "sat",
                    "violations": violations,
                    "witness": model,
                }
            )
    return {
        "target": target,
        "architecture": _TARGETS[target],
        "smem_limit_bytes": _SMEM_LIMIT,
        "problem_bounds": problem_bounds,
        "certified_configs": certified,
        "rejected_configs": rejected,
    }


_EXAMPLE_SOURCE = """\
@triton.jit
def offset(src, out, stride):
    row = tl.program_id(0)
    offset = row * stride
    tl.store(out + row, tl.load(src + offset))

@triton.jit
def masked_max(src, n):
    lanes = tl.arange(0, 32)
    values = tl.load(src + lanes, mask=lanes < n)
    return tl.max(values, axis=0)

@triton.jit
def softmax_scale(block_max):
    m_i = -float("inf")
    m_new = tl.maximum(m_i, block_max)
    return tl.exp(m_i - m_new)
"""

_CONFIGS = [
    (64, 64, 32, 3, 4, 2),
    (64, 64, 128, 8, 4, 2),
    (64, 62, 30, 2, 4, 2),
    (256, 256, 16, 1, 4, 2),
]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)
    audit = {
        "scope": (
            "Offline symbolic models and static resource rules. Does not certify "
            "compiled GPU instructions, actual register allocation, or performance."
        ),
        "solver_limits": {"memory_mb": 512, "timeout_ms_per_query": 2000},
        "relational": [
            check_relational_equiv(kernel, variant)
            for kernel, mutant in (
                ("fused_relu2", "missing_clamp"),
                ("fused_add_rmsnorm", "wrong_scale"),
            )
            for variant in ("correct", mutant)
        ],
        "repair": cegis_repair_triton_source(_EXAMPLE_SOURCE),
        "autotuning": [
            filter_autotune_configs(
                _CONFIGS, {"M": (1, 4096), "N": 1024, "K": 512}, target=target
            )
            for target in _TARGETS
        ],
    }
    directory = Path(__file__).resolve().parents[2] / "reports"
    (directory / "dice1_synthesis_audit.json").write_text(
        json.dumps(audit, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# Dice 1 synthesis audit",
        "",
        audit["scope"],
        "",
        "Z3 limits: 512 MB and 2000 ms per query.",
        "",
        "## Relational equivalence",
        "",
        "| Model | Variant | Real violation | FP gamma (reference / fused) | Witness |",
        "|---|---|---|---|---|",
    ]
    for proof in audit["relational"]:
        exact = proof["exact"]
        gammas = " / ".join(
            bound.get("gamma", "-") for bound in proof["fp_bounds"].values()
        )
        example = (
            json.dumps(exact["counterexample"]) if "counterexample" in exact else ""
        )
        lines.append(
            f"| {proof['kernel']} | {proof['variant']} | {exact['status']} "
            f"| {gammas or '-'} | {example or '-'} |"
        )
    repair = audit["repair"]
    lines += [
        "",
        (
            "FP bounds assume normal round-to-nearest arithmetic with exact inputs and "
            "constants, not approximate reciprocal square root, flush-to-zero or storage casts."
        ),
        "",
        "## Triton repair",
        "",
        (
            f"Final receipt: `{repair['verification']['status']}`. "
            f"Remaining P0/P1 findings: {len(repair['verification']['findings'])}."
        ),
        "",
    ]
    for step in repair["iterations"]:
        applied = ", ".join(step["applied"]) or "none"
        lines.append(
            f"- Pass {step['iteration']}: {len(step['findings'])} findings; edits: {applied}."
        )
    lines += ["", "```diff", repair["diff"].rstrip(), "```", "", "## Autotuning", ""]
    for result in audit["autotuning"]:
        lines += [
            f"### {result['target']} (`{result['architecture']}`)",
            "",
            (
                f"{len(result['certified_configs'])} certified; "
                f"{len(result['rejected_configs'])} rejected."
            ),
            "",
        ]
        for entry in result["rejected_configs"]:
            if entry["status"] != "sat":
                lines.append(f"- {entry['config']}: unknown ({entry['reason']}).")
                continue
            model = entry["witness"]
            lines.append(
                f"- {tuple(entry['config'].values())}: {', '.join(entry['violations'])}. "
                f"SMEM {model['smem_bytes']} B; TMA K/N {model['tma_k_bytes']}/"
                f"{model['tma_n_bytes']} B; registers {model['register_bytes_per_thread']} B/thread."
            )
        lines.append("")
    lines += [
        "See [the JSON receipt](dice1_synthesis_audit.json) for full witnesses.",
        "",
    ]
    (directory / "dice1_synthesis_audit.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    return int(
        any(
            not entry["certified"]
            for entry in audit["relational"]
            if entry["variant"] == "correct"
        )
        or any(
            entry["exact"]["status"] != "sat"
            for entry in audit["relational"]
            if entry["variant"] != "correct"
        )
        or audit["repair"]["verification"]["status"] != "unsat"
        or any(
            len(result["certified_configs"]) != 1
            or any(entry["status"] != "sat" for entry in result["rejected_configs"])
            for result in audit["autotuning"]
        )
    )


if __name__ == "__main__":
    raise SystemExit(main())
