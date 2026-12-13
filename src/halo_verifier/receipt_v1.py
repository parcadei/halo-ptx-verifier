"""Portable receipts for pre-GPU admission checks."""

from __future__ import annotations

import json
import re
from fractions import Fraction
from hashlib import sha256
from math import ceil, floor, isfinite
from pathlib import Path, PureWindowsPath

from ._smt import Inconclusive
from .cost_refinement import (
    CandidateSpec,
    CriticalPathProfile,
    CtaGrid,
    L2Profile,
    PipeProfile,
    RegimeProfile,
    evaluate_pre_gpu_gates,
    get_hw_profile,
)

SCHEMA_VERSION = "halo-receipt-v1"
LEAN_TOOLCHAIN = "leanprover/lean4:v4.34.0"
AXIOM_ALLOWLIST = ("propext", "Classical.choice", "Quot.sound")
GPU_ARCH = {"h100": "sm_90a", "h200": "sm_90a", "b200": "sm_100a", "b300": "sm_103a"}
# Lean 4.34 axiom audit for the bundled theorem references.
_THEOREM_AXIOMS = {
    "HaloCerts.APrioriGates.wave_quantization_lower_bound": ("propext", "Quot.sound"),
    "HaloCerts.APrioriGates.amdahl_strict_dominance": ("propext", "Quot.sound"),
    "HaloCerts.APrioriGates.packed_col_major_stride_valid": AXIOM_ALLOWLIST,
    "HaloCerts.SoftmaxBwdConservation.score_grad_zero_sum_exact": (
        "propext",
        "Quot.sound",
    ),
    "HaloCerts.SwizzleBijection.xor_swizzle_involutive": ("propext", "Quot.sound"),
}
_GIB = 1 << 30


def _digest(payload: dict) -> str:
    """Hash compact, key-sorted JSON with ASCII escapes and no nonfinite numbers."""
    canonical = json.dumps(
        payload, sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return sha256(canonical.encode("utf-8")).hexdigest()


def _ptx_digest(path: Path) -> str:
    if not path.is_file():
        raise ValueError(f"PTX path is not a regular file: {path}")
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_config_receipt(config: dict, hw_name: str) -> dict:
    """Screen a JSON config and bind the result to its inputs and theorem references."""
    if not isinstance(config, dict):
        raise TypeError("config must be a JSON object")

    def dimension(key: str, default: int | None = None) -> int:
        value = config.get(key, default)
        if type(value) is not int or value <= 0:
            raise ValueError(f"{key} must be a positive integer")
        return value

    def quantity(key: str, default: int | None = None) -> Fraction:
        value = config.get(key, default)
        if type(value) not in (int, float) or (
            type(value) is float and not isfinite(value)
        ):
            raise ValueError(f"{key} must be a finite number")
        return Fraction(str(value))

    hw = get_hw_profile(hw_name)
    gpu = hw.name.split("_")[0]
    grid = CtaGrid(
        m=dimension("M"),
        n=dimension("N"),
        tile_m=dimension("tile_m", 128),
        tile_n=dimension("tile_n", 128),
        experts=dimension("experts", 1),
    )
    for key in ("K", "layers"):
        if key in config:
            dimension(key)

    base_vram = quantity("base_vram_gib")
    delta = quantity("vram_delta_gib", 0)
    alpha = quantity("alpha_fraction")
    local_speedup = quantity("local_speedup_x")
    if base_vram < 0 or not 0 <= alpha <= 1 or local_speedup <= 0:
        raise ValueError(
            "expected nonnegative base VRAM, alpha in [0, 1], and positive local speedup"
        )
    step_time = 1 - alpha + alpha / local_speedup
    base_bytes = ceil(base_vram * _GIB)
    projected = (base_vram + delta) * _GIB
    projected_bytes = ceil(projected) if projected >= 0 else floor(projected)

    # The config supplies no pipe or cache measurements; hold those axes fixed.
    pipe = PipeProfile(False, 0, 0, 0, 0, 0, cta_grid=grid)
    l2 = L2Profile(0, 0, 0, 0)
    spec = CandidateSpec(
        case_id="config",
        name="Training or kernel configuration",
        description="Admission under the supplied grid, VRAM, and Amdahl model",
        baseline_pipe=pipe,
        candidate_pipe=pipe,
        baseline_l2=l2,
        candidate_l2=l2,
        regime=RegimeProfile(base_bytes, 0, float(alpha)),
        baseline_critical=CriticalPathProfile(0, 1.0),
        candidate_critical=CriticalPathProfile(
            0,
            float(step_time),
            float(100 * (1 - step_time)),
            vram_delta_bytes=projected_bytes - base_bytes,
        ),
    )
    try:
        evaluation = evaluate_pre_gpu_gates(spec, hw, amdahl_step_time_ratio=step_time)
        verdict = evaluation["verdict"]
        gates = evaluation["gates"]
        failures = [gates[gate]["reason"] for gate in evaluation["failed_gates"]]
        status = "sat" if verdict == "ADMIT" else "unsat"
    except Inconclusive as error:
        verdict, gates, failures, status = "REJECT", {}, [str(error)], "unknown"

    portable_config = {key: value for key, value in config.items() if key != "ptx_path"}
    # Snapshot nested caller data so later caller mutations cannot invalidate the receipt.
    portable_config = json.loads(json.dumps(portable_config, allow_nan=False))
    target = {"kind": "training_config", "sha256": _digest(portable_config)}
    grid_metrics = gates.get("gate_b", {}).get("metrics", {})
    tiles = grid_metrics.get("cta_tiles_2d")
    theorem_params = (
        {"tiles": tiles, "sms": hw.sm_count, "k": tiles // hw.sm_count}
        if tiles
        else {},
        {
            "alpha_fraction": config["alpha_fraction"],
            "local_speedup_x": config["local_speedup_x"],
        },
        {"m": grid.m, "k": config["K"]} if "K" in config else {},
        {},
        {},
    )
    receipt = {
        "schema_version": SCHEMA_VERSION,
        "target": target,
        "config": portable_config,
        "hardware": {
            "gpu": gpu,
            "arch": GPU_ARCH[gpu.lower()],
            "sms": hw.sm_count,
            "hbm_gb": hw.hbm_cap_bytes // _GIB,
        },
        "verdict": verdict,
        "reason": "; ".join(failures) or "PASS: pre-GPU admission gates",
        "metrics": {
            **grid_metrics,
            "amdahl_speedup_x": float(1 / step_time),
            "amdahl_step_time_ratio": float(step_time),
        },
        "z3_checks": [
            {
                "rule": name,
                "status": "sat" if gate["passed"] else "unsat",
                "reason": gate["reason"],
                "metrics": gate["metrics"],
            }
            for name, gate in gates.items()
        ]
        + [
            {
                "rule": "pre_gpu_admission",
                "status": status,
                "reason": "; ".join(failures),
            }
        ],
        "axioms": list(AXIOM_ALLOWLIST),
        "lean_certificates": [
            {
                "theorem": theorem,
                "frozen_spec": f"FrozenSpecs.{theorem.rsplit('.', 1)[-1]}_spec",
                "lean_toolchain": LEAN_TOOLCHAIN,
                "axioms": list(axioms),
                "proof_kind": "kernel",
                "evidence": "reference",
                "params": params,
            }
            for (theorem, axioms), params in zip(
                _THEOREM_AXIOMS.items(), theorem_params
            )
        ],
    }
    if "ptx_path" in config:
        path = config["ptx_path"]
        if not isinstance(path, (str, Path)) or not str(path):
            raise ValueError("ptx_path must be a nonempty path")
        receipt["ptx_sha256"] = _ptx_digest(Path(path))
        target["ptx"] = {
            "path": PureWindowsPath(Path(path).name).name,
            "sha256": receipt["ptx_sha256"],
        }

    receipt["receipt_sha256"] = _digest(receipt)
    return receipt


def verify_receipt(receipt: dict, *, ptx_path: str | Path | None = None) -> dict:
    """Verify receipt integrity and declared proof metadata, not proof execution."""
    errors: list[str] = []
    summary: dict = {}
    if not isinstance(receipt, dict):
        return {
            "valid": False,
            "errors": ["receipt must be a JSON object"],
            "summary": summary,
        }

    if receipt.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"expected schema_version {SCHEMA_VERSION}")
    try:
        payload = {
            key: value for key, value in receipt.items() if key != "receipt_sha256"
        }
        if receipt.get("receipt_sha256") != _digest(payload):
            errors.append("receipt_sha256 mismatch")
    except (TypeError, ValueError, RecursionError):
        return {
            "valid": False,
            "errors": ["receipt is not canonicalizable JSON"],
            "summary": summary,
        }

    verdict = receipt.get("verdict")
    hardware = receipt.get("hardware")
    if verdict not in ("ADMIT", "REJECT") or not isinstance(
        receipt.get("metrics"), dict
    ):
        errors.append("invalid verdict or metrics")
    if not isinstance(hardware, dict) or hardware.get("gpu") not in tuple(
        name.upper() for name in GPU_ARCH
    ):
        errors.append("invalid hardware")
    else:
        summary["hardware"] = hardware["gpu"]
    summary.update({"verdict": verdict, "ptx_verified": False})

    def check_axioms(axioms, location: str) -> bool:
        if not isinstance(axioms, list):
            errors.append(f"{location} must be an array")
        elif any(axiom not in AXIOM_ALLOWLIST for axiom in axioms):
            errors.append(f"{location} contains a forbidden axiom")
        else:
            return True
        return False

    check_axioms(receipt.get("axioms"), "axioms")
    certificates = receipt.get("lean_certificates")
    if not isinstance(certificates, list) or not certificates:
        errors.append("missing lean_certificates")
    else:
        for index, certificate in enumerate(certificates):
            location = f"lean_certificates[{index}]"
            if not isinstance(certificate, dict):
                errors.append(f"{location} must be an object")
                continue
            theorem = certificate.get("theorem")
            axioms = certificate.get("axioms")
            allowed = check_axioms(axioms, f"{location}.axioms")
            if (
                not isinstance(theorem, str)
                or theorem not in _THEOREM_AXIOMS
                or certificate.get("frozen_spec")
                != f"FrozenSpecs.{theorem.rsplit('.', 1)[-1]}_spec"
                or certificate.get("proof_kind") != "kernel"
                or certificate.get("lean_toolchain") != LEAN_TOOLCHAIN
            ):
                errors.append(f"{location} has invalid theorem or proof metadata")
            elif allowed and set(axioms) != set(_THEOREM_AXIOMS[theorem]):
                errors.append(f"{location}.axioms differ from the Lean audit")

    target = receipt.get("target")
    config = receipt.get("config")
    if (
        not isinstance(target, dict)
        or target.get("kind") != "training_config"
        or not isinstance(config, dict)
        or target.get("sha256") != _digest(config)
    ):
        errors.append("invalid target or config SHA-256")
    ptx_digest = receipt.get("ptx_sha256")
    ptx = target.get("ptx") if isinstance(target, dict) else None
    if "ptx_sha256" in receipt or (isinstance(target, dict) and "ptx" in target):
        if (
            not isinstance(ptx_digest, str)
            or re.fullmatch(r"[0-9a-f]{64}", ptx_digest) is None
            or not isinstance(ptx, dict)
            or ptx.get("sha256") != ptx_digest
        ):
            errors.append("invalid PTX SHA-256 binding")
        elif ptx_path is not None:
            try:
                summary["ptx_verified"] = _ptx_digest(Path(ptx_path)) == ptx_digest
                if not summary["ptx_verified"]:
                    errors.append("ptx_sha256 mismatch")
            except (OSError, ValueError) as error:
                errors.append(f"cannot verify PTX: {error}")
    elif ptx_path is not None:
        errors.append("receipt has no PTX SHA-256 binding")

    return {"valid": not errors, "errors": errors, "summary": summary}
