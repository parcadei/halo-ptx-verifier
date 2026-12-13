import json
import os
import subprocess
import sys
from hashlib import sha256

import pytest

from halo_verifier.receipt_v1 import build_config_receipt, verify_receipt


@pytest.fixture
def config():
    return {
        "M": 4096,
        "N": 1024,
        "K": 2048,
        "experts": 2,
        "layers": 12,
        "tile_m": 128,
        "tile_n": 128,
        "base_vram_gib": 64,
        "vram_delta_gib": 4,
        "alpha_fraction": 0.5,
        "local_speedup_x": 2,
    }


def run_cli(*args):
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    return subprocess.run(
        [sys.executable, "-m", "halo_verifier.cli", *map(str, args)],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def test_cli_round_trip(config, tmp_path):
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    receipt_path = tmp_path / "receipt.json"
    certified = run_cli(
        "certify-config", config_path, "--hw", "h100", "--out", receipt_path
    )
    assert certified.returncode == 0, certified.stderr
    receipt = json.loads(certified.stdout)
    assert receipt == json.loads(receipt_path.read_text(encoding="utf-8"))
    assert receipt["verdict"] == "ADMIT"
    assert receipt["schema_version"] == "halo-receipt-v1"
    verified = run_cli("verify-receipt", receipt_path)
    assert verified.returncode == 0, verified.stderr
    assert json.loads(verified.stdout)["valid"] is True


@pytest.mark.parametrize(
    ("hw", "sms", "cap"),
    [
        ("h100", 132, 80),
        ("h200", 132, 126),
        ("b200", 148, 126),
        ("b300", 160, 126),
    ],
)
@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({}, None),
        ({"vram_delta_gib": 70}, "projected VRAM outside TapeSAC budget"),
        ({"N": 384, "M": 8192}, "projection width N below 512"),
        ({"M": 128}, "CTA count below one SM wave"),
    ],
)
def test_certify_config_cli_on_each_hardware(
    config, tmp_path, hw, sms, cap, changes, reason
):
    config.update(changes)
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(config), encoding="utf-8")
    certified = run_cli("certify-config", config_path, "--hw", hw)
    assert certified.returncode == (2 if reason else 0), certified.stderr
    receipt = json.loads(certified.stdout)
    assert receipt["hardware"]["sms"] == sms
    assert receipt["metrics"]["vram_cap_bytes"] == cap * (1 << 30)
    assert receipt["verdict"] == ("REJECT" if reason else "ADMIT")
    assert receipt["z3_checks"][-1]["status"] == ("unsat" if reason else "sat")
    if reason:
        assert reason in receipt["reason"]
    else:
        assert receipt["metrics"]["amdahl_speedup_x"] == pytest.approx(4 / 3)


@pytest.mark.parametrize(
    ("changes", "reason"),
    [
        ({"M": 640, "experts": 4}, "wave occupancy below 75%"),
        (
            {"local_speedup_x": 1, "vram_delta_gib": -5},
            "no strict Amdahl step-time reduction",
        ),
        (
            {"base_vram_gib": 80, "vram_delta_gib": 1 / (1 << 32)},
            "projected VRAM outside TapeSAC budget",
        ),
    ],
)
def test_admission_rejects_beyond_exact_thresholds(config, changes, reason):
    config.update(changes)
    receipt = build_config_receipt(config, "h100")
    assert receipt["verdict"] == "REJECT"
    assert reason in receipt["reason"]
    assert verify_receipt(receipt)["valid"] is True


def test_canonical_digest_binds_config_and_theorem_names(config):
    config["metadata"] = {"description": "μ", "tags": ["example"]}
    reordered = dict(reversed(list(config.items())))
    receipt = build_config_receipt(config, "b200")
    assert receipt == build_config_receipt(reordered, "B200_SXM")
    config["metadata"]["tags"].append("changed")
    assert verify_receipt(receipt)["valid"] is True
    certificates = receipt["lean_certificates"]
    assert {entry["theorem"].split(".")[-1] for entry in certificates} == {
        "wave_quantization_lower_bound",
        "amdahl_strict_dominance",
        "packed_col_major_stride_valid",
        "score_grad_zero_sum_exact",
        "xor_swizzle_involutive",
    }
    assert {entry["lean_toolchain"] for entry in certificates} == {
        "leanprover/lean4:v4.34.0"
    }
    assert set(receipt["axioms"]) == {"propext", "Classical.choice", "Quot.sound"}


@pytest.mark.parametrize(
    ("field", "value", "error"),
    [
        ("verdict", "REJECT", "receipt_sha256 mismatch"),
        ("metrics", {"wave_occupancy_pct": 100}, "receipt_sha256 mismatch"),
        ("schema_version", None, "expected schema_version"),
    ],
)
def test_receipt_tampering_and_missing_version(config, field, value, error):
    receipt = build_config_receipt(config, "h200")
    if value is None:
        del receipt[field]
    else:
        receipt[field] = value
    result = verify_receipt(receipt)
    assert result["valid"] is False
    assert any(error in item for item in result["errors"])


@pytest.mark.parametrize(
    ("axiom", "nested"),
    [
        ("Lean.ofReduceBool", True),
        ("sorryAx", False),
        ("Lean.trustCompiler", True),
        ("Custom.assumption", True),
    ],
)
def test_forbidden_axioms_rejected_even_after_rehash(config, axiom, nested):
    receipt = build_config_receipt(config, "h200")
    entry = receipt["lean_certificates"][0] if nested else receipt
    entry["axioms"].append(axiom)
    del receipt["receipt_sha256"]
    canonical = json.dumps(receipt, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    receipt["receipt_sha256"] = sha256(canonical).hexdigest()

    result = verify_receipt(receipt)
    assert result["valid"] is False
    assert len(result["errors"]) == 1
    assert "forbidden axiom" in result["errors"][0]


@pytest.mark.parametrize("explicit_path", [True, False])
def test_ptx_binding_is_portable_and_detects_changed_bytes(
    config, tmp_path, explicit_path
):
    ptx_path = tmp_path / "original.ptx"
    ptx_bytes = b".version 8.0\n.target sm_90a\n"
    ptx_path.write_bytes(ptx_bytes)
    config_path = tmp_path / "config.json"
    if not explicit_path:
        config["ptx_path"] = ptx_path.name
    config_path.write_text(json.dumps(config), encoding="utf-8")
    receipt_path = tmp_path / "receipt.json"
    ptx_args = ["--ptx", ptx_path] if explicit_path else []
    certified = run_cli(
        "certify-config", config_path, "--hw", "h200", "--out", receipt_path, *ptx_args
    )
    assert certified.returncode == 0, certified.stderr
    receipt = json.loads(certified.stdout)
    assert receipt["ptx_sha256"] == sha256(ptx_bytes).hexdigest()
    assert receipt["target"]["ptx"]["path"] == ptx_path.name
    assert "ptx_path" not in receipt["config"]

    moved = ptx_path.rename(tmp_path / "renamed.ptx")
    verified = run_cli("verify-receipt", receipt_path, "--ptx", moved)
    assert verified.returncode == 0
    assert json.loads(verified.stdout)["summary"]["ptx_verified"] is True

    moved.write_bytes(ptx_bytes + b"// changed\n")
    invalid = run_cli("verify-receipt", receipt_path, "--ptx", moved)
    assert invalid.returncode == 1
    assert json.loads(invalid.stdout)["errors"] == ["ptx_sha256 mismatch"]


def test_verify_cli_returns_one_for_malformed_receipt(tmp_path):
    path = tmp_path / "receipt.json"
    path.write_text("{", encoding="utf-8")
    result = run_cli("verify-receipt", path)
    assert result.returncode == 1
    assert json.loads(result.stdout)["valid"] is False
