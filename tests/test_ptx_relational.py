from hashlib import sha256
from pathlib import Path

import pytest
import z3

from halo_verifier.ptx_relational import (
    LEAN_CORE_AXIOMS,
    ROOT,
    THEOREMS,
    Y_BASE,
    _audit,
    _corpus,
    _data_slice,
    compare_first_store,
    normalize_headers,
    relu_controls,
)


@pytest.fixture(scope="module")
def relu():
    return (ROOT / "reports/ptx_dumps/sm90/track06__fused_relu2.ptx").read_text()


@pytest.mark.skipif(
    not (ROOT / "vendor/TensorLean/lean").exists(),
    reason="Optional external vendor/TensorLean not installed in standalone export",
)
def test_cross_sm_corpus_and_lean_replay():
    # Replays all three original targets through Frontend and checks all #print axioms output.
    report = _audit(ROOT)
    assert (report["originals"], report["direct"], report["composed"]) == (24, 16, 8)
    relations = report["relations"]
    assert len(relations) == 24
    assert len({row["entry"] for row in relations}) == 8
    files = {
        row[key]["file"]: row[key]["sha256"]
        for row in relations
        for key in ("from", "to")
    }
    assert len(files) == 24
    assert all(
        sha256((ROOT / path).read_bytes()).hexdigest() == digest
        for path, digest in files.items()
    )
    for entry in {row["entry"] for row in relations}:
        left, right, composed = [row for row in relations if row["entry"] == entry]
        assert [row["basis"] for row in (left, right, composed)] == [
            "direct",
            "direct",
            "composed",
        ]
        assert left["from"] == right["from"] == composed["via"]
        assert left["to"] == composed["from"] and right["to"] == composed["to"]
        assert [row["from"]["target"] for row in (left, right, composed)] == [
            "sm_90a",
            "sm_90a",
            "sm_100a",
        ]
        assert [row["to"]["target"] for row in (left, right, composed)] == [
            "sm_100a",
            "sm_103a",
            "sm_103a",
        ]
        assert len({row["profile_sha256"] for row in (left, right, composed)}) == 1
        assert len({row["normalized_sha256"] for row in (left, right, composed)}) == 1
        assert all(row["normalized_bytes_equal"] for row in (left, right, composed))
        assert [row["constructor_equality"] for row in (left, right, composed)] == [
            "direct",
            "direct",
            "composed",
        ]
    assert {name for name in report["axioms"]} == {
        f"CrossSmEquiv.{name}" for name in THEOREMS
    }
    for name, dependencies in report["axioms"].items():
        allowed = LEAN_CORE_AXIOMS if name.startswith("CrossSmEquiv.scta_") else set()
        assert set(dependencies) <= allowed
    assert sum("body_theorem" in row for row in relations) == 3
    controls = report["store_control"]["results"]
    assert controls["swap_selp_negate_predicate"]["status"] == "UNSAT"
    assert controls["missing_zero_clamp"]["status"] == "SAT"


def test_corpus_rejects_changed_bytes(monkeypatch):
    read_bytes = Path.read_bytes

    def changed(path):
        data = read_bytes(path)
        return data + b"\n" if path.name == "track06__fused_relu2.ptx" else data

    monkeypatch.setattr(Path, "read_bytes", changed)
    with pytest.raises(ValueError, match="ProofCore SHA-256 mismatch"):
        _corpus(ROOT)


@pytest.mark.parametrize(
    "old,new",
    [
        (b".target sm_90a", b".target sm_103a"),
        (b".version 8.7", b".version 8.8"),
        (b".version 8.7", b".version 8.7\n.version 8.7"),
        (b".address_size 64", b".address_size 32"),
    ],
)
def test_header_normalization_rejects_wrong_or_duplicate_directive(relu, old, new):
    data = relu.encode().replace(old, new, 1)
    with pytest.raises(ValueError, match="unexpected"):
        normalize_headers(data, "sm90")


def test_nonidentical_store_controls(relu):
    swapped, broken = relu_controls(relu)
    assert len({relu, swapped, broken}) == 3
    assert "not.pred %p2, %p2;" in swapped
    assert "selp.f32 %r19, %r11, 0f00000000, %p2;" in swapped
    assert "selp.f32 %r19, %r11, %r11, %p2;" in broken
    assert compare_first_store(relu, swapped) == {"status": "UNSAT", "witness": None}
    result = compare_first_store(relu, broken)
    assert result["status"] == "SAT"
    model = result["witness"]
    assert model["input_bf16"] & 0x8000
    assert model["original_address"] == model["candidate_address"] == Y_BASE
    assert model["original_enabled"] == model["candidate_enabled"] == 1
    assert model["original_defined"] == model["candidate_defined"] == 1
    assert model["original_bf16"] == 0 and model["candidate_bf16"] != 0
    assert _data_slice(broken, z3.BitVecVal(0xBF80, 16))[3].as_long() == 0x3F80


@pytest.mark.parametrize(
    "x,expected",
    [
        (0x0000, 0x0000),
        (0x8000, 0x0000),
        (0xBF80, 0x0000),
        (0x3F88, 0x3F90),
    ],
)
def test_store_bit_patterns(relu, x, expected):
    # 0x3f88 squares to FP32 0x3f908000, exactly halfway between BF16 encodings.
    for source in (relu, relu_controls(relu)[0]):
        enabled, defined, address, value, _ = _data_slice(source, z3.BitVecVal(x, 16))
        assert z3.is_true(enabled) and z3.is_true(defined)
        assert address.as_long() == Y_BASE
        assert value.as_long() == expected


@pytest.mark.parametrize(
    "old,new,key,expected",
    [
        (
            "st.global.b16 [ %rd30 + 0 ]",
            "st.global.b16 [ %rd30 + 2 ]",
            "candidate_address",
            Y_BASE + 2,
        ),
        (
            "st.global.b16 [ %rd30 + 0 ]",
            "st.global.b16 [ %rd30 + 1 ]",
            "candidate_defined",
            0,
        ),
        (
            "st.global.b16 [ %rd30 + 0 ]",
            "@%p1 st.global.b16 [ %rd30 + 0 ]",
            "candidate_enabled",
            0,
        ),
        (
            "ld.global.b16 { %rs1 }, [ %rd22 + 0 ]",
            "ld.global.b16 { %rs1 }, [ %rd22 + 2 ]",
            "candidate_defined",
            0,
        ),
    ],
)
def test_store_observation_mutants(relu, old, new, key, expected):
    assert old in relu
    result = compare_first_store(relu, relu.replace(old, new, 1))
    assert result["status"] == "SAT"
    assert result["witness"][key] == expected
    assert result["witness"]["original_address"] == Y_BASE


@pytest.mark.parametrize(
    "old,new,error",
    [
        ("fused_relu2_param_2,", "changed_arg,", "ABI"),
        ("mul.f32 \t%r27", "div.rn.f32 \t%r27", "unsupported slice opcode"),
    ],
)
def test_unsupported_slice_fails_closed(relu, old, new, error):
    assert old in relu
    with pytest.raises(ValueError, match=error):
        compare_first_store(relu, relu.replace(old, new, 1))
