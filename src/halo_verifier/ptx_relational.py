"""Replay cross-target PTX identity and one differently lowered ReLU² store."""

import json
import os
import re
import subprocess
from functools import cache
from hashlib import sha256
from pathlib import Path

import z3

from ._smt import witness
from .spec_layout_gen import ARCHES, CASES, ROOT, ptx_instructions

VERSIONS = {"sm90": b"8.7", "sm100": b"8.8", "sm103": b"8.8"}
DUMPS = Path("reports/ptx_dumps")
OLEAN_CACHE = Path("/tmp/halo-proofcore-oleans")
THEOREMS = {
    "scta_step_bisim_of_eq",
    "scta_terminal_trace_iff_of_eq",
    "selp_neg_equiv",
    "relu_sm90_eq_sm100",
    "relu_sm90_eq_sm103",
    "relu_sm100_eq_sm103",
}
LEAN_CORE_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}
RELU = "fused_relu2"
N = CASES[RELU][0]["n_elements"]
X_BASE, Y_BASE = 0x10000, 0x20000
BV = z3.BitVecVal
BF16 = z3.FPSort(8, 8)
POINTER_PARAM = ("u64", True)
RELU_PARAMS = [POINTER_PARAM, POINTER_PARAM, ("u32", False)]
SLICE_DEFINITIONS = {
    "ld.param.b64",
    "ld.param.s32",
    "ld.global.b16",
    "mov.u32",
    "mov.u16",
    "mov.b16",
    "cvt.u64.u32",
    "cvt.f32.bf16",
    "cvt.rn.bf16.f32",
    "not.pred",
    "selp.f32",
    "mul.wide.u32",
    "and.b32",
    "or.b32",
    "or.b64",
    "add.s64",
    "shl.b64",
    "setp.gt.s64",
    "setp.le.bf16",
    "mul.f32",
}


def _check_abi(source, entry, threads, runtime_params):
    source = re.sub(r"/\*.*?\*/|//[^\n]*", "", source, flags=re.DOTALL)
    entries = re.findall(
        r"\.entry\s+(\w+)\s*\((.*?)\)\s*\.reqntid[ \t]+([^\r\n]+)", source, re.DOTALL
    )
    if (
        re.findall(r"\.entry\s+(\w+)", source) != [entry]
        or len(entries) != 1
        or entries[0][2] != str(threads)
    ):
        raise ValueError(f"{entry}: unexpected entry or CTA directive")
    params = [
        re.fullmatch(
            r"\.param\s+\.(u32|u64|f32)(\s+\.ptr\s+\.global\s+\.align\s+1)?\s+(\w+)",
            param.strip(),
        )
        for param in entries[0][1].split(",")
    ]
    # Triton appends two internal pointer parameters to these entry signatures.
    if (
        any(param is None for param in params)
        or [(param[1], bool(param[2])) for param in params]
        != runtime_params + [POINTER_PARAM, POINTER_PARAM]
        or [param[3] for param in params]
        != [f"{entry}_param_{i}" for i in range(len(params))]
    ):
        raise ValueError(f"{entry}: unexpected parameter ABI")
    return [param[3] for param in params]


def normalize_headers(data, arch):
    """Replace only the two checked directive values, preserving all other bytes."""
    for directive, expected in (
        (b"version", VERSIONS[arch]),
        (b"target", ARCHES[arch].encode()),
        (b"address_size", b"64"),
    ):
        matches = list(
            re.finditer(rb"(?m)^[ \t]*\." + directive + rb"\b([^\r\n]*)", data)
        )
        if len(matches) != 1 or matches[0][1] != b" " + expected:
            raise ValueError(f"{arch}: unexpected .{directive.decode()} directive")
        if directive != b"address_size":
            start, end = matches[0].span(1)
            data = data[:start] + b" CROSS_SM" + data[end:]
    return data


def _unique(rows, key):
    indexed = {key(row): row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError("duplicate audit identity")
    return indexed


def _corpus(root):
    reports = root / "reports"
    inventory = _unique(
        json.loads((reports / "proofcore_24row_inventory.json").read_text()),
        lambda row: row["file"],
    )
    compile_audit = json.loads((reports / "halo_ptx_audit.json").read_text())
    manifest = _unique(
        compile_audit["compile_manifest"], lambda row: f"reports/{row['path']}"
    )
    compiled = _unique(compile_audit["files"], lambda row: f"reports/{row['path']}")
    specs = _unique(compile_audit["specializations"], lambda row: row["kernel"])
    files = {
        path.relative_to(root).as_posix(): path.read_bytes()
        for arch in ARCHES
        for path in sorted((root / DUMPS / arch).glob("*.ptx"))
    }
    if (
        len(files) != 24
        or not files.keys() == inventory.keys() == manifest.keys() == compiled.keys()
    ):
        raise ValueError("expected the same 24 PTX files in both audits and on disk")

    triads = {}
    for file, data in files.items():
        inv, receipt, compiled_row = inventory[file], manifest[file], compiled[file]
        arch = Path(file).parent.name
        digest = sha256(data).hexdigest()
        if digest != inv["sha256"]:
            raise ValueError(f"{file}: ProofCore SHA-256 mismatch")
        if digest != compiled_row["sha256"] or receipt["ptx_bytes"] != len(data):
            raise ValueError(f"{file}: compile receipt mismatch")

        entry = inv["entry"]
        spec = specs[entry]
        threads = spec["num_warps"] * 32
        track = spec["track"]
        if (
            receipt["kernel"] != entry
            or receipt["track"] != track
            or Path(file).name != f"{track}__{entry}.ptx"
            or not re.fullmatch(r"[0-9a-f]{64}", spec["source_sha256"])
            or not isinstance(spec["constants"], dict)
            or receipt["status"] != "COMPILED"
            or receipt["arch"] != int(arch[2:])
            or not inv["target"]
            == receipt["target"]
            == compiled_row["target"]
            == ARCHES[arch]
            or inv["threads"] != threads
            or inv["launch"]["threads_per_cta"] != threads
        ):
            raise ValueError(
                f"{file}: entry, target, specialization or CTA profile mismatch"
            )
        kinds = {"i32": ("u32", False), "fp32": ("f32", False)}
        runtime_params = [
            POINTER_PARAM if ty.startswith("*") else kinds[ty]
            for ty in spec["signature"].values()
        ]
        _check_abi(data.decode(), entry, threads, runtime_params)
        members = triads.setdefault(entry, {})
        if arch in members:
            raise ValueError(f"duplicate {entry} on {arch}")
        members[arch] = {
            "file": file,
            "sha256": digest,
            "target": ARCHES[arch],
            "version": VERSIONS[arch].decode(),
        }

    if len(triads) != 8 or triads.keys() != specs.keys():
        raise ValueError("expected eight specialization triads")
    relations = []
    for entry, members in triads.items():
        if members.keys() != ARCHES.keys():
            raise ValueError(f"incomplete triad: {entry}")
        bodies = {
            arch: normalize_headers(files[row["file"]], arch)
            for arch, row in members.items()
        }
        if not bodies["sm90"] == bodies["sm100"] == bodies["sm103"]:
            raise ValueError(f"{entry}: PTX differs beyond the two target directives")
        profile = {
            "model": "TensorLean SCTAStep with common Launch, registers and memory",
            "triton_version": compile_audit["triton_version"],
            "specialization": specs[entry],
            "threads_per_cta": specs[entry]["num_warps"] * 32,
            "address_size": 64,
        }
        profile_hash = sha256(json.dumps(profile, sort_keys=True).encode()).hexdigest()
        for left, right in (("sm90", "sm100"), ("sm90", "sm103"), ("sm100", "sm103")):
            relations.append(
                {
                    "entry": entry,
                    "from": members[left],
                    "to": members[right],
                    "normalized_sha256": sha256(bodies["sm90"]).hexdigest(),
                    "profile": profile,
                    "profile_sha256": profile_hash,
                    "basis": "direct" if left == "sm90" else "composed",
                    "via": None if left == "sm90" else members["sm90"],
                }
            )
    return files, triads, relations


def _lean_replay(root, triads):
    vendor = ROOT / "vendor/TensorLean/lean"
    modules = ("Frontend/Kernel.olean", "PtxSem/Semantics/Structured/CTAStep.olean")
    if not all((OLEAN_CACHE / module).is_file() for module in modules):
        raise RuntimeError(
            f"required precompiled modules are missing from {OLEAN_CACHE}"
        )
    toolchain = (vendor / "lean-toolchain").read_text().strip()
    lean_path = [
        OLEAN_CACHE,
        *sorted(vendor.glob(".lake/packages/*/.lake/build/lib/lean")),
    ]
    args = [
        arg
        for entry, members in triads.items()
        for arg in [entry, *(members[arch]["file"] for arch in ARCHES)]
    ]
    result = subprocess.run(
        [
            "elan",
            "run",
            toolchain,
            "lean",
            "-j",
            "1",
            "-DwarningAsError=true",
            "--run",
            str(ROOT / "deep_lean/CrossSmEquiv.lean"),
            *args,
        ],
        check=False,
        cwd=root,
        env={**os.environ, "LEAN_PATH": os.pathsep.join(map(str, lean_path))},
        capture_output=True,
        text=True,
        timeout=240,
    )
    if result.returncode or result.stderr:
        raise RuntimeError(result.stdout + result.stderr)
    theorems, matched = {}, set()
    for line in result.stdout.splitlines():
        theorem = re.fullmatch(
            r"'CrossSmEquiv\.(\w+)' (?:does not depend on any axioms"
            r"|depends on axioms: \[([^\]]+)\])",
            line,
        )
        if theorem and theorem[1] not in theorems:
            dependencies = theorem[2].split(", ") if theorem[2] else []
            allowed = LEAN_CORE_AXIOMS if theorem[1].startswith("scta_") else set()
            if not set(dependencies) <= allowed:
                raise ValueError(f"unexpected Lean axiom: {line}")
            theorems[theorem[1]] = dependencies
        elif (
            line.startswith("constructor matches: ")
            and line.split(": ", 1)[1] not in matched
        ):
            matched.add(line.split(": ", 1)[1])
        else:
            raise ValueError(f"unexpected Lean evidence: {line}")
    if theorems.keys() != THEOREMS or matched != triads.keys():
        raise ValueError("incomplete Lean evidence")
    return {f"CrossSmEquiv.{name}": theorems[name] for name in sorted(theorems)}


def _data_slice(source, input_bits):
    """Follow the fixed launch path; evaluate only reaching definitions of the first store."""
    declarations = _check_abi(source, RELU, 128, RELU_PARAMS)
    params = {
        param: BV(value, bits)
        for param, (value, bits) in zip(
            declarations[:3],
            [(X_BASE, 64), (Y_BASE, 64), (N, 32)],
            strict=True,
        )
    }
    instructions, labels = ptx_instructions(source)
    path, visited, selects, load_addresses = [], set(), {}, {}
    float_domain = []
    pid_lane = {"%ctaid.x": BV(0, 32), "%tid.x": BV(0, 32)}

    def value(token, width, before):
        if token.startswith("%"):
            result = register(token, before)
            if not z3.is_bv(result) or result.size() != width:
                raise ValueError(f"wrong width for {token}: expected {width} bits")
            return result
        if width == 32 and re.fullmatch(r"0[fF][0-9a-fA-F]{8}", token):
            return BV(int("0x" + token[2:], 0), width)
        return BV(int(token, 0), width)

    def predicate(token, before):
        if token is None:
            return z3.BoolVal(True)
        result = register(token.removeprefix("!"), before)
        if not z3.is_bool(result):
            raise ValueError(f"expected predicate: {token}")
        return z3.Not(result) if token.startswith("!") else result

    def address(token, before):
        match = re.fullmatch(r"\[\s*(%\w+)\s*(?:([+-])\s*(\w+))?\s*\]", token)
        if not match:
            raise ValueError(f"unsupported global address: {token}")
        displacement = int(match[3], 0) if match[3] else 0
        return z3.simplify(
            value(match[1], 64, before)
            + (-displacement if match[2] == "-" else displacement)
        )

    @cache
    def register(token, before):
        if token in pid_lane:
            return pid_lane[token]
        for site in range(before - 1, -1, -1):
            guard, op, args = instructions[path[site]]
            if args[0] == token:
                if guard is not None:
                    raise ValueError(f"unsupported guarded definition in slice: {op}")
                return z3.simplify(evaluate(op, args, site))
        raise ValueError(f"undefined register in slice: {token}")

    def evaluate(op, args, site):
        dst, *operands = args

        def val(token, width):
            return value(token, width, site)

        if op in {"ld.param.b64", "ld.param.s32"}:
            (arg,) = operands
            param = params.get(arg.removeprefix("[").removesuffix("]"))
            if param is None or param.size() != (64 if op.endswith("b64") else 32):
                raise ValueError(f"unsupported parameter load: {args}")
            # This dump loads the signed i32 length directly into a b64 register.
            return z3.SignExt(32, param) if op.endswith("s32") else param
        if op == "ld.global.b16":
            (arg,) = operands
            load_addresses[site] = address(arg, site)
            return input_bits
        if op in {"mov.u32", "mov.u16", "mov.b16"}:
            (arg,) = operands
            return val(arg, int(op[-2:]))
        if op == "cvt.u64.u32":
            (arg,) = operands
            return z3.ZeroExt(32, val(arg, 32))
        if op == "cvt.f32.bf16":
            (arg,) = operands
            return z3.Concat(val(arg, 16), BV(0, 16))
        if op == "cvt.rn.bf16.f32":
            (arg,) = operands
            fp = finite(z3.fpBVToFP(val(arg, 32), z3.Float32()))
            return z3.fpToIEEEBV(finite(z3.fpFPToFP(z3.RNE(), fp, BF16)))
        if op == "not.pred":
            (arg,) = operands
            return z3.Not(predicate(arg, site))
        if op == "selp.f32":
            a, b, p = operands
            selects[site] = (dst, a, b, p)
            return z3.If(predicate(p, site), val(a, 32), val(b, 32))

        a, b = operands if len(operands) == 2 else (None, None)
        match op:
            case "mul.wide.u32":
                return z3.ZeroExt(32, val(a, 32)) * z3.ZeroExt(32, val(b, 32))
            case "and.b32":
                return val(a, 32) & val(b, 32)
            case "or.b32" | "or.b64":
                width = int(op[-2:])
                return val(a, width) | val(b, width)
            case "add.s64":
                return val(a, 64) + val(b, 64)
            case "shl.b64":
                return val(a, 64) << z3.ZeroExt(32, val(b, 32))
            case "setp.gt.s64":
                return val(a, 64) > val(b, 64)
            case "setp.le.bf16":
                x, y = (finite(z3.fpBVToFP(val(arg, 16), BF16)) for arg in (a, b))
                return z3.fpLEQ(x, y)
            case "mul.f32":
                x, y = (
                    finite(z3.fpBVToFP(val(arg, 32), z3.Float32())) for arg in (a, b)
                )
                return z3.fpToIEEEBV(finite(z3.fpMul(z3.RNE(), x, y)))
            case _:
                raise ValueError(f"unsupported slice opcode: {op}")

    def finite(fp):
        float_domain.append(z3.Or(z3.fpIsZero(fp), z3.fpIsNormal(fp)))
        return fp

    pc = 0
    while 0 <= pc < len(instructions) and pc not in visited:
        visited.add(pc)
        guard, op, args = instructions[pc]
        if op in {"bra", "bra.uni"}:
            (label,) = args
            take = z3.simplify(predicate(guard, len(path)))
            if not (z3.is_true(take) or z3.is_false(take)):
                raise ValueError(
                    "data-dependent control flow is outside the store slice"
                )
            pc = labels[label] if z3.is_true(take) else pc + 1
            continue
        if op == "st.global.b16":
            dest, data = args
            before = len(path)
            enabled = z3.simplify(predicate(guard, before))
            output = value(data, 16, before)
            store_address = address(dest, before)
            if len(load_addresses) != 1 or len(selects) > 1:
                raise ValueError(
                    "expected one live BF16 load and at most one floating select"
                )
            (load_address,) = load_addresses.values()
            # The modeled input cell is the first BF16 at X_BASE; only Y's extent is writable.
            defined = z3.simplify(
                z3.And(
                    load_address == X_BASE,
                    z3.UGE(store_address, Y_BASE),
                    z3.ULT(store_address, Y_BASE + 2 * N),
                    z3.Extract(0, 0, store_address) == 0,
                    *float_domain,
                )
            )
            return (
                enabled,
                defined,
                store_address,
                output,
                next(iter(selects.values()), None),
            )
        if op not in SLICE_DEFINITIONS or not args:
            raise ValueError(f"unsupported slice opcode: {op}")
        path.append(pc)
        pc += 1
    raise ValueError("no supported first BF16 store on the fixed launch path")


def relu_controls(source):
    """Make PTX text controls at the select found by the original store's backward slice."""
    *_, select = _data_slice(source, z3.BitVec("control_input", 16))
    if select is None:
        raise ValueError("missing floating select")
    dst, a, b, pred = select
    operands = r",\s*".join(map(re.escape, select))
    pattern = rf"(?m)^([ \t]*)selp\.f32\s+{operands};"
    swap, swaps = re.subn(
        pattern,
        rf"\g<1>not.pred {pred}, {pred};"
        rf"\n\g<1>selp.f32 {dst}, {b}, {a}, {pred};",
        source,
    )
    mutant, mutations = re.subn(
        pattern, rf"\g<1>selp.f32 {dst}, {b}, {b}, {pred};", source
    )
    if swaps != 1 or mutations != 1 or len({source, swap, mutant}) != 3:
        raise ValueError(
            "expected two distinct controls at exactly one store-slice select"
        )
    return swap, mutant


def compare_first_store(original, candidate):
    """Compare enablement, defined access, address and bits; unknown raises Inconclusive."""
    x = z3.BitVec("input_bf16", 16)
    magnitude, exponent = z3.Extract(14, 0, x), z3.Extract(14, 7, x)
    # Normal magnitudes in [2^-63, 2^64), plus both signed zeros. A square
    # stays normal finite (or zero) after both RNE operations on these BF16 inputs.
    pre = z3.Or(magnitude == 0, z3.And(z3.UGE(exponent, 64), z3.ULE(exponent, 190)))
    left_on, left_ok, left_addr, left_bits, _ = _data_slice(original, x)
    right_on, right_ok, right_addr, right_bits, _ = _data_slice(candidate, x)

    if witness([pre, left_on, left_ok], input_bf16=x) is None:
        raise ValueError("no admissible defined original store")
    if witness([pre, left_on, z3.Not(left_ok)], input_bf16=x) is not None:
        raise ValueError(
            "original store is not defined throughout the enabled input domain"
        )
    mismatch = z3.simplify(
        z3.Or(
            left_on != right_on,
            z3.And(left_on, right_on, left_ok != right_ok),
            z3.And(
                left_on,
                right_on,
                left_ok,
                right_ok,
                z3.Or(left_addr != right_addr, left_bits != right_bits),
            ),
        )
    )
    model = witness(
        [pre, mismatch],
        input_bf16=x,
        original_enabled=z3.If(left_on, 1, 0),
        candidate_enabled=z3.If(right_on, 1, 0),
        original_defined=z3.If(left_ok, 1, 0),
        candidate_defined=z3.If(right_ok, 1, 0),
        original_address=left_addr,
        candidate_address=right_addr,
        original_bf16=left_bits,
        candidate_bf16=right_bits,
    )
    if model is not None:
        for side in ("original", "candidate"):
            if not (model[f"{side}_enabled"] and model[f"{side}_defined"]):
                model[f"{side}_bf16"] = None
    return {"status": "UNSAT" if model is None else "SAT", "witness": model}


def _audit(root):
    files, triads, relations = _corpus(root)
    original_file = triads[RELU]["sm90"]
    original = files[original_file["file"]].decode()
    swapped, mutant = relu_controls(original)
    controls = {}
    for name, candidate, expected in (
        ("swap_selp_negate_predicate", swapped, "UNSAT"),
        ("missing_zero_clamp", mutant, "SAT"),
    ):
        result = compare_first_store(original, candidate)
        if result["status"] != expected:
            raise ValueError(f"{name}: expected {expected}, found {result}")
        controls[name] = {
            **result,
            "candidate_sha256": sha256(candidate.encode()).hexdigest(),
        }

    axioms = _lean_replay(root, triads)
    if any((root / file).read_bytes() != data for file, data in files.items()):
        raise ValueError("PTX changed during replay")
    for relation in relations:
        relation["normalized_bytes_equal"] = True
        relation["constructor_equality"] = relation["basis"]
        if relation["entry"] == RELU:
            left, right = (
                Path(relation[key]["file"]).parent.name for key in ("from", "to")
            )
            relation["body_theorem"] = f"CrossSmEquiv.relu_{left}_eq_{right}"

    return {
        "scope": "Common TensorLean CTA model, not GPU execution or target legality",
        "originals": 24,
        "direct": 16,
        "composed": 8,
        "relations": relations,
        "axioms": axioms,
        "store_control": {
            "original": original_file,
            "pid": 0,
            "lane": 0,
            "grid_x": CASES[RELU][1],
            "n_elements": N,
            "x_base": X_BASE,
            "y_base": Y_BASE,
            "precondition": "BF16 signed zero or normal with unbiased exponent -63 through 63",
            "results": controls,
        },
    }


def main():
    report = _audit(ROOT)
    stem = ROOT / "reports/cross_sm_ptx_audit"
    stem.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    lines = [
        "# Cross-SM PTX translation audit",
        "",
        "All 24 raw SHA-256 digests match the ProofCore and compiler inventories.",
        "Only the checked PTX version and target values were normalized. Everything else",
        "matches byte for byte within each triad.",
        "",
        "TensorLean parsed and lifted the originals. The 16 direct checks compare quoted",
        "constructor data, including ABI and instruction sites. Eight SM100-to-SM103",
        "relations follow by transitivity through SM90.",
        "",
        "| Entry | SM90 to SM100 | SM90 to SM103 | SM100 to SM103 |",
        "| --- | --- | --- | --- |",
    ]
    for relation in report["relations"]:
        if relation["to"]["target"] == "sm_100a":
            lines.append(
                f"| {relation['entry']} | Direct | Direct | Composed via SM90 |"
            )
    mutant = report["store_control"]["results"]["missing_zero_clamp"]["witness"]
    lines += [
        "",
        "## ReLU² first full-tile store",
        "",
        "The audited store is unpredicated at pid 0, lane 0. The miter checks store",
        "enablement, modeled definedness, the address itself, and all 16 output",
        "bits. The domain includes both signed zeros and BF16 normals with unbiased",
        "exponents from -63 through 63. Multiply and conversion both use IEEE RNE.",
        "",
        "- Swapped selp arms with an explicit not.pred: **UNSAT**.",
        (
            "- Missing zero clamp: **SAT** at input "
            f"0x{mutant['input_bf16']:04x}; original 0x{mutant['original_bf16']:04x}, "
            f"mutant 0x{mutant['candidate_bf16']:04x}."
        ),
        "",
        "## Lean replay",
        "",
    ]
    lines.extend(
        f"- {name}: {', '.join(deps) or 'no axioms'}."
        for name, deps in report["axioms"].items()
    )
    lines += [
        "",
        "The model uses one common launch, register binding and memory. The replay",
        "does not establish GPU target legality, deadlock freedom, or equivalence of",
        "arbitrary different bodies. The store control does not cover the tail tile.",
    ]
    stem.with_suffix(".md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
