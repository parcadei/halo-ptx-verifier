# SPDX-License-Identifier: Apache-2.0
"""Static PTX sites and provenance. No dynamic execution counts are inferred."""

import re
from bisect import bisect_right
from collections import Counter
from hashlib import sha256
from math import prod
from pathlib import Path

from .ptx_checker import _split_operands
from .ptx_perf_scanner import (
    _BRACE,
    _ENTRY,
    _INSTRUCTION,
    _PACKED_WIDTH,
    _TOKEN,
    _TRIVIA,
    _TYPE,
    _WIDTH,
    _unexpected,
)

VOCABULARY = "ptx-site-v1"
TRACKS = dict(
    zip(
        (f"track{i:02}" for i in range(1, 8)),
        ("Gemma", "Meta", "Inkling", "GPT-OSS", "HF", "Nemotron", "Mistral"),
    )
)
_COUNTS = (
    "scalar_b16_loads",
    "scalar_b16_stores",
    "global_loads",
    "global_stores",
    "vector_global_loads",
    "vector_global_stores",
    "div_full_f32",
    "div_rn_f32",
    "shared_atomics",
    "tensor_sites",
    "opaque_sites",
)
_SPACE = {"global", "shared", "local", "param", "const", "generic"}
_REGISTER = re.compile(r"%[\w.$]+")
_DIRECTIVE = re.compile(
    r"(?m)^\s*(\.(?:version|target|address_size|reqntid|maxntid|minnctapersm|"
    r"maxnreg|reqnctapercluster|maxclusterrank|explicitcluster|file))\b([^\n;{]*)"
)
_THREAD_LIMIT = re.compile(r"\.(reqntid|maxntid)\s+([0-9]+(?:\s*,\s*[0-9]+){0,2})")


def metric(tag, value=None, **evidence):
    """Keep the evidence class and scope alongside the number."""
    return {"tag": tag, "value": value, **evidence}


def _leaf(path):
    return path.replace("\\", "/").rsplit("/", 1)[-1]


def scan_sites(source):
    """Lex original sites (including opaque ones), not frontend expansions."""
    files = {
        int(index): _leaf(name)
        for index, name in re.findall(r'(?m)^\s*\.file\s+(\d+)\s+"([^"]+)"', source)
    }
    clean = _TRIVIA.sub(lambda match: re.sub(r"[^\n]", " ", match[0]), source)
    lines = [0, *(m.end() for m in re.finditer("\n", clean))]
    position, functions, failures = 0, [], []
    while entry := _ENTRY.search(clean, position):
        depth, end = 1, len(clean)
        for brace in _BRACE.finditer(clean, entry.end()):
            depth += 1 if brace[0] == "{" else -1
            if depth == 0:
                end = brace.start()
                break
        if depth:
            failures.append(f"unclosed body: {entry[2]}")
        function = _body(clean, lines, entry.end(), end, files)
        header = clean[entry.start() : entry.end() - 1].strip()
        function.update(
            name=entry[2],
            kind=entry[1],
            abi=header,
            launch_limits={
                key: [int(x) for x in dims.split(",")]
                for key, dims in _THREAD_LIMIT.findall(header)
            },
        )
        position = end + 1
        functions.append(function)
    if not functions:
        failures.append("no entry or function body found")
    directives = []
    for directive, raw in _DIRECTIVE.findall(clean):
        raw = raw.strip()
        if directive == ".file" and (parts := raw.split()):
            raw = (
                f'{parts[0]} "{files.get(int(parts[0]), "<unknown>")}"'
                if parts[0].isdigit()
                else raw
            )
        directives.append({"directive": directive, "value": raw})
    return {"functions": functions, "directives": directives, "failures": failures}


def _body(clean, lines, start, end, files):
    sites, labels, directives, tables = [], {}, [], {}
    location = None
    source_chain = []
    last_label = None
    position = start
    while position < end:
        token = _TOKEN.match(clean, position, end)
        begin = position
        if token:
            position = token.end()
            if label := token["label"]:
                labels[label] = len(sites)
                last_label = label
            if debug := token["debug"]:
                fields = debug.split()
                if (
                    fields[0] == ".loc"
                    and len(fields) >= 4
                    and all(x.isdigit() for x in fields[1:4])
                ):
                    file_id, line, column = map(int, fields[1:4])
                    location = {
                        "file_id": file_id,
                        "file": files.get(file_id),
                        "line": line,
                        "column": column,
                    }
                    source_chain = fields[4:]
            statement = token["statement"]
            if not statement:
                continue
            if statement.startswith("."):
                directives.append(statement.strip())
                if statement.split()[0] == ".branchtargets" and last_label is not None:
                    tables[last_label] = list(
                        _split_operands(statement[len(".branchtargets") :].strip())
                    )
                    del labels[last_label]
                    last_label = None
                continue
        else:
            newline = clean.find("\n", position, end)
            position = end if newline == -1 else newline + 1
            statement = clean[begin:position].strip()
        parsed = _INSTRUCTION.fullmatch(statement) if token else None
        predicate, opcode, raw_operands = (
            parsed.groups() if parsed else (None, None, "")
        )
        operands = list(_split_operands(raw_operands or ""))
        base, *modifiers = (opcode or "").split(".")
        types = [part for part in modifiers if _TYPE.fullmatch(part)]
        dtype = types[-1] if types else None
        width = _WIDTH.fullmatch(dtype or "")
        bits = int(width[1]) if width else _PACKED_WIDTH.get(dtype)
        vector = next(
            (int(part[1:]) for part in modifiers if part in {"v2", "v4", "v8"}), 1
        )
        space = next(
            (
                part.split("::")[0]
                for part in modifiers
                if part.split("::")[0] in _SPACE
            ),
            None,
        )
        effect = {
            "ld": "read",
            "ldu": "read",
            "st": "write",
            "atom": "atomic",
            "red": "atomic",
            "bra": "branch",
            "brx": "branch",
            "bar": "sync",
            "barrier": "sync",
            "call": "call",
        }.get(base)
        reason = _unexpected(opcode) if opcode else "unparsed instruction"
        last_label = None
        last = position - 1
        first_line, last_line = bisect_right(lines, begin), bisect_right(lines, last)
        sites.append(
            {
                "id": len(sites),
                "opcode": opcode,
                "base": base or None,
                "modifiers": modifiers,
                "predicate": predicate,
                "operands": operands,
                "types": types,
                "dtype": dtype,
                "operand_facts": [
                    {
                        "text": operand,
                        "registers": _REGISTER.findall(operand),
                        "type": "address"
                        if operand.startswith("[")
                        else "pred"
                        if not index and base == "setp"
                        else (types[-1] if index else types[0])
                        if types and not reason
                        else None,
                    }
                    for index, operand in enumerate(operands)
                ],
                "element_bits": bits,
                "width_bits": bits * vector if bits is not None else None,
                "address_space": space,
                "vector": vector,
                "effect": effect,
                "address": next(
                    (item for item in operands if item.startswith("[")), None
                ),
                "span": [
                    first_line,
                    begin - lines[first_line - 1] + 1,
                    last_line,
                    last - lines[last_line - 1] + 1,
                ],
                "source": location,
                "source_chain": source_chain,
                "raw": statement,
                "opaque": reason,
            }
        )

    edges = []
    for site in sites:
        index, base, guard = site["id"], site["base"], site["predicate"]
        if base in {"bra", "brx"}:
            operands = site["operands"]
            destinations = (
                operands[:1]
                if base == "bra"
                else tables.get(operands[-1], ())
                if operands
                else ()
            )
            for label in destinations or (None,):
                target = labels.get(label)
                edges.append(
                    {
                        "from": index,
                        "to": target if target != len(sites) else None,
                        "guard": guard,
                        "kind": "branch",
                    }
                )
        if base in {"ret", "exit", "trap"}:
            edges.append(
                {"from": index, "to": None, "guard": guard, "kind": "terminal"}
            )
        if (
            base not in {"bra", "brx", "ret", "exit", "trap"} or guard
        ) and index + 1 < len(sites):
            inverse = (
                ("@" + guard[2:] if guard.startswith("@!") else "@!" + guard[1:])
                if guard
                else None
            )
            edges.append(
                {
                    "from": index,
                    "to": index + 1,
                    "guard": inverse
                    if base in {"bra", "brx", "ret", "exit", "trap"}
                    else None,
                    "kind": "fallthrough",
                }
            )
    return {"sites": sites, "labels": labels, "edges": edges, "directives": directives}


def summarize_sites(sites):
    counts = Counter(dict.fromkeys(_COUNTS, 0))
    for site in sites:
        base, modifiers = site["base"], site["modifiers"]
        if base in {"ld", "ldu", "st"} and site["address_space"] == "global":
            direction = "stores" if base == "st" else "loads"
            counts[f"global_{direction}"] += 1
            counts[f"vector_global_{direction}"] += site["vector"] > 1
            counts[f"scalar_b16_{direction}"] += (
                site["vector"] == 1 and site["dtype"] == "b16"
            )
        counts["div_full_f32"] += (
            base == "div" and "full" in modifiers and site["dtype"] == "f32"
        )
        counts["div_rn_f32"] += (
            base == "div" and "rn" in modifiers and site["dtype"] == "f32"
        )
        counts["shared_atomics"] += (
            site["effect"] == "atomic" and site["address_space"] == "shared"
        )
        counts["tensor_sites"] += base in {"mma", "wmma", "wgmma"}
        counts["opaque_sites"] += site["opaque"] is not None
    return dict(counts)


def inventory(ptx_dir, launch_contract=None, lifted=()):
    """Join optional launch and lift receipts by exact PTX digest, never name alone."""
    ptx_dir = Path(ptx_dir)
    paths = sorted(ptx_dir.rglob("*.ptx"))
    if not paths:
        raise ValueError("no PTX dumps found")
    contracts = launch_contract or {}
    lift_by_key = {}
    for row in lifted:
        key = row["sha256"], row["entry"]
        if key in lift_by_key:
            raise ValueError("duplicate lift receipt")
        lift_by_key[key] = row
    rows, totals, seen = [], Counter(), set()
    for path in paths:
        data = path.read_bytes()
        digest = sha256(data).hexdigest()
        parsed = scan_sites(data.decode("utf-8"))
        sites = [site for fn in parsed["functions"] for site in fn["sites"]]
        counts = summarize_sites(sites)
        tag = (
            "unknown"
            if parsed["failures"] or any(site["opcode"] is None for site in sites)
            else "exact_under"
        )
        directives = parsed["directives"]
        entries = {
            fn["name"]: fn["launch_limits"]
            for fn in parsed["functions"]
            if fn["kind"] == "entry"
        }
        dimensions = next(iter(entries.values())) if len(entries) == 1 else {}
        track = path.stem.split("__")[0]
        seen.add(track)
        relative = path.relative_to(ptx_dir).as_posix()
        join = contracts.get(relative)
        runtime = (
            metric("measured", join["launch"], receipt=join["receipt"])
            if join
            and join.get("ptx_sha256") == digest
            and join.get("receipt")
            and join.get("launch")
            else metric("unknown", reason="no digest-matched runtime launch receipt")
        )
        if runtime["tag"] == "measured":
            limits = entries.get(join.get("entry"), dimensions)
            block = join["launch"].get("block")
            if block is not None:
                if len(block) != 3 or any(type(n) is not int or n <= 0 for n in block):
                    raise ValueError(
                        "runtime block must contain three positive dimensions"
                    )
                required, maximum = limits.get("reqntid"), limits.get("maxntid")
                if (
                    required
                    and list(block) != [*required, *([1] * (3 - len(required)))]
                ) or (maximum and prod(block) > prod(maximum)):
                    runtime = metric(
                        "unknown",
                        reason="runtime receipt conflicts with PTX launch directive",
                    )
        for fn in parsed["functions"]:
            lift = lift_by_key.get((digest, fn["name"]))
            if lift:
                fn["lift"] = {
                    "reported_original_sites": lift["counts"]["instructions"],
                    "frontend_sites": lift["frontend_instructions"],
                    "lift_ok": lift["lift"],
                    "provenance": lift.get("provenance"),
                }
        rows.append(
            {
                "file": relative,
                "track": track,
                "track_name": TRACKS.get(track),
                "sha256": digest,
                "target": next(
                    (d["value"] for d in directives if d["directive"] == ".target"),
                    None,
                ),
                "static_sites": metric(
                    tag, len(sites), scope="lexed source sites; not an issue count"
                ),
                "counts": metric(tag, counts, scope="lexed source sites"),
                "launch": {
                    **dimensions,
                    "runtime": runtime,
                    "entry_limits": entries,
                    "note": ".maxntid bounds legal launches; .reqntid requires dimensions but is not a runtime receipt.",
                },
                **parsed,
            }
        )
        totals.update(counts)
    return {
        "schema": VOCABULARY,
        "rows": rows,
        "totals": metric(
            "unknown"
            if any(row["counts"]["tag"] == "unknown" for row in rows)
            else "exact_under",
            dict(totals),
            scope="sum of lexed source sites",
        ),
        "coverage_gaps": [
            {"track": name, "tag": "unknown", "reason": "no PTX dump"}
            for track, name in TRACKS.items()
            if track not in seen
        ],
    }
