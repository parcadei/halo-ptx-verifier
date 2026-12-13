"""Compile only the two TensorLean imports into an out-of-tree olean directory.

Lake 4.34.1 does not accept build -j; Lean runs sequentially with four threads.
"""

import argparse
import os
import subprocess
from pathlib import Path


def build(vendor: Path, output: Path) -> None:
    vendor, output = vendor.resolve(), output.resolve()
    if output.is_relative_to(vendor.parent):
        raise ValueError("the olean directory must be outside vendor/TensorLean")
    output.mkdir(parents=True, exist_ok=True)
    toolchain = (vendor / "lean-toolchain").read_text().strip()
    packages = sorted((vendor / ".lake/packages").iterdir())
    env = {
        **os.environ,
        "LEAN_SRC_PATH": os.pathsep.join(map(str, [vendor, *packages])),
        "LEAN_PATH": os.pathsep.join(
            [str(output)]
            + [
                str(path)
                for path in sorted(vendor.glob(".lake/packages/*/.lake/build/lib/lean"))
            ]
        ),
    }

    def lean(*args, **kwargs):
        return subprocess.run(
            ["elan", "run", toolchain, "lean", "-j", "4", *args],
            cwd=vendor,
            env=env,
            check=True,
            **kwargs,
        )

    built = set()

    def compile_module(source: Path) -> None:
        if source in built:
            return
        imports = lean("--src-deps", source, capture_output=True, text=True).stdout
        for line in imports.splitlines():
            dependency = Path(line).resolve()
            if dependency.is_relative_to(vendor) and not dependency.is_relative_to(
                vendor / ".lake"
            ):
                compile_module(dependency)
        olean = output / source.relative_to(vendor).with_suffix(".olean")
        olean.parent.mkdir(parents=True, exist_ok=True)
        lean("-DautoImplicit=false", "-o", olean, source)
        built.add(source)

    for target in ("Frontend.lean", "PtxSemSemantics.lean"):
        compile_module(vendor / target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--source",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "vendor/TensorLean/lean",
    )
    args = parser.parse_args()
    build(args.source, args.output)
