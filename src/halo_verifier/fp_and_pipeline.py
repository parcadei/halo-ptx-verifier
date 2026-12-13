"""Audit normal-RN reduction bounds and explicit-stream launch contracts."""

import argparse
import json
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path

import z3

from ._smt import Inconclusive, witness

FP32_U = Fraction(1, 2**24)
BF16_U = Fraction(1, 2**8)


def _gamma(steps: int, unit_roundoff: Fraction) -> Fraction | None:
    ku = steps * unit_roundoff
    return ku / (1 - ku) if ku < 1 else None


def compare_roundoff(
    terms: int, depth: int, unit_roundoff: Fraction = FP32_U
) -> dict[str, int | str | None]:
    """Compare absolute bounds with the same sum of absolute input magnitudes."""
    if terms < 1 or not (terms - 1).bit_length() <= depth <= terms - 1:
        raise ValueError("depth must be between ceil(log2(terms)) and terms - 1")
    if not isinstance(unit_roundoff, Fraction):
        raise TypeError("unit roundoff must be an exact Fraction")
    if not 0 < unit_roundoff < 1:
        raise ValueError("unit roundoff must be between zero and one")
    gamma_tree = _gamma(depth, unit_roundoff)
    gamma_linear = _gamma(terms - 1, unit_roundoff)
    return {
        "terms": terms,
        "depth": depth,
        "linear_steps": terms - 1,
        "unit_roundoff": str(unit_roundoff),
        "gamma_tree": str(gamma_tree) if gamma_tree is not None else None,
        "gamma_linear": str(gamma_linear) if gamma_linear is not None else None,
        "linear_over_tree": (
            str(gamma_linear / gamma_tree)
            if gamma_linear is not None and gamma_tree
            else None
        ),
    }


@dataclass(frozen=True)
class ByteSpan:
    lo: int
    hi: int

    def __post_init__(self):
        if not isinstance(self.lo, int) or not isinstance(self.hi, int):
            raise TypeError("byte span endpoints must be integers")
        if not 0 <= self.lo < self.hi:
            raise ValueError("byte spans must be nonempty, nonnegative and half-open")

    def contains(self, addr):
        return z3.And(self.lo <= addr, addr < self.hi)


@dataclass(frozen=True)
class Launch:
    name: str
    stream: str
    writes: tuple[ByteSpan, ...] = ()


@dataclass(frozen=True)
class RecordEvent:
    stream: str
    event: str


@dataclass(frozen=True)
class WaitEvent:
    stream: str
    event: str


@dataclass(frozen=True)
class Handoff:
    producer: str
    consumer: str
    reads: ByteSpan


@dataclass(frozen=True)
class PipelineViolation:
    code: str
    producer: str
    consumer: str
    witness: dict[str, int]
    writer: str | None = None


def check_pipeline(
    commands: tuple[Launch | RecordEvent | WaitEvent, ...],
    handoffs: tuple[Handoff, ...],
) -> list[PipelineViolation]:
    """Find possible violations for a fixed submission trace.

    A producer initializes all its declared write bytes. A third-party writer
    may write any declared byte at any time during its launch. The consumer
    may read its handoff at any time during its launch. Launch completion
    includes all declared writes; hidden streams and async work are not modeled.
    """
    starts = [z3.Int(f"start_{i}") for i in range(len(commands))]
    finishes = [z3.Int(f"finish_{i}") for i in range(len(commands))]
    constraints = [z3.And(0 <= s, s < f) for s, f in zip(starts, finishes)]
    launches: dict[str, tuple[int, Launch]] = {}
    stream_tail: dict[str, int] = {}
    records: dict[str, int] = {}
    for i, command in enumerate(commands):
        if command.stream in stream_tail:
            constraints.append(finishes[stream_tail[command.stream]] < starts[i])
        stream_tail[command.stream] = i

        if isinstance(command, Launch):
            if command.name in launches:
                raise ValueError(f"duplicate launch name: {command.name}")
            launches[command.name] = (i, command)
        elif isinstance(command, RecordEvent):
            records[command.event] = i
        elif command.event in records:
            # A wait binds only to the last record submitted before it.
            constraints.append(finishes[records[command.event]] < starts[i])

    issues = []
    addr, produced_at, write_at, read_at = z3.Ints("byte produced_at write_at read_at")
    for handoff in handoffs:
        producer, consumer = handoff.producer, handoff.consumer
        if producer == consumer or producer not in launches or consumer not in launches:
            raise ValueError(
                "handoff needs distinct, known producer and consumer launches"
            )
        p, source = launches[producer]
        c, _ = launches[consumer]
        in_handoff = handoff.reads.contains(addr)

        uninitialized = witness(
            [
                in_handoff,
                z3.Not(z3.Or(*(span.contains(addr) for span in source.writes))),
            ],
            byte=addr,
        )
        if uninitialized is not None:
            issues.append(
                PipelineViolation(
                    "uninitialized_handoff", producer, consumer, uninitialized
                )
            )

        unordered = witness(
            [
                *constraints,
                starts[c] < read_at,
                read_at < finishes[c],
                starts[p] < produced_at,
                produced_at < finishes[p],
                read_at < produced_at,
            ],
            producer_start=starts[p],
            producer_finish=finishes[p],
            consumer_start=starts[c],
            consumer_finish=finishes[c],
            produced_at=produced_at,
            read_at=read_at,
        )
        if unordered is not None:
            issues.append(
                PipelineViolation("unordered_producer", producer, consumer, unordered)
            )

        for writer, (w, launch) in launches.items():
            if w in (p, c) or not launch.writes:
                continue
            clobber = witness(
                [
                    *constraints,
                    in_handoff,
                    z3.Or(*(span.contains(addr) for span in source.writes)),
                    z3.Or(*(span.contains(addr) for span in launch.writes)),
                    starts[p] < produced_at,
                    produced_at < finishes[p],
                    starts[w] < write_at,
                    write_at < finishes[w],
                    starts[c] < read_at,
                    read_at < finishes[c],
                    produced_at < write_at,
                    write_at < read_at,
                ],
                byte=addr,
                produced_at=produced_at,
                write_at=write_at,
                read_at=read_at,
            )
            if clobber is not None:
                issues.append(
                    PipelineViolation(
                        "workspace_clobber", producer, consumer, clobber, writer
                    )
                )
    return issues


def audit() -> dict:
    live = ByteSpan(4096, 4352)
    producer = Launch("grouped_gemm", "producer", (live,))
    consumer = Launch("moe_gather_reduce", "consumer")
    record = RecordEvent(producer.stream, "output_ready")
    wait = WaitEvent(consumer.stream, record.event)
    handoffs = (Handoff(producer.name, consumer.name, live),)
    cases = {
        "same_stream": (
            producer,
            Launch(consumer.name, producer.stream),
        ),
        "cross_stream_event": (
            producer,
            record,
            wait,
            Launch("workspace", consumer.stream, (ByteSpan(4352, 4608),)),
            consumer,
        ),
        "cross_stream_no_event": (producer, consumer),
        "aliased_workspace": (
            producer,
            record,
            wait,
            Launch("workspace", consumer.stream, (ByteSpan(4224, 4480),)),
            consumer,
        ),
    }
    return {
        "model": "Declared launch contracts and offline stage bounds, not a GPU run or ABI proof.",
        "roundoff": {
            "fused_relu2": {
                **compare_roundoff(1, 0),
                "stage": "No summation. FP32 select and square followed by a BF16 RN-even store.",
                "cast_bound_fp32_significand_ulp": 2**15,
                "cast_unit_roundoff_for_normal_values": str(BF16_U),
            },
            "fused_add_rmsnorm": {
                **compare_roundoff(128, 7),
                "stage": "SM90 sum of 128 already-rounded lane partials per row.",
                "warp_adds": 5,
                "cross_warp_adds": 2,
                "lane_local_roundings": 8,
                "lane_local_gamma": str(_gamma(8, FP32_U)),
                "excluded": (
                    "Residual addition, normalization and output cast are outside these "
                    "bounds. A positive "
                    "exact denominator does not rule out FTZ; the rsqrt approximation "
                    "and a lower bound on the rounded denominator must be checked separately."
                ),
            },
        },
        "pipelines": {
            name: [asdict(issue) for issue in check_pipeline(commands, handoffs)]
            for name, commands in cases.items()
        },
    }


def write_audit(report: dict, destination: Path):
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "fp_pipeline_audit.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    lines = [
        "# Round-off and launch pipeline audit",
        "",
        report["model"],
        "",
        "## Reduction bounds",
        "",
        (
            "Each gamma multiplies the same sum of absolute stage inputs. The formula "
            "assumes normal round-to-nearest adds without underflow or overflow and "
            "requires steps × unit roundoff < 1. See "
            "[Higham, §4.6](https://doi.org/10.1137/1.9780898718027)."
        ),
        "",
        "| Kernel | Terms | Tree depth | Linear steps | Tree gamma | Linear gamma | Linear / tree |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for kernel, row in report["roundoff"].items():
        columns = (
            "terms",
            "depth",
            "linear_steps",
            "gamma_tree",
            "gamma_linear",
            "linear_over_tree",
        )
        vals = " | ".join(
            str(row[key]) if row[key] is not None else "N/A" for key in columns
        )
        lines.append(f"| `{kernel}` | {vals} |")
    relu = report["roundoff"]["fused_relu2"]
    rms = report["roundoff"]["fused_add_rmsnorm"]
    lines += [
        "",
        (
            f"- `fused_relu2`: {relu['stage']} The store cast contributes at most "
            f"{relu['cast_bound_fp32_significand_ulp']} FP32 significand ULP "
            "in the finite lattice model; there is no reduction improvement factor."
        ),
        (
            f"- `fused_add_rmsnorm`: {rms['stage']} The local "
            "[SM90 PTX](ptx_dumps/sm90/track04__fused_add_rmsnorm.ptx) "
            f"has {rms['warp_adds']} warp adds and {rms['cross_warp_adds']} cross-warp adds "
            f"per leaf path. The preceding lane-local square and seven serial FMAs "
            f"add a separate gamma_{rms['lane_local_roundings']} = {rms['lane_local_gamma']} "
            "times the sum of exact squares of the rounded residuals, under the same "
            f"normal-RN assumptions. {rms['excluded']}"
        ),
        (
            "- FP8 proofs cover the [E4M3 and E5M2 bit budgets](https://arxiv.org/abs/2209.05433) "
            "and exact dyadic block-exponent scaling, not hardware quantization."
        ),
        "",
        "## Launch contracts",
        "",
        (
            "The examples use synthetic byte spans. An event wait binds to a prior "
            "record of the same event; submitting kernels in order on different "
            "streams does not order execution. See the "
            "[CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html)."
        ),
        "",
        "| Example | Result | Z3 witness |",
        "| --- | --- | --- |",
    ]
    for name, issues in report["pipelines"].items():
        if not issues:
            lines.append(f"| `{name}` | Accepted | None |")
        for issue in issues:
            model = ", ".join(
                f"{key}={value}" for key, value in issue["witness"].items()
            )
            lines.append(f"| `{name}` | Rejected: `{issue['code']}` | `{model}` |")
    (destination / "fp_pipeline_audit.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()
    try:
        report = audit()
    except Inconclusive as exc:
        parser.exit(1, f"Pipeline audit inconclusive: {exc}\n")
    write_audit(report, args.out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
