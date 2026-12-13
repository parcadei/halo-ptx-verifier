# Copyright 2026 Halo PTX Verifier Contributors.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0

"""Z3-backed Grab-Drop-Glue taped dataflow & Play #5 pre-allocation admission checker.

Grounded in Abbott & Zardini (2026), *"Grab, Drop, Glue: Formalizing Deep Learning's
Data Flows"* (arXiv:2612.04311v1), and applied to Halo training-step schedules:

1. **Grab (FSDP/EP parameter shard leases):** proves no grabbed weight shard is
   unsharded/freed or mutated before its backward consumer completes.
2. **Drop (LIFO activation tape + CUDA-Graph / staging pool reuse):** proves strict
   LIFO nesting, no physical pool-slot overwrite while a taped activation is live,
   and recompute-thunk dependency liveness (HTC congruence ``≈_Γ`` / TapeSAC).
3. **Phase Peak Admission (VRAM + Host Pinned):** proves concurrent live GPU bytes
   and host-pinned offload bytes never exceed phase budgets across all schedule steps.
4. **Play #5 Collective Admission Consensus:** proves all ranks in a collective group
   unanimously admit or unanimously refuse a fast path, preventing split-rank deadlock.
"""

from __future__ import annotations

import bisect
import json
import math
import re
import subprocess
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import z3

# Bound Z3 memory and runtime strictly (512 MB cap, 2000 ms per query).
Z3_MEMORY_MAX_MB = 512
Z3_TIMEOUT_MS = 2000
z3.set_param("memory_max_size", Z3_MEMORY_MAX_MB)

StorageTier = Literal["vram", "host_offload", "recompute"]
AssignmentAction = Literal["keep_vram", "offload_host", "recompute"]

MIB = 1024 * 1024
GIB = 1024 * 1024 * 1024

# NVIDIA Hopper (SM90) architectural register file limits (PTX ISA / Hopper Tuning Guide):
# 255 32-bit registers/thread max; 128 regs/thread preserves >= 2 CTAs/SM occupancy at 256 threads.
SM90_ARCH_MAX_REGS_PER_THREAD = 255
SM90_DEFAULT_REG_CAP = 128

AXIOM_RE = re.compile(
    r"'([^']+)' (?:does not depend on any axioms|depends on axioms: \[([^\]]+)\])"
)
KERNEL_AXIOMS = {"propext", "Classical.choice", "Quot.sound"}


class InconclusiveQuery(RuntimeError):
    """Raised if Z3 returns unknown within the 2000 ms timeout budget."""


@dataclass(frozen=True)
class ParameterGrab:
    """A parameter/weight shard grabbed for forward and held through backward."""

    shard_id: str
    grab_step: int
    bwd_use_step: int
    free_step: int
    bytes: int


@dataclass(frozen=True)
class TapeSlot:
    """An activation slot dropped on forward and popped in LIFO order on backward."""

    uid: str
    pool_slot_id: int
    storage: StorageTier
    fwd_push_step: int
    bwd_pop_step: int
    bytes: int
    recompute_deps: tuple[str, ...] = ()


@dataclass(frozen=True)
class PoolWrite:
    """A physical buffer write/reuse (e.g. CUDA-Graph buffer or optimizer slot reuse)."""

    label: str
    pool_slot_id: int
    write_step: int


@dataclass(frozen=True)
class PhaseBudget:
    """Memory capacity bounds for a training phase (e.g. 32768x1 long-context step)."""

    phase_name: str
    seq_len: int
    micro_batch: int
    max_vram_bytes: int
    max_host_pinned_bytes: int


@dataclass(frozen=True)
class RankAdmission:
    """Per-rank Play #5 pre-allocation admission decision."""

    rank_id: int
    free_vram_bytes: int
    free_host_bytes: int
    required_vram_bytes: int
    required_host_bytes: int
    admitted_fast_path: bool


@dataclass(frozen=True)
class TapedSchedule:
    """Complete finite Grab-Drop-Glue schedule for a training step."""

    name: str
    description: str
    grabs: tuple[ParameterGrab, ...]
    slots: tuple[TapeSlot, ...]
    pool_writes: tuple[PoolWrite, ...]
    budget: PhaseBudget
    ranks: tuple[RankAdmission, ...]


@dataclass(frozen=True)
class Violation:
    """A concrete SAT counterexample witness from Z3."""

    code: str
    message: str
    witness: dict[str, Any]


@dataclass(frozen=True)
class ScheduleCheckResult:
    """Deterministic verification outcome for a single TapedSchedule."""

    schedule_name: str
    verdict: Literal["UNSAT", "SAT"]
    safe: bool
    violations: tuple[Violation, ...]
    peak_vram_bytes: int
    peak_host_pinned_bytes: int
    tape_depth: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "schedule_name": self.schedule_name,
            "verdict": self.verdict,
            "safe": self.safe,
            "peak_vram_bytes": self.peak_vram_bytes,
            "peak_host_pinned_bytes": self.peak_host_pinned_bytes,
            "tape_depth": self.tape_depth,
            "violations": [asdict(v) for v in self.violations],
        }


def _new_solver() -> z3.Solver:
    solver = z3.Solver()
    solver.set(timeout=Z3_TIMEOUT_MS)
    return solver


def _check_grab_safety(schedule: TapedSchedule) -> list[Violation]:
    """Query Z3 for any parameter grab freed/unsharded before its backward consumer."""
    if not schedule.grabs:
        return []
    solver = _new_solver()
    idx = z3.Int("grab_idx")
    grab_step = z3.Int("grab_step")
    bwd_use = z3.Int("bwd_use_step")
    free_step = z3.Int("free_step")

    cases = []
    for i, g in enumerate(schedule.grabs):
        cases.append(
            z3.And(
                idx == i,
                grab_step == g.grab_step,
                bwd_use == g.bwd_use_step,
                free_step == g.free_step,
            )
        )
    solver.add(z3.Or(*cases))
    # Violation: freed before or at backward use, or grabbed after backward use.
    solver.add(z3.Or(free_step <= bwd_use, grab_step > bwd_use))

    res = solver.check()
    if res == z3.unsat:
        return []
    if res != z3.sat:
        raise InconclusiveQuery(f"grab_safety: {solver.reason_unknown()}")

    m = solver.model()
    bad_idx = m.eval(idx, model_completion=True).as_long()
    g = schedule.grabs[bad_idx]
    return [
        Violation(
            code="premature_free_grab",
            message=(
                f"Shard '{g.shard_id}' freed at step {g.free_step} before backward "
                f"consumer at step {g.bwd_use_step} (grabbed at {g.grab_step})."
            ),
            witness={
                "shard_id": g.shard_id,
                "grab_step": m.eval(grab_step, model_completion=True).as_long(),
                "free_step": m.eval(free_step, model_completion=True).as_long(),
                "bwd_use_step": m.eval(bwd_use, model_completion=True).as_long(),
            },
        )
    ]


def _check_lifo_and_pool_overwrite(schedule: TapedSchedule) -> list[Violation]:
    """Query Z3 for LIFO order inversion, physical pool-slot overwrite, or evicted recompute deps."""
    violations: list[Violation] = []
    slots = schedule.slots
    if not slots:
        return violations

    # 1. Laminar LIFO nesting: push_i < pop_i and no crossing intervals
    #    (if push_i < push_j < pop_i then pop_j < pop_i; disjoint push_i < pop_i <= push_j is valid).
    solver = _new_solver()
    i_var, j_var = z3.Ints("slot_i slot_j")
    push_i, pop_i, push_j, pop_j = z3.Ints("push_i pop_i push_j pop_j")

    pair_cases = []
    for i, si in enumerate(slots):
        for j, sj in enumerate(slots):
            pair_cases.append(
                z3.And(
                    i_var == i,
                    j_var == j,
                    push_i == si.fwd_push_step,
                    pop_i == si.bwd_pop_step,
                    push_j == sj.fwd_push_step,
                    pop_j == sj.bwd_pop_step,
                )
            )
    solver.add(z3.Or(*pair_cases))
    solver.add(
        z3.Or(
            push_i >= pop_i,
            z3.And(push_i < push_j, push_j < pop_i, pop_j >= pop_i),
        )
    )
    res = solver.check()
    if res == z3.sat:
        m = solver.model()
        si = slots[m.eval(i_var, model_completion=True).as_long()]
        sj = slots[m.eval(j_var, model_completion=True).as_long()]
        violations.append(
            Violation(
                code="lifo_order_inversion",
                message=(
                    f"LIFO tape violation between '{si.uid}' ({si.fwd_push_step}->{si.bwd_pop_step}) "
                    f"and '{sj.uid}' ({sj.fwd_push_step}->{sj.bwd_pop_step})."
                ),
                witness={
                    "outer_slot": si.uid,
                    "inner_slot": sj.uid,
                    "push_i": m.eval(push_i, model_completion=True).as_long(),
                    "pop_i": m.eval(pop_i, model_completion=True).as_long(),
                    "push_j": m.eval(push_j, model_completion=True).as_long(),
                    "pop_j": m.eval(pop_j, model_completion=True).as_long(),
                },
            )
        )
    elif res != z3.unsat:
        raise InconclusiveQuery(f"lifo_order: {solver.reason_unknown()}")

    # 2. Physical pool-slot overwrite (CUDA-Graph / staging pool reuse before backward pop).
    if schedule.pool_writes:
        solver = _new_solver()
        s_idx, w_idx = z3.Ints("slot_idx write_idx")
        s_pool, w_pool = z3.Ints("slot_pool write_pool")
        push_t, pop_t, write_t = z3.Ints("fwd_push_step bwd_pop_step write_step")

        slot_cases = [
            z3.And(
                s_idx == i,
                s_pool == s.pool_slot_id,
                push_t == s.fwd_push_step,
                pop_t == s.bwd_pop_step,
            )
            for i, s in enumerate(slots)
            if s.storage != "recompute"
        ]
        write_cases = [
            z3.And(
                w_idx == k,
                w_pool == w.pool_slot_id,
                write_t == w.write_step,
            )
            for k, w in enumerate(schedule.pool_writes)
        ]
        if slot_cases and write_cases:
            solver.add(z3.Or(*slot_cases))
            solver.add(z3.Or(*write_cases))
            solver.add(s_pool == w_pool, push_t < write_t, write_t < pop_t)

            res = solver.check()
            if res == z3.sat:
                m = solver.model()
                s = slots[m.eval(s_idx, model_completion=True).as_long()]
                w = schedule.pool_writes[m.eval(w_idx, model_completion=True).as_long()]
                violations.append(
                    Violation(
                        code="lifo_slot_overwrite",
                        message=(
                            f"Pool write '{w.label}' overwrites pool slot {w.pool_slot_id} "
                            f"at step {w.write_step} while taped slot '{s.uid}' is live "
                            f"({s.fwd_push_step}..{s.bwd_pop_step})."
                        ),
                        witness={
                            "slot_uid": s.uid,
                            "writer_label": w.label,
                            "pool_slot_id": m.eval(
                                s_pool, model_completion=True
                            ).as_long(),
                            "fwd_push_step": m.eval(
                                push_t, model_completion=True
                            ).as_long(),
                            "write_step": m.eval(
                                write_t, model_completion=True
                            ).as_long(),
                            "bwd_pop_step": m.eval(
                                pop_t, model_completion=True
                            ).as_long(),
                        },
                    )
                )
            elif res != z3.unsat:
                raise InconclusiveQuery(f"pool_overwrite: {solver.reason_unknown()}")

    # 3. Recompute dependency liveness (HTC Drop-vs-Recompute congruence).
    slot_by_uid = {s.uid: s for s in slots}
    recompute_pairs: list[tuple[TapeSlot, str]] = [
        (s, dep) for s in slots if s.storage == "recompute" for dep in s.recompute_deps
    ]
    if recompute_pairs:
        solver = _new_solver()
        p_idx = z3.Int("recompute_pair_idx")
        dep_exists = z3.Bool("dep_exists")
        dep_push, dep_pop, rec_push, rec_pop = z3.Ints(
            "dep_push dep_pop rec_push rec_pop"
        )
        cases = []
        for idx_p, (rec_slot, dep_uid) in enumerate(recompute_pairs):
            dep_slot = slot_by_uid.get(dep_uid)
            if dep_slot is None:
                cases.append(
                    z3.And(
                        p_idx == idx_p,
                        dep_exists == z3.BoolVal(False),
                        dep_push == -1,
                        dep_pop == -1,
                        rec_push == rec_slot.fwd_push_step,
                        rec_pop == rec_slot.bwd_pop_step,
                    )
                )
            else:
                cases.append(
                    z3.And(
                        p_idx == idx_p,
                        dep_exists == z3.BoolVal(True),
                        dep_push == dep_slot.fwd_push_step,
                        dep_pop == dep_slot.bwd_pop_step,
                        rec_push == rec_slot.fwd_push_step,
                        rec_pop == rec_slot.bwd_pop_step,
                    )
                )
        solver.add(z3.Or(*cases))
        solver.add(
            z3.Or(
                z3.Not(dep_exists),
                dep_push > rec_push,
                dep_pop < rec_pop,
            )
        )
        res = solver.check()
        if res == z3.sat:
            m = solver.model()
            rec_slot, dep_uid = recompute_pairs[
                m.eval(p_idx, model_completion=True).as_long()
            ]
            violations.append(
                Violation(
                    code="recompute_dep_not_live",
                    message=(
                        f"Recompute slot '{rec_slot.uid}' requires dependency '{dep_uid}' "
                        f"which is not live across its backward recomputation."
                    ),
                    witness={
                        "recompute_slot": rec_slot.uid,
                        "dep_uid": dep_uid,
                        "rec_push": m.eval(rec_push, model_completion=True).as_long(),
                        "rec_pop": m.eval(rec_pop, model_completion=True).as_long(),
                        "dep_push": m.eval(dep_push, model_completion=True).as_long(),
                        "dep_pop": m.eval(dep_pop, model_completion=True).as_long(),
                    },
                )
            )
        elif res != z3.unsat:
            raise InconclusiveQuery(f"recompute_deps: {solver.reason_unknown()}")

    return violations


def _compute_peak_bytes(schedule: TapedSchedule) -> tuple[int, int, int]:
    """Compute exact peak live VRAM bytes, peak host-pinned bytes, and max step."""
    steps = {0}
    for g in schedule.grabs:
        steps.update((g.grab_step, g.bwd_use_step, g.free_step))
    for s in schedule.slots:
        steps.update((s.fwd_push_step, s.bwd_pop_step))
    for w in schedule.pool_writes:
        steps.add(w.write_step)

    max_step = max(steps)
    peak_vram = 0
    peak_host = 0
    for t in range(max_step + 1):
        vram = sum(
            g.bytes for g in schedule.grabs if g.grab_step <= t < g.free_step
        ) + sum(
            s.bytes
            for s in schedule.slots
            if s.storage == "vram" and s.fwd_push_step <= t < s.bwd_pop_step
        )
        host = sum(
            s.bytes
            for s in schedule.slots
            if s.storage == "host_offload" and s.fwd_push_step <= t < s.bwd_pop_step
        )
        peak_vram = max(peak_vram, vram)
        peak_host = max(peak_host, host)
    return peak_vram, peak_host, max_step


def _check_phase_peak_memory(schedule: TapedSchedule, max_step: int) -> list[Violation]:
    """Query Z3 for any step t where concurrent live VRAM or host-pinned bytes exceed budget."""
    solver = _new_solver()
    t = z3.Int("step")
    solver.add(t >= 0, t <= max_step)

    vram_terms = [
        z3.If(z3.And(g.grab_step <= t, t < g.free_step), g.bytes, 0)
        for g in schedule.grabs
    ] + [
        z3.If(z3.And(s.fwd_push_step <= t, t < s.bwd_pop_step), s.bytes, 0)
        for s in schedule.slots
        if s.storage == "vram"
    ]
    host_terms = [
        z3.If(z3.And(s.fwd_push_step <= t, t < s.bwd_pop_step), s.bytes, 0)
        for s in schedule.slots
        if s.storage == "host_offload"
    ]

    live_vram = z3.Sum(*vram_terms) if vram_terms else z3.IntVal(0)
    live_host = z3.Sum(*host_terms) if host_terms else z3.IntVal(0)

    vram_var = z3.Int("live_vram_bytes")
    host_var = z3.Int("live_host_pinned_bytes")
    solver.add(vram_var == live_vram, host_var == live_host)
    solver.add(
        z3.Or(
            vram_var > schedule.budget.max_vram_bytes,
            host_var > schedule.budget.max_host_pinned_bytes,
        )
    )

    res = solver.check()
    if res == z3.unsat:
        return []
    if res != z3.sat:
        raise InconclusiveQuery(f"phase_peak_memory: {solver.reason_unknown()}")

    m = solver.model()
    step_val = m.eval(t, model_completion=True).as_long()
    vram_val = m.eval(vram_var, model_completion=True).as_long()
    host_val = m.eval(host_var, model_completion=True).as_long()
    return [
        Violation(
            code="phase_peak_oom",
            message=(
                f"Phase '{schedule.budget.phase_name}' ({schedule.budget.seq_len}x"
                f"{schedule.budget.micro_batch}) exceeds memory budget at step {step_val}: "
                f"VRAM {vram_val // MIB} MiB / {schedule.budget.max_vram_bytes // MIB} MiB, "
                f"Host {host_val // MIB} MiB / {schedule.budget.max_host_pinned_bytes // MIB} MiB."
            ),
            witness={
                "phase_name": schedule.budget.phase_name,
                "seq_len": schedule.budget.seq_len,
                "micro_batch": schedule.budget.micro_batch,
                "step": step_val,
                "live_vram_bytes": vram_val,
                "max_vram_bytes": schedule.budget.max_vram_bytes,
                "live_host_pinned_bytes": host_val,
                "max_host_pinned_bytes": schedule.budget.max_host_pinned_bytes,
            },
        )
    ]


def _check_play5_rank_consensus(schedule: TapedSchedule) -> list[Violation]:
    """Query Z3 for split-rank Play #5 pre-allocation admission or unsafe local admission."""
    if not schedule.ranks:
        return []

    solver = _new_solver()
    ra, rb = z3.Ints("rank_a rank_b")
    admit_a, admit_b = z3.Bools("admit_a admit_b")
    free_v_a, req_v_a = z3.Ints("free_vram_a req_vram_a")
    free_h_a, req_h_a = z3.Ints("free_host_a req_host_a")
    free_v_b = z3.Int("free_vram_b")

    cases_a = [
        z3.And(
            ra == r.rank_id,
            admit_a == z3.BoolVal(r.admitted_fast_path),
            free_v_a == r.free_vram_bytes,
            req_v_a == r.required_vram_bytes,
            free_h_a == r.free_host_bytes,
            req_h_a == r.required_host_bytes,
        )
        for r in schedule.ranks
    ]
    cases_b = [
        z3.And(
            rb == r.rank_id,
            admit_b == z3.BoolVal(r.admitted_fast_path),
            free_v_b == r.free_vram_bytes,
        )
        for r in schedule.ranks
    ]
    solver.add(z3.Or(*cases_a), z3.Or(*cases_b))
    # Violation: split-rank disagreement (one admits, one refuses -> collective deadlock),
    # OR a rank admits fast path without sufficient VRAM/host headroom.
    solver.add(
        z3.Or(
            z3.And(admit_a, z3.Not(admit_b)),
            z3.And(admit_a, z3.Or(free_v_a < req_v_a, free_h_a < req_h_a)),
        )
    )

    res = solver.check()
    if res == z3.unsat:
        return []
    if res != z3.sat:
        raise InconclusiveQuery(f"play5_consensus: {solver.reason_unknown()}")

    m = solver.model()
    rank_a_val = m.eval(ra, model_completion=True).as_long()
    rank_b_val = m.eval(rb, model_completion=True).as_long()
    admit_a_val = bool(m.eval(admit_a, model_completion=True))
    admit_b_val = bool(m.eval(admit_b, model_completion=True))

    if admit_a_val != admit_b_val:
        return [
            Violation(
                code="split_rank_refusal",
                message=(
                    f"Play #5 split-rank admission deadlock: rank {rank_a_val} admitted "
                    f"fast path while rank {rank_b_val} refused."
                ),
                witness={
                    "admit_rank": rank_a_val,
                    "refuse_rank": rank_b_val,
                    "admit_free_vram_bytes": m.eval(
                        free_v_a, model_completion=True
                    ).as_long(),
                    "refuse_free_vram_bytes": m.eval(
                        free_v_b, model_completion=True
                    ).as_long(),
                    "required_vram_bytes": m.eval(
                        req_v_a, model_completion=True
                    ).as_long(),
                },
            )
        ]

    return [
        Violation(
            code="unsafe_local_admission",
            message=(
                f"Rank {rank_a_val} admitted fast path without sufficient pre-allocation headroom."
            ),
            witness={
                "rank_id": rank_a_val,
                "free_vram_bytes": m.eval(free_v_a, model_completion=True).as_long(),
                "required_vram_bytes": m.eval(req_v_a, model_completion=True).as_long(),
                "free_host_bytes": m.eval(free_h_a, model_completion=True).as_long(),
                "required_host_bytes": m.eval(req_h_a, model_completion=True).as_long(),
            },
        )
    ]


def check_taped_schedule(schedule: TapedSchedule) -> ScheduleCheckResult:
    """Run all four Z3 safety & admission checks on a finite Grab-Drop-Glue schedule."""
    peak_vram, peak_host, max_step = _compute_peak_bytes(schedule)
    violations: list[Violation] = []
    violations.extend(_check_grab_safety(schedule))
    violations.extend(_check_lifo_and_pool_overwrite(schedule))
    violations.extend(_check_phase_peak_memory(schedule, max_step))
    violations.extend(_check_play5_rank_consensus(schedule))

    safe = len(violations) == 0
    return ScheduleCheckResult(
        schedule_name=schedule.name,
        verdict="UNSAT" if safe else "SAT",
        safe=safe,
        violations=tuple(violations),
        peak_vram_bytes=peak_vram,
        peak_host_pinned_bytes=peak_host,
        tape_depth=len(schedule.slots),
    )


verify_taped_schedule = check_taped_schedule


# ---------------------------------------------------------------------------
# Taped-Category Grab-Drop-Glue Optimizer Mechanisms
# 1. Exact O(|V| * K) Laminar LIFO Tree-Knapsack DP (optimize_laminar_tape)
# 2. Glue Deforestation Pass (deforest_immediate_pops)
# 3. Setup-Epoch Consensus Planner (plan_setup_epoch)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TapeBlockSpec:
    """Forward/backward LIFO block specification for laminar tree-knapsack DP."""

    uid: str
    pool_slot_id: int
    fwd_push_step: int
    bwd_pop_step: int
    vram_bytes: int
    host_bytes: int
    recompute_ms: float
    offload_ms: float
    vram_ms: float = 0.0
    recompute_deps: tuple[str, ...] = ()


@dataclass(frozen=True)
class LaminarOptimizationResult:
    """Result of exact bottom-up laminar LIFO tree-knapsack optimization."""

    schedule_name: str
    feasible: bool
    assignments: dict[str, AssignmentAction]
    total_overhead_ms: float
    peak_vram_bytes: int
    peak_host_bytes: int
    max_vram_bytes: int
    max_host_bytes: int
    pareto_states_evaluated: int
    schedule: TapedSchedule | None
    verification: ScheduleCheckResult | None

    @property
    def certified_unsat(self) -> bool:
        return (
            self.feasible
            and self.verification is not None
            and self.verification.verdict == "UNSAT"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schedule_name": self.schedule_name,
            "feasible": self.feasible,
            "certified_unsat": self.certified_unsat,
            "assignments": dict(sorted(self.assignments.items())),
            "total_overhead_ms": round(self.total_overhead_ms, 6)
            if math.isfinite(self.total_overhead_ms)
            else None,
            "peak_vram_bytes": self.peak_vram_bytes,
            "peak_host_bytes": self.peak_host_bytes,
            "max_vram_bytes": self.max_vram_bytes,
            "max_host_bytes": self.max_host_bytes,
            "pareto_states_evaluated": self.pareto_states_evaluated,
            "verification": self.verification.to_dict() if self.verification else None,
        }


@dataclass(frozen=True)
class _DPNodeState:
    peak_vram: int
    peak_host: int
    cost: float
    action: AssignmentAction
    child_ptrs: tuple[int, ...]


def _pareto_prune_3d(
    candidates: list[tuple[int, int, float, Any]],
) -> list[tuple[int, int, float, Any]]:
    """Exact 3D Pareto pruning over (peak_vram, peak_host, cost) in O(N log N).

    A state (v1, h1, c1) dominates (v2, h2, c2) iff v1 <= v2, h1 <= h2, and c1 <= c2.
    """
    if len(candidates) <= 1:
        return candidates

    ordered = sorted(candidates, key=lambda item: (item[0], item[1], item[2]))
    kept: list[tuple[int, int, float, Any]] = []
    # Maintain 2D frontier of (h, cost) with strictly increasing h and strictly decreasing cost.
    frontier_h: list[int] = []
    frontier_c: list[float] = []

    for item in ordered:
        _, h, cost, _ = item
        idx = bisect.bisect_right(frontier_h, h) - 1
        if idx >= 0 and frontier_c[idx] <= cost:
            continue

        kept.append(item)
        # Insert (h, cost) into frontier and remove any entries with h' >= h and c' >= cost.
        pos = bisect.bisect_left(frontier_h, h)
        end = pos
        while end < len(frontier_h) and frontier_c[end] >= cost:
            end += 1
        frontier_h[pos:end] = [h]
        frontier_c[pos:end] = [cost]

    return kept


def _build_laminar_forest(
    blocks: Sequence[TapeBlockSpec],
) -> tuple[list[TapeBlockSpec], list[int], list[list[int]], list[set[str]]]:
    """Validate strict laminarity and build parent/children/ancestor tables."""
    seen_uids: set[str] = set()
    for b in blocks:
        if b.uid in seen_uids:
            raise ValueError(f"Duplicate tape block uid '{b.uid}'.")
        seen_uids.add(b.uid)
        if b.fwd_push_step >= b.bwd_pop_step:
            raise ValueError(
                f"Block '{b.uid}' has invalid interval "
                f"[{b.fwd_push_step}, {b.bwd_pop_step})."
            )
        if b.vram_bytes < 0 or b.host_bytes < 0:
            raise ValueError(f"Block '{b.uid}' has negative memory bytes.")
        if b.recompute_ms < 0.0 or b.offload_ms < 0.0 or b.vram_ms < 0.0:
            raise ValueError(f"Block '{b.uid}' has negative latency overhead.")

    ordered = sorted(blocks, key=lambda b: (b.fwd_push_step, -b.bwd_pop_step))
    n = len(ordered)
    children: list[list[int]] = [[] for _ in range(n)]
    ancestors: list[set[str]] = [set() for _ in range(n)]
    roots: list[int] = []
    stack: list[int] = []

    for i, b in enumerate(ordered):
        while stack and ordered[stack[-1]].bwd_pop_step <= b.fwd_push_step:
            stack.pop()
        if stack:
            parent_idx = stack[-1]
            parent_blk = ordered[parent_idx]
            if b.bwd_pop_step >= parent_blk.bwd_pop_step:
                raise ValueError(
                    f"Non-laminar overlapping blocks '{parent_blk.uid}' "
                    f"[{parent_blk.fwd_push_step}, {parent_blk.bwd_pop_step}) and "
                    f"'{b.uid}' [{b.fwd_push_step}, {b.bwd_pop_step})."
                )
            children[parent_idx].append(i)
            ancestors[i] = ancestors[parent_idx] | {parent_blk.uid}
        else:
            roots.append(i)
        stack.append(i)

    return ordered, roots, children, ancestors


def _compute_local_grab_vram(
    ordered: Sequence[TapeBlockSpec],
    roots: Sequence[int],
    children: Sequence[Sequence[int]],
    grabs: Sequence[ParameterGrab],
) -> tuple[list[int], int]:
    """Compute max fixed-grab VRAM on steps uncovered by children for each node and outside roots."""
    n = len(ordered)
    if not grabs:
        return [0] * n, 0

    event_points: set[int] = {0}
    for g in grabs:
        event_points.update((g.grab_step, g.bwd_use_step, g.free_step))
    for b in ordered:
        event_points.update((b.fwd_push_step, b.bwd_pop_step))

    def grab_vram_at(t: int) -> int:
        return sum(g.bytes for g in grabs if g.grab_step <= t < g.free_step)

    sorted_events = sorted(event_points)
    local_grab = [0] * n
    for i, b in enumerate(ordered):
        child_intervals = [
            (ordered[c].fwd_push_step, ordered[c].bwd_pop_step) for c in children[i]
        ]
        peak = 0
        for t in sorted_events:
            if not (b.fwd_push_step <= t < b.bwd_pop_step):
                continue
            if any(cs <= t < ce for cs, ce in child_intervals):
                continue
            peak = max(peak, grab_vram_at(t))
        local_grab[i] = peak

    root_intervals = [
        (ordered[r].fwd_push_step, ordered[r].bwd_pop_step) for r in roots
    ]
    outside_peak = 0
    for t in sorted_events:
        if any(rs <= t < re for rs, re in root_intervals):
            continue
        outside_peak = max(outside_peak, grab_vram_at(t))

    return local_grab, outside_peak


def _action_to_storage(action: AssignmentAction) -> StorageTier:
    if action == "keep_vram":
        return "vram"
    if action == "offload_host":
        return "host_offload"
    return "recompute"


def optimize_laminar_tape(
    blocks: Sequence[TapeBlockSpec],
    max_vram_bytes: int,
    max_host_bytes: int,
    *,
    schedule_name: str = "laminar_dp_optimized",
    description: str = "Exact laminar LIFO tree-knapsack DP schedule.",
    grabs: Sequence[ParameterGrab] = (),
    pool_writes: Sequence[PoolWrite] = (),
    ranks: Sequence[RankAdmission] = (),
    seq_len: int = 8192,
    micro_batch: int = 1,
    verify: bool = True,
) -> LaminarOptimizationResult:
    """Compute exact minimum-overhead {keep_vram, offload_host, recompute} assignment.

    Uses bottom-up Pareto-frontier dynamic programming over the laminar LIFO interval
    tree. Because siblings in a laminar tree are pairwise disjoint in time, their peak
    memories compose by ``max`` while latency overheads compose by ``+``, giving exact
    O(|V| * K) complexity in the Pareto frontier size K.

    When ``verify=True`` (default), automatically feeds the synthesized schedule into
    ``verify_taped_schedule`` (Z3 capped at 512 MB / 2000 ms) to certify ``UNSAT``.
    """
    if max_vram_bytes < 0 or max_host_bytes < 0:
        raise ValueError("Memory budgets must be non-negative.")

    ordered, roots, children, ancestors = _build_laminar_forest(blocks)
    local_grab, outside_grab = _compute_local_grab_vram(ordered, roots, children, grabs)
    budget = PhaseBudget(
        phase_name=schedule_name,
        seq_len=seq_len,
        micro_batch=micro_batch,
        max_vram_bytes=max_vram_bytes,
        max_host_pinned_bytes=max_host_bytes,
    )

    if outside_grab > max_vram_bytes:
        return LaminarOptimizationResult(
            schedule_name=schedule_name,
            feasible=False,
            assignments={},
            total_overhead_ms=math.inf,
            peak_vram_bytes=outside_grab,
            peak_host_bytes=0,
            max_vram_bytes=max_vram_bytes,
            max_host_bytes=max_host_bytes,
            pareto_states_evaluated=0,
            schedule=None,
            verification=None,
        )

    if not ordered:
        schedule = TapedSchedule(
            name=schedule_name,
            description=description,
            grabs=tuple(grabs),
            slots=(),
            pool_writes=tuple(pool_writes),
            budget=budget,
            ranks=tuple(ranks),
        )
        ver = verify_taped_schedule(schedule) if verify else None
        return LaminarOptimizationResult(
            schedule_name=schedule_name,
            feasible=True,
            assignments={},
            total_overhead_ms=0.0,
            peak_vram_bytes=outside_grab,
            peak_host_bytes=0,
            max_vram_bytes=max_vram_bytes,
            max_host_bytes=max_host_bytes,
            pareto_states_evaluated=1,
            schedule=schedule,
            verification=ver,
        )

    # Post-order traversal over the laminar forest.
    post_order: list[int] = []
    dfs_stack: list[tuple[int, bool]] = [(r, False) for r in reversed(roots)]
    while dfs_stack:
        node_idx, expanded = dfs_stack.pop()
        if expanded:
            post_order.append(node_idx)
        else:
            dfs_stack.append((node_idx, True))
            for child_idx in reversed(children[node_idx]):
                dfs_stack.append((child_idx, False))

    dp_tables: list[list[_DPNodeState]] = [[] for _ in ordered]
    states_evaluated = 0

    for u in post_order:
        blk = ordered[u]
        base_v = local_grab[u]
        if base_v > max_vram_bytes:
            dp_tables[u] = []
            continue

        # Merge pairwise-disjoint children: peak memory composes by max, cost by sum.
        merged: list[tuple[int, int, float, tuple[int, ...]]] = [(base_v, 0, 0.0, ())]
        for c in children[u]:
            c_table = dp_tables[c]
            if not c_table:
                merged = []
                break
            next_candidates: list[tuple[int, int, float, tuple[int, ...]]] = []
            for mv, mh, mc, mptrs in merged:
                for c_idx, cst in enumerate(c_table):
                    nv = max(mv, cst.peak_vram)
                    nh = max(mh, cst.peak_host)
                    if nv <= max_vram_bytes and nh <= max_host_bytes:
                        next_candidates.append(
                            (nv, nh, mc + cst.cost, mptrs + (c_idx,))
                        )
            states_evaluated += len(next_candidates)
            merged = _pareto_prune_3d(next_candidates)
            if not merged:
                break

        if not merged:
            dp_tables[u] = []
            continue

        can_recompute = all(dep in ancestors[u] for dep in blk.recompute_deps)
        actions: list[tuple[AssignmentAction, int, int, float]] = [
            ("keep_vram", blk.vram_bytes, 0, blk.vram_ms),
            ("offload_host", 0, blk.host_bytes, blk.offload_ms),
        ]
        if can_recompute:
            actions.append(("recompute", 0, 0, blk.recompute_ms))

        node_candidates: list[tuple[int, int, float, _DPNodeState]] = []
        for action, dv, dh, dc in actions:
            for mv, mh, mc, mptrs in merged:
                nv = mv + dv
                nh = mh + dh
                if nv <= max_vram_bytes and nh <= max_host_bytes:
                    nc = mc + dc
                    st = _DPNodeState(
                        peak_vram=nv,
                        peak_host=nh,
                        cost=nc,
                        action=action,
                        child_ptrs=mptrs,
                    )
                    node_candidates.append((nv, nh, nc, st))

        states_evaluated += len(node_candidates)
        pruned_node = _pareto_prune_3d(node_candidates)
        dp_tables[u] = [item[3] for item in pruned_node]

    # Merge pairwise-disjoint roots at the virtual root.
    root_merged: list[tuple[int, int, float, tuple[int, ...]]] = [
        (outside_grab, 0, 0.0, ())
    ]
    for r in roots:
        r_table = dp_tables[r]
        if not r_table:
            root_merged = []
            break
        next_candidates = []
        for mv, mh, mc, mptrs in root_merged:
            for r_idx, rst in enumerate(r_table):
                nv = max(mv, rst.peak_vram)
                nh = max(mh, rst.peak_host)
                if nv <= max_vram_bytes and nh <= max_host_bytes:
                    next_candidates.append((nv, nh, mc + rst.cost, mptrs + (r_idx,)))
        states_evaluated += len(next_candidates)
        root_merged = _pareto_prune_3d(next_candidates)
        if not root_merged:
            break

    if not root_merged:
        return LaminarOptimizationResult(
            schedule_name=schedule_name,
            feasible=False,
            assignments={},
            total_overhead_ms=math.inf,
            peak_vram_bytes=0,
            peak_host_bytes=0,
            max_vram_bytes=max_vram_bytes,
            max_host_bytes=max_host_bytes,
            pareto_states_evaluated=states_evaluated,
            schedule=None,
            verification=None,
        )

    best_vram, best_host, best_cost, best_root_ptrs = min(
        root_merged, key=lambda item: (item[2], item[0], item[1])
    )

    # Reconstruct per-block optimal assignments top-down.
    assignments: dict[str, AssignmentAction] = {}
    recon_stack: list[tuple[int, int]] = [
        (r, best_root_ptrs[k]) for k, r in enumerate(roots)
    ]
    while recon_stack:
        u, st_idx = recon_stack.pop()
        st = dp_tables[u][st_idx]
        assignments[ordered[u].uid] = st.action
        for k, c in enumerate(children[u]):
            recon_stack.append((c, st.child_ptrs[k]))

    slots = tuple(
        TapeSlot(
            uid=b.uid,
            pool_slot_id=b.pool_slot_id,
            storage=_action_to_storage(assignments[b.uid]),
            fwd_push_step=b.fwd_push_step,
            bwd_pop_step=b.bwd_pop_step,
            bytes=(
                b.vram_bytes
                if assignments[b.uid] == "keep_vram"
                else b.host_bytes
                if assignments[b.uid] == "offload_host"
                else 0
            ),
            recompute_deps=b.recompute_deps,
        )
        for b in ordered
    )

    schedule = TapedSchedule(
        name=schedule_name,
        description=description,
        grabs=tuple(grabs),
        slots=slots,
        pool_writes=tuple(pool_writes),
        budget=budget,
        ranks=tuple(ranks),
    )
    ver = verify_taped_schedule(schedule) if verify else None

    return LaminarOptimizationResult(
        schedule_name=schedule_name,
        feasible=True,
        assignments=assignments,
        total_overhead_ms=best_cost,
        peak_vram_bytes=best_vram,
        peak_host_bytes=best_host,
        max_vram_bytes=max_vram_bytes,
        max_host_bytes=max_host_bytes,
        pareto_states_evaluated=states_evaluated,
        schedule=schedule,
        verification=ver,
    )


@dataclass(frozen=True)
class DeforestationResult:
    """Result of Glue Deforestation Pass eliminating immediate push-pop HBM round-trips."""

    original_schedule_name: str
    deforested_schedule: TapedSchedule
    fused_slots: tuple[str, ...]
    rejected_slots: dict[str, str]
    slot_bytes_eliminated: int
    hbm_bytes_eliminated: int
    base_regs_per_thread: int
    max_regs_per_thread: int
    verification: ScheduleCheckResult | None

    @property
    def certified_unsat(self) -> bool:
        return self.verification is not None and self.verification.verdict == "UNSAT"

    def to_dict(self) -> dict[str, Any]:
        return {
            "original_schedule_name": self.original_schedule_name,
            "deforested_schedule_name": self.deforested_schedule.name,
            "certified_unsat": self.certified_unsat,
            "fused_slots": list(self.fused_slots),
            "rejected_slots": dict(sorted(self.rejected_slots.items())),
            "slot_bytes_eliminated": self.slot_bytes_eliminated,
            "hbm_bytes_eliminated": self.hbm_bytes_eliminated,
            "base_regs_per_thread": self.base_regs_per_thread,
            "max_regs_per_thread": self.max_regs_per_thread,
            "verification": self.verification.to_dict() if self.verification else None,
        }


def deforest_immediate_pops(
    schedule: TapedSchedule,
    *,
    reg_pressure_by_uid: dict[str, int] | None = None,
    base_regs_per_thread: int = 64,
    max_regs_per_thread: int = SM90_DEFAULT_REG_CAP,
    consumer_counts: dict[str, int] | None = None,
    verify: bool = True,
) -> DeforestationResult:
    """Eliminate single-consumer immediate push-pop tape slots within SM90 register cap.

    Applies the ``tapePop (tapePush t s) = some (s, t)`` cancellation identity to any
    materialized tape slot ``s`` with:
    1. No intervening push or pop strictly between ``s.fwd_push_step`` and ``s.bwd_pop_step``.
    2. Exactly one consumer (not referenced by any other slot's ``recompute_deps``, and
       ``consumer_counts.get(s.uid, 1) == 1``).
    3. Fused register footprint ``base_regs_per_thread + slot_regs <= max_regs_per_thread``
       (capped at SM90 architectural limit of 255 regs/thread).

    Eliminating a materialized slot deletes both its forward HBM write and backward HBM read
    (``2 * s.bytes`` HBM traffic eliminated, ``s.bytes`` tape storage eliminated).
    """
    if max_regs_per_thread <= 0 or max_regs_per_thread > SM90_ARCH_MAX_REGS_PER_THREAD:
        raise ValueError(
            f"max_regs_per_thread must be in [1, {SM90_ARCH_MAX_REGS_PER_THREAD}], "
            f"got {max_regs_per_thread}."
        )
    if base_regs_per_thread < 0:
        raise ValueError("base_regs_per_thread must be non-negative.")

    reg_map = reg_pressure_by_uid or {}
    c_counts = consumer_counts or {}

    # Any slot referenced as a recompute dependency has >= 2 consumers.
    recompute_dep_refs: set[str] = {
        dep for s in schedule.slots for dep in s.recompute_deps
    }

    fused_uids: list[str] = []
    rejected: dict[str, str] = {}
    remaining_slots: list[TapeSlot] = []
    slot_bytes_eliminated = 0

    for s in schedule.slots:
        if s.storage == "recompute" or s.bytes <= 0:
            rejected[s.uid] = "no_hbm_roundtrip"
            remaining_slots.append(s)
            continue

        # Immediate push-pop check: no other slot is pushed or popped strictly inside (push, pop).
        has_intervening = any(
            o.uid != s.uid
            and (
                (s.fwd_push_step < o.fwd_push_step < s.bwd_pop_step)
                or (s.fwd_push_step < o.bwd_pop_step < s.bwd_pop_step)
            )
            for o in schedule.slots
        )
        if has_intervening:
            rejected[s.uid] = "not_immediate_push_pop"
            remaining_slots.append(s)
            continue

        consumers = c_counts.get(s.uid, 1)
        if s.uid in recompute_dep_refs or consumers != 1:
            rejected[s.uid] = "multi_consumer"
            remaining_slots.append(s)
            continue

        slot_regs = reg_map.get(s.uid, 0)
        if slot_regs < 0:
            raise ValueError(
                f"Negative register pressure {slot_regs} for slot '{s.uid}'."
            )
        if base_regs_per_thread + slot_regs > max_regs_per_thread:
            rejected[s.uid] = "exceeds_sm90_register_cap"
            remaining_slots.append(s)
            continue

        fused_uids.append(s.uid)
        slot_bytes_eliminated += s.bytes

    deforested_schedule = TapedSchedule(
        name=f"{schedule.name}_deforested",
        description=(
            f"{schedule.description} [Glue-deforested: {len(fused_uids)} immediate "
            f"push-pop slot(s) fused within {max_regs_per_thread} SM90 regs/thread.]"
        ),
        grabs=schedule.grabs,
        slots=tuple(remaining_slots),
        pool_writes=schedule.pool_writes,
        budget=schedule.budget,
        ranks=schedule.ranks,
    )
    ver = verify_taped_schedule(deforested_schedule) if verify else None

    return DeforestationResult(
        original_schedule_name=schedule.name,
        deforested_schedule=deforested_schedule,
        fused_slots=tuple(fused_uids),
        rejected_slots=rejected,
        slot_bytes_eliminated=slot_bytes_eliminated,
        hbm_bytes_eliminated=2 * slot_bytes_eliminated,
        base_regs_per_thread=base_regs_per_thread,
        max_regs_per_thread=max_regs_per_thread,
        verification=ver,
    )


@dataclass(frozen=True)
class RankHeadroom:
    """Per-rank available memory headroom reported at a setup-epoch boundary."""

    rank_id: int
    free_vram_bytes: int
    free_host_bytes: int


@dataclass(frozen=True)
class SetupEpochPlan:
    """Epoch-wide consensus plan synthesized once per setup boundary (0 host syncs/step)."""

    epoch_name: str
    rank_count: int
    consensus_vram_bytes: int
    consensus_host_bytes: int
    setup_boundary_syncs: int
    host_syncs_per_step: int
    admitted: bool
    split_rank_verdict: Literal["UNSAT", "SAT"]
    ranks: tuple[RankAdmission, ...]
    optimization: LaminarOptimizationResult
    schedule: TapedSchedule | None
    verification: ScheduleCheckResult | None

    @property
    def certified_unsat(self) -> bool:
        if self.split_rank_verdict != "UNSAT":
            return False
        if self.admitted:
            return (
                self.verification is not None and self.verification.verdict == "UNSAT"
            )
        return True

    def to_dict(self) -> dict[str, Any]:
        return {
            "epoch_name": self.epoch_name,
            "rank_count": self.rank_count,
            "consensus_vram_bytes": self.consensus_vram_bytes,
            "consensus_host_bytes": self.consensus_host_bytes,
            "setup_boundary_syncs": self.setup_boundary_syncs,
            "host_syncs_per_step": self.host_syncs_per_step,
            "admitted": self.admitted,
            "split_rank_verdict": self.split_rank_verdict,
            "certified_unsat": self.certified_unsat,
            "optimization": self.optimization.to_dict(),
            "verification": self.verification.to_dict() if self.verification else None,
        }


def plan_setup_epoch(
    epoch_name: str,
    blocks: Sequence[TapeBlockSpec],
    rank_headrooms: Sequence[RankHeadroom | tuple[int, int]],
    *,
    grabs: Sequence[ParameterGrab] = (),
    pool_writes: Sequence[PoolWrite] = (),
    seq_len: int = 8192,
    micro_batch: int = 1,
    vram_reserve_bytes: int = 0,
    host_reserve_bytes: int = 0,
) -> SetupEpochPlan:
    """Synthesize a single-boundary consensus laminar plan across N ranks.

    Computes the single setup-epoch ``min`` consensus budget across all ranks once
    (``setup_boundary_syncs = 1``, ``host_syncs_per_step = 0``), runs
    ``optimize_laminar_tape`` against that consensus budget, assigns unanimous
    Play #5 rank admissions, and proves via Z3 that split-rank admission is ``UNSAT``.
    """
    if not rank_headrooms:
        raise ValueError("rank_headrooms must contain at least one rank.")
    if vram_reserve_bytes < 0 or host_reserve_bytes < 0:
        raise ValueError("Reserve bytes must be non-negative.")

    normalized_ranks: list[RankHeadroom] = []
    for idx, entry in enumerate(rank_headrooms):
        if isinstance(entry, RankHeadroom):
            normalized_ranks.append(entry)
        else:
            fv, fh = entry
            normalized_ranks.append(
                RankHeadroom(rank_id=idx, free_vram_bytes=fv, free_host_bytes=fh)
            )

    for r in normalized_ranks:
        if r.free_vram_bytes < 0 or r.free_host_bytes < 0:
            raise ValueError(f"Rank {r.rank_id} has negative free memory headroom.")

    consensus_vram = max(
        0, min(r.free_vram_bytes for r in normalized_ranks) - vram_reserve_bytes
    )
    consensus_host = max(
        0, min(r.free_host_bytes for r in normalized_ranks) - host_reserve_bytes
    )

    opt = optimize_laminar_tape(
        blocks=blocks,
        max_vram_bytes=consensus_vram,
        max_host_bytes=consensus_host,
        schedule_name=f"{epoch_name}_consensus",
        description=(
            f"Setup-epoch consensus plan for {len(normalized_ranks)} ranks "
            f"(min VRAM {consensus_vram // MIB} MiB, min Host {consensus_host // MIB} MiB, "
            f"host_syncs_per_step=0)."
        ),
        grabs=grabs,
        pool_writes=pool_writes,
        seq_len=seq_len,
        micro_batch=micro_batch,
        verify=False,
    )

    if opt.feasible and opt.schedule is not None:
        req_vram = opt.peak_vram_bytes
        req_host = opt.peak_host_bytes
        admissions = tuple(
            RankAdmission(
                rank_id=r.rank_id,
                free_vram_bytes=r.free_vram_bytes,
                free_host_bytes=r.free_host_bytes,
                required_vram_bytes=req_vram,
                required_host_bytes=req_host,
                admitted_fast_path=True,
            )
            for r in normalized_ranks
        )
        full_schedule = TapedSchedule(
            name=opt.schedule.name,
            description=opt.schedule.description,
            grabs=opt.schedule.grabs,
            slots=opt.schedule.slots,
            pool_writes=opt.schedule.pool_writes,
            budget=opt.schedule.budget,
            ranks=admissions,
        )
        ver = verify_taped_schedule(full_schedule)
        split_violations = [
            v
            for v in ver.violations
            if v.code in ("split_rank_refusal", "unsafe_local_admission")
        ]
        split_verdict: Literal["UNSAT", "SAT"] = (
            "UNSAT" if not split_violations else "SAT"
        )
        return SetupEpochPlan(
            epoch_name=epoch_name,
            rank_count=len(normalized_ranks),
            consensus_vram_bytes=consensus_vram,
            consensus_host_bytes=consensus_host,
            setup_boundary_syncs=1,
            host_syncs_per_step=0,
            admitted=True,
            split_rank_verdict=split_verdict,
            ranks=admissions,
            optimization=LaminarOptimizationResult(
                schedule_name=opt.schedule_name,
                feasible=opt.feasible,
                assignments=opt.assignments,
                total_overhead_ms=opt.total_overhead_ms,
                peak_vram_bytes=opt.peak_vram_bytes,
                peak_host_bytes=opt.peak_host_bytes,
                max_vram_bytes=opt.max_vram_bytes,
                max_host_bytes=opt.max_host_bytes,
                pareto_states_evaluated=opt.pareto_states_evaluated,
                schedule=full_schedule,
                verification=ver,
            ),
            schedule=full_schedule,
            verification=ver,
        )

    # Infeasible under consensus budget: unanimous refusal (still 0 split-rank deadlock).
    admissions = tuple(
        RankAdmission(
            rank_id=r.rank_id,
            free_vram_bytes=r.free_vram_bytes,
            free_host_bytes=r.free_host_bytes,
            required_vram_bytes=consensus_vram + 1,
            required_host_bytes=consensus_host,
            admitted_fast_path=False,
        )
        for r in normalized_ranks
    )
    refusal_probe = TapedSchedule(
        name=f"{epoch_name}_unanimous_refusal",
        description="Unanimous setup-epoch refusal (consensus budget infeasible).",
        grabs=(),
        slots=(),
        pool_writes=(),
        budget=PhaseBudget(
            phase_name=epoch_name,
            seq_len=seq_len,
            micro_batch=micro_batch,
            max_vram_bytes=consensus_vram,
            max_host_pinned_bytes=consensus_host,
        ),
        ranks=admissions,
    )
    split_violations = _check_play5_rank_consensus(refusal_probe)
    return SetupEpochPlan(
        epoch_name=epoch_name,
        rank_count=len(normalized_ranks),
        consensus_vram_bytes=consensus_vram,
        consensus_host_bytes=consensus_host,
        setup_boundary_syncs=1,
        host_syncs_per_step=0,
        admitted=False,
        split_rank_verdict="UNSAT" if not split_violations else "SAT",
        ranks=admissions,
        optimization=opt,
        schedule=None,
        verification=None,
    )


# ---------------------------------------------------------------------------
# Concrete Halo Training-Step Schedules (3 Safe UNSAT + 4 Mutant SAT)
# ---------------------------------------------------------------------------


def gemma4_tiled_tapesac_schedule() -> TapedSchedule:
    """Safe UNSAT: Gemma 4 64 MiB tiled-global + TapeSAC LIFO tape + recompute thunk."""
    return TapedSchedule(
        name="gemma4_tiled_tapesac",
        description=(
            "Gemma 4 64 MiB tiled-global attention with TapeSAC LIFO activation tape, "
            "score recomputation from live Q/K/V slots, and post-pop optimizer slot reuse."
        ),
        grabs=(
            ParameterGrab(
                "fsdp_attn_qkv",
                grab_step=0,
                bwd_use_step=9,
                free_step=10,
                bytes=256 * MIB,
            ),
            ParameterGrab(
                "fsdp_mlp_gate_up",
                grab_step=2,
                bwd_use_step=7,
                free_step=8,
                bytes=512 * MIB,
            ),
        ),
        slots=(
            TapeSlot(
                "attn_qkv_tile",
                pool_slot_id=0,
                storage="vram",
                fwd_push_step=1,
                bwd_pop_step=9,
                bytes=64 * MIB,
            ),
            TapeSlot(
                "attn_scores_recomp",
                pool_slot_id=1,
                storage="recompute",
                fwd_push_step=2,
                bwd_pop_step=8,
                bytes=0,
                recompute_deps=("attn_qkv_tile",),
            ),
            TapeSlot(
                "mlp_swiglu_act",
                pool_slot_id=2,
                storage="vram",
                fwd_push_step=3,
                bwd_pop_step=7,
                bytes=128 * MIB,
            ),
        ),
        pool_writes=(
            PoolWrite("opt_adam_m_reuse_slot2", pool_slot_id=2, write_step=11),
            PoolWrite("opt_adam_v_reuse_slot0", pool_slot_id=0, write_step=12),
        ),
        budget=PhaseBudget(
            phase_name="gemma4_8k_tiled_global",
            seq_len=8192,
            micro_batch=1,
            max_vram_bytes=2 * GIB,
            max_host_pinned_bytes=1 * GIB,
        ),
        ranks=(
            RankAdmission(0, 6 * GIB, 8 * GIB, 2 * GIB, 1 * GIB, True),
            RankAdmission(1, 5 * GIB, 8 * GIB, 2 * GIB, 1 * GIB, True),
        ),
    )


def meta_raw_offload_schedule() -> TapedSchedule:
    """Safe UNSAT: Meta raw host-offload schedule within host-pinned + VRAM budget."""
    return TapedSchedule(
        name="meta_raw_offload",
        description=(
            "Meta raw activation offload to host pinned memory within VRAM + host budget, "
            "strict LIFO unwind, and unanimous Play #5 rank admission."
        ),
        grabs=(
            ParameterGrab(
                "fsdp_layer0_proj",
                grab_step=0,
                bwd_use_step=8,
                free_step=9,
                bytes=512 * MIB,
            ),
            ParameterGrab(
                "fsdp_layer1_proj",
                grab_step=2,
                bwd_use_step=6,
                free_step=7,
                bytes=512 * MIB,
            ),
        ),
        slots=(
            TapeSlot(
                "layer0_raw_offload",
                pool_slot_id=10,
                storage="host_offload",
                fwd_push_step=1,
                bwd_pop_step=8,
                bytes=768 * MIB,
            ),
            TapeSlot(
                "layer1_raw_offload",
                pool_slot_id=11,
                storage="host_offload",
                fwd_push_step=3,
                bwd_pop_step=6,
                bytes=768 * MIB,
            ),
            TapeSlot(
                "layer1_norm_vram",
                pool_slot_id=12,
                storage="vram",
                fwd_push_step=4,
                bwd_pop_step=5,
                bytes=128 * MIB,
            ),
        ),
        pool_writes=(
            PoolWrite("host_staging_recycle_11", pool_slot_id=11, write_step=9),
            PoolWrite("host_staging_recycle_10", pool_slot_id=10, write_step=10),
        ),
        budget=PhaseBudget(
            phase_name="meta_16k_raw_offload",
            seq_len=16384,
            micro_batch=1,
            max_vram_bytes=2 * GIB,
            max_host_pinned_bytes=2 * GIB,
        ),
        ranks=(
            RankAdmission(0, 4 * GIB, 4 * GIB, 2 * GIB, 2 * GIB, True),
            RankAdmission(1, 4 * GIB, 4 * GIB, 2 * GIB, 2 * GIB, True),
            RankAdmission(2, 4 * GIB, 4 * GIB, 2 * GIB, 2 * GIB, True),
            RankAdmission(3, 4 * GIB, 4 * GIB, 2 * GIB, 2 * GIB, True),
        ),
    )


def gpt_oss_aligned_expert_schedule() -> TapedSchedule:
    """Safe UNSAT: GPT-OSS aligned EP/FSDP expert lane with safe grab/drop lifetimes."""
    return TapedSchedule(
        name="gpt_oss_aligned_expert",
        description=(
            "GPT-OSS aligned expert lane with EP shard leases held through backward "
            "grouped-GEMM and clean LIFO tape unwind."
        ),
        grabs=(
            ParameterGrab(
                "ep_router_w",
                grab_step=0,
                bwd_use_step=9,
                free_step=10,
                bytes=128 * MIB,
            ),
            ParameterGrab(
                "ep_expert_lane0",
                grab_step=1,
                bwd_use_step=8,
                free_step=9,
                bytes=512 * MIB,
            ),
            ParameterGrab(
                "ep_expert_lane1",
                grab_step=2,
                bwd_use_step=7,
                free_step=8,
                bytes=512 * MIB,
            ),
        ),
        slots=(
            TapeSlot(
                "router_dispatch_idx",
                pool_slot_id=20,
                storage="vram",
                fwd_push_step=1,
                bwd_pop_step=9,
                bytes=32 * MIB,
            ),
            TapeSlot(
                "expert_lane0_in",
                pool_slot_id=21,
                storage="vram",
                fwd_push_step=2,
                bwd_pop_step=8,
                bytes=192 * MIB,
            ),
            TapeSlot(
                "expert_lane1_in",
                pool_slot_id=22,
                storage="vram",
                fwd_push_step=3,
                bwd_pop_step=7,
                bytes=192 * MIB,
            ),
        ),
        pool_writes=(
            PoolWrite("cuda_graph_reuse_22", pool_slot_id=22, write_step=8),
            PoolWrite("cuda_graph_reuse_21", pool_slot_id=21, write_step=9),
        ),
        budget=PhaseBudget(
            phase_name="gpt_oss_ep_aligned",
            seq_len=8192,
            micro_batch=1,
            max_vram_bytes=2 * GIB,
            max_host_pinned_bytes=512 * MIB,
        ),
        ranks=(
            RankAdmission(0, 8 * GIB, 4 * GIB, 2 * GIB, 512 * MIB, True),
            RankAdmission(1, 8 * GIB, 4 * GIB, 2 * GIB, 512 * MIB, True),
        ),
    )


def mutant_premature_free_grab_schedule() -> TapedSchedule:
    """Mutant SAT: FSDP/EP weight shard unsharded/freed before its backward consumer."""
    base = gpt_oss_aligned_expert_schedule()
    return TapedSchedule(
        name="mutant_premature_free_grab",
        description="Mutant: FSDP/EP expert shard freed at step 5 while backward consumes it at step 8.",
        grabs=(
            base.grabs[0],
            ParameterGrab(
                "ep_expert_lane0",
                grab_step=1,
                bwd_use_step=8,
                free_step=5,
                bytes=512 * MIB,
            ),
            base.grabs[2],
        ),
        slots=base.slots,
        pool_writes=base.pool_writes,
        budget=base.budget,
        ranks=base.ranks,
    )


def mutant_lifo_slot_overwrite_schedule() -> TapedSchedule:
    """Mutant SAT: CUDA-Graph / staging pool reuses physical tape slot 0 before backward pop."""
    base = gemma4_tiled_tapesac_schedule()
    return TapedSchedule(
        name="mutant_lifo_slot_overwrite",
        description="Mutant: CUDA Graph buffer pool overwrites pool_slot_id=0 at step 5 before pop at step 9.",
        grabs=base.grabs,
        slots=base.slots,
        pool_writes=(
            PoolWrite("cuda_graph_premature_reuse_slot0", pool_slot_id=0, write_step=5),
        ),
        budget=base.budget,
        ranks=base.ranks,
    )


def mutant_phase_peak_oom_32k_schedule() -> TapedSchedule:
    """Mutant SAT: 32768x1 long-context phase exceeds concurrent GPU VRAM + pinned capacity."""
    return TapedSchedule(
        name="mutant_phase_peak_oom_32k",
        description="Mutant: 32768x1 phase concurrent live activations + shards exceed 24 GiB VRAM cap.",
        grabs=(
            ParameterGrab(
                "fsdp_32k_attn", grab_step=0, bwd_use_step=8, free_step=9, bytes=8 * GIB
            ),
            ParameterGrab(
                "fsdp_32k_mlp", grab_step=1, bwd_use_step=7, free_step=8, bytes=8 * GIB
            ),
        ),
        slots=(
            TapeSlot(
                "act_32k_qkv",
                pool_slot_id=30,
                storage="vram",
                fwd_push_step=2,
                bwd_pop_step=7,
                bytes=6 * GIB,
            ),
            TapeSlot(
                "act_32k_ffn",
                pool_slot_id=31,
                storage="vram",
                fwd_push_step=3,
                bwd_pop_step=6,
                bytes=6 * GIB,
            ),
            TapeSlot(
                "act_32k_offload",
                pool_slot_id=32,
                storage="host_offload",
                fwd_push_step=3,
                bwd_pop_step=6,
                bytes=4 * GIB,
            ),
        ),
        pool_writes=(),
        budget=PhaseBudget(
            phase_name="long_context_32768x1",
            seq_len=32768,
            micro_batch=1,
            max_vram_bytes=24 * GIB,
            max_host_pinned_bytes=8 * GIB,
        ),
        ranks=(
            RankAdmission(0, 32 * GIB, 16 * GIB, 24 * GIB, 8 * GIB, True),
            RankAdmission(1, 32 * GIB, 16 * GIB, 24 * GIB, 8 * GIB, True),
        ),
    )


def mutant_split_rank_refusal_schedule() -> TapedSchedule:
    """Mutant SAT: Rank 0 admits fast path while Rank 1 refuses -> collective deadlock."""
    base = meta_raw_offload_schedule()
    return TapedSchedule(
        name="mutant_split_rank_refusal",
        description="Mutant: Play #5 split-rank admission where rank 0 admits fast path and rank 1 refuses.",
        grabs=base.grabs,
        slots=base.slots,
        pool_writes=base.pool_writes,
        budget=base.budget,
        ranks=(
            RankAdmission(0, 4 * GIB, 4 * GIB, 2 * GIB, 2 * GIB, True),
            RankAdmission(1, 1 * GIB, 4 * GIB, 2 * GIB, 2 * GIB, False),
        ),
    )


def all_benchmark_schedules() -> tuple[TapedSchedule, ...]:
    """Return the canonical 3 safe schedules + 4 mutant schedules."""
    return (
        gemma4_tiled_tapesac_schedule(),
        meta_raw_offload_schedule(),
        gpt_oss_aligned_expert_schedule(),
        mutant_premature_free_grab_schedule(),
        mutant_lifo_slot_overwrite_schedule(),
        mutant_phase_peak_oom_32k_schedule(),
        mutant_split_rank_refusal_schedule(),
    )


def audit_lean_taped_autograd(repo_root: Path) -> dict[str, Any]:
    """Run Lean 4 Audit.lean and extract TapedAutograd theorem axiom receipts."""
    lean_dir = repo_root / "lean_certs"
    build_res = subprocess.run(
        ["lake", "build", "HaloCerts.TapedAutograd"],
        cwd=lean_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    if build_res.returncode != 0:
        raise RuntimeError(
            f"lake build HaloCerts.TapedAutograd failed:\n{build_res.stdout}{build_res.stderr}"
        )

    audit_res = subprocess.run(
        ["lake", "env", "lean", "--json", "Audit.lean"],
        cwd=lean_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    if audit_res.returncode != 0:
        raise RuntimeError(f"Audit.lean failed:\n{audit_res.stdout}{audit_res.stderr}")

    theorems: dict[str, list[str]] = {}
    disallowed: dict[str, list[str]] = {}
    for line in audit_res.stdout.splitlines():
        if not line.strip():
            continue
        msg = json.loads(line)
        if msg.get("severity") != "information":
            continue
        match = AXIOM_RE.fullmatch(msg["data"])
        if not match:
            continue
        name, deps = match.groups()
        if not name.startswith("HaloCerts.TapedAutograd."):
            continue
        # Filter to user-authored theorems (skip compiler-generated helper lemmas).
        short = name.removeprefix("HaloCerts.TapedAutograd.")
        if "." in short or short.startswith("inst"):
            continue
        axioms = sorted(part.strip() for part in deps.split(",")) if deps else []
        theorems[name] = axioms
        bad = sorted(set(axioms) - KERNEL_AXIOMS)
        if bad:
            disallowed[name] = bad

    return {
        "module": "HaloCerts.TapedAutograd",
        "theorem_count": len(theorems),
        "sorry_count": sum(1 for ax in theorems.values() if "sorryAx" in ax),
        "custom_axiom_count": len(disallowed),
        "theorems": dict(sorted(theorems.items())),
        "disallowed": disallowed,
    }


def laminar_dp_32k_benchmark() -> LaminarOptimizationResult:
    """Benchmark exact O(|V| * K) laminar DP on a 32K branching LIFO tape."""
    grabs = (
        ParameterGrab(
            "fsdp_32k_attn", grab_step=0, bwd_use_step=15, free_step=16, bytes=6 * GIB
        ),
        ParameterGrab(
            "fsdp_32k_mlp", grab_step=1, bwd_use_step=14, free_step=15, bytes=6 * GIB
        ),
    )
    blocks = (
        TapeBlockSpec(
            uid="layer0_attn_qkv",
            pool_slot_id=40,
            fwd_push_step=1,
            bwd_pop_step=14,
            vram_bytes=4 * GIB,
            host_bytes=4 * GIB,
            recompute_ms=9.5,
            offload_ms=2.2,
        ),
        TapeBlockSpec(
            uid="layer0_attn_scores",
            pool_slot_id=41,
            fwd_push_step=2,
            bwd_pop_step=7,
            vram_bytes=5 * GIB,
            host_bytes=5 * GIB,
            recompute_ms=1.8,
            offload_ms=3.4,
            recompute_deps=("layer0_attn_qkv",),
        ),
        TapeBlockSpec(
            uid="layer0_attn_softmax",
            pool_slot_id=42,
            fwd_push_step=3,
            bwd_pop_step=6,
            vram_bytes=2 * GIB,
            host_bytes=2 * GIB,
            recompute_ms=0.9,
            offload_ms=1.5,
            recompute_deps=("layer0_attn_qkv",),
        ),
        TapeBlockSpec(
            uid="layer0_mlp_gate",
            pool_slot_id=43,
            fwd_push_step=8,
            bwd_pop_step=13,
            vram_bytes=4 * GIB,
            host_bytes=4 * GIB,
            recompute_ms=4.1,
            offload_ms=2.0,
        ),
        TapeBlockSpec(
            uid="layer0_mlp_swiglu",
            pool_slot_id=44,
            fwd_push_step=9,
            bwd_pop_step=12,
            vram_bytes=3 * GIB,
            host_bytes=3 * GIB,
            recompute_ms=1.2,
            offload_ms=1.8,
        ),
        TapeBlockSpec(
            uid="layer0_mlp_norm",
            pool_slot_id=45,
            fwd_push_step=10,
            bwd_pop_step=11,
            vram_bytes=1 * GIB,
            host_bytes=1 * GIB,
            recompute_ms=0.4,
            offload_ms=0.8,
        ),
    )
    return optimize_laminar_tape(
        blocks=blocks,
        max_vram_bytes=20 * GIB,
        max_host_bytes=6 * GIB,
        schedule_name="laminar_dp_32k_branching",
        description="32768x1 branching LIFO tape optimized via exact laminar tree-knapsack DP.",
        grabs=grabs,
        seq_len=32768,
        micro_batch=1,
        verify=True,
    )


def glue_deforestation_benchmark() -> DeforestationResult:
    """Benchmark Glue Deforestation Pass under SM90 128-reg/thread occupancy cap."""
    schedule = TapedSchedule(
        name="sm90_deforestation_bench",
        description="Mixed outer + immediate push-pop tape slots under SM90 register-pressure cap.",
        grabs=(
            ParameterGrab(
                "fsdp_blk_w",
                grab_step=0,
                bwd_use_step=11,
                free_step=12,
                bytes=512 * MIB,
            ),
        ),
        slots=(
            TapeSlot(
                "outer_qkv",
                pool_slot_id=50,
                storage="vram",
                fwd_push_step=1,
                bwd_pop_step=10,
                bytes=256 * MIB,
            ),
            TapeSlot(
                "imm_rmsnorm_scale",
                pool_slot_id=51,
                storage="vram",
                fwd_push_step=2,
                bwd_pop_step=3,
                bytes=64 * MIB,
            ),
            TapeSlot(
                "imm_swiglu_gate",
                pool_slot_id=52,
                storage="vram",
                fwd_push_step=4,
                bwd_pop_step=5,
                bytes=128 * MIB,
            ),
            TapeSlot(
                "imm_heavy_mma_tile",
                pool_slot_id=53,
                storage="vram",
                fwd_push_step=6,
                bwd_pop_step=7,
                bytes=192 * MIB,
            ),
        ),
        pool_writes=(),
        budget=PhaseBudget("sm90_deforest", 8192, 1, 2 * GIB, 1 * GIB),
        ranks=(RankAdmission(0, 8 * GIB, 8 * GIB, 2 * GIB, 1 * GIB, True),),
    )
    return deforest_immediate_pops(
        schedule,
        reg_pressure_by_uid={
            "imm_rmsnorm_scale": 24,
            "imm_swiglu_gate": 48,
            "imm_heavy_mma_tile": 96,
        },
        base_regs_per_thread=64,
        max_regs_per_thread=SM90_DEFAULT_REG_CAP,
        verify=True,
    )


def setup_epoch_8rank_benchmark() -> SetupEpochPlan:
    """Benchmark 8-rank heterogeneous setup-epoch consensus planner (0 host syncs/step)."""
    grabs = (
        ParameterGrab(
            "fsdp_epoch_attn", grab_step=0, bwd_use_step=9, free_step=10, bytes=4 * GIB
        ),
        ParameterGrab(
            "fsdp_epoch_mlp", grab_step=1, bwd_use_step=8, free_step=9, bytes=4 * GIB
        ),
    )
    blocks = (
        TapeBlockSpec("blk0_qkv", 60, 1, 8, 4 * GIB, 4 * GIB, 6.0, 2.0),
        TapeBlockSpec("blk0_attn", 61, 2, 5, 4 * GIB, 4 * GIB, 1.5, 2.5),
        TapeBlockSpec("blk0_ffn", 62, 6, 7, 3 * GIB, 3 * GIB, 2.2, 1.4),
    )
    headrooms = (
        RankHeadroom(0, 24 * GIB, 12 * GIB),
        RankHeadroom(1, 22 * GIB, 10 * GIB),
        RankHeadroom(2, 20 * GIB, 8 * GIB),
        RankHeadroom(3, 18 * GIB, 6 * GIB),
        RankHeadroom(4, 24 * GIB, 12 * GIB),
        RankHeadroom(5, 16 * GIB, 6 * GIB),  # Tightest VRAM rank sets consensus min
        RankHeadroom(6, 21 * GIB, 4 * GIB),  # Tightest Host rank sets consensus min
        RankHeadroom(7, 19 * GIB, 8 * GIB),
    )
    return plan_setup_epoch(
        epoch_name="epoch0_8rank_32k",
        blocks=blocks,
        rank_headrooms=headrooms,
        grabs=grabs,
        seq_len=32768,
        micro_batch=1,
    )


def run_taped_audit(repo_root: Path) -> dict[str, Any]:
    """Run Lean 4 axiom audit + all 7 Z3 schedule checks + 3 optimizer receipts."""
    lean_receipt = audit_lean_taped_autograd(repo_root)
    results = [check_taped_schedule(s).to_dict() for s in all_benchmark_schedules()]
    safe_count = sum(1 for r in results if r["verdict"] == "UNSAT")
    mutant_count = sum(1 for r in results if r["verdict"] == "SAT")

    dp_receipt = laminar_dp_32k_benchmark().to_dict()
    deforest_receipt = glue_deforestation_benchmark().to_dict()
    epoch_receipt = setup_epoch_8rank_benchmark().to_dict()

    return {
        "reference": {
            "paper": "Grab, Drop, Glue: Formalizing Deep Learning's Data Flows",
            "authors": "Vincent Abbott, Gioele Zardini",
            "date": "2026-12-02",
            "arxiv": "https://arxiv.org/html/2612.04311v1",
        },
        "z3_caps": {
            "memory_max_size_mb": Z3_MEMORY_MAX_MB,
            "timeout_ms": Z3_TIMEOUT_MS,
        },
        "lean_certificate": lean_receipt,
        "summary": {
            "total_schedules": len(results),
            "safe_unsat_count": safe_count,
            "mutants_caught_sat_count": mutant_count,
        },
        "schedules": results,
        "optimizer": {
            "laminar_dp": dp_receipt,
            "glue_deforestation": deforest_receipt,
            "setup_epoch_consensus": epoch_receipt,
        },
    }


def render_audit_markdown(audit: dict[str, Any]) -> str:
    """Render deterministic Markdown audit report from the JSON audit payload."""
    lean = audit["lean_certificate"]
    summary = audit["summary"]
    lines = [
        "# Grab, Drop, Glue — Taped Autograd & Play #5 Admission Audit",
        "",
        "Clean-room Lean 4 + Z3 verification prototype inspired by Abbott & Zardini (Dec 2, 2026),",
        '*"Grab, Drop, Glue: Formalizing Deep Learning\'s Data Flows"* (`arXiv:2612.04311v1`).',
        "",
        "## 1. Lean 4 Certificate (`HaloCerts.TapedAutograd`)",
        "",
        f"- **Public theorems audited:** `{lean['theorem_count']}`",
        f"- **`sorryAx` count:** `{lean['sorry_count']}`",
        f"- **Custom axioms:** `{lean['custom_axiom_count']}`",
        "",
        "| Theorem | Axioms |",
        "|---|---|",
    ]
    for name, axioms in lean["theorems"].items():
        ax_str = ", ".join(axioms) if axioms else "(none — pure kernel)"
        lines.append(f"| `{name}` | `{ax_str}` |")

    lines.extend(
        [
            "",
            "## 2. Z3 Taped Dataflow & Play #5 Admission Results",
            "",
            f"- **Z3 caps:** `memory_max_size={audit['z3_caps']['memory_max_size_mb']} MB`, `timeout={audit['z3_caps']['timeout_ms']} ms`",
            f"- **Safe schedules proved `UNSAT`:** `{summary['safe_unsat_count']}`",
            f"- **Mutants caught (`SAT` with witness):** `{summary['mutants_caught_sat_count']}`",
            "",
            "| Schedule | Verdict | Tape Depth | Peak VRAM (MiB) | Peak Host Pinned (MiB) | Violation Code(s) |",
            "|---|---|---:|---:|---:|---|",
        ]
    )

    for r in audit["schedules"]:
        codes = ", ".join(v["code"] for v in r["violations"]) or "none (safe)"
        lines.append(
            f"| `{r['schedule_name']}` | **{r['verdict']}** | {r['tape_depth']} | "
            f"{r['peak_vram_bytes'] // MIB} | {r['peak_host_pinned_bytes'] // MIB} | `{codes}` |"
        )

    lines.extend(["", "## 3. Counterexample Witnesses (SAT Mutants)", ""])
    for r in audit["schedules"]:
        if r["verdict"] != "SAT":
            continue
        lines.append(f"### `{r['schedule_name']}`")
        for v in r["violations"]:
            lines.append(f"- **Code:** `{v['code']}`")
            lines.append(f"- **Detail:** {v['message']}")
            lines.append(f"- **Witness:** `{json.dumps(v['witness'], sort_keys=True)}`")
        lines.append("")

    opt = audit.get("optimizer")
    if opt:
        dp = opt["laminar_dp"]
        df = opt["glue_deforestation"]
        ep = opt["setup_epoch_consensus"]
        lines.extend(
            [
                "## 4. Taped-Category Grab-Drop-Glue Optimizer Receipts",
                "",
                "### 4.1 Exact Laminar LIFO Tree-Knapsack DP (`optimize_laminar_tape`)",
                "",
                f"- **Schedule:** `{dp['schedule_name']}`",
                f"- **Feasible / Z3 Certified UNSAT:** `{dp['feasible']}` / `{dp['certified_unsat']}`",
                f"- **Optimal Total Overhead:** `{dp['total_overhead_ms']} ms`",
                f"- **Peak VRAM / Budget:** `{dp['peak_vram_bytes'] // MIB} MiB` / `{dp['max_vram_bytes'] // MIB} MiB`",
                f"- **Peak Host / Budget:** `{dp['peak_host_bytes'] // MIB} MiB` / `{dp['max_host_bytes'] // MIB} MiB`",
                f"- **Pareto States Evaluated:** `{dp['pareto_states_evaluated']}`",
                f"- **Assignments:** `{json.dumps(dp['assignments'], sort_keys=True)}`",
                "",
                "### 4.2 Glue Deforestation Pass (`deforest_immediate_pops`)",
                "",
                f"- **Schedule:** `{df['original_schedule_name']}` -> `{df['deforested_schedule_name']}`",
                f"- **SM90 Register Cap:** `{df['base_regs_per_thread']} base + slot <= {df['max_regs_per_thread']} regs/thread`",
                f"- **Fused Slots:** `{df['fused_slots']}`",
                f"- **Rejected Slots:** `{json.dumps(df['rejected_slots'], sort_keys=True)}`",
                f"- **Tape Storage Eliminated:** `{df['slot_bytes_eliminated'] // MIB} MiB` (`{df['slot_bytes_eliminated']} bytes`)",
                f"- **HBM Round-Trip Traffic Eliminated:** `{df['hbm_bytes_eliminated'] // MIB} MiB` (`{df['hbm_bytes_eliminated']} bytes`)",
                f"- **Z3 Certified UNSAT:** `{df['certified_unsat']}`",
                "",
                "### 4.3 Setup-Epoch Consensus Planner (`plan_setup_epoch`)",
                "",
                f"- **Epoch:** `{ep['epoch_name']}` (`{ep['rank_count']}` heterogeneous ranks)",
                f"- **Consensus Min Budget:** VRAM `{ep['consensus_vram_bytes'] // MIB} MiB`, Host `{ep['consensus_host_bytes'] // MIB} MiB`",
                f"- **Syncs:** `setup_boundary_syncs={ep['setup_boundary_syncs']}`, `host_syncs_per_step={ep['host_syncs_per_step']}`",
                f"- **Admitted / Split-Rank Verdict / Z3 Certified UNSAT:** `{ep['admitted']}` / **{ep['split_rank_verdict']}** / `{ep['certified_unsat']}`",
                f"- **Optimal Overhead:** `{ep['optimization']['total_overhead_ms']} ms`",
                f"- **Assignments:** `{json.dumps(ep['optimization']['assignments'], sort_keys=True)}`",
                "",
            ]
        )

    return "\n".join(lines).rstrip() + "\n"


def write_audit_reports(repo_root: Path) -> tuple[Path, Path, dict[str, Any]]:
    """Run the full audit and write reports/taped_autograd_audit.{json,md}."""
    audit = run_taped_audit(repo_root)
    reports_dir = repo_root / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    json_path = reports_dir / "taped_autograd_audit.json"
    md_path = reports_dir / "taped_autograd_audit.md"
    json_path.write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    md_path.write_text(render_audit_markdown(audit), encoding="utf-8")
    return json_path, md_path, audit


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    j_path, m_path, payload = write_audit_reports(root)
    print(
        f"Wrote {j_path} and {m_path} (safe={payload['summary']['safe_unsat_count']}, mutants={payload['summary']['mutants_caught_sat_count']})"
    )
