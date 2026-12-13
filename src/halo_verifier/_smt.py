"""Small queries shared by both front ends."""

import z3

# Bound Z3 memory so symbolic checks can never OOM the host (512 MB cap).
z3.set_param("memory_max_size", 512)


class Inconclusive(RuntimeError):
    """A symbolic query failed to settle within its time budget."""


def witness(constraints, **values):
    solver = z3.Solver()
    solver.set(timeout=2000)
    solver.add(*constraints)
    result = solver.check()
    if result == z3.unsat:
        return None
    if result != z3.sat:
        raise Inconclusive(solver.reason_unknown())
    model = solver.model()
    return {
        key: model.eval(
            z3.IntVal(value) if isinstance(value, int) else value, model_completion=True
        ).as_long()
        for key, value in values.items()
    }


def negative_infinity_nan():
    sort = z3.Float32()
    previous, block = z3.FPs("previous_max block_max", sort)
    updated = z3.fpMax(previous, block)
    negative_infinity = z3.fpMinusInfinity(sort)
    solver = z3.Solver()
    solver.set(timeout=2000)
    solver.add(
        previous == negative_infinity,
        block == negative_infinity,
        z3.fpIsNaN(z3.fpSub(z3.RNE(), previous, updated)),
    )
    assert solver.check() == z3.sat
    model = solver.model()
    return {
        key: str(model.eval(value))
        for key, value in {
            "previous_max": previous,
            "block_max": block,
            "updated_max": updated,
            "difference": z3.fpSub(z3.RNE(), previous, updated),
        }.items()
    }
