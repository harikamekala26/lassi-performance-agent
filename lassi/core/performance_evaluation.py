"""Correctness-first evaluation for LASSI performance candidates."""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class EvaluationResult:
    passed: bool
    reason: str
    wall_s: float | None = None


def validate_run(run):
    """Reject unsuccessful or incomplete execution."""

    if run.exit_code != 0:
        return "execution failed"

    if run.hang is not False:
        return "termination not verified"

    if run.sim_ub is True:
        return "undefined behavior"

    if run.sim_gap is not None:
        return "simulator gap"

    if run.workdir_incomplete is not False:
        return "workdir completeness not verified"

    if run.stdout_truncated is not False:
        return "stdout completeness not verified"

    if run.stderr_truncated is not False:
        return "stderr completeness not verified"

    if any(
        d.severity == "error"
        for d in run.diagnostics
    ):
        return "execution diagnostic error"

    return None


def evaluate_run(reference, candidate, oracle):
    """Compare a candidate against an independent reference."""

    problem = validate_run(reference)

    if problem:
        return EvaluationResult(
            False, "reference: " + problem
        )

    problem = validate_run(candidate)

    if problem:
        return EvaluationResult(
            False, "candidate: " + problem
        )

    if not reference.output_files:
        return EvaluationResult(
            False, "reference outputs missing"
        )

    problem = oracle.reference_problem(
        reference.output_files,
        side="performance reference",
    )

    if problem is not None:
        return EvaluationResult(
            False, "invalid reference: " + problem
        )

    if not candidate.output_files:
        return EvaluationResult(
            False, "candidate outputs missing"
        )

    stats = list(oracle.compare(
        reference.output_files,
        candidate.output_files,
    ))

    if not stats or not all(s.passed for s in stats):
        return EvaluationResult(
            False, "numerical correctness failed"
        )

    elapsed = candidate.wall_s

    if (
        elapsed is None
        or not math.isfinite(elapsed)
        or elapsed <= 0
    ):
        return EvaluationResult(
            False, "invalid execution timing"
        )

    return EvaluationResult(
        True, "correctness passed", elapsed
    )


def evaluate_pairs(engine, baseline, candidate):
    """Apply the existing engine policy after correctness."""

    if not baseline or len(baseline) != len(candidate):
        raise ValueError("Incomplete paired measurements")

    results = [*baseline, *candidate]

    if any(not result.passed for result in results):
        return engine.evaluate(False, [], [])

    for result in results:
        if (
            result.wall_s is None
            or not math.isfinite(result.wall_s)
            or result.wall_s <= 0
        ):
            raise ValueError("Invalid paired timing")

    return engine.evaluate(
        True,
        [r.wall_s for r in baseline],
        [r.wall_s for r in candidate],
    )
