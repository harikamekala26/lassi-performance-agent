from math import isfinite
from statistics import median


def evaluate_candidate(
    correctness_passed,
    baseline_times,
    candidate_times,
    min_improvement=0.05,
    min_win_rate=0.80,
):
    if not 0 <= min_improvement < 1:
        raise ValueError("Invalid improvement threshold")

    if not 0 <= min_win_rate <= 1:
        raise ValueError("Invalid win rate threshold")

    if not correctness_passed:
        return {
            "accepted": False,
            "selected": "baseline",
            "reason": "Correctness gate failed",
            "timing": None,
        }

    if len(baseline_times) != len(candidate_times):
        raise ValueError("Timing sample count mismatch")

    if len(baseline_times) < 5:
        raise ValueError("Insufficient timing samples")

    for value in [*baseline_times, *candidate_times]:
        if not isfinite(value) or value <= 0:
            raise ValueError("Invalid timing sample")

    baseline = median(baseline_times)
    candidate = median(candidate_times)

    speedup = baseline / candidate
    improvement = 1 - candidate / baseline

    wins = sum(
        c < b
        for b, c in zip(baseline_times, candidate_times)
    )

    win_rate = wins / len(baseline_times)

    improvement_passed = improvement >= min_improvement
    consistency_passed = win_rate >= min_win_rate

    accepted = improvement_passed and consistency_passed

    if not improvement_passed:
        reason = "Insufficient performance improvement"
    elif not consistency_passed:
        reason = "Inconsistent performance improvement"
    else:
        reason = "All acceptance gates passed"

    return {
        "accepted": accepted,
        "selected": "candidate" if accepted else "baseline",
        "reason": reason,
        "timing": {
            "baseline_median_s": baseline,
            "candidate_median_s": candidate,
            "speedup": speedup,
            "improvement_pct": improvement * 100,
            "paired_wins": wins,
            "paired_trials": len(baseline_times),
            "win_rate": win_rate,
            "improvement_gate_passed": improvement_passed,
            "consistency_gate_passed": consistency_passed,
        },
    }
