from math import isfinite


def build_feedback(results):
    feedback = []

    for result in results:
        decision = result.get("decision", {})
        timing = decision.get("timing") or {}
        correctness = result.get("correctness", {})

        item = {
            "candidate": result["candidate"],
            "configuration": {
                "tile": result.get("tile"),
                "order": result.get("order"),
            },
            "status": result["status"],
            "correctness": {
                "passed": correctness.get("passed"),
                "failed": correctness.get("failed"),
            },
            "accepted": decision.get("accepted", False),
            "reason": decision.get("reason"),
            "speedup": timing.get("speedup"),
            "improvement_pct": timing.get(
                "improvement_pct"
            ),
            "paired_wins": timing.get("paired_wins"),
            "error": result.get("error"),
        }

        if result["status"] != "completed":
            item["category"] = "execution_failure"

        elif correctness.get("failed", 0) > 0:
            item["category"] = "correctness_failure"

        elif not timing:
            item["category"] = "missing_performance"

        elif decision.get("accepted"):
            item["category"] = "eligible"

        elif not timing.get("improvement_gate_passed"):
            item["category"] = "insufficient_improvement"

        elif not timing.get("consistency_gate_passed"):
            item["category"] = "inconsistent_performance"

        else:
            item["category"] = "rejected"

        feedback.append(item)

    return feedback


def summarize_feedback(feedback):
    eligible = [
        item for item in feedback
        if item["category"] == "eligible"
        and item["speedup"] is not None
        and isfinite(item["speedup"])
        and item["speedup"] > 0
    ]

    best = max(
        eligible,
        key=lambda item: item["speedup"],
        default=None,
    )

    return {
        "total_attempts": len(feedback),
        "eligible_attempts": len(eligible),
        "rejected_attempts": (
            len(feedback) - len(eligible)
        ),
        "best_candidate": (
            best["candidate"] if best else None
        ),
        "best_speedup": (
            best["speedup"] if best else None
        ),
        "attempts": feedback,
    }
