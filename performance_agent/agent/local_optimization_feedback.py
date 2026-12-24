
"""Structured feedback for local optimization attempts."""

import math

from agent.cpp_fingerprint import find_duplicate

WORKLOADS = (
    "transpose", "matmul", "stencil", "reduction"
)

STATUSES = (
    "rejected_duplicate",
    "rejected_generation_format",
    "rejected_static_review",
    "rejected_compilation",
    "rejected_correctness",
    "rejected_performance",
    "awaiting_confirmation",
    "confirmed",
    "error",
)

MAX_DIAGNOSTIC_CHARS = 8000


def duplicate_feedback(source, known_sources):

    duplicate = find_duplicate(
        source, known_sources
    )

    if duplicate is None:
        return None

    return {
        "status": "rejected_duplicate",
        "duplicate_of": duplicate,
        "kernel_executed": False,
        "instruction": (
            "Produce a distinct optimization rather "
            "than changing formatting or comments."
        ),
    }


def build_feedback(workload, attempt, record):

    if workload not in WORKLOADS:
        raise ValueError("Unsupported workload")

    if type(attempt) is not int or attempt < 1:
        raise ValueError("Invalid attempt")

    status = record["status"]

    if status not in STATUSES:
        raise ValueError("Unsupported outcome")

    result = {
        "workload": workload,
        "attempt": attempt,
        "status": status,
        "candidate_sha256":
            record.get("candidate_sha256"),
        "retry_recommended": False,
        "evidence": {},
        "instruction": "",
    }

    evidence = result["evidence"]

    if status == "rejected_duplicate":

        evidence["duplicate_of"] = record.get(
            "duplicate_of"
        )

        result["retry_recommended"] = True

        result["instruction"] = (
            "Generate a structurally different "
            "optimization. Preserve kernel semantics."
        )

    elif status == "rejected_generation_format":

        result["retry_recommended"] = True

        result["instruction"] = (
            "Return exactly one complete C++ code "
            "block with the required kernel signature."
        )

    elif status == "rejected_static_review":

        evidence["diagnostic"] = str(
            record.get("diagnostic", "")
        )[:MAX_DIAGNOSTIC_CHARS]

        result["retry_recommended"] = True

        result["instruction"] = (
            "Repair the reported source issues "
            "without weakening correctness or safety."
        )

    elif status == "rejected_compilation":

        evidence["diagnostic"] = str(
            record.get("diagnostic", "")
        )[:MAX_DIAGNOSTIC_CHARS]

        evidence["kernel_executed"] = False

        result["retry_recommended"] = True

        result["instruction"] = (
            "Repair the compiler diagnostics. "
            "Preserve the intended optimization."
        )

    elif status == "rejected_correctness":

        correctness = record["correctness"]

        if correctness["passed"] is not False:
            raise ValueError(
                "Inconsistent correctness rejection"
            )

        failures = [
            item
            for item in correctness["records"]
            if item["passed"] is False
        ]

        if not failures:
            raise ValueError(
                "Missing failing correctness evidence"
            )

        evidence["executed_cases"] = (
            correctness["executed_cases"]
        )

        evidence["failed_cases"] = len(failures)

        evidence["first_failure"] = failures[0]

        result["retry_recommended"] = True

        result["instruction"] = (
            "Repair the failing case. Check indexing, "
            "boundary conditions, initialization, "
            "remainder handling and input preservation."
        )

    elif status in (
        "rejected_performance",
        "awaiting_confirmation",
        "confirmed",
    ):

        benchmark = record["benchmark"]

        speedup = benchmark["speedup"]

        if (
            not isinstance(speedup, (int, float))
            or isinstance(speedup, bool)
            or not math.isfinite(speedup)
            or speedup <= 0
        ):
            raise ValueError("Invalid speedup")

        accepted = benchmark["accepted"]

        if type(accepted) is not bool:
            raise ValueError("Invalid acceptance gate")

        if accepted != (
            status != "rejected_performance"
        ):
            raise ValueError(
                "Inconsistent performance outcome"
            )

        evidence.update({
            "reference_strategy":
                benchmark.get("reference_strategy"),
            "reference_median_ms":
                benchmark["reference_median_ms"],
            "candidate_median_ms":
                benchmark["candidate_median_ms"],
            "speedup": speedup,
            "paired_wins": benchmark["paired_wins"],
            "paired_trials": benchmark["paired_trials"],
            "accepted": accepted,
        })

        if status == "rejected_performance":

            result["retry_recommended"] = True

            result["instruction"] = (
                "The candidate failed the measured "
                "performance gate. Investigate redundant "
                "memory traffic, loop overhead and "
                "dependency chains. Do not assume an "
                "optimization is beneficial without "
                "benchmark evidence."
            )

        elif status == "awaiting_confirmation":

            result["instruction"] = (
                "Candidate passed initial gates. "
                "Require fresh confirmation before "
                "selecting it."
            )

        else:

            result["instruction"] = (
                "Confirmed candidate. Stop recovery."
            )

    else:

        evidence["error"] = str(
            record.get("error", "")
        )[:MAX_DIAGNOSTIC_CHARS]

        result["instruction"] = (
            "Stop. Inspect the infrastructure error "
            "before attempting another generation."
        )

    return result


def next_action(feedback, attempt, max_attempts):

    if (
        type(attempt) is not int
        or type(max_attempts) is not int
        or not 1 <= attempt <= max_attempts
    ):
        raise ValueError("Invalid attempt budget")

    if feedback["status"] == "error":
        return "stop_infrastructure_error"

    if feedback["status"] == "confirmed":
        return "stop_confirmed"

    if feedback["status"] == "awaiting_confirmation":
        return "confirm_candidate"

    if feedback["retry_recommended"] is not True:
        return "stop"

    if attempt == max_attempts:
        return "retain_reference"

    return "regenerate"
