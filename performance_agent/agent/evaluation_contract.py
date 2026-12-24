import hashlib

from math import isclose

from agent.acceptance import evaluate_candidate
from agent.workload import get_workload


def verify_candidate_identity(proposal):
    if not proposal.candidate_path.is_file():
        raise ValueError("Candidate source missing")

    actual_hash = hashlib.sha256(
        proposal.candidate_path.read_bytes()
    ).hexdigest()

    if actual_hash != proposal.candidate_sha256:
        raise ValueError("Candidate source hash mismatch")

    return actual_hash


def validate_evaluation(proposal, result):
    workload = get_workload(proposal.workload)

    actual_hash = verify_candidate_identity(proposal)

    if result["candidate_sha256"] != actual_hash:
        raise ValueError("Evaluation hash mismatch")

    correctness = result["correctness"]

    passed = correctness["passed"]
    failed = correctness["failed"]

    if type(passed) is not int or type(failed) is not int:
        raise ValueError("Invalid correctness counts")

    if passed < 0 or failed < 0:
        raise ValueError("Negative correctness counts")

    workload.require_pipeline_support()

    # Other workload evaluators are not implemented.
    if workload.name != "transpose":
        raise ValueError("Unsupported evaluation contract")

    expected = workload.expected_extended_cases

    if passed + failed != expected:
        raise ValueError("Incomplete correctness coverage")

    reported = result["decision"]

    if type(reported["accepted"]) is not bool:
        raise ValueError("Invalid acceptance status")

    if failed:
        computed = evaluate_candidate(False, [], [])

    else:
        baseline = result["baseline_samples_s"]
        candidate = result["candidate_samples_s"]

        if len(baseline) != workload.repeats:
            raise ValueError("Invalid baseline sample count")

        if len(candidate) != workload.repeats:
            raise ValueError("Invalid candidate sample count")

        computed = evaluate_candidate(
            True,
            baseline,
            candidate,
            min_improvement=workload.min_improvement,
        )

    for key in ("accepted", "selected", "reason"):
        if reported[key] != computed[key]:
            raise ValueError(
                f"Inconsistent evaluation decision: {key}"
            )

    reported_timing = reported.get("timing")
    computed_timing = computed["timing"]

    if computed_timing is None:
        if reported_timing is not None:
            raise ValueError(
                "Unexpected timing for incorrect candidate"
            )

    else:
        if not isinstance(reported_timing, dict):
            raise ValueError("Missing timing report")

        for key, expected_value in computed_timing.items():
            actual_value = reported_timing[key]

            if isinstance(expected_value, bool):
                valid = actual_value is expected_value

            elif isinstance(expected_value, int):
                valid = (
                    type(actual_value) is int
                    and actual_value == expected_value
                )

            else:
                valid = (
                    type(actual_value) in (int, float)
                    and isclose(
                        actual_value,
                        expected_value,
                        rel_tol=1e-9,
                        abs_tol=1e-12,
                    )
                )

            if not valid:
                raise ValueError(
                    f"Inconsistent timing metric: {key}"
                )

    return {
        "candidate_sha256": actual_hash,
        "correctness": correctness,
        "decision": computed,
        "contract_validated": True,
    }
