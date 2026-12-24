from agent.workload import get_workload


def require(condition, message):

    if not condition:
        raise ValueError(message)


def validate_independent_correctness(report):

    require(
        report.get("workload") == "transpose",
        "Unsupported correctness workload",
    )

    workload = get_workload(report["workload"])
    workload.require_pipeline_support()

    digest = report["candidate_sha256"]

    entries = report["independent_cases"]

    expected = workload.independent_cases

    require(
        len(entries) == len(expected),
        "Independent case count mismatch",
    )

    total_elements = 0
    total_mismatches = 0
    passed = 0

    for index, (entry, case) in enumerate(
        zip(entries, expected),
        start=1,
    ):

        size, seed, pattern = case

        require(
            type(entry["size"]) is int
            and entry["size"] == size,
            f"Case {index}: dimension mismatch",
        )

        require(
            type(entry["seed"]) is int
            and entry["seed"] == seed,
            f"Case {index}: seed mismatch",
        )

        require(
            entry["pattern"] == pattern,
            f"Case {index}: pattern mismatch",
        )

        result = entry["result"]

        require(
            result["candidate_sha256"] == digest,
            f"Case {index}: candidate mismatch",
        )

        require(
            result["matrix_size"] == size,
            f"Case {index}: execution dimension mismatch",
        )

        require(
            result["status"] == "completed",
            f"Case {index}: execution incomplete",
        )

        require(
            result["container_removed"] is True
            and result["source_integrity_verified"] is True
            and result["timed_out"] is False
            and result["output_limit_exceeded"] is False,
            f"Case {index}: execution integrity failed",
        )

        correctness = result["correctness"]

        require(
            correctness["passed"] is True
            and correctness["output_correct"] is True
            and correctness["input_unchanged"] is True,
            f"Case {index}: correctness failed",
        )

        require(
            type(correctness["elements_checked"]) is int
            and correctness["elements_checked"]
            == workload.output_elements(size),
            f"Case {index}: element count mismatch",
        )

        require(
            type(correctness["mismatches"]) is int
            and correctness["mismatches"] == 0,
            f"Case {index}: numerical mismatch",
        )

        total_elements += correctness[
            "elements_checked"
        ]

        total_mismatches += correctness[
            "mismatches"
        ]

        passed += 1

    reconstructed = {
        "planned_cases": len(expected),
        "completed_cases": len(entries),
        "passed": passed,
        "failed": len(entries) - passed,
        "elements_checked": total_elements,
        "mismatches": total_mismatches,
        "all_passed": passed == len(expected),
    }

    require(
        reconstructed
        == report["independent_correctness"],
        "Independent correctness summary mismatch",
    )

    return reconstructed
