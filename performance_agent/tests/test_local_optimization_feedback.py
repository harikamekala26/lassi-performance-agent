
import pytest

from agent import local_optimization_feedback as fb


def benchmark(accepted=True):

    return {
        "reference_strategy": "baseline",
        "reference_median_ms": 1.0,
        "candidate_median_ms":
            0.5 if accepted else 2.0,
        "speedup": 2.0 if accepted else 0.5,
        "paired_wins": 10 if accepted else 0,
        "paired_trials": 10,
        "accepted": accepted,
    }


@pytest.mark.parametrize("workload", fb.WORKLOADS)
def test_duplicate_feedback(workload):

    result = fb.build_feedback(
        workload, 1,
        {
            "status": "rejected_duplicate",
            "duplicate_of": "baseline",
        },
    )

    assert result["retry_recommended"]
    assert result["evidence"]["duplicate_of"] == "baseline"


def test_lexical_duplicate():

    result = fb.duplicate_feedback(
        "int x = 1;",
        {"baseline": "int x=1;"},
    )

    assert result["duplicate_of"] == "baseline"
    assert result["kernel_executed"] is False


def test_distinct_candidate():

    assert fb.duplicate_feedback(
        "int x=2;",
        {"baseline": "int x=1;"},
    ) is None


def test_compilation_feedback():

    result = fb.build_feedback(
        "stencil", 1,
        {
            "status": "rejected_compilation",
            "diagnostic": "missing header",
        },
    )

    assert result["retry_recommended"]
    assert result["evidence"]["kernel_executed"] is False


def test_correctness_feedback():

    result = fb.build_feedback(
        "stencil", 1,
        {
            "status": "rejected_correctness",
            "correctness": {
                "passed": False,
                "executed_cases": 320,
                "records": [
                    {
                        "size": 3,
                        "passed": False,
                    }
                ],
            },
        },
    )

    assert result["evidence"]["failed_cases"] == 1
    assert result["evidence"]["first_failure"]["size"] == 3


def test_missing_correctness_failure():

    with pytest.raises(ValueError):

        fb.build_feedback(
            "stencil", 1,
            {
                "status": "rejected_correctness",
                "correctness": {
                    "passed": False,
                    "executed_cases": 320,
                    "records": [],
                },
            },
        )


def test_performance_rejection():

    result = fb.build_feedback(
        "reduction", 1,
        {
            "status": "rejected_performance",
            "benchmark": benchmark(False),
        },
    )

    assert result["retry_recommended"]
    assert result["evidence"]["speedup"] == 0.5


def test_confirmation_required():

    result = fb.build_feedback(
        "matmul", 1,
        {
            "status": "awaiting_confirmation",
            "benchmark": benchmark(),
        },
    )

    assert fb.next_action(
        result, 1, 3
    ) == "confirm_candidate"


def test_confirmed_stop():

    result = fb.build_feedback(
        "matmul", 1,
        {
            "status": "confirmed",
            "benchmark": benchmark(),
        },
    )

    assert fb.next_action(
        result, 1, 3
    ) == "stop_confirmed"


def test_infrastructure_stop():

    result = fb.build_feedback(
        "reduction", 1,
        {
            "status": "error",
            "error": "Docker unavailable",
        },
    )

    assert fb.next_action(
        result, 1, 3
    ) == "stop_infrastructure_error"


def test_retry_budget():

    feedback = {
        "status": "rejected_duplicate",
        "retry_recommended": True,
    }

    assert fb.next_action(
        feedback, 1, 2
    ) == "regenerate"

    assert fb.next_action(
        feedback, 2, 2
    ) == "retain_reference"


@pytest.mark.parametrize(
    "attempt,budget", [(0,3),(4,3),(1,0)]
)
def test_invalid_budget(attempt, budget):

    with pytest.raises(ValueError):

        fb.next_action({}, attempt, budget)


@pytest.mark.parametrize(
    "speedup", [0,-1,float("nan"),float("inf")]
)
def test_invalid_speedup(speedup):

    data = benchmark()
    data["speedup"] = speedup

    with pytest.raises(ValueError):

        fb.build_feedback(
            "matmul", 1,
            {
                "status": "awaiting_confirmation",
                "benchmark": data,
            },
        )


def test_inconsistent_acceptance():

    with pytest.raises(ValueError):

        fb.build_feedback(
            "reduction", 1,
            {
                "status": "rejected_performance",
                "benchmark": benchmark(True),
            },
        )


def test_invalid_workload():

    with pytest.raises(ValueError):
        fb.build_feedback("unknown", 1, {})


def test_invalid_status():

    with pytest.raises(ValueError):

        fb.build_feedback(
            "stencil", 1,
            {"status": "unknown"},
        )


def test_static_review_feedback():

    result = fb.build_feedback(
        "stencil", 1,
        {
            "status": "rejected_static_review",
            "diagnostic": "Incorrect boundary index",
        },
    )

    assert result["retry_recommended"]


def test_generation_format_feedback():

    result = fb.build_feedback(
        "stencil", 1,
        {"status": "rejected_generation_format"},
    )

    assert result["retry_recommended"]


def test_diagnostic_limit():

    result = fb.build_feedback(
        "stencil", 1,
        {
            "status": "rejected_compilation",
            "diagnostic": "x" * 10000,
        },
    )

    assert len(
        result["evidence"]["diagnostic"]
    ) == fb.MAX_DIAGNOSTIC_CHARS
