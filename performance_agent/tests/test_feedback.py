import pytest

from agent.feedback import (
    build_feedback,
    summarize_feedback,
)


def make_result(
    name="candidate",
    accepted=True,
    speedup=2.0,
    failed=0,
    status="completed",
    improvement=True,
    consistency=True,
):
    return {
        "candidate": name,
        "status": status,
        "correctness": {
            "passed": 240 - failed,
            "failed": failed,
        },
        "decision": {
            "accepted": accepted,
            "timing": {
                "speedup": speedup,
                "improvement_gate_passed": improvement,
                "consistency_gate_passed": consistency,
            },
        },
    }


def test_eligible_candidate():
    result = build_feedback([make_result()])
    assert result[0]["category"] == "eligible"


def test_correctness_failure():
    result = build_feedback([
        make_result(accepted=False, failed=10)
    ])
    assert result[0]["category"] == "correctness_failure"


def test_execution_failure():
    result = build_feedback([
        make_result(accepted=False, status="error")
    ])
    assert result[0]["category"] == "execution_failure"


def test_insufficient_improvement():
    result = build_feedback([
        make_result(
            accepted=False,
            speedup=1.02,
            improvement=False,
        )
    ])
    assert result[0]["category"] == "insufficient_improvement"


def test_inconsistent_performance():
    result = build_feedback([
        make_result(
            accepted=False,
            consistency=False,
        )
    ])
    assert result[0]["category"] == "inconsistent_performance"


def test_best_candidate():
    feedback = build_feedback([
        make_result("first", speedup=2.0),
        make_result("second", speedup=3.0),
    ])
    summary = summarize_feedback(feedback)

    assert summary["best_candidate"] == "second"
    assert summary["best_speedup"] == 3.0


def test_no_eligible_candidate():
    feedback = build_feedback([
        make_result(
            accepted=False,
            improvement=False,
        )
    ])
    summary = summarize_feedback(feedback)

    assert summary["best_candidate"] is None


def test_empty_feedback():
    summary = summarize_feedback([])

    assert summary["total_attempts"] == 0
    assert summary["best_candidate"] is None


def test_missing_performance():
    result = make_result(accepted=False)
    result["decision"]["timing"] = None

    feedback = build_feedback([result])

    assert feedback[0]["category"] == "missing_performance"


def test_rejected_candidate_not_selected():
    feedback = build_feedback([
        make_result("valid", speedup=2.0),
        make_result(
            "invalid",
            accepted=False,
            speedup=10.0,
            failed=1,
        ),
    ])

    summary = summarize_feedback(feedback)

    assert summary["best_candidate"] == "valid"
