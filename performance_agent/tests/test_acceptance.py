import pytest

from agent.acceptance import evaluate_candidate


def test_accept_correct_faster_candidate():
    result = evaluate_candidate(
        True, [1.0] * 10, [0.5] * 10
    )
    assert result["accepted"]
    assert result["selected"] == "candidate"


def test_reject_incorrect_candidate():
    result = evaluate_candidate(False, [], [])
    assert not result["accepted"]
    assert result["timing"] is None


def test_reject_insufficient_improvement():
    result = evaluate_candidate(
        True, [1.0] * 10, [0.97] * 10
    )
    assert not result["accepted"]
    assert result["timing"]["paired_wins"] == 10


def test_reject_slower_candidate():
    result = evaluate_candidate(
        True, [1.0] * 10, [1.2] * 10
    )
    assert not result["accepted"]


def test_reject_inconsistent_candidate():
    result = evaluate_candidate(
        True,
        [1.0] * 10,
        [0.5] * 6 + [1.2] * 4,
    )
    assert not result["accepted"]
    assert result["timing"]["improvement_gate_passed"]
    assert not result["timing"]["consistency_gate_passed"]


def test_mismatched_samples():
    with pytest.raises(ValueError):
        evaluate_candidate(
            True, [1.0] * 10, [0.5] * 5
        )


def test_insufficient_samples():
    with pytest.raises(ValueError):
        evaluate_candidate(True, [1.0], [0.5])


@pytest.mark.parametrize(
    "invalid", [0, -1, float("nan"), float("inf")]
)
def test_invalid_timing(invalid):
    with pytest.raises(ValueError):
        evaluate_candidate(
            True, [1.0] * 10, [invalid] * 10
        )


def test_invalid_threshold():
    with pytest.raises(ValueError):
        evaluate_candidate(
            True, [1.0] * 10, [0.5] * 10,
            min_improvement=-0.1
        )
