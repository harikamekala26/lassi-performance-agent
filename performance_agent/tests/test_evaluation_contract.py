import hashlib
import pytest

from types import SimpleNamespace

from agent.acceptance import evaluate_candidate
from agent.evaluation_contract import (
    verify_candidate_identity,
    validate_evaluation,
)


@pytest.fixture
def proposal(tmp_path):
    source = tmp_path / "candidate.cpp"
    source.write_text("void optimized() {}")

    return SimpleNamespace(
        workload="transpose",
        candidate_path=source,
        candidate_sha256=hashlib.sha256(
            source.read_bytes()
        ).hexdigest(),
    )


def make_result(proposal, correct=True, faster=True):
    baseline = [1.0] * 10
    candidate = [0.5 if faster else 1.2] * 10

    return {
        "candidate_sha256": proposal.candidate_sha256,
        "correctness": {
            "passed": 240 if correct else 120,
            "failed": 0 if correct else 120,
        },
        "baseline_samples_s": baseline,
        "candidate_samples_s": candidate,
        "decision": evaluate_candidate(
            correct,
            baseline,
            candidate,
        ),
    }


def test_valid_evaluation(proposal):
    result = validate_evaluation(
        proposal,
        make_result(proposal),
    )

    assert result["contract_validated"]
    assert result["decision"]["accepted"]


def test_modified_candidate(proposal):
    proposal.candidate_path.write_text(
        "void optimized() { int x = 1; }"
    )

    with pytest.raises(ValueError):
        verify_candidate_identity(proposal)


def test_missing_candidate(proposal):
    proposal.candidate_path.unlink()

    with pytest.raises(ValueError):
        verify_candidate_identity(proposal)


def test_wrong_evaluation_hash(proposal):
    result = make_result(proposal)
    result["candidate_sha256"] = "invalid"

    with pytest.raises(ValueError):
        validate_evaluation(proposal, result)


def test_incomplete_correctness(proposal):
    result = make_result(proposal)
    result["correctness"]["passed"] = 239

    with pytest.raises(ValueError):
        validate_evaluation(proposal, result)


def test_negative_correctness_count(proposal):
    result = make_result(proposal)
    result["correctness"]["failed"] = -1

    with pytest.raises(ValueError):
        validate_evaluation(proposal, result)


def test_incorrect_candidate_rejected(proposal):
    result = validate_evaluation(
        proposal,
        make_result(proposal, correct=False),
    )

    assert not result["decision"]["accepted"]


def test_false_acceptance(proposal):
    result = make_result(proposal, faster=False)
    result["decision"]["accepted"] = True

    with pytest.raises(ValueError):
        validate_evaluation(proposal, result)


def test_fabricated_speedup(proposal):
    result = make_result(proposal)
    result["decision"]["timing"]["speedup"] = 100.0

    with pytest.raises(ValueError):
        validate_evaluation(proposal, result)


def test_missing_timing_samples(proposal):
    result = make_result(proposal)
    result["baseline_samples_s"] = [1.0] * 5

    with pytest.raises(ValueError):
        validate_evaluation(proposal, result)


def test_slow_candidate_rejected(proposal):
    result = validate_evaluation(
        proposal,
        make_result(proposal, faster=False),
    )

    assert not result["decision"]["accepted"]


def test_incorrect_selection(proposal):
    result = make_result(proposal)
    result["decision"]["selected"] = "baseline"

    with pytest.raises(ValueError):
        validate_evaluation(proposal, result)


def test_fabricated_paired_wins(proposal):
    result = make_result(proposal)
    result["decision"]["timing"]["paired_wins"] = 100

    with pytest.raises(ValueError):
        validate_evaluation(proposal, result)


def test_invalid_acceptance_type(proposal):
    result = make_result(proposal)
    result["decision"]["accepted"] = "true"

    with pytest.raises(ValueError):
        validate_evaluation(proposal, result)
