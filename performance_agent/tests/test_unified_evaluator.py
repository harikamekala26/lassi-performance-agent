import hashlib
import json

from dataclasses import replace

import pytest

from agent import unified_evaluator as ue
from agent import real_evaluator, oracle_executor
from agent.candidate_registry import CandidateRegistry
from agent.generation import GenerationResult
from agent.scoped_authorization import approval_phrase
from agent.transpose_oracle import TestCase as OracleCase


VALID_SOURCE = """
#include <cstdint>
#include <vector>

using Matrix = std::vector<int64_t>;

void optimized(const Matrix& A, Matrix& B, int n) {
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i)
            B[j*n+i] = A[i*n+j];
}
"""


def policies():
    return (
        set(real_evaluator.trusted_candidate_hashes()),
        set(oracle_executor.trusted_candidate_hashes()),
    )


@pytest.fixture
def candidate(tmp_path):
    path = tmp_path / "candidate.cpp"
    path.write_text(VALID_SOURCE)

    proposal = GenerationResult(
        workload="transpose",
        hypothesis="Loop interchange",
        candidate_path=path,
        candidate_sha256=hashlib.sha256(
            path.read_bytes()
        ).hexdigest(),
        generation_seconds=0.0,
        provider="test-fixture",
        validated=False,
    )

    registry = CandidateRegistry("transpose")

    registry.register(
        proposal,
        "test-candidate",
        "deterministic",
    )

    return registry, proposal


@pytest.fixture
def backend(candidate, monkeypatch):
    registry, proposal = candidate

    state = {
        "oracle_calls": 0,
        "evaluator_calls": 0,
        "contract_calls": 0,
        "oracle_overrides": {},
        "oracle_exception": None,
        "extended_failed": 0,
        "accepted": True,
        "evaluator_exception": None,
        "contract_exception": None,
    }

    # Small synthetic cases for unit tests only.
    from dataclasses import replace
    from agent.workload import get_workload

    workload = replace(
        get_workload("transpose"),
        independent_cases=(
            (0, 42, "random"),
            (3, 42, "asymmetric"),
            (7, 7, "negative"),
        ),
    )

    monkeypatch.setattr(
        ue,
        "get_workload",
        lambda name: workload,
    )

    def fake_oracle(path, values, n, output):
        state["oracle_calls"] += 1

        assert proposal.candidate_sha256 in (
            oracle_executor.trusted_candidate_hashes()
        )

        if state["oracle_exception"]:
            raise state["oracle_exception"]

        result = {
            "status": "completed",
            "candidate_sha256":
                proposal.candidate_sha256,
            "container_removed": True,
            "source_integrity_verified": True,
            "timed_out": False,
            "output_limit_exceeded": False,
            "correctness": {
                "passed": True,
                "output_correct": True,
                "input_unchanged": True,
                "mismatches": 0,
                "elements_checked": n*n,
            },
        }

        overrides = state["oracle_overrides"]

        for key, value in overrides.items():
            if key == "correctness":
                result[key].update(value)
            else:
                result[key] = value

        return result

    def fake_evaluator(current):
        state["evaluator_calls"] += 1

        assert current == proposal

        assert proposal.candidate_sha256 in (
            real_evaluator.trusted_candidate_hashes()
        )

        if state["evaluator_exception"]:
            raise state["evaluator_exception"]

        failed = state["extended_failed"]

        return {
            "status": "completed",
            "candidate_sha256":
                proposal.candidate_sha256,
            "correctness": {
                "passed": 240-failed,
                "failed": failed,
                "total": 240,
            },
            "benchmark_executed": failed == 0,
            "decision": {
                "accepted": (
                    state["accepted"] and failed == 0
                ),
            },
        }

    def fake_contract(current, evaluation):
        state["contract_calls"] += 1

        if state["contract_exception"]:
            raise state["contract_exception"]

        return {
            "decision": evaluation["decision"],
        }

    monkeypatch.setattr(
        oracle_executor,
        "execute_oracle",
        fake_oracle,
    )

    monkeypatch.setattr(
        real_evaluator,
        "evaluate_proposal",
        fake_evaluator,
    )

    monkeypatch.setattr(
        ue,
        "validate_evaluation",
        fake_contract,
    )

    return state


def run_candidate(
    candidate,
    tmp_path,
    approval=None,
):
    registry, proposal = candidate

    original = policies()

    if approval is None:
        approval = approval_phrase(
            proposal.candidate_sha256
        )

    output = tmp_path / "unified-run"

    result = ue.evaluate_registered_candidate(
        registry,
        proposal,
        approval,
        output,
    )

    assert policies() == original

    assert result["selected_for_deployment"] == (
        "baseline"
    )

    assert result["new_inference_executed"] is False

    with (output / "unified-report.json").open() as f:
        saved = json.load(f)

    assert saved == result

    return result


def test_successful_provisional_acceptance(
    candidate, backend, tmp_path
):
    result = run_candidate(candidate, tmp_path)

    assert result["status"] == "awaiting_confirmation"
    assert result["accepted"] is True
    assert result["confirmation_required"] is True

    assert result["provisional_candidate"][
        "candidate_sha256"
    ] == candidate[1].candidate_sha256

    assert backend["oracle_calls"] == 3
    assert backend["evaluator_calls"] == 1
    assert backend["contract_calls"] == 1

    summary = result["independent_correctness"]

    assert summary["all_passed"] is True
    assert summary["passed"] == 3
    assert summary["elements_checked"] == 58

    assert result["benchmark_executed"] is True

    receipt = result["authorization"]

    assert receipt["authorization_revoked"] is True
    assert receipt["execution_authorized"] is False
    assert receipt["source_integrity_verified"] is True
    assert receipt["permanent_allowlist_unchanged"] is True


@pytest.mark.parametrize(
    "approval",
    ["", "APPROVE", "INVALID"],
)
def test_invalid_approval(
    candidate, backend, tmp_path, approval
):
    result = run_candidate(
        candidate, tmp_path, approval
    )

    assert result["status"] == "error"
    assert result["failure_stage"] == "authorization"
    assert result["accepted"] is False
    assert backend["oracle_calls"] == 0
    assert backend["evaluator_calls"] == 0


def test_unregistered_candidate(
    candidate, backend, tmp_path
):
    _, proposal = candidate

    result = run_candidate(
        (CandidateRegistry("transpose"), proposal),
        tmp_path,
    )

    assert result["status"] == "error"
    assert result["failure_stage"] == "registration"
    assert backend["oracle_calls"] == 0


def test_modified_candidate(
    candidate, backend, tmp_path
):
    _, proposal = candidate

    proposal.candidate_path.write_text("modified")

    result = run_candidate(candidate, tmp_path)

    assert result["status"] == "error"
    assert result["failure_stage"] == "registration"
    assert backend["oracle_calls"] == 0


def test_preflight_rejection(
    candidate, backend, tmp_path
):
    _, proposal = candidate

    path = tmp_path / "rejected.cpp"

    path.write_text(
        VALID_SOURCE + "\nint main() { return 0; }\n"
    )

    rejected = replace(
        proposal,
        candidate_path=path,
        candidate_sha256=hashlib.sha256(
            path.read_bytes()
        ).hexdigest(),
    )

    registry = CandidateRegistry("transpose")

    registry.register(
        rejected, "rejected", "llm"
    )

    result = run_candidate(
        (registry, rejected), tmp_path
    )

    assert result["status"] == "rejected_preflight"
    assert result["authorization"] is None
    assert result["benchmark_executed"] is False
    assert backend["oracle_calls"] == 0
    assert backend["evaluator_calls"] == 0


@pytest.mark.parametrize(
    "overrides",
    [
        {"passed": False},
        {"output_correct": False},
        {"input_unchanged": False},
        {"mismatches": 1},
        {"elements_checked": 999},
    ],
)
def test_independent_correctness_rejection(
    candidate, backend, tmp_path, overrides
):
    backend["oracle_overrides"] = {
        "correctness": overrides,
    }

    result = run_candidate(candidate, tmp_path)

    assert result["status"] == (
        "rejected_independent_correctness"
    )

    assert result["accepted"] is False
    assert result["benchmark_executed"] is False

    assert backend["oracle_calls"] == 1
    assert backend["evaluator_calls"] == 0
    assert backend["contract_calls"] == 0

    assert result["authorization"][
        "authorization_revoked"
    ] is True


@pytest.mark.parametrize(
    "overrides",
    [
        {"status": "error",
         "error": "Synthetic compiler failure"},
        {"candidate_sha256": "b"*64},
        {"container_removed": False},
        {"source_integrity_verified": False},
        {"timed_out": True},
        {"output_limit_exceeded": True},
    ],
)
def test_oracle_execution_failure(
    candidate, backend, tmp_path, overrides
):
    backend["oracle_overrides"] = overrides

    result = run_candidate(candidate, tmp_path)

    assert result["status"] == "error"

    assert result["failure_stage"] == (
        "independent_correctness"
    )

    assert backend["oracle_calls"] == 1
    assert backend["evaluator_calls"] == 0
    assert result["accepted"] is False

    assert result["authorization"][
        "authorization_revoked"
    ] is True


def test_oracle_exception(
    candidate, backend, tmp_path
):
    backend["oracle_exception"] = RuntimeError(
        "Synthetic oracle exception"
    )

    result = run_candidate(candidate, tmp_path)

    assert result["status"] == "error"
    assert backend["evaluator_calls"] == 0

    assert result["authorization"][
        "authorization_revoked"
    ] is True


def test_extended_correctness_rejection(
    candidate, backend, tmp_path
):
    backend["extended_failed"] = 12

    result = run_candidate(candidate, tmp_path)

    assert result["status"] == (
        "rejected_extended_correctness"
    )

    assert result["benchmark_executed"] is False
    assert result["accepted"] is False
    assert result["confirmation_required"] is False


def test_performance_rejection(
    candidate, backend, tmp_path
):
    backend["accepted"] = False

    result = run_candidate(candidate, tmp_path)

    assert result["status"] == "rejected_performance"
    assert result["benchmark_executed"] is True
    assert result["accepted"] is False
    assert result["provisional_candidate"] is None


def test_extended_evaluator_exception(
    candidate, backend, tmp_path
):
    backend["evaluator_exception"] = RuntimeError(
        "Synthetic evaluator failure"
    )

    result = run_candidate(candidate, tmp_path)

    assert result["status"] == "error"

    assert result["failure_stage"] == (
        "extended_evaluation"
    )

    assert result["benchmark_executed"] is None
    assert result["accepted"] is False

    assert result["authorization"][
        "authorization_revoked"
    ] is True


def test_contract_rejection(
    candidate, backend, tmp_path
):
    backend["contract_exception"] = ValueError(
        "Synthetic contract violation"
    )

    result = run_candidate(candidate, tmp_path)

    assert result["status"] == "error"

    assert result["failure_stage"] == (
        "evaluation_contract"
    )

    assert result["accepted"] is False
    assert result["provisional_candidate"] is None

    assert result["authorization"][
        "authorization_revoked"
    ] is True


def test_existing_output_rejected(
    candidate, backend, tmp_path
):
    registry, proposal = candidate

    output = tmp_path / "existing"
    output.mkdir()

    with pytest.raises(FileExistsError):
        ue.evaluate_registered_candidate(
            registry,
            proposal,
            approval_phrase(
                proposal.candidate_sha256
            ),
            output,
        )

    assert backend["oracle_calls"] == 0
    assert backend["evaluator_calls"] == 0


@pytest.mark.parametrize(
    "overrides, expected_status",
    [
        ({}, "rejected_compilation"),
        ({"candidate_fault_established": False}, "error"),
        ({"compilation_failed": False}, "error"),
        ({"source_integrity_verified": False}, "error"),
        ({"container_removed": False}, "error"),
        ({"timed_out": True}, "error"),
        ({"output_limit_exceeded": True}, "error"),
        ({"exit_code": 21}, "error"),
        ({"stdout_bytes": 100}, "error"),
        ({"diagnostic": ""}, "error"),
        ({"candidate_sha256": "0" * 64}, "error"),
        ({"benchmark_executed": True}, "error"),
    ],
)
def test_verified_compilation_recovery(
    candidate, backend, tmp_path,
    overrides, expected_status,
):
    from agent.evaluation_feedback import (
        build_evaluation_feedback,
    )
    from agent import real_evaluator, oracle_executor

    registry, proposal = candidate

    original_functions = (
        real_evaluator.trusted_candidate_hashes,
        oracle_executor.trusted_candidate_hashes,
    )

    evidence = {
        "status": "rejected_compilation",
        "candidate_sha256": proposal.candidate_sha256,
        "candidate_fault_established": True,
        "compilation_failed": True,
        "container_removed": True,
        "source_integrity_verified": True,
        "timed_out": False,
        "output_limit_exceeded": False,
        "exit_code": 20,
        "stdout_bytes": 0,
        "benchmark_executed": False,
        "diagnostic": (
            "/src/candidate.cpp:25:15: error: "
            "tile_size_i was not declared in this scope"
        ),
    }

    evidence.update(overrides)
    backend["oracle_overrides"] = evidence

    result = run_candidate(candidate, tmp_path)

    assert result["status"] == expected_status, result
    assert result["accepted"] is False
    assert result["selected_for_deployment"] == "baseline"
    assert backend["evaluator_calls"] == 0

    assert (
        real_evaluator.trusted_candidate_hashes
        is original_functions[0]
    )
    assert (
        oracle_executor.trusted_candidate_hashes
        is original_functions[1]
    )

    if expected_status == "rejected_compilation":
        assert result["benchmark_executed"] is False
        assert result["confirmation_required"] is False

        receipt = result["authorization"]
        assert receipt["authorization_revoked"] is True
        assert receipt["execution_authorized"] is False
        assert receipt["source_integrity_verified"] is True

        feedback = build_evaluation_feedback(
            1, proposal, result
        )

        assert feedback["retry_recommended"] is True
        assert "tile_size_i" in str(feedback)
