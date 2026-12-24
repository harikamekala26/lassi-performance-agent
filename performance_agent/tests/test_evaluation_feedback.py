import hashlib
import json

from copy import deepcopy

import pytest

from agent.generation import GenerationResult
from agent.evaluation_feedback import (
    build_evaluation_feedback,
)
from agent.feedback_builder import (
    build_feedback_context,
)


SOURCE = """
#include <cstdint>
#include <vector>

using Matrix = std::vector<int64_t>;

void optimized(const Matrix& A, Matrix& B, int n) {
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i)
            B[j*n+i] = A[i*n+j];
}
"""


@pytest.fixture
def proposal(tmp_path):

    path = tmp_path / "candidate.cpp"
    path.write_text(SOURCE)

    return GenerationResult(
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


@pytest.fixture
def report(proposal):

    digest = proposal.candidate_sha256

    timing = {
        "baseline_median_s": 0.01,
        "candidate_median_s": 0.02,
        "speedup": 0.5,
        "improvement_pct": -100.0,
        "paired_wins": 0,
        "paired_trials": 10,
        "win_rate": 0.0,
        "improvement_gate_passed": False,
        "consistency_gate_passed": False,
    }

    decision = {
        "accepted": False,
        "selected": "baseline",
        "reason": "Insufficient performance improvement",
        "timing": timing,
    }

    return {
        "experiment": "unified-candidate-evaluation",
        "workload": "transpose",
        "candidate_sha256": digest,
        "status": "rejected_performance",
        "failure_stage": "performance",
        "error": None,
        "accepted": False,
        "confirmation_required": False,
        "selected_for_deployment": "baseline",
        "benchmark_executed": True,
        "registration": {
            "candidate_id": "fixture-ji",
            "origin": "deterministic",
        },
        "preflight": {
            "passed": True,
            "findings": [],
        },
        "authorization": {
            "candidate_sha256": digest,
            "execution_authorized": False,
            "authorization_revoked": True,
            "permanent_allowlist_unchanged": True,
            "source_integrity_verified": True,
        },
        "independent_correctness": {
            "planned_cases": 13,
            "completed_cases": 13,
            "passed": 13,
            "failed": 0,
            "all_passed": True,
            "elements_checked": 4541386,
            "mismatches": 0,
        },
        "independent_cases": [],
        "extended_evaluation": {
            "candidate_sha256": digest,
            "status": "completed",
            "measurement_origin": "synthetic-test",
            "correctness": {
                "passed": 240,
                "failed": 0,
                "elements_checked": 90869780,
            },
            "contract_validated": True,
            "benchmark_executed": True,
            "decision": deepcopy(decision),
        },
        "decision": decision,
    }


def build(proposal, report, attempt=1):

    return build_evaluation_feedback(
        attempt=attempt,
        proposal=proposal,
        report=report,
    )


def test_performance_feedback(proposal, report):

    feedback = build(proposal, report)

    assert feedback["failure_stage"] == "performance"
    assert feedback["accepted"] is False
    assert feedback["retry_recommended"] is True
    assert feedback["execution_authorized"] is False

    assert feedback["candidate_sha256"] == (
        proposal.candidate_sha256
    )

    assert feedback["candidate_source"] == SOURCE

    assert feedback["candidate_origin"] == (
        "deterministic"
    )

    assert feedback["evidence"]["timing"] == (
        report["decision"]["timing"]
    )

    assert feedback["correctness_summary"][
        "independent"
    ]["passed"] == 13

    assert feedback["correctness_summary"][
        "extended"
    ]["passed"] == 240

    assert feedback["measurement_origin"] == (
        "synthetic-test"
    )

    assert feedback["selected_for_deployment"] == (
        "baseline"
    )

    json.dumps(feedback, allow_nan=False)


def test_preflight_feedback(proposal, report):

    report.update({
        "status": "rejected_preflight",
        "failure_stage": "preflight",
        "authorization": None,
        "benchmark_executed": False,
        "independent_correctness": None,
        "extended_evaluation": None,
        "decision": None,
    })

    report["preflight"] = {
        "passed": False,
        "findings": [{
            "category": "prohibited_intrinsics",
            "evidence": "_mm256_loadu_si256",
            "line": 5,
        }],
    }

    feedback = build(proposal, report)

    assert feedback["failure_stage"] == "preflight"
    assert feedback["retry_recommended"] is True
    assert feedback["evidence"]["total_findings"] == 1
    assert feedback["benchmark_executed"] is False


def test_independent_correctness_feedback(
    proposal, report
):

    report.update({
        "status": "rejected_independent_correctness",
        "failure_stage": "independent_correctness",
        "benchmark_executed": False,
        "extended_evaluation": None,
        "decision": None,
    })

    report["independent_correctness"] = {
        "planned_cases": 13,
        "completed_cases": 1,
        "passed": 0,
        "failed": 1,
        "all_passed": False,
        "elements_checked": 9,
        "mismatches": 2,
    }

    report["independent_cases"] = [{
        "size": 3,
        "seed": 42,
        "pattern": "asymmetric",
        "result": {
            "status": "completed",
            "candidate_sha256":
                proposal.candidate_sha256,
            "correctness": {
                "passed": False,
                "output_correct": False,
                "input_unchanged": True,
                "mismatches": 2,
                "elements_checked": 9,
                "first_mismatch": {
                    "index": 1,
                    "expected": 3,
                    "actual": 1,
                },
            },
        },
    }]

    feedback = build(proposal, report)

    assert feedback["failure_stage"] == "correctness"

    assert feedback["evidence"][
        "correctness_stage"
    ] == "independent"

    assert len(
        feedback["evidence"]["failing_cases"]
    ) == 1

    failure = feedback["evidence"]["failing_cases"][0]

    assert failure["size"] == 3
    assert failure["correctness"]["mismatches"] == 2
    assert feedback["benchmark_executed"] is False


def test_extended_correctness_feedback(
    proposal, report
):

    report.update({
        "status": "rejected_extended_correctness",
        "failure_stage": "extended_correctness",
        "benchmark_executed": False,
    })

    extended = report["extended_evaluation"]

    extended["correctness"]["passed"] = 228
    extended["correctness"]["failed"] = 12
    extended["benchmark_executed"] = False

    feedback = build(proposal, report)

    assert feedback["failure_stage"] == "correctness"

    assert feedback["evidence"][
        "correctness_stage"
    ] == "extended"

    assert feedback["evidence"]["summary"][
        "failed"
    ] == 12


@pytest.mark.parametrize(
    "stage",
    [
        "registration",
        "authorization",
        "independent_correctness",
        "extended_evaluation",
        "evaluation_contract",
        "authorization_restoration",
    ],
)
def test_infrastructure_feedback(
    proposal, report, stage
):

    report.update({
        "status": "error",
        "failure_stage": stage,
        "error": "Synthetic infrastructure failure",
        "benchmark_executed": None,
        "authorization": None,
        "extended_evaluation": None,
        "decision": None,
    })

    feedback = build(proposal, report)

    assert feedback["failure_stage"] == (
        "infrastructure"
    )

    assert feedback["retry_recommended"] is False

    assert feedback["candidate_fault_established"] is False

    assert stage in feedback["evidence"]["diagnostic"]


def test_provisional_acceptance(proposal, report):

    report.update({
        "status": "awaiting_confirmation",
        "accepted": True,
        "confirmation_required": True,
        "failure_stage": None,
    })

    assert build(proposal, report) is None


@pytest.mark.parametrize(
    "key,value",
    [
        ("experiment", "unexpected-report"),
        ("candidate_sha256", "b"*64),
        ("workload", "matmul"),
        ("selected_for_deployment", "candidate"),
        ("accepted", True),
        ("confirmation_required", True),
        ("status", "unknown"),
        ("benchmark_executed", False),
    ],
)
def test_invalid_report_fields(
    proposal, report, key, value
):

    report[key] = value

    with pytest.raises(ValueError):
        build(proposal, report)


@pytest.mark.parametrize(
    "key,value",
    [
        ("execution_authorized", True),
        ("authorization_revoked", False),
        ("permanent_allowlist_unchanged", False),
        ("source_integrity_verified", False),
        ("candidate_sha256", "b"*64),
    ],
)
def test_invalid_authorization_receipt(
    proposal, report, key, value
):

    report["authorization"][key] = value

    with pytest.raises(ValueError):
        build(proposal, report)


def test_missing_authorization(proposal, report):

    report["authorization"] = None

    with pytest.raises(ValueError):
        build(proposal, report)


def test_decision_mismatch(proposal, report):

    report["extended_evaluation"]["decision"][
        "reason"
    ] = "Different decision"

    with pytest.raises(ValueError):
        build(proposal, report)


def test_unvalidated_contract(proposal, report):

    report["extended_evaluation"][
        "contract_validated"
    ] = False

    with pytest.raises(ValueError):
        build(proposal, report)


def test_independent_gate_not_passed(
    proposal, report
):

    report["independent_correctness"][
        "all_passed"
    ] = False

    with pytest.raises(ValueError):
        build(proposal, report)


def test_extended_gate_not_passed(
    proposal, report
):

    report["extended_evaluation"]["correctness"][
        "failed"
    ] = 1

    with pytest.raises(ValueError):
        build(proposal, report)


def test_modified_candidate(proposal, report):

    proposal.candidate_path.write_text("modified")

    with pytest.raises(ValueError):
        build(proposal, report)


def test_missing_candidate(proposal, report):

    proposal.candidate_path.unlink()

    with pytest.raises(ValueError):
        build(proposal, report)


@pytest.mark.parametrize(
    "attempt",
    [0, -1, True, "1"],
)
def test_invalid_attempt(
    proposal, report, attempt
):

    with pytest.raises(ValueError):
        build(proposal, report, attempt)


def test_feedback_does_not_mutate_report(
    proposal, report
):

    original = deepcopy(report)

    feedback = build(proposal, report)

    assert report == original

    feedback["evidence"]["timing"]["speedup"] = 99

    assert report == original


def test_feedback_context_integration(
    proposal, report
):

    feedback = build(proposal, report)

    context = build_feedback_context(
        guidance={
            "target": "linux/arm64",
            "hardware_counters_available": False,
        },
        history=[feedback],
    )

    assert context["previous_candidate_hashes"] == [
        proposal.candidate_sha256
    ]

    assert context["total_previous_attempts"] == 1
    assert context["retry_recommended"] is True
    assert context["execution_authorized"] is False

    assert context["previous_attempts"][0][
        "failure_stage"
    ] == "performance"
