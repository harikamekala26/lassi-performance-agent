import hashlib
import json

import pytest

from agent.feedback_builder import (
    build_failure_feedback,
    build_feedback_context,
)


HASH = "a" * 64


def failure(stage, evidence, attempt=1):

    return build_failure_feedback(
        attempt=attempt,
        stage=stage,
        evidence=evidence,
        candidate_sha256=HASH,
    )


def test_generation_failure():

    result = build_failure_feedback(
        attempt=1,
        stage="generation",
        evidence={
            "diagnostic": "Missing code fence"
        },
    )

    assert result["failure_stage"] == "generation"
    assert result["retry_recommended"] is True


def test_duplicate_failure():

    result = failure(
        "duplicate",
        {"previous_candidate_sha256": HASH},
    )

    assert result["accepted"] is False
    assert result["retry_recommended"] is True


def test_preflight_grouping():

    findings = [
        {
            "category": "prohibited_intrinsics",
            "evidence": "_mm256_loadu_si256",
            "line": line,
        }
        for line in (10, 11, 12)
    ]

    result = failure(
        "preflight",
        {"findings": findings},
    )

    evidence = result["evidence"]

    assert evidence["total_findings"] == 3
    assert evidence["unique_findings"] == 1
    assert evidence["findings"][0]["occurrences"] == 3


def test_preflight_truncation():

    findings = [
        {
            "category": "prohibited_intrinsics",
            "evidence": f"intrinsic_{i}",
            "line": i + 1,
        }
        for i in range(20)
    ]

    result = failure(
        "preflight",
        {"findings": findings},
    )

    assert result["evidence"]["unique_findings"] == 20
    assert len(result["evidence"]["findings"]) == 12
    assert result["evidence"]["findings_truncated"] is True


def test_compiler_feedback():

    result = failure(
        "compilation",
        {
            "diagnostic": "error: missing declaration"
        },
    )

    assert "missing declaration" in (
        result["evidence"]["diagnostic"]
    )


def test_diagnostic_truncation():

    result = failure(
        "compilation",
        {"diagnostic": "x" * 5000},
    )

    assert len(
        result["evidence"]["diagnostic"]
    ) == 4000

    assert result["evidence"]["diagnostic_truncated"] is True


def test_correctness_feedback():

    result = failure(
        "correctness",
        {
            "size": 7,
            "mismatches": 12,
            "first_mismatch": {
                "expected": 21,
                "actual": 12,
            },
        },
    )

    assert result["evidence"]["mismatches"] == 12


def test_performance_feedback():

    timing = {
        "baseline_median_s": 0.035,
        "candidate_median_s": 0.034,
        "speedup": 0.035 / 0.034,
        "improvement_pct": 100 * (1 - 0.034 / 0.035),
        "paired_wins": 10,
        "paired_trials": 10,
    }

    result = failure(
        "performance",
        {
            "timing": timing,
            "reason": "Insufficient performance improvement",
        },
    )

    assert result["evidence"]["timing"] == timing

    assert result["evidence"][
        "minimum_improvement_pct"
    ] == 5.0


def test_infrastructure_failure():

    result = failure(
        "infrastructure",
        {"diagnostic": "Docker unavailable"},
    )

    assert result["retry_recommended"] is False
    assert result["candidate_fault_established"] is False
    assert result["requirements"] == []


def test_no_execution_authorization():

    result = failure(
        "compilation",
        {"diagnostic": "Compiler error"},
    )

    assert result["execution_authorized"] is False


def test_source_identity():

    source = "void optimized() {}"

    digest = hashlib.sha256(
        source.encode()
    ).hexdigest()

    result = build_failure_feedback(
        attempt=1,
        stage="compilation",
        evidence={"diagnostic": "Compiler error"},
        candidate_sha256=digest,
        candidate_source=source,
    )

    assert result["candidate_source"] == source


def test_source_identity_mismatch():

    with pytest.raises(ValueError):

        build_failure_feedback(
            attempt=1,
            stage="compilation",
            evidence={"diagnostic": "Compiler error"},
            candidate_sha256=HASH,
            candidate_source="modified source",
        )


def test_feedback_history():

    history = [
        failure(
            "compilation",
            {"diagnostic": f"Error {i}"},
            attempt=i,
        )
        for i in range(1, 6)
    ]

    context = build_feedback_context(
        {"architecture": "aarch64"},
        history,
        max_history=3,
    )

    assert len(context["previous_attempts"]) == 3

    assert context["previous_attempts"][0]["attempt"] == 3

    assert context["total_previous_attempts"] == 5
    assert context["history_truncated"] is True

    assert context["previous_candidate_hashes"] == [HASH]


def test_infrastructure_stops_retry():

    context = build_feedback_context(
        {},
        [
            failure(
                "infrastructure",
                {"diagnostic": "Docker unavailable"},
            )
        ],
    )

    assert context["retry_recommended"] is False


def test_empty_history():

    context = build_feedback_context({}, [])

    assert context["retry_recommended"] is True
    assert context["previous_attempts"] == []


def test_serializable_feedback():

    result = failure(
        "compilation",
        {"diagnostic": "Compiler error"},
    )

    assert json.loads(json.dumps(result)) == result


def test_evidence_not_modified():

    evidence = {
        "first_mismatch": {
            "expected": 1,
            "actual": 2,
        }
    }

    result = failure(
        "correctness",
        evidence,
    )

    result["evidence"]["first_mismatch"]["actual"] = 3

    assert evidence["first_mismatch"]["actual"] == 2


def test_nonchronological_history():

    item = failure(
        "compilation",
        {"diagnostic": "Compiler error"},
    )

    with pytest.raises(ValueError):

        build_feedback_context({}, [item, item])


@pytest.mark.parametrize(
    "stage,evidence",
    [
        ("unknown", {}),
        ("compilation", {}),
        ("compilation", {"diagnostic": ""}),
        ("preflight", {"findings": []}),
        ("correctness", {}),
        ("performance", {"timing": {}}),
        ("duplicate", {"previous_candidate_sha256": "b" * 64}),
    ],
)
def test_invalid_evidence(stage, evidence):

    with pytest.raises(ValueError):

        failure(stage, evidence)


@pytest.mark.parametrize(
    "attempt",
    [0, -1, True, 1.5],
)
def test_invalid_attempt(attempt):

    with pytest.raises(ValueError):

        failure(
            "compilation",
            {"diagnostic": "Compiler error"},
            attempt=attempt,
        )


@pytest.mark.parametrize(
    "budget",
    [0, -1, 11, True],
)
def test_invalid_history_budget(budget):

    with pytest.raises(ValueError):

        build_feedback_context(
            {},
            [],
            max_history=budget,
        )
