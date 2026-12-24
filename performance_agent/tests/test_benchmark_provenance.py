import json

from copy import deepcopy
from pathlib import Path

import pytest

from agent.generation import GenerationResult

from agent.benchmark_provenance import (
    validate_benchmark_provenance,
)


ROOT = Path(__file__).resolve().parents[1]

REPORT = Path(__file__).resolve().parent / "fixtures" / "unified-report.json"

SOURCE = ROOT / "workloads" / "transpose"


@pytest.fixture
def measured_evaluation():

    report = json.loads(REPORT.read_text())

    registration = report["registration"]

    proposal = GenerationResult(
        workload=registration["workload"],
        hypothesis=registration["hypothesis"],
        candidate_path=Path(
            registration["candidate_path"]
        ),
        candidate_sha256=registration[
            "candidate_sha256"
        ],
        generation_seconds=registration[
            "generation_seconds"
        ],
        provider=registration["provider"],
        validated=False,
    )

    return proposal, report


def validate(data, expected=None):

    proposal, report = data

    return validate_benchmark_provenance(
        proposal,
        report,
        SOURCE,
        expected=expected,
    )


def test_actual_measured_evaluation(
    measured_evaluation,
):

    fingerprint = validate(measured_evaluation)

    assert fingerprint["workload"] == "transpose"

    assert fingerprint["measurement_origin"] == (
        "actual-docker-execution"
    )

    assert fingerprint["platform"] == "linux/arm64"

    assert fingerprint["target"]["threads"] == 1

    assert set(fingerprint["source_hashes"]) == {
        "baseline.cpp",
        "correctness.cpp",
        "benchmark.cpp",
    }


def test_identical_fingerprint(
    measured_evaluation,
):

    fingerprint = validate(measured_evaluation)

    assert validate(
        measured_evaluation,
        expected=fingerprint,
    ) == fingerprint


@pytest.mark.parametrize(
    "key,value",
    [
        ("experiment", "unknown"),
        ("workload", "matmul"),
        ("candidate_sha256", "a" * 64),
        ("status", "error"),
        ("benchmark_executed", False),
        ("selected_for_deployment", "candidate"),
        ("accepted", True),
        ("confirmation_required", True),
        ("provisional_candidate", {}),
    ],
)
def test_invalid_top_level_fields(
    measured_evaluation,
    key,
    value,
):

    _, report = measured_evaluation

    report[key] = value

    with pytest.raises(ValueError):
        validate(measured_evaluation)


@pytest.mark.parametrize(
    "section,key,value",
    [
        (
            "registration",
            "candidate_sha256",
            "a" * 64,
        ),
        (
            "registration",
            "candidate_path",
            "/invalid/candidate.cpp",
        ),
        (
            "preflight",
            "candidate_sha256",
            "a" * 64,
        ),
        ("preflight", "passed", False),
        (
            "authorization",
            "candidate_sha256",
            "a" * 64,
        ),
        (
            "authorization",
            "candidate_path",
            "/invalid/candidate.cpp",
        ),
        (
            "authorization",
            "candidate_id",
            "different-candidate",
        ),
        ("authorization", "origin", "llm"),
        (
            "authorization",
            "authorization_revoked",
            False,
        ),
        (
            "authorization",
            "permanent_allowlist_unchanged",
            False,
        ),
        (
            "authorization",
            "source_integrity_verified",
            False,
        ),
        (
            "authorization",
            "execution_authorized",
            True,
        ),
        (
            "extended_evaluation",
            "candidate_sha256",
            "a" * 64,
        ),
        (
            "extended_evaluation",
            "status",
            "error",
        ),
        (
            "extended_evaluation",
            "measurement_origin",
            "synthetic-test",
        ),
        (
            "extended_evaluation",
            "contract_validated",
            False,
        ),
        (
            "extended_evaluation",
            "benchmark_executed",
            False,
        ),
    ],
)
def test_invalid_nested_fields(
    measured_evaluation,
    section,
    key,
    value,
):

    _, report = measured_evaluation

    report[section][key] = value

    with pytest.raises(ValueError):
        validate(measured_evaluation)


@pytest.mark.parametrize(
    "key,value",
    [
        ("all_passed", False),
        ("planned_cases", 12),
        ("completed_cases", 12),
        ("passed", 12),
        ("failed", 1),
        ("mismatches", 1),
        ("elements_checked", 0),
    ],
)
def test_independent_summary_integrity(
    measured_evaluation,
    key,
    value,
):

    _, report = measured_evaluation

    report["independent_correctness"][key] = value

    with pytest.raises(ValueError):
        validate(measured_evaluation)


def test_missing_independent_case(
    measured_evaluation,
):

    _, report = measured_evaluation

    report["independent_cases"].pop()

    with pytest.raises(ValueError):
        validate(measured_evaluation)


@pytest.mark.parametrize(
    "key,value",
    [
        ("status", "error"),
        ("candidate_sha256", "a" * 64),
        ("container_removed", False),
        ("source_integrity_verified", False),
        ("timed_out", True),
        ("output_limit_exceeded", True),
    ],
)
def test_independent_execution_integrity(
    measured_evaluation,
    key,
    value,
):

    _, report = measured_evaluation

    result = report["independent_cases"][0]["result"]

    result[key] = value

    with pytest.raises(ValueError):
        validate(measured_evaluation)


@pytest.mark.parametrize(
    "key,value",
    [
        ("passed", False),
        ("output_correct", False),
        ("input_unchanged", False),
        ("mismatches", 1),
        ("elements_checked", -1),
    ],
)
def test_independent_correctness_integrity(
    measured_evaluation,
    key,
    value,
):

    _, report = measured_evaluation

    correctness = (
        report["independent_cases"][0]
        ["result"]["correctness"]
    )

    correctness[key] = value

    with pytest.raises(ValueError):
        validate(measured_evaluation)


@pytest.mark.parametrize(
    "filename",
    [
        "baseline.cpp",
        "correctness.cpp",
        "benchmark.cpp",
        "candidate.cpp",
    ],
)
def test_source_hash_mismatch(
    measured_evaluation,
    filename,
):

    _, report = measured_evaluation

    report["extended_evaluation"][
        "source_hashes"
    ][filename] = "a" * 64

    with pytest.raises(ValueError):
        validate(measured_evaluation)


def test_unexpected_source_manifest(
    measured_evaluation,
):

    _, report = measured_evaluation

    report["extended_evaluation"][
        "source_hashes"
    ]["unexpected.cpp"] = "a" * 64

    with pytest.raises(ValueError):
        validate(measured_evaluation)


@pytest.mark.parametrize(
    "execution_name",
    [
        "correctness_execution",
        "benchmark_execution",
    ],
)
@pytest.mark.parametrize(
    "key,value",
    [
        ("status", "error"),
        ("source_integrity_verified", False),
        ("container_removed", False),
        ("platform", "linux/amd64"),
    ],
)
def test_execution_integrity(
    measured_evaluation,
    execution_name,
    key,
    value,
):

    _, report = measured_evaluation

    report["extended_evaluation"][
        execution_name
    ][key] = value

    with pytest.raises(ValueError):
        validate(measured_evaluation)


def test_nonlocal_docker_rejected(
    measured_evaluation,
):

    _, report = measured_evaluation

    report["extended_evaluation"][
        "benchmark_execution"
    ]["docker_environment"][
        "local_endpoint_verified"
    ] = False

    with pytest.raises(ValueError):
        validate(measured_evaluation)


def test_execution_image_mismatch(
    measured_evaluation,
):

    _, report = measured_evaluation

    report["extended_evaluation"][
        "benchmark_execution"
    ]["image"] = "different-image"

    with pytest.raises(ValueError):
        validate(measured_evaluation)


def test_decision_mismatch(
    measured_evaluation,
):

    _, report = measured_evaluation

    report["decision"]["reason"] = "Modified reason"

    with pytest.raises(ValueError):
        validate(measured_evaluation)


@pytest.mark.parametrize(
    "key,value",
    [
        ("workload", "matmul"),
        ("platform", "linux/amd64"),
        ("image", "different-image"),
        ("measurement_origin", "synthetic-test"),
        ("source_hashes", {}),
        ("target", {}),
        ("docker_environment", {}),
    ],
)
def test_cross_candidate_fingerprint_mismatch(
    measured_evaluation,
    key,
    value,
):

    fingerprint = validate(measured_evaluation)

    fingerprint[key] = value

    with pytest.raises(ValueError):
        validate(
            measured_evaluation,
            expected=fingerprint,
        )


def test_report_not_mutated(
    measured_evaluation,
):

    _, report = measured_evaluation

    original = deepcopy(report)

    fingerprint = validate(measured_evaluation)

    assert report == original

    fingerprint["target"]["threads"] = 99

    assert report == original



def test_disabled_provenance_contract(
    monkeypatch, measured_evaluation
):
    from dataclasses import replace
    from agent import benchmark_provenance
    from agent.workload import get_workload

    workload = replace(
        get_workload("transpose"),
        pipeline_supported=False,
    )

    monkeypatch.setattr(
        benchmark_provenance,
        "get_workload",
        lambda name: workload,
    )

    with pytest.raises(ValueError):
        validate(measured_evaluation)


def test_provenance_consumes_registry_coverage(
    monkeypatch, measured_evaluation
):
    from dataclasses import replace
    from agent import benchmark_provenance
    from agent.workload import get_workload

    workload = replace(
        get_workload("transpose"),
        independent_cases=((0, 42, "random"),),
    )

    monkeypatch.setattr(
        benchmark_provenance,
        "get_workload",
        lambda name: workload,
    )

    with pytest.raises(
        ValueError,
        match="Independent correctness gate failed",
    ):
        validate(measured_evaluation)


def test_registry_migration_preserves_fingerprint(
    measured_evaluation
):
    from agent.workload import get_workload

    workload = get_workload("transpose")
    _, report = measured_evaluation

    original = deepcopy(report)

    fingerprint = validate(measured_evaluation)

    assert fingerprint["workload"] == workload.name

    assert report["independent_correctness"]["passed"] == (
        workload.expected_independent_cases
    )

    assert report["independent_correctness"]["elements_checked"] == (
        workload.expected_independent_elements
    )

    assert report == original
