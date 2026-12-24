import json

from copy import deepcopy
from pathlib import Path

import pytest

from agent.correctness_provenance import (
    validate_independent_correctness,
)

from agent.unified_evaluator import INDEPENDENT_CASES


ROOT = Path(__file__).resolve().parents[1]

REPORT = Path(__file__).resolve().parent / "fixtures" / "unified-report.json"


@pytest.fixture
def measured_report():

    return json.loads(REPORT.read_text())


def test_actual_correctness_provenance(
    measured_report,
):

    summary = validate_independent_correctness(
        measured_report
    )

    assert summary["planned_cases"] == 13
    assert summary["completed_cases"] == 13
    assert summary["passed"] == 13
    assert summary["failed"] == 0
    assert summary["elements_checked"] == 4541386
    assert summary["mismatches"] == 0
    assert summary["all_passed"] is True


def test_expected_element_count():

    assert sum(
        case.size ** 2
        for case in INDEPENDENT_CASES
    ) == 4541386


def test_duplicate_case(measured_report):

    entries = measured_report["independent_cases"]

    entries[0] = deepcopy(entries[1])

    with pytest.raises(ValueError):

        validate_independent_correctness(
            measured_report
        )


def test_reordered_cases(measured_report):

    entries = measured_report["independent_cases"]

    entries[0], entries[1] = (
        entries[1], entries[0]
    )

    with pytest.raises(ValueError):

        validate_independent_correctness(
            measured_report
        )


def test_missing_case(measured_report):

    measured_report["independent_cases"].pop()

    with pytest.raises(ValueError):

        validate_independent_correctness(
            measured_report
        )


def test_extra_case(measured_report):

    entries = measured_report["independent_cases"]

    entries.append(deepcopy(entries[-1]))

    with pytest.raises(ValueError):

        validate_independent_correctness(
            measured_report
        )


@pytest.mark.parametrize(
    "key,value",
    [
        ("size", 999),
        ("size", False),
        ("seed", 999),
        ("seed", True),
        ("pattern", "invalid"),
    ],
)
def test_case_identity(
    measured_report,
    key,
    value,
):

    measured_report["independent_cases"][0][
        key
    ] = value

    with pytest.raises(ValueError):

        validate_independent_correctness(
            measured_report
        )


@pytest.mark.parametrize(
    "key,value",
    [
        ("candidate_sha256", "a" * 64),
        ("matrix_size", 999),
        ("status", "error"),
        ("container_removed", False),
        ("source_integrity_verified", False),
        ("timed_out", True),
        ("output_limit_exceeded", True),
    ],
)
def test_execution_integrity(
    measured_report,
    key,
    value,
):

    measured_report["independent_cases"][0][
        "result"
    ][key] = value

    with pytest.raises(ValueError):

        validate_independent_correctness(
            measured_report
        )


@pytest.mark.parametrize(
    "key,value",
    [
        ("passed", False),
        ("output_correct", False),
        ("input_unchanged", False),
        ("elements_checked", 1),
        ("elements_checked", False),
        ("mismatches", 1),
        ("mismatches", False),
    ],
)
def test_case_correctness(
    measured_report,
    key,
    value,
):

    measured_report["independent_cases"][0][
        "result"
    ]["correctness"][key] = value

    with pytest.raises(ValueError):

        validate_independent_correctness(
            measured_report
        )


@pytest.mark.parametrize(
    "key,value",
    [
        ("planned_cases", 12),
        ("completed_cases", 12),
        ("passed", 12),
        ("failed", 1),
        ("elements_checked", 0),
        ("mismatches", 1),
        ("all_passed", False),
    ],
)
def test_aggregate_integrity(
    measured_report,
    key,
    value,
):

    measured_report["independent_correctness"][
        key
    ] = value

    with pytest.raises(ValueError):

        validate_independent_correctness(
            measured_report
        )


def test_unsupported_workload(measured_report):

    measured_report["workload"] = "matmul"

    with pytest.raises(ValueError):

        validate_independent_correctness(
            measured_report
        )


def test_report_not_mutated(measured_report):

    original = deepcopy(measured_report)

    summary = validate_independent_correctness(
        measured_report
    )

    assert measured_report == original

    summary["passed"] = 0

    assert measured_report == original
