from dataclasses import replace

import pytest

from agent.workload import get_workload
from agent.unified_evaluator import INDEPENDENT_CASES
from agent.correctness_provenance import (
    validate_independent_correctness,
)


def test_independent_coverage_preserved():
    workload = get_workload("transpose")

    assert workload.expected_independent_cases == 13
    assert workload.expected_independent_elements == 4541386


def test_compatibility_alias():
    workload = get_workload("transpose")

    assert tuple(
        (case.size, case.seed, case.pattern)
        for case in INDEPENDENT_CASES
    ) == workload.independent_cases


@pytest.mark.parametrize(
    "cases",
    [
        (),
        [],
        ((-1, 42, "random"),),
        ((True, 42, "random"),),
        ((1, -1, "random"),),
        ((1, True, "random"),),
        ((1, 42, "unknown"),),
        ((1, 42),),
        ((1, 42, "random"), (1, 42, "random")),
    ],
)
def test_invalid_independent_contract(cases):
    with pytest.raises(ValueError):
        replace(
            get_workload("transpose"),
            independent_cases=cases,
        )


@pytest.mark.parametrize(
    "name",
    ["matmul", "stencil", "reduction"],
)
def test_disabled_independent_contract(name):
    workload = get_workload(name)

    with pytest.raises(ValueError):
        _ = workload.expected_independent_cases

    with pytest.raises(ValueError):
        _ = workload.expected_independent_elements


def test_derived_independent_coverage():
    workload = replace(
        get_workload("transpose"),
        independent_cases=(
            (0, 42, "random"),
            (3, 7, "negative"),
        ),
    )

    assert workload.expected_independent_cases == 2
    assert workload.expected_independent_elements == 9


def test_provenance_consumes_registry(monkeypatch):
    from agent import correctness_provenance

    workload = replace(
        get_workload("transpose"),
        independent_cases=((0, 42, "random"),),
    )

    monkeypatch.setattr(
        correctness_provenance,
        "get_workload",
        lambda name: workload,
    )

    digest = "a" * 64

    summary = {
        "planned_cases": 1,
        "completed_cases": 1,
        "passed": 1,
        "failed": 0,
        "elements_checked": 0,
        "mismatches": 0,
        "all_passed": True,
    }

    report = {
        "workload": "transpose",
        "candidate_sha256": digest,
        "independent_cases": [{
            "case": 1,
            "size": 0,
            "seed": 42,
            "pattern": "random",
            "result": {
                "candidate_sha256": digest,
                "matrix_size": 0,
                "status": "completed",
                "container_removed": True,
                "source_integrity_verified": True,
                "timed_out": False,
                "output_limit_exceeded": False,
                "correctness": {
                    "passed": True,
                    "output_correct": True,
                    "input_unchanged": True,
                    "elements_checked": 0,
                    "mismatches": 0,
                },
            },
        }],
        "independent_correctness": summary,
    }

    assert validate_independent_correctness(report) == summary

    report["independent_cases"] = []

    with pytest.raises(ValueError):
        validate_independent_correctness(report)
