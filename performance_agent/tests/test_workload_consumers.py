from dataclasses import replace
from types import SimpleNamespace
import hashlib

import pytest

from agent import source_analyzer
from agent import evaluation_contract
from agent.workload import get_workload


def transpose_source():
    return get_workload(
        "transpose"
    ).baseline.read_bytes().decode("utf-8")


def test_compatibility_alias():
    assert (
        source_analyzer.TRANSPOSE_BASELINE_SHA256
        == get_workload("transpose").baseline_sha256
    )


def test_analyzer_uses_registry_hash(monkeypatch):
    workload = replace(
        get_workload("transpose"),
        baseline_sha256="0" * 64,
    )

    monkeypatch.setattr(
        source_analyzer,
        "get_workload",
        lambda name: workload,
    )

    result = source_analyzer.analyze_source(
        "transpose",
        transpose_source(),
    )

    assert result["status"] == "unsupported_source"
    assert result["observations"] == []


def test_disabled_analyzer_fails_closed(monkeypatch):
    workload = replace(
        get_workload("transpose"),
        pipeline_supported=False,
    )

    monkeypatch.setattr(
        source_analyzer,
        "get_workload",
        lambda name: workload,
    )

    result = source_analyzer.analyze_source(
        "transpose",
        transpose_source(),
    )

    assert result["status"] == "unsupported_source"


@pytest.mark.parametrize(
    "name",
    ["matmul", "stencil", "reduction"],
)
def test_unimplemented_analyzers(name):
    result = source_analyzer.analyze_source(
        name,
        transpose_source(),
    )

    assert result["status"] == "unsupported_source"


def test_analyzer_preserves_transpose_metrics():
    result = source_analyzer.analyze_source(
        "transpose",
        transpose_source(),
    )

    assert result["status"] == "analyzed"
    assert result["input_read_stride_bytes"] == 8
    assert result["output_write_stride_bytes"] == 16384
    assert result["matrix_bytes"] == 33554432
    assert result["measured_performance"] is False


def make_evaluation(tmp_path, passed, failed):
    path = tmp_path / "candidate.cpp"
    path.write_text("void optimized() {}")

    digest = hashlib.sha256(
        path.read_bytes()
    ).hexdigest()

    proposal = SimpleNamespace(
        workload="transpose",
        candidate_path=path,
        candidate_sha256=digest,
    )

    result = {
        "candidate_sha256": digest,
        "correctness": {
            "passed": passed,
            "failed": failed,
        },
        "decision": evaluation_contract.evaluate_candidate(
            False, [], []
        ),
    }

    return proposal, result


def test_evaluation_uses_registry_coverage(
    monkeypatch, tmp_path
):
    workload = replace(
        get_workload("transpose"),
        correctness_sizes=(0, 1, 2),
        benchmark_size=2,
        seeds=(42,),
        correctness_patterns=("random", "zero"),
        independent_cases=((0, 42, "random"),),
    )

    monkeypatch.setattr(
        evaluation_contract,
        "get_workload",
        lambda name: workload,
    )

    proposal, result = make_evaluation(
        tmp_path, 5, 1
    )

    validated = evaluation_contract.validate_evaluation(
        proposal, result
    )

    assert validated["contract_validated"] is True
    assert validated["decision"]["accepted"] is False


def test_incomplete_registry_coverage(
    monkeypatch, tmp_path
):
    workload = replace(
        get_workload("transpose"),
        correctness_sizes=(0, 1, 2),
        benchmark_size=2,
        seeds=(42,),
        correctness_patterns=("random", "zero"),
        independent_cases=((0, 42, "random"),),
    )

    monkeypatch.setattr(
        evaluation_contract,
        "get_workload",
        lambda name: workload,
    )

    proposal, result = make_evaluation(
        tmp_path, 4, 1
    )

    with pytest.raises(
        ValueError,
        match="Incomplete correctness coverage",
    ):
        evaluation_contract.validate_evaluation(
            proposal, result
        )


def test_disabled_evaluation_contract(
    monkeypatch, tmp_path
):
    workload = replace(
        get_workload("transpose"),
        pipeline_supported=False,
    )

    monkeypatch.setattr(
        evaluation_contract,
        "get_workload",
        lambda name: workload,
    )

    proposal, result = make_evaluation(
        tmp_path, 239, 1
    )

    with pytest.raises(
        ValueError,
        match="Unsupported pipeline workload",
    ):
        evaluation_contract.validate_evaluation(
            proposal, result
        )
