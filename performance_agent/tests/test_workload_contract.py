from dataclasses import replace
import hashlib

import pytest

from agent.workload import WORKLOADS, get_workload


def test_only_transpose_pipeline_enabled():
    assert {
        name
        for name, workload in WORKLOADS.items()
        if workload.pipeline_supported
    } == {"transpose"}


def test_transpose_baseline_identity():
    workload = get_workload("transpose")

    assert hashlib.sha256(
        workload.baseline.read_bytes()
    ).hexdigest() == workload.baseline_sha256


def test_transpose_extended_coverage():
    workload = get_workload("transpose")

    assert workload.expected_extended_cases == 240
    assert workload.expected_extended_elements == 90869780


def test_transpose_strategies():
    workload = get_workload("transpose")

    assert workload.optimization_strategies == (
        "loop_interchange",
        "loop_tiling",
        "tiled_loop_interchange",
    )


@pytest.mark.parametrize(
    "name, inputs, rank",
    [
        ("transpose", 1, 2),
        ("matmul", 2, 2),
        ("stencil", 1, 2),
        ("reduction", 1, 0),
    ],
)
def test_workload_shape_contract(name, inputs, rank):
    workload = get_workload(name)

    assert workload.input_count == inputs
    assert workload.output_rank == rank
    assert workload.output_elements(7) == 7 ** rank


def test_empty_matrix_output():
    assert get_workload("transpose").output_elements(0) == 0


def test_empty_reduction_output():
    assert get_workload("reduction").output_elements(0) == 1


@pytest.mark.parametrize(
    "name",
    ["matmul", "stencil", "reduction"],
)
def test_unimplemented_workload_fails_closed(name):
    workload = get_workload(name)

    with pytest.raises(ValueError):
        workload.require_pipeline_support()

    with pytest.raises(ValueError):
        _ = workload.expected_extended_cases

    with pytest.raises(ValueError):
        _ = workload.expected_extended_elements


@pytest.mark.parametrize(
    "size",
    [-1, True, 2.5, "7", None],
)
def test_invalid_output_dimension(size):
    with pytest.raises(ValueError):
        get_workload("transpose").output_elements(size)


@pytest.mark.parametrize(
    "changes",
    [
        {"output_rank": -1},
        {"output_rank": True},
        {"input_count": 0},
        {"input_count": True},
        {"pipeline_supported": 1},
        {"baseline_sha256": "invalid"},
        {"baseline_sha256": ""},
        {"correctness_patterns": ()},
        {"correctness_patterns": ("random", "random")},
        {"correctness_patterns": ["random"]},
        {"optimization_strategies": ()},
        {"optimization_strategies": ("",)},
    ],
)
def test_invalid_enabled_contract(changes):
    with pytest.raises(ValueError):
        replace(get_workload("transpose"), **changes)


def test_coverage_is_derived():
    workload = replace(
        get_workload("transpose"),
        correctness_sizes=(0, 1, 2),
        benchmark_size=2,
        seeds=(42,),
        correctness_patterns=("random", "zero"),
        independent_cases=((0, 42, "random"),),
    )

    assert workload.expected_extended_cases == 6
    assert workload.expected_extended_elements == 10
