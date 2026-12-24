import pytest

from agent.source_analyzer import analyze_source
from agent.workload import get_workload


def baseline_source():

    return get_workload(
        "transpose"
    ).baseline.read_bytes().decode("utf-8")


def test_verified_baseline():

    result = analyze_source(
        "transpose",
        baseline_source(),
    )

    assert result["status"] == "analyzed"


def test_memory_strides():

    result = analyze_source(
        "transpose",
        baseline_source(),
    )

    assert result["input_read_stride_bytes"] == 8

    assert result["output_write_stride_bytes"] == 16384


def test_matrix_footprint():

    result = analyze_source(
        "transpose",
        baseline_source(),
    )

    assert result["matrix_bytes"] == 33554432

    assert result[
        "minimum_logical_data_bytes"
    ] == 67108864


def test_custom_dimension():

    result = analyze_source(
        "transpose",
        baseline_source(),
        dimension=7,
    )

    assert result["output_write_stride_bytes"] == 56

    assert result["matrix_bytes"] == 392


def test_zero_dimension():

    result = analyze_source(
        "transpose",
        baseline_source(),
        dimension=0,
    )

    assert result["matrix_bytes"] == 0


def test_unknown_source_not_analyzed():

    result = analyze_source(
        "transpose",
        baseline_source() + "\n// modified",
    )

    assert result["status"] == "unsupported_source"

    assert result["observations"] == []


def test_unsupported_workload_source():

    result = analyze_source(
        "matmul",
        "void baseline() {}",
    )

    assert result["status"] == "unsupported_source"


def test_no_unmeasured_claims():

    result = analyze_source(
        "transpose",
        baseline_source(),
    )

    assert result["measured_performance"] is False

    assert result[
        "hardware_counters_available"
    ] is False

    assert all(
        item["requires_measurement"]
        for item in result["optimization_hypotheses"]
    )


@pytest.mark.parametrize(
    "dimension",
    [-1, True, 2.5, "2048"],
)
def test_invalid_dimension(dimension):

    with pytest.raises(ValueError):

        analyze_source(
            "transpose",
            baseline_source(),
            dimension=dimension,
        )


@pytest.mark.parametrize(
    "source",
    ["", "   ", None, 123],
)
def test_invalid_source(source):

    with pytest.raises(ValueError):

        analyze_source(
            "transpose",
            source,
        )
