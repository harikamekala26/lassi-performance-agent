from dataclasses import replace

import pytest

from agent.workload import WORKLOADS, get_workload


def test_registered_workloads():
    assert set(WORKLOADS) == {
        "matmul", "transpose", "stencil", "reduction"
    }


@pytest.mark.parametrize("name", list(WORKLOADS))
def test_workload_configuration(name):
    workload = get_workload(name)

    assert workload.name == name
    assert workload.data_type == "int64_t"
    assert workload.repeats == 10
    assert workload.min_improvement == 0.05
    assert workload.benchmark_size in workload.correctness_sizes


def test_unknown_workload():
    with pytest.raises(ValueError):
        get_workload("unknown")


def test_invalid_benchmark_size():
    with pytest.raises(ValueError):
        replace(get_workload("matmul"), benchmark_size=0)


def test_untested_benchmark_size():
    with pytest.raises(ValueError):
        replace(get_workload("matmul"), benchmark_size=513)


def test_invalid_repeats():
    with pytest.raises(ValueError):
        replace(get_workload("matmul"), repeats=2)


def test_invalid_threshold():
    with pytest.raises(ValueError):
        replace(get_workload("matmul"), min_improvement=-0.1)


def test_missing_source_files(tmp_path):
    workload = replace(
        get_workload("matmul"),
        source_dir=tmp_path
    )

    with pytest.raises(FileNotFoundError):
        workload.validate_files()


def test_complete_source_files(tmp_path):
    workload = replace(
        get_workload("matmul"),
        source_dir=tmp_path
    )

    for path in (
        workload.baseline,
        workload.correctness,
        workload.benchmark,
    ):
        path.touch()

    workload.validate_files()
