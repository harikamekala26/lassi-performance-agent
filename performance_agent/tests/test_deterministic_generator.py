import hashlib
import json

import pytest

from agent.deterministic_generator import (
    render_transpose,
    generate_deterministic_candidate,
)
from agent.optimization_planner import build_plan
from agent.static_preflight import inspect_source
from agent.workload import get_workload


def baseline():

    return get_workload(
        "transpose"
    ).baseline.read_bytes().decode("utf-8")


def configurations():

    return build_plan(
        "transpose",
        baseline(),
        mode="deterministic-only",
    )["deterministic_candidates"]


@pytest.mark.parametrize(
    "index",
    range(9),
)
def test_generated_candidate(index, tmp_path):

    config = configurations()[index]

    result = generate_deterministic_candidate(
        "transpose",
        baseline(),
        config,
        tmp_path / "generation",
    )

    content = result.candidate_path.read_bytes()

    assert hashlib.sha256(
        content
    ).hexdigest() == result.candidate_sha256

    assert result.validated is False

    assert inspect_source(
        content.decode("utf-8")
    )["passed"] is True

    report = json.loads(
        (
            result.candidate_path.parent
            / "generation-report.json"
        ).read_text()
    )

    assert report["configuration"] == config
    assert report["compiled"] is False
    assert report["executed"] is False
    assert report["execution_authorized"] is False
    assert report["performance_measured"] is False


def test_unique_sources():

    sources = [
        render_transpose(config)
        for config in configurations()
    ]

    assert len(sources) == 9
    assert len(set(sources)) == 9


def test_repeatable_generation():

    config = configurations()[0]

    assert render_transpose(config) == (
        render_transpose(config)
    )


def test_interchange_order():

    source = render_transpose(
        configurations()[0]
    )

    assert source.index(
        "for (int j"
    ) < source.index(
        "for (int i"
    )


def test_tiled_bounds():

    for config in configurations()[1:]:

        source = render_transpose(config)

        assert "std::min(ii + tile, n)" in source
        assert "std::min(jj + tile, n)" in source


def test_tiled_loop_orders():

    for config in configurations()[1:]:

        source = render_transpose(config)

        i_loop = source.index("for (int i =")
        j_loop = source.index("for (int j =")

        if config["parameters"]["loop_order"] == "ij":
            assert i_loop < j_loop
        else:
            assert j_loop < i_loop


def test_no_overwrite(tmp_path):

    output = tmp_path / "generation"

    config = configurations()[0]

    generate_deterministic_candidate(
        "transpose",
        baseline(),
        config,
        output,
    )

    original = (
        output / "candidate.cpp"
    ).read_bytes()

    with pytest.raises(FileExistsError):

        generate_deterministic_candidate(
            "transpose",
            baseline(),
            config,
            output,
        )

    assert (
        output / "candidate.cpp"
    ).read_bytes() == original


def test_modified_baseline(tmp_path):

    with pytest.raises(
        ValueError,
        match="Unsupported baseline",
    ):

        generate_deterministic_candidate(
            "transpose",
            baseline() + "\n// modified",
            configurations()[0],
            tmp_path / "generation",
        )


def test_unsupported_workload(tmp_path):

    with pytest.raises(ValueError):

        generate_deterministic_candidate(
            "matmul",
            "void baseline() {}",
            configurations()[0],
            tmp_path / "generation",
        )


@pytest.mark.parametrize(
    "changes",
    [
        {"origin": "llm"},
        {"strategy": "unknown"},
        {"id": "wrong-id"},
        {"parameters": None},
        {"parameters": {"loop_order": "invalid"}},
        {"parameters": {"loop_order": "ij"}},
        {"parameters": {
            "loop_order": "ji",
            "tile_size": 8,
        }},
    ],
)
def test_invalid_interchange_configuration(changes):

    config = configurations()[0]

    config.update(changes)

    with pytest.raises(ValueError):

        render_transpose(config)


@pytest.mark.parametrize(
    "size",
    [0, -1, 257, True, 2.5],
)
def test_invalid_tile_size(size):

    config = configurations()[1]

    config["parameters"]["tile_size"] = size

    with pytest.raises(ValueError):

        render_transpose(config)


def test_strategy_mismatch():

    config = configurations()[1]

    config["strategy"] = "tiled_loop_interchange"

    with pytest.raises(ValueError):

        render_transpose(config)
