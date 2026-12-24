
from dataclasses import replace

import pytest

from agent import source_analyzer
from agent import optimization_planner
from agent import deterministic_generator
from agent import optimization_prompt
from agent import generation

from agent.workload import get_workload


def baseline():
    return get_workload(
        "transpose"
    ).baseline.read_bytes().decode("utf-8")


def restricted_workload():
    return replace(
        get_workload("transpose"),
        optimization_strategies=("loop_tiling",),
    )


def test_analyzer_dispatch(monkeypatch):
    monkeypatch.setattr(
        source_analyzer,
        "SOURCE_ANALYZERS",
        {},
    )

    result = source_analyzer.analyze_source(
        "transpose", baseline()
    )

    assert result["status"] == "unsupported_source"


def test_analyzer_respects_registry(monkeypatch):
    monkeypatch.setattr(
        source_analyzer,
        "get_workload",
        lambda name: restricted_workload(),
    )

    result = source_analyzer.analyze_source(
        "transpose", baseline()
    )

    assert result["status"] == "analyzed"

    assert [
        item["strategy"]
        for item in result["optimization_hypotheses"]
    ] == ["loop_tiling"]


def test_planner_dispatch(monkeypatch):
    monkeypatch.setattr(
        optimization_planner,
        "CANDIDATE_PLANNERS",
        {},
    )

    plan = optimization_planner.build_plan(
        "transpose", baseline()
    )

    assert plan["status"] == "unsupported_source"
    assert plan["deterministic_candidates"] == []
    assert plan["llm_attempt_budget"] == 0


def test_planner_respects_registry(monkeypatch):
    for module in (
        source_analyzer,
        optimization_planner,
    ):
        monkeypatch.setattr(
            module,
            "get_workload",
            lambda name: restricted_workload(),
        )

    plan = optimization_planner.build_plan(
        "transpose",
        baseline(),
    )

    candidates = plan["deterministic_candidates"]

    assert len(candidates) == 4

    assert [
        item["id"] for item in candidates
    ] == [
        "tile8-ij",
        "tile16-ij",
        "tile32-ij",
        "tile64-ij",
    ]

    assert plan["candidate_budget"] == {
        "deterministic": 4,
        "llm": 3,
        "maximum_total": 7,
    }

    assert [
        item["strategy"]
        for item in plan["llm_guidance"][
            "optimization_hypotheses"
        ]
    ] == ["loop_tiling"]


def test_renderer_dispatch(monkeypatch, tmp_path):
    config = optimization_planner.build_plan(
        "transpose", baseline()
    )["deterministic_candidates"][0]

    monkeypatch.setattr(
        deterministic_generator,
        "DETERMINISTIC_RENDERERS",
        {},
    )

    output = tmp_path / "generation"

    with pytest.raises(
        ValueError,
        match="Unsupported workload renderer",
    ):
        deterministic_generator.generate_deterministic_candidate(
            "transpose",
            baseline(),
            config,
            output,
        )

    assert not output.exists()


def test_renderer_rejects_disabled_strategy(
    monkeypatch, tmp_path
):
    config = optimization_planner.build_plan(
        "transpose", baseline()
    )["deterministic_candidates"][0]

    monkeypatch.setattr(
        deterministic_generator,
        "get_workload",
        lambda name: restricted_workload(),
    )

    output = tmp_path / "generation"

    with pytest.raises(
        ValueError,
        match="Strategy not enabled",
    ):
        deterministic_generator.generate_deterministic_candidate(
            "transpose",
            baseline(),
            config,
            output,
        )

    assert not output.exists()


@pytest.mark.parametrize(
    "name",
    ["matmul", "stencil", "reduction"],
)
def test_disabled_prompt(name):
    with pytest.raises(ValueError):
        optimization_prompt.build_optimization_prompt(
            name,
            "void baseline() {}",
        )


@pytest.mark.parametrize(
    "name",
    ["matmul", "stencil", "reduction"],
)
def test_disabled_generation(name, tmp_path):
    calls = []

    def provider(prompt):
        calls.append(prompt)
        raise AssertionError("Unexpected inference")

    output = tmp_path / "generation"

    with pytest.raises(ValueError):
        generation.generate_candidate(
            name,
            "void baseline() {}",
            output,
            provider,
            "mock",
        )

    assert calls == []
    assert not output.exists()


def test_missing_prompt_implementation(monkeypatch):
    monkeypatch.setattr(
        optimization_prompt,
        "SUPPORTED_PROMPT_WORKLOADS",
        frozenset(),
    )

    with pytest.raises(
        ValueError,
        match="Unsupported prompt workload",
    ):
        optimization_prompt.build_optimization_prompt(
            "transpose", baseline()
        )


def test_missing_generation_implementation(
    monkeypatch, tmp_path
):
    monkeypatch.setattr(
        generation,
        "SUPPORTED_PROMPT_WORKLOADS",
        frozenset(),
    )

    calls = []
    output = tmp_path / "generation"

    with pytest.raises(
        ValueError,
        match="Unsupported generation workload",
    ):
        generation.generate_candidate(
            "transpose",
            baseline(),
            output,
            lambda prompt: calls.append(prompt),
            "mock",
        )

    assert calls == []
    assert not output.exists()


def test_registry_flag_cannot_enable_wrong_analyzer(
    monkeypatch
):
    fake = replace(
        get_workload("transpose"),
        name="matmul",
    )

    monkeypatch.setattr(
        source_analyzer,
        "get_workload",
        lambda name: fake,
    )

    result = source_analyzer.analyze_source(
        "matmul", baseline()
    )

    assert result["status"] == "unsupported_source"
    assert result["observations"] == []
