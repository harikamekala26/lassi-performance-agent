import json

import pytest

from agent.optimization_planner import build_plan
from agent.workload import get_workload


def baseline_source():

    return get_workload(
        "transpose"
    ).baseline.read_bytes().decode("utf-8")


def make_plan(**kwargs):

    return build_plan(
        "transpose",
        baseline_source(),
        **kwargs,
    )


def test_default_hybrid_plan():

    plan = make_plan()

    assert plan["status"] == "planned"
    assert plan["mode"] == "hybrid"

    assert len(
        plan["deterministic_candidates"]
    ) == 9

    assert plan["llm_attempt_budget"] == 3

    assert plan["candidate_budget"][
        "maximum_total"
    ] == 12


def test_llm_only():

    plan = make_plan(mode="llm-only")

    assert plan["deterministic_candidates"] == []
    assert plan["llm_guidance"] is not None
    assert plan["llm_attempt_budget"] == 3


def test_deterministic_only():

    plan = make_plan(
        mode="deterministic-only"
    )

    assert len(
        plan["deterministic_candidates"]
    ) == 9

    assert plan["llm_guidance"] is None
    assert plan["llm_attempt_budget"] == 0


def test_custom_tile_sizes():

    plan = make_plan(
        tile_sizes=(8, 16)
    )

    assert len(
        plan["deterministic_candidates"]
    ) == 5


def test_unique_candidate_ids():

    plan = make_plan()

    ids = [
        item["id"]
        for item in plan["deterministic_candidates"]
    ]

    assert len(ids) == len(set(ids))


def test_both_loop_orders():

    plan = make_plan()

    ids = {
        item["id"]
        for item in plan["deterministic_candidates"]
    }

    for size in (8, 16, 32, 64):

        assert f"tile{size}-ij" in ids
        assert f"tile{size}-ji" in ids

    assert "interchange-ji" in ids


def test_no_unmeasured_performance():

    plan = make_plan()

    assert plan["performance_measured"] is False
    assert plan["selected_candidate"] is None

    assert all(
        item["requires_measurement"]
        for item in plan["deterministic_candidates"]
    )


def test_no_execution_authorization():

    assert make_plan()[
        "execution_authorized"
    ] is False


def test_no_handwritten_results_disclosed():

    guidance = make_plan()["llm_guidance"]

    assert guidance[
        "handwritten_results_disclosed"
    ] is False

    assert "speedup" not in guidance


def test_target_constraints():

    guidance = make_plan()["llm_guidance"]

    target = guidance["target_constraints"]

    assert target["architecture"] == "aarch64"
    assert target["allow_intrinsics"] is False
    assert target["allow_inline_assembly"] is False


def test_unknown_source():

    plan = build_plan(
        "transpose",
        baseline_source() + "\n// modified",
    )

    assert plan["status"] == "unsupported_source"
    assert plan["deterministic_candidates"] == []
    assert plan["llm_guidance"] is None


def test_unsupported_workload():

    plan = build_plan(
        "matmul",
        "void baseline() {}",
    )

    assert plan["status"] == "unsupported_source"


def test_repeatable_plan():

    assert make_plan() == make_plan()


def test_serialization():

    plan = make_plan()

    assert json.loads(
        json.dumps(plan)
    ) == plan


def test_custom_llm_budget():

    plan = make_plan(
        max_llm_attempts=5
    )

    assert plan["llm_attempt_budget"] == 5


def test_invalid_mode():

    with pytest.raises(ValueError):

        make_plan(mode="unknown")


@pytest.mark.parametrize(
    "budget",
    [0, -1, 11, True, 2.5],
)
def test_invalid_budget(budget):

    with pytest.raises(ValueError):

        make_plan(
            max_llm_attempts=budget
        )


@pytest.mark.parametrize(
    "sizes",
    [
        (),
        [8, 16],
        (0,),
        (-8,),
        (257,),
        (True,),
        (8.5,),
        (8, 8),
        tuple(range(1, 10)),
    ],
)
def test_invalid_tile_sizes(sizes):

    with pytest.raises(ValueError):

        make_plan(tile_sizes=sizes)
