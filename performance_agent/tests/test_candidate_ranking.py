import hashlib

from copy import deepcopy

import pytest

from agent.candidate_ranking import rank_candidates


def make_report(
    candidate_id="candidate-a",
    origin="deterministic",
    baseline=0.04,
    candidate=0.02,
    wins=10,
):

    digest = hashlib.sha256(
        candidate_id.encode()
    ).hexdigest()

    timing = {
        "baseline_median_s": baseline,
        "candidate_median_s": candidate,
        "speedup": baseline / candidate,
        "improvement_pct": (
            1 - candidate / baseline
        ) * 100,
        "paired_wins": wins,
        "paired_trials": 10,
        "win_rate": wins / 10,
        "improvement_gate_passed": True,
        "consistency_gate_passed": True,
    }

    decision = {
        "accepted": True,
        "selected": "candidate",
        "reason": "Performance criteria satisfied",
        "timing": timing,
    }

    return {
        "experiment": "unified-candidate-evaluation",
        "workload": "transpose",
        "candidate_sha256": digest,
        "status": "awaiting_confirmation",
        "accepted": True,
        "confirmation_required": True,
        "selected_for_deployment": "baseline",
        "benchmark_executed": True,
        "registration": {
            "candidate_id": candidate_id,
            "candidate_sha256": digest,
            "origin": origin,
        },
        "preflight": {
            "passed": True,
            "candidate_sha256": digest,
        },
        "independent_correctness": {
            "planned_cases": 13,
            "completed_cases": 13,
            "passed": 13,
            "failed": 0,
            "mismatches": 0,
            "elements_checked": 4541386,
            "all_passed": True,
        },
        "extended_evaluation": {
            "candidate_sha256": digest,
            "contract_validated": True,
            "benchmark_executed": True,
            "measurement_origin": "synthetic-test",
            "correctness": {
                "passed": 240,
                "failed": 0,
                "elements_checked": 90869780,
            },
            "decision": deepcopy(decision),
        },
        "authorization": {
            "candidate_sha256": digest,
            "execution_authorized": False,
            "authorization_revoked": True,
            "permanent_allowlist_unchanged": True,
            "source_integrity_verified": True,
        },
        "decision": decision,
        "provisional_candidate": {
            "candidate_id": candidate_id,
            "candidate_sha256": digest,
            "origin": origin,
            "candidate_path": (
                f"synthetic/{candidate_id}/candidate.cpp"
            ),
        },
    }


def make_rejected(candidate_id, status):

    report = make_report(candidate_id)

    report.update({
        "status": status,
        "accepted": False,
        "confirmation_required": False,
        "provisional_candidate": None,
    })

    return report


def test_empty_ranking():

    result = rank_candidates([])

    assert result["evaluated_candidates"] == 0
    assert result["eligible_candidates"] == 0
    assert result["provisional_winner"] is None
    assert result["confirmation_required"] is False
    assert result["confirmed"] is False
    assert result["selected_for_deployment"] == "baseline"


def test_single_eligible_candidate():

    report = make_report()

    result = rank_candidates([report])

    assert result["eligible_candidates"] == 1
    assert result["excluded_candidates"] == 0

    winner = result["provisional_winner"]

    assert winner["candidate_id"] == "candidate-a"
    assert winner["timing"]["speedup"] == 2.0
    assert winner["rank"] == 1

    assert result["confirmation_required"] is True
    assert result["confirmed"] is False
    assert result["execution_authorized"] is False
    assert result["selected_for_deployment"] == "baseline"


def test_mixed_origin_ranking():

    deterministic = make_report(
        "deterministic-a",
        origin="deterministic",
        candidate=0.02,
    )

    llm = make_report(
        "llm-a",
        origin="llm",
        candidate=0.01,
    )

    result = rank_candidates([
        deterministic,
        llm,
    ])

    assert result["eligible_candidates"] == 2

    assert result["ranking"][0]["origin"] == "llm"
    assert result["ranking"][0]["timing"]["speedup"] == 4.0

    assert result["ranking"][1]["origin"] == "deterministic"

    assert result["provisional_winner"]["candidate_id"] == (
        "llm-a"
    )


def test_deterministic_candidate_can_win():

    deterministic = make_report(
        "deterministic-a",
        candidate=0.01,
    )

    llm = make_report(
        "llm-a",
        origin="llm",
        candidate=0.02,
    )

    result = rank_candidates([llm, deterministic])

    assert result["provisional_winner"]["origin"] == (
        "deterministic"
    )


def test_speedup_is_primary_criterion():

    faster = make_report(
        "faster",
        candidate=0.01,
        wins=8,
    )

    slower = make_report(
        "slower",
        candidate=0.02,
        wins=10,
    )

    result = rank_candidates([slower, faster])

    assert result["provisional_winner"]["candidate_id"] == (
        "faster"
    )


def test_win_rate_tiebreaker():

    first = make_report("first", wins=8)
    second = make_report("second", wins=10)

    result = rank_candidates([first, second])

    assert result["provisional_winner"]["candidate_id"] == (
        "second"
    )


def test_hash_tiebreaker():

    first = make_report("first")
    second = make_report("second")

    result_a = rank_candidates([first, second])
    result_b = rank_candidates([second, first])

    expected = min(
        first["candidate_sha256"],
        second["candidate_sha256"],
    )

    assert result_a["provisional_winner"][
        "candidate_sha256"
    ] == expected

    assert result_a["ranking"] == result_b["ranking"]


@pytest.mark.parametrize(
    "status",
    [
        "rejected_preflight",
        "rejected_independent_correctness",
        "rejected_extended_correctness",
        "rejected_performance",
        "error",
    ],
)
def test_rejected_candidate_excluded(status):

    report = make_rejected("rejected", status)

    result = rank_candidates([report])

    assert result["eligible_candidates"] == 0
    assert result["excluded_candidates"] == 1
    assert result["provisional_winner"] is None
    assert result["selected_for_deployment"] == "baseline"


def test_mixed_accepted_and_rejected():

    reports = [
        make_report("accepted-a"),
        make_report(
            "accepted-b",
            origin="llm",
            candidate=0.01,
        ),
        make_rejected(
            "rejected-a",
            "rejected_performance",
        ),
        make_rejected(
            "rejected-b",
            "rejected_preflight",
        ),
    ]

    result = rank_candidates(reports)

    assert result["evaluated_candidates"] == 4
    assert result["eligible_candidates"] == 2
    assert result["excluded_candidates"] == 2

    assert result["provisional_winner"]["candidate_id"] == (
        "accepted-b"
    )


def test_duplicate_candidate_rejected():

    report = make_report()

    with pytest.raises(ValueError):
        rank_candidates([report, deepcopy(report)])


@pytest.mark.parametrize(
    "key,value",
    [
        ("experiment", "invalid"),
        ("accepted", False),
        ("confirmation_required", False),
        ("selected_for_deployment", "candidate"),
        ("benchmark_executed", False),
    ],
)
def test_invalid_top_level_fields(key, value):

    report = make_report()
    report[key] = value

    with pytest.raises(ValueError):
        rank_candidates([report])


@pytest.mark.parametrize(
    "section,key,value",
    [
        ("registration", "origin", "unknown"),
        ("registration", "candidate_id", ""),
        ("registration", "candidate_sha256", "b"*64),
        ("preflight", "passed", False),
        ("preflight", "candidate_sha256", "b"*64),
        ("independent_correctness", "all_passed", False),
        ("independent_correctness", "passed", 12),
        ("independent_correctness", "failed", 1),
        ("independent_correctness", "mismatches", 1),
        ("independent_correctness", "elements_checked", 0),
        ("extended_evaluation", "contract_validated", False),
        ("extended_evaluation", "benchmark_executed", False),
        ("extended_evaluation", "candidate_sha256", "b"*64),
        ("authorization", "execution_authorized", True),
        ("authorization", "authorization_revoked", False),
        ("authorization", "permanent_allowlist_unchanged", False),
        ("authorization", "source_integrity_verified", False),
        ("authorization", "candidate_sha256", "b"*64),
        ("provisional_candidate", "candidate_id", "wrong"),
        ("provisional_candidate", "origin", "wrong"),
        ("provisional_candidate", "candidate_sha256", "b"*64),
    ],
)
def test_invalid_nested_fields(section, key, value):

    report = make_report()
    report[section][key] = value

    with pytest.raises(ValueError):
        rank_candidates([report])


@pytest.mark.parametrize(
    "key,value",
    [
        ("passed", 239),
        ("failed", 1),
        ("elements_checked", 0),
    ],
)
def test_extended_correctness_gate(key, value):

    report = make_report()

    report["extended_evaluation"]["correctness"][key] = (
        value
    )

    with pytest.raises(ValueError):
        rank_candidates([report])


@pytest.mark.parametrize(
    "key,value",
    [
        ("baseline_median_s", 0),
        ("candidate_median_s", -1),
        ("speedup", 99),
        ("speedup", float("inf")),
        ("improvement_pct", 99),
        ("win_rate", 0.1),
        ("paired_wins", 11),
        ("paired_trials", 9),
        ("paired_trials", True),
        ("improvement_gate_passed", False),
        ("consistency_gate_passed", False),
    ],
)
def test_invalid_timing(key, value):

    report = make_report()

    report["decision"]["timing"][key] = value

    report["extended_evaluation"]["decision"] = (
        deepcopy(report["decision"])
    )

    with pytest.raises(ValueError):
        rank_candidates([report])


def test_insufficient_performance_improvement():

    report = make_report(
        baseline=0.04,
        candidate=0.039,
    )

    with pytest.raises(ValueError):
        rank_candidates([report])


def test_insufficient_paired_wins():

    report = make_report(wins=7)

    with pytest.raises(ValueError):
        rank_candidates([report])


def test_inconsistent_decision():

    report = make_report()

    report["extended_evaluation"]["decision"][
        "reason"
    ] = "Different decision"

    with pytest.raises(ValueError):
        rank_candidates([report])


def test_inconsistent_rejection():

    report = make_rejected(
        "rejected",
        "rejected_performance",
    )

    report["accepted"] = True

    with pytest.raises(ValueError):
        rank_candidates([report])


def test_ranking_does_not_mutate_reports():

    reports = [
        make_report("first"),
        make_report("second"),
    ]

    original = deepcopy(reports)

    result = rank_candidates(reports)

    assert reports == original

    result["ranking"][0]["timing"]["speedup"] = 99

    assert reports == original


def test_provisional_winner_is_independent_copy():

    result = rank_candidates([make_report()])

    result["provisional_winner"]["timing"]["speedup"] = 99

    assert result["ranking"][0]["timing"]["speedup"] == 2.0


@pytest.mark.parametrize(
    "reports",
    [None, {}, "invalid", [None]],
)
def test_invalid_report_collection(reports):

    with pytest.raises(ValueError):
        rank_candidates(reports)



@pytest.mark.parametrize(
    "name",
    ["matmul", "stencil", "reduction", "unknown", None],
)
def test_unsupported_ranking_workload(name):
    report = make_report()
    report["workload"] = name

    with pytest.raises(ValueError):
        rank_candidates([report])


def test_missing_ranking_workload():
    report = make_report()
    del report["workload"]

    with pytest.raises(ValueError):
        rank_candidates([report])


def test_cross_workload_ranking_rejected():
    first = make_report("first")
    second = make_report("second")

    second["workload"] = "matmul"

    with pytest.raises(ValueError):
        rank_candidates([first, second])


def test_disabled_ranking_contract(monkeypatch):
    from dataclasses import replace
    from agent import candidate_ranking
    from agent.workload import get_workload

    workload = replace(
        get_workload("transpose"),
        pipeline_supported=False,
    )

    monkeypatch.setattr(
        candidate_ranking,
        "get_workload",
        lambda name: workload,
    )

    with pytest.raises(ValueError):
        rank_candidates([make_report()])


def test_ranking_consumes_registry_coverage(monkeypatch):
    from dataclasses import replace
    from agent import candidate_ranking
    from agent.workload import get_workload

    workload = replace(
        get_workload("transpose"),
        independent_cases=(
            (0, 42, "random"),
            (3, 42, "random"),
        ),
        correctness_sizes=(0, 1, 2),
        benchmark_size=2,
        seeds=(42,),
        correctness_patterns=("random", "zero"),
    )

    monkeypatch.setattr(
        candidate_ranking,
        "get_workload",
        lambda name: workload,
    )

    report = make_report()

    report["independent_correctness"].update({
        "planned_cases": workload.expected_independent_cases,
        "completed_cases": workload.expected_independent_cases,
        "passed": workload.expected_independent_cases,
        "elements_checked": workload.expected_independent_elements,
    })

    report["extended_evaluation"]["correctness"].update({
        "passed": workload.expected_extended_cases,
        "elements_checked": workload.expected_extended_elements,
    })

    result = rank_candidates([report])

    assert result["eligible_candidates"] == 1
    assert result["confirmation_required"] is True
    assert result["confirmed"] is False
    assert result["selected_for_deployment"] == "baseline"
    assert result["execution_authorized"] is False

    report["independent_correctness"]["passed"] -= 1

    with pytest.raises(ValueError):
        rank_candidates([report])


def test_old_coverage_rejected_under_changed_contract(monkeypatch):
    from dataclasses import replace
    from agent import candidate_ranking
    from agent.workload import get_workload

    workload = replace(
        get_workload("transpose"),
        independent_cases=((0, 42, "random"),),
    )

    monkeypatch.setattr(
        candidate_ranking,
        "get_workload",
        lambda name: workload,
    )

    with pytest.raises(ValueError):
        rank_candidates([make_report()])
