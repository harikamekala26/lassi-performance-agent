
import copy

import pytest

from agent import matmul_controller as ctl
from agent import matmul_evaluator as ev
from agent.matmul_backend import render_candidate


def synthetic_record(name="candidate", latency=1.0):

    sha = ev.digest(name.encode())

    records = []

    for n in ev.SIZES:
        for seed in ev.SEEDS:
            for pattern in ev.PATTERNS:

                records.append({
                    "size": n,
                    "seed": seed,
                    "pattern": pattern,
                    "passed": True,
                    "verdict": {
                        "passed": True,
                        "output_correct": True,
                        "a_unchanged": True,
                        "b_unchanged": True,
                        "elements_checked": n*n,
                    },
                })

    correctness = {
        "passed": True,
        "candidate_sha256": sha,
        "expected_cases": len(records),
        "executed_cases": len(records),
        "elements_checked": sum(
            r["size"]**2 for r in records
        ),
        "records": records,
    }

    reference = [2.0]*10
    candidate = [latency]*10

    benchmark = ev.summarize_pairs(
        reference, candidate
    )

    benchmark.update({
        "candidate_sha256": sha,
        "reference_sha256": ev.digest(
            render_candidate("baseline").encode()
        ),
        "reference_strategy": "baseline",
        "size": 512,
        "reference_samples_s": reference,
        "candidate_samples_s": candidate,
    })

    return {
        "name": name,
        "candidate_sha256": sha,
        "status": "awaiting_confirmation",
        "accepted": True,
        "correctness": correctness,
        "benchmark": benchmark,
    }


def test_deterministic_candidates():
    assert len(ctl.deterministic_candidates()) == 4


def test_valid_correctness():

    r = synthetic_record()

    assert ctl.validate_correctness(
        r["correctness"], r["candidate_sha256"]
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("passed", False),
        ("executed_cases", 279),
        ("expected_cases", 279),
        ("elements_checked", 0),
        ("candidate_sha256", "invalid"),
    ],
)
def test_invalid_correctness(field, value):

    r = synthetic_record()
    r["correctness"][field] = value

    with pytest.raises(ValueError):
        ctl.validate_correctness(
            r["correctness"],
            r["candidate_sha256"],
        )


@pytest.mark.parametrize(
    "field",
    [
        "passed",
        "output_correct",
        "a_unchanged",
        "b_unchanged",
    ],
)
def test_invalid_verdict(field):

    r = synthetic_record()

    r["correctness"]["records"][0][
        "verdict"
    ][field] = False

    with pytest.raises(ValueError):
        ctl.rank_candidates([r])


def test_missing_case():

    r = synthetic_record()

    r["correctness"]["records"].pop()

    with pytest.raises(ValueError):
        ctl.rank_candidates([r])


@pytest.mark.parametrize(
    "field,value",
    [
        ("speedup", 1000),
        ("paired_wins", 0),
        ("accepted", False),
        ("size", 256),
        ("candidate_sha256", "invalid"),
        ("candidate_median_ms", 0.01),
    ],
)
def test_invalid_benchmark(field, value):

    r = synthetic_record()
    r["benchmark"][field] = value

    with pytest.raises(ValueError):
        ctl.rank_candidates([r])


def test_ranking():

    slow = synthetic_record("slow", 1.5)
    fast = synthetic_record("fast", 0.5)

    ranked = ctl.rank_candidates([slow, fast])

    assert ranked[0]["name"] == "fast"


def test_duplicate_rejected():

    r = synthetic_record()

    with pytest.raises(ValueError):
        ctl.rank_candidates([r, copy.deepcopy(r)])


def test_rejected_candidate_excluded():

    r = synthetic_record()

    r["status"] = "rejected_performance"
    r["accepted"] = False

    assert ctl.rank_candidates([r]) == []


def test_invalid_mode(tmp_path):

    with pytest.raises(ValueError):
        ctl.search(tmp_path / "run", "unknown")

    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize(
    "mode", ["llm-only", "hybrid"]
)
def test_missing_reviewed_candidate(tmp_path, mode):

    with pytest.raises(ValueError):
        ctl.search(tmp_path / "run", mode)


def test_unconfirmed_search_required(tmp_path):

    with pytest.raises(ValueError):
        ctl.confirm({}, tmp_path / "run")


def test_wrong_reference_rejected():

    r = synthetic_record()

    r["benchmark"]["reference_sha256"] = "invalid"

    with pytest.raises(ValueError):
        ctl.rank_candidates([r])
