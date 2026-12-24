import hashlib
import json

from copy import deepcopy
from pathlib import Path

import pytest

from agent.prompt_budget import (
    PromptBudget,
    PromptBudgetExceeded,
    compact_timing,
    compact_feedback,
    build_budgeted_prompt,
)


ROOT = Path(__file__).resolve().parents[1]

BASELINE = (
    ROOT / "workloads/transpose/baseline.cpp"
).read_text()


def digest(source):

    return hashlib.sha256(
        source.encode("utf-8")
    ).hexdigest()


def make_feedback():

    history = []
    outcomes = []
    hashes = []

    for index in range(1, 4):

        source = (
            f"// Synthetic candidate {index}\n"
            + "// synthetic source\n" * 400
        )

        candidate_hash = digest(source)

        hashes.append(candidate_hash)

        timing = {
            "baseline_median_s": 0.04,
            "candidate_median_s": 0.05,
            "speedup": 0.8,
            "improvement_pct": -25.0,
            "paired_wins": 0,
            "paired_trials": 10,
            "paired_win_rate": 0.0,
            "improvement_gate_passed": False,
            "consistency_gate_passed": False,
            "baseline_samples_s": [0.04] * 10,
            "candidate_samples_s": [0.05] * 10,
        }

        outcomes.append({
            "candidate_id": f"candidate-{index}",
            "candidate_sha256": candidate_hash,
            "origin": "llm",
            "hypothesis": "Synthetic optimization",
            "accepted": False,
            "timing": deepcopy(timing),
            "reason": "Performance gate failed",
        })

        history.append({
            "attempt": index,
            "failure_stage": "performance",
            "candidate_sha256": candidate_hash,
            "candidate_source": source,
            "accepted": False,
            "retry_recommended": True,
            "candidate_fault_established": True,
            "requirements": [
                "Preserve exact semantics.",
                "Use portable C++17.",
            ],
            "evidence": {
                "timing": deepcopy(timing),
                "reason": "Performance gate failed",
                "minimum_improvement_pct": 5.0,
                "minimum_paired_win_rate": 0.8,
            },
            "execution_authorized": False,
        })

    return {
        "planner_guidance": {
            "measured_outcomes": outcomes,
            "previous_candidate_hashes": hashes,
            "constraints": [
                "Portable C++17",
                "Single-threaded execution",
                "Preserve exact output semantics",
            ],
        },
        "previous_attempts": history,
        "previous_candidate_hashes": hashes,
        "total_previous_attempts": 3,
        "history_truncated": False,
        "execution_authorized": False,
        "retry_recommended": True,
        "previous_attempt_summaries": [
            {
                "candidate_id": item["candidate_id"],
                "candidate_sha256": (
                    item["candidate_sha256"]
                ),
                "status": "rejected_performance",
            }
            for item in outcomes
        ],
    }


def build(feedback, budget=None):

    return build_budgeted_prompt(
        workload_name="transpose",
        baseline_source=BASELINE,
        feedback=feedback,
        budget=budget,
    )


def test_default_budget():

    budget = PromptBudget()

    assert budget.input_token_budget == 5632
    assert budget.maximum_prompt_bytes == 11264


@pytest.mark.parametrize(
    "field,value",
    [
        ("context_tokens", 0),
        ("context_tokens", -1),
        ("context_tokens", True),
        ("generation_reserve", 0),
        ("generation_reserve", 8192),
        ("safety_margin", 0),
        ("safety_margin", 8192),
        ("estimated_bytes_per_token", 0),
        ("estimated_bytes_per_token", 1.5),
        ("estimated_bytes_per_token", True),
    ],
)
def test_invalid_budget(field, value):

    with pytest.raises(ValueError):

        PromptBudget(**{field: value})


@pytest.mark.parametrize(
    "size,expected",
    [
        (0, True),
        (1, True),
        (11263, True),
        (11264, True),
        (11265, False),
        (12000, False),
    ],
)
def test_budget_boundaries(size, expected):

    assert (
        PromptBudget().fits("a" * size)
        is expected
    )


@pytest.mark.parametrize(
    "text,expected",
    [
        ("abc", 2),
        ("abcd", 2),
        ("é", 1),
        ("漢", 2),
        ("😀", 2),
    ],
)
def test_utf8_accounting(text, expected):

    assert (
        PromptBudget().estimate_tokens(text)
        == expected
    )


def test_invalid_prompt_type():

    with pytest.raises(ValueError):

        PromptBudget().estimate_tokens(None)


def test_timing_compaction():

    timing = {
        "speedup": 2.0,
        "improvement_pct": 50.0,
        "paired_wins": 10,
        "paired_trials": 10,
        "baseline_samples_s": [0.04] * 10,
        "candidate_samples_s": [0.02] * 10,
    }

    original = deepcopy(timing)

    result = compact_timing(timing)

    assert result["speedup"] == 2.0
    assert result["improvement_pct"] == 50.0
    assert result["paired_wins"] == 10
    assert result["paired_trials"] == 10

    assert "baseline_samples_s" not in result
    assert "candidate_samples_s" not in result

    assert timing == original


def test_invalid_timing():

    with pytest.raises(ValueError):

        compact_timing([])


def test_invalid_feedback():

    with pytest.raises(ValueError):

        compact_feedback("invalid")


def test_feedback_compaction_preserves_outcomes():

    feedback = make_feedback()

    result = compact_feedback(feedback)

    original = feedback[
        "planner_guidance"
    ]["measured_outcomes"]

    compacted = result[
        "planner_guidance"
    ]["measured_outcomes"]

    assert len(compacted) == len(original)

    for before, after in zip(original, compacted):

        assert (
            before["candidate_sha256"]
            == after["candidate_sha256"]
        )

        assert (
            before["accepted"]
            == after["accepted"]
        )

        assert (
            before["timing"]["speedup"]
            == after["timing"]["speedup"]
        )


def test_compaction_does_not_mutate_feedback():

    feedback = make_feedback()

    original = deepcopy(feedback)

    compact_feedback(feedback)

    assert feedback == original


def test_budgeted_prompt_fits():

    result = build(make_feedback())

    assert PromptBudget().fits(result["prompt"])

    report = result["budget_report"]

    assert (
        report["final_prompt_bytes"]
        <= report["maximum_prompt_bytes"]
    )

    assert (
        report["final_prompt_bytes"]
        < report["original_prompt_bytes"]
    )


def test_baseline_source_preserved():

    result = build(make_feedback())

    assert BASELINE.strip() in result["prompt"]


def test_all_candidate_hashes_preserved():

    feedback = make_feedback()

    result = build(feedback)

    for candidate_hash in feedback[
        "previous_candidate_hashes"
    ]:

        assert candidate_hash in result["prompt"]


def test_constraints_preserved():

    feedback = make_feedback()

    result = build(feedback)

    for constraint in feedback[
        "planner_guidance"
    ]["constraints"]:

        assert constraint in result["prompt"]


def test_all_measured_outcomes_preserved():

    feedback = make_feedback()

    result = build(feedback)

    outcomes = result["feedback"][
        "planner_guidance"
    ]["measured_outcomes"]

    assert len(outcomes) == 3

    for outcome in outcomes:

        assert outcome["timing"]["speedup"] == 0.8
        assert outcome["timing"]["paired_wins"] == 0
        assert outcome["accepted"] is False


def test_source_removal_order():

    result = build(make_feedback())

    actions = [
        action
        for action in result[
            "budget_report"
        ]["compaction_actions"]
        if isinstance(action, dict)
    ]

    assert actions

    attempts = [
        action["attempt"]
        for action in actions
    ]

    assert attempts == sorted(attempts)

    assert attempts[0] == 1


def test_omitted_source_marked():

    result = build(make_feedback())

    history = result[
        "feedback"
    ]["previous_attempts"]

    omitted = [
        entry for entry in history
        if entry.get("candidate_source_omitted")
    ]

    assert omitted

    for entry in omitted:

        assert entry["candidate_source"] is None
        assert entry["candidate_sha256"]
        assert entry["evidence"]
        assert entry["requirements"]


def test_correctness_evidence_preserved():

    feedback = make_feedback()

    evidence = {
        "failing_cases": [
            {
                "size": 33,
                "seed": 21,
                "pattern": "asymmetric",
                "mismatches": 17,
            }
        ]
    }

    feedback["previous_attempts"][-1].update({
        "failure_stage": "correctness",
        "evidence": deepcopy(evidence),
    })

    result = build(feedback)

    assert (
        result["feedback"][
            "previous_attempts"
        ][-1]["evidence"]
        == evidence
    )


def test_compiler_evidence_preserved():

    feedback = make_feedback()

    evidence = {
        "diagnostic": (
            "error: tile_size_i was not declared"
        ),
        "diagnostic_truncated": False,
    }

    feedback["previous_attempts"][-1].update({
        "failure_stage": "compilation",
        "evidence": deepcopy(evidence),
    })

    result = build(feedback)

    assert (
        result["feedback"][
            "previous_attempts"
        ][-1]["evidence"]
        == evidence
    )

    assert evidence["diagnostic"] in result["prompt"]


def test_oversized_mandatory_content_rejected():

    feedback = make_feedback()

    feedback["planner_guidance"][
        "constraints"
    ].append("mandatory " * 3000)

    with pytest.raises(PromptBudgetExceeded):

        build(feedback)


def test_budgeted_build_does_not_mutate_input():

    feedback = make_feedback()

    original = deepcopy(feedback)

    build(feedback)

    assert feedback == original


def test_failed_build_does_not_mutate_input():

    feedback = make_feedback()

    feedback["planner_guidance"][
        "constraints"
    ].append("mandatory " * 3000)

    original = deepcopy(feedback)

    with pytest.raises(PromptBudgetExceeded):

        build(feedback)

    assert feedback == original


def test_prompt_hash():

    result = build(make_feedback())

    assert (
        result["budget_report"]["prompt_sha256"]
        == digest(result["prompt"])
    )


def test_report_is_serializable():

    result = build(make_feedback())

    json.dumps(result, allow_nan=False)


def test_report_does_not_claim_exact_token_count():

    result = build(make_feedback())

    report = result["budget_report"]

    assert (
        report["exact_token_count_available"]
        is False
    )

    assert (
        report["estimation_method"]
        == "utf8-byte-ratio-heuristic"
    )


def test_no_execution_authorization():

    result = build(make_feedback())

    report = result["budget_report"]

    assert report["inference_performed"] is False
    assert report["execution_authorized"] is False


def test_deterministic_compaction():

    feedback = make_feedback()

    first = build(feedback)
    second = build(feedback)

    assert first == second
