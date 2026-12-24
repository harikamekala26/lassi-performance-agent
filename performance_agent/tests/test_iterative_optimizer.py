import json
import pytest

from agent.iterative_optimizer import optimize
from agent.acceptance import evaluate_candidate


BASELINE = "void baseline() {}"


def response(number):
    return f"""
HYPOTHESIS:
Optimization strategy {number}

OPTIMIZED_CODE:
void optimized() {{
    int value = {number};
    (void)value;
}}
"""


def evaluation(proposal, correct=True, faster=True):
    baseline = [1.0] * 10
    candidate = [0.5 if faster else 1.2] * 10

    return {
        "candidate_sha256": proposal.candidate_sha256,
        "correctness": {
            "passed": 240 if correct else 120,
            "failed": 0 if correct else 120,
        },
        "decision": evaluate_candidate(
            correct, baseline, candidate
        ),
    }


def run_pipeline(tmp_path, generator, evaluator, attempts=3):
    return optimize(
        workload_name="transpose",
        baseline_source=BASELINE,
        output_dir=tmp_path / "pipeline",
        generate=generator,
        evaluate=evaluator,
        provider="mock",
        max_attempts=attempts,
    )


def test_first_attempt_accepted(tmp_path):
    result = run_pipeline(
        tmp_path,
        lambda prompt: response(1),
        evaluation,
    )

    assert result["attempts_used"] == 1
    assert result["confirmation_required"]
    assert result["selected"] == "baseline"


def test_retry_after_correctness_failure(tmp_path):
    responses = iter([response(1), response(2)])
    calls = []

    def evaluator(proposal):
        calls.append(proposal)
        return evaluation(
            proposal,
            correct=len(calls) > 1,
        )

    result = run_pipeline(
        tmp_path,
        lambda prompt: next(responses),
        evaluator,
    )

    assert result["attempts_used"] == 2
    assert not result["attempts"][0]["accepted"]
    assert result["attempts"][1]["accepted"]


def test_retry_after_generation_failure(tmp_path):
    responses = iter(["invalid", response(2)])

    result = run_pipeline(
        tmp_path,
        lambda prompt: next(responses),
        evaluation,
    )

    assert result["attempts_used"] == 2
    assert result["attempts"][0]["status"] == \
        "generation_failed"


def test_duplicate_candidate(tmp_path):
    calls = []

    def evaluator(proposal):
        calls.append(proposal)
        return evaluation(proposal, faster=False)

    result = run_pipeline(
        tmp_path,
        lambda prompt: response(1),
        evaluator,
    )

    assert len(calls) == 1
    assert result["attempts"][1]["status"] == \
        "duplicate_candidate"
    assert result["selected"] == "baseline"


def test_retry_budget_exhausted(tmp_path):
    responses = iter([
        response(1),
        response(2),
        response(3),
    ])

    result = run_pipeline(
        tmp_path,
        lambda prompt: next(responses),
        lambda proposal: evaluation(
            proposal, faster=False
        ),
    )

    assert result["attempts_used"] == 3
    assert result["status"] == "baseline_retained"
    assert not result["confirmation_required"]


def test_feedback_reaches_next_prompt(tmp_path):
    prompts = []

    def generator(prompt):
        prompts.append(prompt)
        return response(len(prompts))

    calls = []

    def evaluator(proposal):
        calls.append(proposal)
        return evaluation(
            proposal,
            correct=len(calls) > 1,
        )

    run_pipeline(tmp_path, generator, evaluator)

    assert len(prompts) == 2
    assert "Correctness gate failed" in prompts[1]


def test_evaluation_failure(tmp_path):
    def evaluator(proposal):
        raise RuntimeError("Sandbox execution failed")

    result = run_pipeline(
        tmp_path,
        lambda prompt: response(1),
        evaluator,
        attempts=1,
    )

    assert result["attempts"][0]["status"] == \
        "evaluation_failed"
    assert result["selected"] == "baseline"


def test_hash_mismatch(tmp_path):
    def evaluator(proposal):
        result = evaluation(proposal)
        result["candidate_sha256"] = "invalid"
        return result

    result = run_pipeline(
        tmp_path,
        lambda prompt: response(1),
        evaluator,
        attempts=1,
    )

    assert result["attempts"][0]["status"] == \
        "evaluation_failed"
    assert not result["confirmation_required"]


def test_report_saved(tmp_path):
    result = run_pipeline(
        tmp_path,
        lambda prompt: response(1),
        evaluation,
    )

    report = json.loads(
        (
            tmp_path / "pipeline"
            / "pipeline-report.json"
        ).read_text()
    )

    assert report == result


@pytest.mark.parametrize("attempts", [0, -1, 11])
def test_invalid_attempt_budget(tmp_path, attempts):
    with pytest.raises(ValueError):
        run_pipeline(
            tmp_path,
            lambda prompt: response(1),
            evaluation,
            attempts=attempts,
        )
