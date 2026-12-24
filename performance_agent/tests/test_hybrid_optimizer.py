import json
import hashlib

from pathlib import Path
from copy import deepcopy

import pytest

import agent.hybrid_optimizer as hybrid

from agent.generation import GenerationResult
from agent.scoped_authorization import approval_phrase
from agent.deterministic_generator import render_transpose


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "workloads" / "transpose"


@pytest.fixture
def environment(tmp_path, monkeypatch):

    baseline = (SOURCE / "baseline.cpp").read_text()

    state = {
        "approvals": [],
        "evaluations": [],
        "llm_contexts": [],
        "provenance_checks": [],
        "duplicate": False,
        "decline": False,
        "invalid_approval": False,
        "evaluation_error": False,
        "provenance_error": False,
        "generation_error": False,
        "preflight_rejection": False,
    }

    def approve(proposal, registration, preflight):

        assert preflight["passed"] is True

        state["approvals"].append(
            proposal.candidate_sha256
        )

        if state["decline"]:
            return None

        if state["invalid_approval"]:
            return "INVALID"

        # Synthetic test approval only.
        # The evaluator is mocked below.

        return approval_phrase(
            proposal.candidate_sha256
        )

    def fake_generate(
        workload_name,
        baseline_source,
        output_dir,
        generate,
        provider,
        feedback=None,
        baseline_profile=None,
    ):

        state["llm_contexts"].append(
            deepcopy(feedback)
        )

        if state["generation_error"]:
            raise RuntimeError(
                "Synthetic generation failure"
            )

        if state["duplicate"]:

            source = render_transpose({
                "id": "interchange-ji",
                "origin": "deterministic",
                "strategy": "loop_interchange",
                "parameters": {
                    "loop_order": "ji",
                },
            })

        else:

            source = render_transpose({
                "id": "tile16-ij",
                "origin": "deterministic",
                "strategy": "loop_tiling",
                "parameters": {
                    "tile_size": 16,
                    "loop_order": "ij",
                },
            })

            source += (
                "\n// Synthetic LLM attempt "
                + str(len(state["llm_contexts"]))
                + "\n"
            )

        if state["preflight_rejection"]:

            source = (
                "#include <immintrin.h>\n"
                + source
            )

        output = Path(output_dir)

        output.mkdir(
            parents=True,
            exist_ok=False,
        )

        candidate = output / "candidate.cpp"

        candidate.write_text(source)

        digest = hashlib.sha256(
            candidate.read_bytes()
        ).hexdigest()

        return GenerationResult(
            workload=workload_name,
            hypothesis="Synthetic optimization",
            candidate_path=candidate,
            candidate_sha256=digest,
            generation_seconds=0.0,
            provider=provider,
            validated=False,
        )

    def fake_evaluate(
        registry,
        proposal,
        approval,
        output_dir,
    ):

        registration = registry.verify(proposal)

        assert approval == approval_phrase(
            proposal.candidate_sha256
        )

        state["evaluations"].append(
            proposal.candidate_sha256
        )

        digest = proposal.candidate_sha256

        is_llm = (
            registration["origin"] == "llm"
        )

        baseline_time = 0.04

        candidate_time = (
            0.01 if is_llm else 0.02
        )

        accepted = True

        timing = {
            "baseline_median_s": baseline_time,
            "candidate_median_s": candidate_time,
            "speedup": (
                baseline_time / candidate_time
            ),
            "improvement_pct": (
                1 - candidate_time / baseline_time
            ) * 100,
            "paired_wins": 10,
            "paired_trials": 10,
            "win_rate": 1.0,
            "improvement_gate_passed": True,
            "consistency_gate_passed": True,
        }

        decision = {
            "accepted": accepted,
            "selected": "candidate",
            "reason": "Synthetic accepted evaluation",
            "timing": timing,
        }

        report = {
            "experiment": "unified-candidate-evaluation",
            "workload": "transpose",
            "candidate_sha256": digest,
            "status": "awaiting_confirmation",
            "accepted": True,
            "confirmation_required": True,
            "selected_for_deployment": "baseline",
            "benchmark_executed": True,
            "registration": registration,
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
                "candidate_id": registration[
                    "candidate_id"
                ],
                "candidate_sha256": digest,
                "candidate_path": str(
                    proposal.candidate_path
                ),
                "origin": registration["origin"],
            },
            "failure_stage": None,
            "error": None,
        }

        if state["evaluation_error"]:

            report.update({
                "status": "error",
                "accepted": False,
                "confirmation_required": False,
                "provisional_candidate": None,
                "failure_stage": "independent_correctness",
                "error": "Synthetic infrastructure failure",
            })

        output = Path(output_dir)

        output.mkdir(
            parents=True,
            exist_ok=False,
        )

        (output / "unified-report.json").write_text(
            json.dumps(report, indent=2)
        )

        return report

    def fake_provenance(
        proposal,
        report,
        baseline_source_dir,
        expected=None,
    ):

        state["provenance_checks"].append(
            proposal.candidate_sha256
        )

        if state["provenance_error"]:

            raise ValueError(
                "Synthetic provenance mismatch"
            )

        fingerprint = {
            "workload": "transpose",
            "measurement_origin": "synthetic-test",
        }

        if expected is not None:

            assert expected == fingerprint

        return fingerprint

    monkeypatch.setattr(
        hybrid,
        "generate_candidate",
        fake_generate,
    )

    monkeypatch.setattr(
        hybrid,
        "evaluate_registered_candidate",
        fake_evaluate,
    )

    monkeypatch.setattr(
        hybrid,
        "validate_benchmark_provenance",
        fake_provenance,
    )

    def run(**overrides):

        arguments = {
            "workload_name": "transpose",
            "baseline_source": baseline,
            "output_dir": tmp_path / "experiment",
            "request_approval": approve,
            "generate": lambda prompt: "unused",
            "provider": "synthetic-test",
            "mode": "hybrid",
            "tile_sizes": (8,),
            "max_llm_attempts": 2,
            "baseline_source_dir": SOURCE,
        }

        arguments.update(overrides)

        return hybrid.optimize_hybrid(
            **arguments
        )

    return state, run, tmp_path


def test_complete_hybrid_search(environment):

    state, run, _ = environment

    report = run()

    assert report["status"] == (
        "awaiting_confirmation"
    )

    assert report["search_completed"] is True

    assert report["deterministic_attempts"] == 3
    assert report["llm_attempts"] == 2
    assert report["attempts_used"] == 5

    assert len(state["approvals"]) == 5
    assert len(state["evaluations"]) == 5
    assert len(state["provenance_checks"]) == 5

    assert report["ranking"][
        "eligible_candidates"
    ] == 5

    assert report["provisional_winner"][
        "origin"
    ] == "llm"

    assert report["confirmation_required"] is True
    assert report["confirmed"] is False

    assert report["selected_for_deployment"] == (
        "baseline"
    )

    assert report["execution_authorized"] is False


def test_deterministic_only(environment):

    state, run, _ = environment

    report = run(
        mode="deterministic-only",
        generate=None,
        provider=None,
    )

    assert report["search_completed"] is True
    assert report["deterministic_attempts"] == 3
    assert report["llm_attempts"] == 0

    assert len(state["llm_contexts"]) == 0

    assert report["provisional_winner"][
        "origin"
    ] == "deterministic"


def test_llm_only(environment):

    state, run, _ = environment

    report = run(mode="llm-only")

    assert report["search_completed"] is True
    assert report["deterministic_attempts"] == 0
    assert report["llm_attempts"] == 2

    assert len(state["evaluations"]) == 2


def test_does_not_stop_at_first_acceptance(
    environment,
):

    state, run, _ = environment

    report = run()

    assert len(state["evaluations"]) == 5

    assert report["ranking"][
        "eligible_candidates"
    ] == 5


def test_measured_outcomes_reach_llm(environment):

    state, run, _ = environment

    run()

    context = state["llm_contexts"][0]

    guidance = context["planner_guidance"]

    outcomes = guidance["measured_outcomes"]

    assert len(outcomes) == 3

    assert all(
        item["origin"] == "deterministic"
        for item in outcomes
    )

    assert all(
        item["timing"]["speedup"] == 2.0
        for item in outcomes
    )


def test_previous_llm_result_reaches_next_attempt(
    environment,
):

    state, run, _ = environment

    run()

    context = state["llm_contexts"][1]

    outcomes = context[
        "planner_guidance"
    ]["measured_outcomes"]

    assert len(outcomes) == 4

    assert outcomes[-1]["origin"] == "llm"


def test_duplicate_candidates_not_executed(
    environment,
):

    state, run, _ = environment

    state["duplicate"] = True

    report = run()

    assert report["search_completed"] is True
    assert report["attempts_used"] == 5

    assert len(state["approvals"]) == 3
    assert len(state["evaluations"]) == 3

    duplicates = [
        item for item in report["attempts"]
        if item["status"] == "duplicate"
    ]

    assert len(duplicates) == 2

    assert report["registry"][
        "unique_candidates"
    ] == 3


def test_declined_approval_stops_search(
    environment,
):

    state, run, _ = environment

    state["decline"] = True

    report = run()

    assert report["status"] == "error"
    assert report["failure_stage"] == "approval"

    assert report["search_completed"] is False
    assert report["provisional_winner"] is None

    assert len(state["approvals"]) == 1
    assert len(state["evaluations"]) == 0

    assert report["selected_for_deployment"] == (
        "baseline"
    )


def test_invalid_approval_stops_search(
    environment,
):

    state, run, _ = environment

    state["invalid_approval"] = True

    report = run()

    assert report["status"] == "error"
    assert report["failure_stage"] == "approval"

    assert len(state["evaluations"]) == 0


def test_infrastructure_failure_stops_search(
    environment,
):

    state, run, _ = environment

    state["evaluation_error"] = True

    report = run()

    assert report["status"] == "error"

    assert report["failure_stage"] == (
        "independent_correctness"
    )

    assert len(state["evaluations"]) == 1
    assert len(state["llm_contexts"]) == 0

    assert report["provisional_winner"] is None
    assert report["search_completed"] is False


def test_provenance_failure_stops_search(
    environment,
):

    state, run, _ = environment

    state["provenance_error"] = True

    report = run()

    assert report["status"] == "error"

    assert report["failure_stage"] == (
        "benchmark_provenance"
    )

    assert len(state["evaluations"]) == 1

    assert report["provisional_winner"] is None
    assert report["confirmed"] is False


def test_generation_failure_retains_baseline(
    environment,
):

    state, run, _ = environment

    state["generation_error"] = True

    report = run()

    assert report["status"] == "error"

    assert report["failure_stage"] == (
        "llm_generation"
    )

    assert len(state["evaluations"]) == 3

    assert report["provisional_winner"] is None

    assert report["selected_for_deployment"] == (
        "baseline"
    )


def test_preflight_rejection_skips_execution(
    environment,
):

    state, run, _ = environment

    state["preflight_rejection"] = True

    report = run(mode="llm-only")

    assert report["status"] == "baseline_retained"

    assert len(state["approvals"]) == 0
    assert len(state["evaluations"]) == 0

    assert len(report["feedback_history"]) == 2

    assert all(
        item["failure_stage"] == "preflight"
        for item in report["feedback_history"]
    )


def test_preflight_feedback_reaches_next_attempt(
    environment,
):

    state, run, _ = environment

    state["preflight_rejection"] = True

    run(mode="llm-only")

    context = state["llm_contexts"][1]

    previous = context["previous_attempts"]

    assert len(previous) == 1

    assert previous[0]["failure_stage"] == (
        "preflight"
    )


def test_report_persisted(environment):

    _, run, tmp_path = environment

    report = run()

    path = (
        tmp_path
        / "experiment"
        / "hybrid-report.json"
    )

    assert path.is_file()

    saved = json.loads(path.read_text())

    assert saved == report


def test_existing_output_not_overwritten(
    environment,
):

    _, run, tmp_path = environment

    output = tmp_path / "experiment"

    output.mkdir()

    sentinel = output / "preserve.txt"

    sentinel.write_text("unchanged")

    with pytest.raises(FileExistsError):
        run()

    assert sentinel.read_text() == "unchanged"


@pytest.mark.parametrize(
    "overrides",
    [
        {"workload_name": "matmul"},
        {"mode": "invalid"},
        {"request_approval": None},
        {"generate": None},
        {"provider": None},
        {"baseline_source": "modified source"},
        {"max_llm_attempts": 0},
    ],
)
def test_invalid_configuration(
    environment,
    overrides,
):

    state, run, _ = environment

    with pytest.raises(ValueError):
        run(**overrides)

    assert len(state["approvals"]) == 0
    assert len(state["evaluations"]) == 0


def test_baseline_remains_unchanged(environment):

    _, run, _ = environment

    baseline = SOURCE / "baseline.cpp"

    before = baseline.read_bytes()

    run()

    assert baseline.read_bytes() == before
