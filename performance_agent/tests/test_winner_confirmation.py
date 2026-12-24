import json
import hashlib

from copy import deepcopy
from pathlib import Path

import pytest

import agent.hybrid_optimizer as hybrid
import agent.winner_confirmation as confirmation

from agent.scoped_authorization import approval_phrase

from test_hybrid_optimizer import environment


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "workloads" / "transpose"


@pytest.fixture
def confirmation_environment(
    environment,
    monkeypatch,
):

    _, run, tmp_path = environment

    search = run()

    assert search["status"] == "awaiting_confirmation"

    assert search["confirmation_required"] is True

    state = {
        "approvals": [],
        "evaluations": [],
        "provenance_checks": [],
        "decline_round": None,
        "invalid_approval_round": None,
        "performance_failure_round": None,
        "correctness_failure_round": None,
        "infrastructure_failure_round": None,
        "provenance_failure_round": None,
        "authorization_failure_round": None,
        "mutation_round": None,
    }

    original_evaluator = (
        hybrid.evaluate_registered_candidate
    )

    original_provenance = (
        hybrid.validate_benchmark_provenance
    )

    def approve(proposal, registration, preflight):

        assert preflight["passed"] is True

        state["approvals"].append({
            "sha256": proposal.candidate_sha256,
            "path": str(proposal.candidate_path),
        })

        index = len(state["approvals"])

        if index == state["decline_round"]:
            return None

        if index == state["invalid_approval_round"]:
            return "INVALID"

        # Synthetic approval for mocked execution only.

        return approval_phrase(
            proposal.candidate_sha256
        )

    def evaluate(
        registry,
        proposal,
        approval,
        output_dir,
    ):

        result = original_evaluator(
            registry,
            proposal,
            approval,
            output_dir,
        )

        state["evaluations"].append(
            str(proposal.candidate_path)
        )

        index = len(state["evaluations"])

        if index == state["performance_failure_round"]:

            timing = {
                "baseline_median_s": 0.04,
                "candidate_median_s": 0.05,
                "speedup": 0.8,
                "improvement_pct": -25.0,
                "paired_wins": 0,
                "paired_trials": 10,
                "win_rate": 0.0,
                "improvement_gate_passed": False,
                "consistency_gate_passed": False,
            }

            decision = {
                "accepted": False,
                "selected": "baseline",
                "reason": "Insufficient improvement",
                "timing": timing,
            }

            result.update({
                "status": "rejected_performance",
                "accepted": False,
                "confirmation_required": False,
                "provisional_candidate": None,
                "failure_stage": "performance",
                "decision": decision,
            })

            result["extended_evaluation"][
                "decision"
            ] = deepcopy(decision)

        if index == state["correctness_failure_round"]:

            result.update({
                "status":
                    "rejected_independent_correctness",
                "accepted": False,
                "confirmation_required": False,
                "provisional_candidate": None,
                "benchmark_executed": False,
                "failure_stage":
                    "independent_correctness",
                "extended_evaluation": None,
                "decision": None,
            })

            result["independent_correctness"].update({
                "all_passed": False,
                "passed": 12,
                "failed": 1,
                "mismatches": 1,
            })

        if index == state["infrastructure_failure_round"]:

            result.update({
                "status": "error",
                "accepted": False,
                "confirmation_required": False,
                "provisional_candidate": None,
                "failure_stage": "evaluation",
                "error": "Synthetic infrastructure failure",
            })

        if index == state["authorization_failure_round"]:

            result["authorization"][
                "authorization_revoked"
            ] = False

        if index == state["mutation_round"]:

            with Path(
                proposal.candidate_path
            ).open("a") as f:

                f.write("\n// Synthetic mutation\n")

        # Keep the synthetic report on disk consistent
        # with the returned fixture.

        path = Path(output_dir) / "unified-report.json"

        path.write_text(
            json.dumps(result, indent=2)
        )

        return result

    def provenance(
        proposal,
        report,
        baseline_source_dir,
        expected=None,
    ):

        state["provenance_checks"].append(
            str(proposal.candidate_path)
        )

        if (
            state["provenance_failure_round"]
            is not None
            and len(state["evaluations"])
            == state["provenance_failure_round"]
        ):

            raise ValueError(
                "Synthetic provenance mismatch"
            )

        return original_provenance(
            proposal,
            report,
            baseline_source_dir,
            expected=expected,
        )

    monkeypatch.setattr(
        confirmation,
        "evaluate_registered_candidate",
        evaluate,
    )

    monkeypatch.setattr(
        confirmation,
        "validate_benchmark_provenance",
        provenance,
    )

    def confirm(**overrides):

        arguments = {
            "search_report": search,
            "output_dir": tmp_path / "confirmation",
            "request_approval": approve,
            "baseline_source_dir": SOURCE,
            "rounds": 3,
        }

        arguments.update(overrides)

        return confirmation.confirm_winner(
            **arguments
        )

    return state, confirm, search, tmp_path


def test_successful_confirmation(
    confirmation_environment,
):

    state, confirm, search, _ = (
        confirmation_environment
    )

    result = confirm()

    assert result["status"] == "confirmed"

    assert result["confirmed"] is True

    assert result["accepted_rounds"] == 3

    assert result["rounds_completed"] == 3

    assert result["selected_for_deployment"] == (
        search["provisional_winner"]["candidate_id"]
    )

    assert result["execution_authorized"] is False

    assert len(state["approvals"]) == 3

    assert len(state["evaluations"]) == 3

    assert len(state["provenance_checks"]) == 4


def test_fresh_snapshot_each_round(
    confirmation_environment,
):

    state, confirm, search, _ = (
        confirmation_environment
    )

    result = confirm()

    paths = [
        Path(path)
        for path in state["evaluations"]
    ]

    assert len(set(paths)) == 3

    digest = search["provisional_winner"][
        "candidate_sha256"
    ]

    for path in paths:

        assert path.is_file()

        assert hashlib.sha256(
            path.read_bytes()
        ).hexdigest() == digest

    assert result["candidate_sha256"] == digest


def test_confirmation_statistics(
    confirmation_environment,
):

    _, confirm, _, _ = confirmation_environment

    result = confirm()

    assert result["accepted_round_speedups"] == [
        4.0, 4.0, 4.0
    ]

    assert result["median_round_speedup"] == 4.0

    assert result["minimum_round_speedup"] == 4.0

    assert result["maximum_round_speedup"] == 4.0


@pytest.mark.parametrize("round_id", [1, 2, 3])
def test_performance_failure_retains_baseline(
    confirmation_environment,
    round_id,
):

    state, confirm, _, _ = (
        confirmation_environment
    )

    state["performance_failure_round"] = round_id

    result = confirm()

    assert result["status"] == "confirmation_failed"

    assert result["confirmed"] is False

    assert result["accepted_rounds"] == round_id - 1

    assert result["rounds_completed"] == round_id

    assert result["selected_for_deployment"] == (
        "baseline"
    )

    assert len(state["evaluations"]) == round_id


def test_correctness_failure_retains_baseline(
    confirmation_environment,
):

    state, confirm, _, _ = (
        confirmation_environment
    )

    state["correctness_failure_round"] = 2

    result = confirm()

    assert result["status"] == "confirmation_failed"

    assert result["accepted_rounds"] == 1

    assert result["rounds_completed"] == 2

    assert result["confirmed"] is False

    assert result["selected_for_deployment"] == (
        "baseline"
    )


@pytest.mark.parametrize("round_id", [1, 2, 3])
def test_declined_approval(
    confirmation_environment,
    round_id,
):

    state, confirm, _, _ = (
        confirmation_environment
    )

    state["decline_round"] = round_id

    result = confirm()

    assert result["status"] == "error"

    assert result["failure_stage"] == "approval"

    assert result["confirmed"] is False

    assert len(state["evaluations"]) == round_id - 1

    assert result["selected_for_deployment"] == (
        "baseline"
    )


def test_invalid_approval(
    confirmation_environment,
):

    state, confirm, _, _ = (
        confirmation_environment
    )

    state["invalid_approval_round"] = 1

    result = confirm()

    assert result["status"] == "error"

    assert result["failure_stage"] == "approval"

    assert len(state["evaluations"]) == 0

    assert result["confirmed"] is False


@pytest.mark.parametrize(
    "state_key,expected_stage",
    [
        (
            "infrastructure_failure_round",
            "evaluation",
        ),
        (
            "provenance_failure_round",
            "benchmark_provenance",
        ),
        (
            "authorization_failure_round",
            "authorization_restoration",
        ),
        (
            "mutation_round",
            "authorization_restoration",
        ),
    ],
)
def test_confirmation_integrity_failure(
    confirmation_environment,
    state_key,
    expected_stage,
):

    state, confirm, _, _ = (
        confirmation_environment
    )

    state[state_key] = 2

    result = confirm()

    assert result["status"] == "error"

    assert result["failure_stage"] == expected_stage

    assert result["confirmed"] is False

    assert result["accepted_rounds"] == 1

    assert result["selected_for_deployment"] == (
        "baseline"
    )

    assert len(state["evaluations"]) == 2


@pytest.mark.parametrize(
    "key,value",
    [
        ("experiment", "invalid"),
        ("status", "baseline_retained"),
        ("search_completed", False),
        ("confirmation_required", False),
        ("confirmed", True),
        ("execution_authorized", True),
        ("selected_for_deployment", "candidate"),
        ("workload", "matmul"),
        ("baseline_sha256", "a" * 64),
        ("ranking", {}),
        ("provisional_winner", None),
        ("benchmark_fingerprint", None),
    ],
)
def test_invalid_search_report(
    confirmation_environment,
    key,
    value,
):

    state, confirm, search, _ = (
        confirmation_environment
    )

    invalid = deepcopy(search)

    invalid[key] = value

    with pytest.raises(ValueError):

        confirm(search_report=invalid)

    assert len(state["approvals"]) == 0

    assert len(state["evaluations"]) == 0


@pytest.mark.parametrize(
    "rounds",
    [0, 1, 2, 4, True, "3"],
)
def test_invalid_confirmation_budget(
    confirmation_environment,
    rounds,
):

    state, confirm, _, _ = (
        confirmation_environment
    )

    with pytest.raises(ValueError):

        confirm(rounds=rounds)

    assert len(state["evaluations"]) == 0


def test_original_candidate_mutation(
    confirmation_environment,
):

    state, confirm, search, _ = (
        confirmation_environment
    )

    digest = search["provisional_winner"][
        "candidate_sha256"
    ]

    original = next(
        item for item in search["evaluations"]
        if item["candidate_sha256"] == digest
    )

    # This is a temporary test candidate, not the
    # actual research baseline or saved experiment.

    source = Path(
        original["registration"]["candidate_path"]
    )

    with source.open("a") as f:

        f.write("\n// Changed test source\n")

    with pytest.raises(ValueError):

        confirm()

    assert len(state["evaluations"]) == 0


def test_confirmation_report_persisted(
    confirmation_environment,
):

    _, confirm, _, tmp_path = (
        confirmation_environment
    )

    result = confirm()

    path = (
        tmp_path
        / "confirmation"
        / "confirmation-report.json"
    )

    assert json.loads(path.read_text()) == result


def test_search_report_not_mutated(
    confirmation_environment,
):

    _, confirm, search, _ = (
        confirmation_environment
    )

    original = deepcopy(search)

    confirm()

    assert search == original


def test_existing_output_preserved(
    confirmation_environment,
):

    state, confirm, _, tmp_path = (
        confirmation_environment
    )

    output = tmp_path / "confirmation"

    output.mkdir()

    sentinel = output / "preserve.txt"

    sentinel.write_text("unchanged")

    with pytest.raises(FileExistsError):

        confirm()

    assert sentinel.read_text() == "unchanged"

    assert len(state["evaluations"]) == 0


def test_baseline_unchanged(
    confirmation_environment,
):

    _, confirm, _, _ = (
        confirmation_environment
    )

    baseline = SOURCE / "baseline.cpp"

    before = baseline.read_bytes()

    confirm()

    assert baseline.read_bytes() == before
