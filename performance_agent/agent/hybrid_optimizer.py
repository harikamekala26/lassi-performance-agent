import hashlib
import json
import time

from pathlib import Path
from copy import deepcopy

from agent.optimization_planner import build_plan

from agent.deterministic_generator import (
    generate_deterministic_candidate,
)

from agent.generation import generate_candidate
from agent.candidate_registry import CandidateRegistry
from agent.static_preflight import inspect_candidate
from agent.scoped_authorization import verify_approval

from agent.unified_evaluator import (
    evaluate_registered_candidate,
)

from agent.evaluation_feedback import (
    build_evaluation_feedback,
)

from agent.feedback_builder import (
    build_failure_feedback,
    build_feedback_context,
)

from agent.benchmark_provenance import (
    validate_benchmark_provenance,
)

from agent.candidate_ranking import rank_candidates


BENCHMARK_STATUSES = {
    "awaiting_confirmation",
    "rejected_performance",
}

REJECTION_STATUSES = {
    "rejected_compilation",
    "rejected_preflight",
    "rejected_independent_correctness",
    "rejected_extended_correctness",
    "rejected_performance",
}


def source_digest(source):

    return hashlib.sha256(
        source.encode("utf-8")
    ).hexdigest()


def write_report(path, report):

    with Path(path).open("x") as f:

        json.dump(
            report,
            f,
            indent=2,
            allow_nan=False,
        )

        f.write("\n")


def optimize_hybrid(
    workload_name,
    baseline_source,
    output_dir,
    request_approval,
    generate=None,
    provider=None,
    mode="hybrid",
    tile_sizes=(8, 16, 32, 64),
    max_llm_attempts=3,
    baseline_source_dir=None,
):

    if workload_name != "transpose":

        raise ValueError(
            "Only transpose is currently supported"
        )

    if not callable(request_approval):

        raise ValueError(
            "Explicit approval callback required"
        )

    if mode in ("hybrid", "llm-only"):

        if not callable(generate):

            raise ValueError(
                "LLM generation callback required"
            )

        if not isinstance(provider, str) or not provider:

            raise ValueError(
                "LLM provider name required"
            )

    source_dir = Path(
        baseline_source_dir
        or Path("workloads") / workload_name
    )

    baseline_path = source_dir / "baseline.cpp"

    baseline_sha256 = source_digest(
        baseline_source
    )

    def verify_baseline():

        actual = hashlib.sha256(
            baseline_path.read_bytes()
        ).hexdigest()

        if actual != baseline_sha256:

            raise ValueError(
                "Baseline source mismatch"
            )

    verify_baseline()

    plan = build_plan(
        workload_name,
        baseline_source,
        mode=mode,
        tile_sizes=tile_sizes,
        max_llm_attempts=max_llm_attempts,
    )

    if plan["status"] != "planned":

        raise ValueError(
            "Unsupported baseline source"
        )

    output = Path(output_dir)

    output.mkdir(
        parents=True,
        exist_ok=False,
    )

    registry = CandidateRegistry(
        workload_name
    )

    attempts = []
    evaluations = []
    feedback_history = []
    measured_outcomes = []

    fingerprint = None

    started = time.monotonic()

    report = {
        "experiment": "hybrid-optimization",
        "workload": workload_name,
        "mode": mode,
        "status": "started",
        "baseline_sha256": baseline_sha256,
        "plan": plan,
        "attempts": attempts,
        "evaluations": evaluations,
        "feedback_history": feedback_history,
        "measured_outcomes": measured_outcomes,
        "benchmark_fingerprint": None,
        "ranking": None,
        "provisional_winner": None,
        "confirmation_required": False,
        "confirmed": False,
        "selected_for_deployment": "baseline",
        "execution_authorized": False,
        "search_completed": False,
        "failure_stage": None,
        "error": None,
    }

    stage = "initialization"

    def process_candidate(
        proposal,
        candidate_id,
        origin,
        attempt,
        candidate_dir,
    ):

        nonlocal fingerprint
        nonlocal stage

        verify_baseline()

        stage = "registration"

        registration = registry.register(
            proposal,
            candidate_id=candidate_id,
            origin=origin,
        )

        attempt["registration"] = registration

        attempt["candidate_sha256"] = (
            proposal.candidate_sha256
        )

        attempt["candidate_path"] = str(
            proposal.candidate_path
        )

        attempt["hypothesis"] = (
            proposal.hypothesis
        )

        attempt["generation_seconds"] = (
            proposal.generation_seconds
        )

        if registration["status"] == "duplicate":

            attempt["status"] = "duplicate"

            attempt["duplicate_of"] = (
                registration["duplicate_of"]
            )

            # Duplicate source is already represented
            # in the registry. Do not execute it again.

            return

        stage = "preflight"

        preflight = inspect_candidate(
            proposal.candidate_path,
            proposal.candidate_sha256,
        )

        attempt["preflight"] = preflight

        if preflight["passed"] is not True:

            attempt["status"] = (
                "rejected_preflight"
            )

            feedback = build_failure_feedback(
                attempt=attempt["attempt"],
                stage="preflight",
                evidence={
                    "findings": preflight["findings"],
                },
                candidate_sha256=(
                    proposal.candidate_sha256
                ),
                candidate_source=(
                    Path(
                        proposal.candidate_path
                    ).read_text()
                ),
            )

            feedback_history.append(feedback)

            return

        stage = "approval"

        approval = request_approval(
            proposal,
            deepcopy(registration),
            deepcopy(preflight),
        )

        if approval is None:

            attempt["status"] = (
                "approval_declined"
            )

            raise PermissionError(
                "Candidate execution not approved"
            )

        verify_approval(
            proposal.candidate_sha256,
            approval,
        )

        stage = "evaluation"

        evaluation = evaluate_registered_candidate(
            registry,
            proposal,
            approval,
            candidate_dir / "unified",
        )

        evaluations.append(evaluation)

        attempt["status"] = evaluation["status"]

        attempt["evaluation_report"] = str(
            candidate_dir
            / "unified"
            / "unified-report.json"
        )

        attempt["accepted"] = (
            evaluation["accepted"]
        )

        if evaluation["status"] == "error":

            stage = (
                evaluation.get("failure_stage")
                or "evaluation"
            )

            raise RuntimeError(
                evaluation.get("error")
                or "Evaluation infrastructure failure"
            )

        if evaluation["status"] not in (
            BENCHMARK_STATUSES
            | REJECTION_STATUSES
        ):

            raise ValueError(
                "Unexpected evaluation status"
            )

        registry.verify(proposal)

        verify_baseline()

        if evaluation["status"] in BENCHMARK_STATUSES:

            stage = "benchmark_provenance"

            fingerprint = (
                validate_benchmark_provenance(
                    proposal,
                    evaluation,
                    source_dir,
                    expected=fingerprint,
                )
            )

            measured_outcomes.append({
                "candidate_id": candidate_id,
                "candidate_sha256": (
                    proposal.candidate_sha256
                ),
                "origin": origin,
                "hypothesis": proposal.hypothesis,
                "accepted": evaluation["accepted"],
                "timing": deepcopy(
                    evaluation["decision"]["timing"]
                ),
                "reason": (
                    evaluation["decision"]["reason"]
                ),
            })

        if evaluation["status"] in REJECTION_STATUSES:

            stage = "evaluation_feedback"

            feedback = build_evaluation_feedback(
                attempt=attempt["attempt"],
                proposal=proposal,
                report=evaluation,
            )

            feedback_history.append(feedback)

            if not feedback["retry_recommended"]:

                raise RuntimeError(
                    "Evaluation does not permit retry"
                )

    def new_attempt(candidate_id, origin):

        attempt = {
            "attempt": len(attempts) + 1,
            "candidate_id": candidate_id,
            "origin": origin,
            "status": "started",
            "accepted": False,
        }

        attempts.append(attempt)

        return attempt

    try:

        for configuration in plan[
            "deterministic_candidates"
        ]:

            stage = "deterministic_generation"

            candidate_id = configuration["id"]

            attempt = new_attempt(
                candidate_id,
                "deterministic",
            )

            candidate_dir = (
                output / candidate_id
            )

            proposal = (
                generate_deterministic_candidate(
                    workload_name,
                    baseline_source,
                    configuration,
                    candidate_dir,
                )
            )

            process_candidate(
                proposal,
                candidate_id,
                "deterministic",
                attempt,
                candidate_dir,
            )

        for index in range(
            1,
            plan["llm_attempt_budget"] + 1,
        ):

            stage = "llm_generation"

            candidate_id = f"llm-{index:02d}"

            attempt = new_attempt(
                candidate_id,
                "llm",
            )

            candidate_dir = (
                output / candidate_id
            )

            guidance = deepcopy(
                plan["llm_guidance"]
            )

            guidance["measured_outcomes"] = (
                deepcopy(measured_outcomes)
            )

            guidance["previous_candidate_hashes"] = (
                registry.snapshot()[
                    "candidate_hashes"
                ]
            )

            context = build_feedback_context(
                guidance,
                feedback_history,
                max_history=3,
            )

            context["previous_attempt_summaries"] = [
                {
                    "candidate_id": item["candidate_id"],
                    "status": item["status"],
                    "candidate_sha256": item.get(
                        "candidate_sha256"
                    ),
                }
                for item in attempts[:-1]
            ]

            try:

                proposal = generate_candidate(
                    workload_name,
                    baseline_source,
                    candidate_dir,
                    generate=generate,
                    provider=provider,
                    feedback=context,
                )

            except Exception as exc:

                attempt["status"] = (
                    "generation_failed"
                )

                attempt["error"] = str(exc)

                # Generation errors are conservatively
                # treated as blocking until provider
                # and parser failures are distinguished.

                raise

            process_candidate(
                proposal,
                candidate_id,
                "llm",
                attempt,
                candidate_dir,
            )

        stage = "ranking"

        verify_baseline()

        ranking = rank_candidates(
            evaluations
        )

        report["ranking"] = ranking

        report["provisional_winner"] = (
            ranking["provisional_winner"]
        )

        report["confirmation_required"] = (
            ranking["confirmation_required"]
        )

        report["search_completed"] = True

        report["status"] = (
            "awaiting_confirmation"
            if ranking["provisional_winner"]
            else "baseline_retained"
        )

    except Exception as exc:

        report["status"] = "error"

        report["failure_stage"] = stage

        report["error"] = str(exc)

        report["provisional_winner"] = None

        report["confirmation_required"] = False

        report["search_completed"] = False

        if attempts:

            if attempts[-1]["status"] == "started":

                attempts[-1]["status"] = "error"

            attempts[-1]["controller_error"] = (
                str(exc)
            )

    finally:

        report["registry"] = registry.snapshot()

        report["benchmark_fingerprint"] = (
            fingerprint
        )

        report["attempts_used"] = len(
            attempts
        )

        report["evaluations_completed"] = len(
            evaluations
        )

        report["deterministic_attempts"] = sum(
            item["origin"] == "deterministic"
            for item in attempts
        )

        report["llm_attempts"] = sum(
            item["origin"] == "llm"
            for item in attempts
        )

        report["wall_seconds"] = (
            time.monotonic() - started
        )

        report["confirmed"] = False

        report["selected_for_deployment"] = (
            "baseline"
        )

        report["execution_authorized"] = False

        write_report(
            output / "hybrid-report.json",
            report,
        )

    return report
