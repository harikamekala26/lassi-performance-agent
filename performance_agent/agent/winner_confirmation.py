import hashlib
import json
import time

from copy import deepcopy
from pathlib import Path
from statistics import median

from agent.generation import GenerationResult
from agent.candidate_registry import CandidateRegistry
from agent.candidate_ranking import rank_candidates
from agent.static_preflight import inspect_candidate
from agent.scoped_authorization import verify_approval

from agent.unified_evaluator import (
    evaluate_registered_candidate,
)

from agent.benchmark_provenance import (
    validate_benchmark_provenance,
)


CONFIRMATION_ROUNDS = 3


def require(condition, message):

    if not condition:
        raise ValueError(message)


def sha256(path):

    return hashlib.sha256(
        Path(path).read_bytes()
    ).hexdigest()


def reconstruct_proposal(registration):

    return GenerationResult(
        workload=registration["workload"],
        hypothesis=registration["hypothesis"],
        candidate_path=Path(
            registration["candidate_path"]
        ),
        candidate_sha256=registration[
            "candidate_sha256"
        ],
        generation_seconds=registration[
            "generation_seconds"
        ],
        provider=registration["provider"],
        validated=False,
    )


def confirm_winner(
    search_report,
    output_dir,
    request_approval,
    baseline_source_dir=None,
    rounds=CONFIRMATION_ROUNDS,
):

    require(
        type(rounds) is int and rounds == 3,
        "Exactly three confirmation rounds required",
    )

    require(
        callable(request_approval),
        "Explicit approval callback required",
    )

    require(
        search_report.get("experiment")
        == "hybrid-optimization",
        "Invalid search report",
    )

    require(
        search_report.get("status")
        == "awaiting_confirmation",
        "Search is not awaiting confirmation",
    )

    require(
        search_report.get("search_completed") is True,
        "Incomplete optimization search",
    )

    require(
        search_report.get("confirmation_required") is True,
        "Confirmation is not required",
    )

    require(
        search_report.get("confirmed") is False,
        "Search already confirmed",
    )

    require(
        search_report.get("execution_authorized") is False,
        "Unexpected active authorization",
    )

    require(
        search_report.get("selected_for_deployment")
        == "baseline",
        "Unexpected deployment selection",
    )

    workload = search_report["workload"]

    require(
        workload == "transpose",
        "Unsupported confirmation workload",
    )

    source_dir = Path(
        baseline_source_dir
        or Path("workloads") / workload
    )

    baseline = source_dir / "baseline.cpp"

    baseline_digest = search_report[
        "baseline_sha256"
    ]

    require(
        sha256(baseline) == baseline_digest,
        "Baseline changed since search",
    )

    ranking = rank_candidates(
        search_report["evaluations"]
    )

    require(
        ranking == search_report["ranking"],
        "Search ranking mismatch",
    )

    winner = ranking["provisional_winner"]

    require(
        winner is not None,
        "No eligible candidate",
    )

    require(
        winner == search_report["provisional_winner"],
        "Provisional winner mismatch",
    )

    digest = winner["candidate_sha256"]

    matches = [
        evaluation
        for evaluation in search_report["evaluations"]
        if evaluation["candidate_sha256"] == digest
    ]

    require(
        len(matches) == 1,
        "Ambiguous winner evaluation",
    )

    original = matches[0]

    require(
        original["accepted"] is True,
        "Original candidate was not accepted",
    )

    proposal = reconstruct_proposal(
        original["registration"]
    )

    require(
        proposal.candidate_sha256 == digest,
        "Winner identity mismatch",
    )

    expected = search_report[
        "benchmark_fingerprint"
    ]

    require(
        isinstance(expected, dict) and bool(expected),
        "Missing benchmark fingerprint",
    )

    fingerprint = validate_benchmark_provenance(
        proposal,
        original,
        source_dir,
        expected=expected,
    )

    source = Path(proposal.candidate_path)

    require(
        source.is_file() and not source.is_symlink(),
        "Invalid winner source",
    )

    candidate_bytes = source.read_bytes()

    require(
        hashlib.sha256(candidate_bytes).hexdigest()
        == digest,
        "Winner source changed",
    )

    output = Path(output_dir)

    output.mkdir(
        parents=True,
        exist_ok=False,
    )

    started = time.monotonic()

    results = []

    report = {
        "experiment": "winner-confirmation",
        "workload": workload,
        "status": "started",
        "candidate_id": winner["candidate_id"],
        "candidate_sha256": digest,
        "candidate_origin": winner["origin"],
        "original_candidate_path": str(source),
        "baseline_sha256": baseline_digest,
        "benchmark_fingerprint": deepcopy(fingerprint),
        "confirmation_rounds": rounds,
        "rounds": results,
        "accepted_rounds": 0,
        "confirmed": False,
        "selected_for_deployment": "baseline",
        "execution_authorized": False,
        "failure_stage": None,
        "error": None,
    }

    stage = "initialization"

    try:

        for index in range(1, rounds + 1):

            stage = "source_integrity"

            require(
                sha256(source) == digest,
                "Original candidate changed",
            )

            require(
                sha256(baseline) == baseline_digest,
                "Baseline changed",
            )

            round_dir = output / f"round-{index:02d}"

            round_dir.mkdir(exist_ok=False)

            snapshot = round_dir / "candidate.cpp"

            with snapshot.open("xb") as f:
                f.write(candidate_bytes)

            require(
                sha256(snapshot) == digest,
                "Confirmation snapshot mismatch",
            )

            fresh = GenerationResult(
                workload=workload,
                hypothesis=proposal.hypothesis,
                candidate_path=snapshot,
                candidate_sha256=digest,
                generation_seconds=0.0,
                provider=proposal.provider,
                validated=False,
            )

            stage = "registration"

            registry = CandidateRegistry(workload)

            registration = registry.register(
                fresh,
                candidate_id=winner["candidate_id"],
                origin=winner["origin"],
            )

            stage = "preflight"

            preflight = inspect_candidate(
                snapshot,
                digest,
            )

            require(
                preflight["passed"] is True,
                "Confirmation preflight failed",
            )

            stage = "approval"

            approval = request_approval(
                fresh,
                deepcopy(registration),
                deepcopy(preflight),
            )

            if approval is None:

                raise PermissionError(
                    "Confirmation execution not approved"
                )

            verify_approval(digest, approval)

            stage = "evaluation"

            evaluation = evaluate_registered_candidate(
                registry,
                fresh,
                approval,
                round_dir / "unified",
            )

            entry = {
                "round": index,
                "candidate_sha256": digest,
                "candidate_path": str(snapshot),
                "status": evaluation["status"],
                "accepted": False,
                "evaluation": evaluation,
            }

            results.append(entry)

            if evaluation["status"] == "error":

                stage = (
                    evaluation.get("failure_stage")
                    or "evaluation"
                )

                raise RuntimeError(
                    evaluation.get("error")
                    or "Confirmation evaluation failed"
                )

            stage = "authorization_restoration"

            receipt = evaluation["authorization"]

            require(
                receipt["candidate_sha256"] == digest,
                "Authorization identity mismatch",
            )

            require(
                receipt["execution_authorized"] is False
                and receipt["authorization_revoked"] is True
                and receipt["permanent_allowlist_unchanged"]
                is True
                and receipt["source_integrity_verified"]
                is True,
                "Confirmation authorization not restored",
            )

            registry.verify(fresh)

            require(
                sha256(source) == digest,
                "Original candidate changed",
            )

            require(
                sha256(baseline) == baseline_digest,
                "Baseline changed",
            )

            stage = "benchmark_provenance"

            if evaluation["status"] in (
                "awaiting_confirmation",
                "rejected_performance",
            ):

                validate_benchmark_provenance(
                    fresh,
                    evaluation,
                    source_dir,
                    expected=fingerprint,
                )

            elif evaluation["status"] in (
                "rejected_compilation",
                "rejected_independent_correctness",
                "rejected_extended_correctness",
            ):

                require(
                    evaluation["accepted"] is False,
                    "Inconsistent correctness rejection",
                )

                report["status"] = "confirmation_failed"

                break

            else:

                raise ValueError(
                    "Unexpected confirmation status"
                )

            entry["accepted"] = (
                evaluation["accepted"] is True
            )

            if not entry["accepted"]:

                report["status"] = "confirmation_failed"

                break

        accepted = sum(
            entry["accepted"] is True
            for entry in results
        )

        report["accepted_rounds"] = accepted

        stage = "final_integrity"

        require(
            sha256(source) == digest,
            "Original candidate changed",
        )

        require(
            sha256(baseline) == baseline_digest,
            "Baseline changed",
        )

        if accepted == rounds and len(results) == rounds:

            report["confirmed"] = True

            report["status"] = "confirmed"

            report["selected_for_deployment"] = (
                winner["candidate_id"]
            )

        else:

            report["status"] = "confirmation_failed"

    except Exception as exc:

        report["status"] = "error"

        report["failure_stage"] = stage

        report["error"] = str(exc)

        report["confirmed"] = False

        report["selected_for_deployment"] = "baseline"

    finally:

        report["accepted_rounds"] = sum(
            entry["accepted"] is True
            for entry in results
        )

        speedups = [
            entry["evaluation"]["decision"]["timing"][
                "speedup"
            ]
            for entry in results
            if entry["accepted"] is True
        ]

        report["rounds_completed"] = len(results)

        report["accepted_round_speedups"] = speedups

        report["median_round_speedup"] = (
            median(speedups) if speedups else None
        )

        report["minimum_round_speedup"] = (
            min(speedups) if speedups else None
        )

        report["maximum_round_speedup"] = (
            max(speedups) if speedups else None
        )

        report["wall_seconds"] = (
            time.monotonic() - started
        )

        report["execution_authorized"] = False

        with (
            output / "confirmation-report.json"
        ).open("x") as f:

            json.dump(
                report,
                f,
                indent=2,
                allow_nan=False,
            )

            f.write("\n")

    return report
