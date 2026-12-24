import hashlib
import json

from copy import deepcopy

from agent.feedback_builder import (
    build_failure_feedback,
)


def build_evaluation_feedback(
    attempt,
    proposal,
    report,
):
    if type(attempt) is not int or attempt < 1:
        raise ValueError("Invalid attempt number")

    if not isinstance(report, dict):
        raise ValueError("Invalid evaluation report")

    if report.get("experiment") != (
        "unified-candidate-evaluation"
    ):
        raise ValueError("Unexpected report type")

    digest = proposal.candidate_sha256

    if report.get("candidate_sha256") != digest:
        raise ValueError("Report candidate hash mismatch")

    if report.get("workload") != proposal.workload:
        raise ValueError("Report workload mismatch")

    path = proposal.candidate_path

    if path.is_symlink() or not path.is_file():
        raise ValueError("Invalid candidate source")

    if not 0 < path.stat().st_size <= 256 * 1024:
        raise ValueError("Invalid candidate source size")

    raw = path.read_bytes()

    if not 0 < len(raw) <= 256 * 1024:
        raise ValueError("Invalid candidate source size")

    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Candidate source hash mismatch")

    source = raw.decode("utf-8")

    if report.get("selected_for_deployment") != "baseline":
        raise ValueError("Unexpected deployment selection")

    status = report.get("status")

    if status == "awaiting_confirmation":

        if (
            report.get("accepted") is not True
            or report.get("confirmation_required") is not True
        ):
            raise ValueError("Invalid provisional acceptance")

        return None

    if report.get("accepted") is not False:
        raise ValueError("Invalid rejection status")

    if report.get("confirmation_required") is not False:
        raise ValueError("Unexpected confirmation requirement")

    if status == "rejected_preflight":

        stage = "preflight"

        preflight = report["preflight"]

        if preflight["passed"] is not False:
            raise ValueError("Invalid preflight rejection")

        if report.get("authorization") is not None:
            raise ValueError("Unexpected authorization")

        if report.get("benchmark_executed") is not False:
            raise ValueError("Unexpected benchmark execution")

        evidence = {
            "findings": preflight["findings"],
        }

    elif status == "rejected_compilation":

        stage = "compilation"
        failure = report.get("compilation_failure")

        if not isinstance(failure, dict):
            raise ValueError("Missing compilation evidence")

        if not (
            failure.get("status") == "rejected_compilation"
            and failure.get("candidate_sha256") == digest
            and failure.get("candidate_fault_established") is True
            and failure.get("compilation_failed") is True
            and failure.get("container_removed") is True
            and failure.get("source_integrity_verified") is True
            and failure.get("timed_out") is False
            and failure.get("output_limit_exceeded") is False
            and failure.get("exit_code") == 20
            and failure.get("stdout_bytes") == 0
            and failure.get("benchmark_executed") is False
            and report.get("benchmark_executed") is False
            and report.get("extended_evaluation") is None
            and report.get("decision") is None
        ):
            raise ValueError("Invalid compilation evidence")

        diagnostic = failure.get("diagnostic")

        if not isinstance(diagnostic, str) or not diagnostic.strip():
            raise ValueError("Missing compiler diagnostic")

        evidence = {
            "diagnostic": diagnostic,
        }

    elif status == "rejected_independent_correctness":

        stage = "correctness"

        summary = report["independent_correctness"]

        if (
            summary["all_passed"] is not False
            or summary["failed"] < 1
        ):
            raise ValueError("Invalid correctness rejection")

        if report.get("benchmark_executed") is not False:
            raise ValueError("Unexpected benchmark execution")

        failing_cases = []

        for entry in report["independent_cases"]:

            result = entry["result"]

            if result["status"] != "completed":
                raise ValueError("Incomplete oracle execution")

            if result["candidate_sha256"] != digest:
                raise ValueError("Oracle candidate mismatch")

            correctness = result["correctness"]

            passed = (
                correctness["passed"] is True
                and correctness["output_correct"] is True
                and correctness["input_unchanged"] is True
                and correctness["mismatches"] == 0
                and correctness["elements_checked"]
                == entry["size"] ** 2
            )

            if not passed:
                failing_cases.append({
                    "size": entry["size"],
                    "seed": entry["seed"],
                    "pattern": entry["pattern"],
                    "correctness": deepcopy(correctness),
                })

        if not failing_cases:
            raise ValueError("Missing failing cases")

        evidence = {
            "correctness_stage": "independent",
            "summary": deepcopy(summary),
            "failing_cases": failing_cases,
            "benchmark_executed": False,
        }

    elif status == "rejected_extended_correctness":

        stage = "correctness"

        extended = report["extended_evaluation"]

        if extended["candidate_sha256"] != digest:
            raise ValueError("Extended candidate mismatch")

        correctness = extended["correctness"]

        if correctness["failed"] < 1:
            raise ValueError("Missing correctness failures")

        if (
            report.get("benchmark_executed") is not False
            or extended.get("benchmark_executed") is not False
        ):
            raise ValueError("Unexpected benchmark execution")

        evidence = {
            "correctness_stage": "extended",
            "summary": deepcopy(correctness),
            "benchmark_executed": False,
        }

    elif status == "rejected_performance":

        stage = "performance"

        independent = report["independent_correctness"]
        extended = report["extended_evaluation"]
        decision = report["decision"]

        if independent["all_passed"] is not True:
            raise ValueError("Independent correctness not passed")

        if extended["candidate_sha256"] != digest:
            raise ValueError("Extended candidate mismatch")

        if extended["correctness"]["failed"] != 0:
            raise ValueError("Extended correctness not passed")

        if extended.get("contract_validated") is not True:
            raise ValueError("Evaluation contract not validated")

        if (
            report.get("benchmark_executed") is not True
            or extended.get("benchmark_executed") is not True
        ):
            raise ValueError("Missing benchmark execution")

        if decision != extended["decision"]:
            raise ValueError("Decision mismatch")

        if decision["accepted"] is not False:
            raise ValueError("Invalid performance rejection")

        evidence = {
            "timing": deepcopy(decision["timing"]),
            "reason": decision["reason"],
        }

    elif status == "error":

        # Do not blame the candidate without sufficient
        # evidence distinguishing compiler and infrastructure
        # failures.
        stage = "infrastructure"

        diagnostic = report.get("error")

        if not isinstance(diagnostic, str) or not diagnostic.strip():
            raise ValueError("Missing error diagnostic")

        evidence = {
            "diagnostic": (
                f"Evaluation stage: "
                f"{report.get('failure_stage')}\n"
                f"{diagnostic}"
            ),
        }

    else:
        raise ValueError("Unsupported evaluation outcome")

    if stage not in ("preflight", "infrastructure"):

        receipt = report.get("authorization")

        if not isinstance(receipt, dict):
            raise ValueError("Missing authorization receipt")

        if receipt.get("candidate_sha256") != digest:
            raise ValueError("Authorization candidate mismatch")

        for key in (
            "authorization_revoked",
            "permanent_allowlist_unchanged",
            "source_integrity_verified",
        ):
            if receipt.get(key) is not True:
                raise ValueError(
                    f"Authorization verification failed: {key}"
                )

        if receipt.get("execution_authorized") is not False:
            raise ValueError("Authorization remains active")

    feedback = build_failure_feedback(
        attempt=attempt,
        stage=stage,
        evidence=evidence,
        candidate_sha256=digest,
        candidate_source=source,
    )

    feedback["evaluation_status"] = status
    feedback["evaluation_failure_stage"] = (
        report.get("failure_stage")
    )

    feedback["measurement_origin"] = (
        (report.get("extended_evaluation") or {})
        .get("measurement_origin")
    )

    registration = report.get("registration") or {}

    feedback["candidate_id"] = registration.get(
        "candidate_id"
    )

    feedback["candidate_origin"] = registration.get(
        "origin"
    )

    feedback["optimization_hypothesis"] = (
        proposal.hypothesis
    )

    feedback["correctness_summary"] = {
        "independent": deepcopy(
            report.get("independent_correctness")
        ),
        "extended": deepcopy(
            (report.get("extended_evaluation") or {})
            .get("correctness")
        ),
    }

    feedback["benchmark_executed"] = report.get(
        "benchmark_executed"
    )

    feedback["selected_for_deployment"] = "baseline"

    json.dumps(feedback, allow_nan=False)

    return feedback
