"""Bounded, approval-gated local optimization orchestration."""

import hashlib
import json
import time

from pathlib import Path

from agent.local_workload_controller import validate_request
from agent.local_optimization_feedback import (
    duplicate_feedback,
    build_feedback,
    next_action,
)

MAX_SOURCE_BYTES = 256 * 1024
MAX_ATTEMPTS = 10


def digest(source):
    return hashlib.sha256(source).hexdigest()


def save_json(path, value):
    with Path(path).open("x") as handle:
        json.dump(value, handle, indent=2)


def validate_source(source):
    if not isinstance(source, str):
        raise ValueError("Candidate must be source text")

    data = source.encode("utf-8")

    if not data or len(data) > MAX_SOURCE_BYTES:
        raise ValueError("Invalid source size")

    if not source.strip() or chr(0) in source:
        raise ValueError("Invalid candidate source")

    return data


def run_recovery(
    workload,
    mode,
    output,
    baseline_source,
    deterministic_sources,
    generate,
    request_approval,
    evaluate,
    confirm,
    reference,
    max_attempts=3,
):
    """Coordinate candidates using trusted execution adapters.

    Approval callbacks authorize an exact source hash.
    Evaluation adapters must independently enforce execution
    authorization and verify correctness and performance.
    """

    validate_request(workload, mode)

    if (
        type(max_attempts) is not int
        or not 1 <= max_attempts <= MAX_ATTEMPTS
    ):
        raise ValueError("Invalid attempt budget")

    validate_source(baseline_source)

    if reference.get("confirmed") is not True:
        raise ValueError("Validated reference required")

    if mode == "llm-only" and deterministic_sources:
        raise ValueError("Deterministic hints in LLM-only mode")

    if (
        mode == "llm-only"
        and reference.get("selected") != "baseline"
    ):
        raise ValueError("LLM-only requires baseline reference")

    known = {"baseline": baseline_source}

    for name, source in deterministic_sources.items():
        validate_source(source)
        if name == "baseline":
            raise ValueError("Reserved source name")
        known[name] = source

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)

    started = time.monotonic()

    report = {
        "workload": workload,
        "mode": mode,
        "status": "started",
        "reference": reference,
        "selected": reference["selected"],
        "confirmed": False,
        "attempts": [],
        "model_calls": 0,
        "max_attempts": max_attempts,
        "human_approval_required": True,
    }

    feedback = None
    parent = None

    try:
        if mode == "deterministic-only":
            report["status"] = "reference_retained"
            return report

        for attempt in range(1, max_attempts + 1):
            folder = output / f"attempt-{attempt}"
            folder.mkdir()

            record = {
                "attempt": attempt,
                "workload": workload,
                "mode": mode,
                "parent_sha256": (
                    digest(parent.encode("utf-8"))
                    if parent is not None else None
                ),
                "candidate_sha256": None,
                "kernel_execution_authorized": False,
            }

            report["attempts"].append(record)

            context = {
                "workload": workload,
                "mode": mode,
                "attempt": attempt,
                "baseline_source": baseline_source,
                "deterministic_sources": deterministic_sources,
                "reference": reference,
                "parent_source": parent,
                "feedback": feedback,
            }

            save_json(folder / "generation-context.json", context)

            report["model_calls"] += 1
            source = generate(context)

            try:
                data = validate_source(source)
            except (ValueError, UnicodeError) as exc:
                record["status"] = "rejected_generation_format"
                record["diagnostic"] = str(exc)
            else:
                sha = digest(data)

                candidate = folder / "candidate.cpp"

                with candidate.open("xb") as handle:
                    handle.write(data)

                record["candidate_sha256"] = sha
                record["candidate_path"] = str(candidate.resolve())

                duplicate = duplicate_feedback(source, known)

                if duplicate is not None:
                    record.update(duplicate)
                else:
                    known[f"attempt-{attempt}"] = source
                    parent = source

                    approval = request_approval(
                        workload, candidate, sha
                    )

                    if candidate.is_symlink():
                        raise PermissionError("Candidate symlink")

                    if candidate.read_bytes() != data:
                        raise PermissionError(
                            "Candidate changed during approval"
                        )

                    if approval != sha:
                        record["status"] = "rejected_static_review"
                        record["diagnostic"] = (
                            "Exact source hash was not approved"
                        )
                        report["status"] = "approval_required"
                    else:
                        record["kernel_execution_authorized"] = True

                        result = evaluate(
                            workload,
                            candidate,
                            sha,
                            folder / "evaluation",
                            reference,
                        )

                        if result.get("candidate_sha256") != sha:
                            raise RuntimeError(
                                "Evaluation identity mismatch"
                            )

                        record["evaluation"] = result
                        record["status"] = result["status"]

                        if record["status"] == "awaiting_confirmation":
                            if result["correctness"]["passed"] is not True:
                                raise RuntimeError(
                                    "Missing correctness acceptance"
                                )

                            if result["benchmark"]["accepted"] is not True:
                                raise RuntimeError(
                                    "Missing performance acceptance"
                                )

                            confirmation = confirm(
                                workload,
                                candidate,
                                sha,
                                folder / "confirmation",
                                result,
                                reference,
                            )

                            if confirmation.get("candidate_sha256") != sha:
                                raise RuntimeError(
                                    "Confirmation identity mismatch"
                                )

                            record["confirmation"] = confirmation

                            if confirmation.get("status") == "error":
                                raise RuntimeError(
                                    "Confirmation infrastructure error"
                                )

                            if (
                                confirmation.get("confirmed") is True
                                and confirmation.get("status") == "confirmed"
                            ):
                                record["status"] = "confirmed"
                                report["selected"] = "llm-reviewed"
                                report["selected_sha256"] = sha
                                report["confirmed"] = True
                                report["status"] = "confirmed"
                            else:
                                record["status"] = "confirmation_rejected"
                                report["status"] = "reference_retained"

                        if candidate.read_bytes() != data:
                            raise RuntimeError(
                                "Candidate source integrity failure"
                            )

            if record["status"] in (
                "confirmed",
                "confirmation_rejected",
            ):
                save_json(folder / "attempt-report.json", record)
                break

            evidence = dict(record.get("evaluation", record))

            feedback = build_feedback(
                workload, attempt, evidence
            )

            record["feedback"] = feedback

            action = next_action(
                feedback, attempt, max_attempts
            )

            record["next_action"] = action

            save_json(folder / "attempt-report.json", record)

            if report["status"] == "approval_required":
                break

            if action != "regenerate":
                report["status"] = (
                    "error"
                    if action == "stop_infrastructure_error"
                    else "reference_retained"
                )
                break

        if report["status"] == "started":
            report["status"] = "reference_retained"

    except Exception as exc:
        report["status"] = "error"
        report["error"] = str(exc)
        report["selected"] = reference["selected"]
        report["confirmed"] = False
        report.pop("selected_sha256", None)

    finally:
        report["wall_seconds"] = time.monotonic() - started
        save_json(output / "recovery-controller-report.json", report)

    return report
