import json
import time

from pathlib import Path

from agent import real_evaluator, oracle_executor
from agent.static_preflight import inspect_candidate
from agent.scoped_authorization import authorize_candidate
from agent.evaluation_contract import validate_evaluation
from agent.transpose_oracle import TestCase
from agent.workload_oracle import resolve_oracle
from agent.workload import get_workload


# Compatibility alias for existing consumers.
INDEPENDENT_CASES = tuple(
    TestCase(*case)
    for case in get_workload("transpose").independent_cases
)


def evaluate_registered_candidate(
    registry,
    proposal,
    approval,
    output_dir,
):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)

    start = time.monotonic()
    receipt = None
    stage = "registration"

    report = {
        "experiment": "unified-candidate-evaluation",
        "workload": proposal.workload,
        "candidate_sha256": proposal.candidate_sha256,
        "status": "started",
        "registration": None,
        "preflight": None,
        "authorization": None,
        "independent_cases": [],
        "independent_correctness": None,
        "extended_evaluation": None,
        "benchmark_executed": None,
        "decision": None,
        "accepted": False,
        "provisional_candidate": None,
        "confirmation_required": False,
        "selected_for_deployment": "baseline",
        "new_inference_executed": False,
        "failure_stage": None,
        "error": None,
    }

    try:
        if proposal.workload != "transpose":
            raise ValueError("Unsupported workload")

        workload = get_workload(proposal.workload)
        workload.require_pipeline_support()
        oracle_backend = resolve_oracle(workload)

        independent_cases = tuple(
            TestCase(*case)
            for case in workload.independent_cases
        )

        if proposal.validated is not False:
            raise ValueError("Unexpected validation status")

        record = registry.verify(proposal)
        report["registration"] = record

        stage = "preflight"

        preflight = inspect_candidate(
            proposal.candidate_path,
            proposal.candidate_sha256,
        )

        report["preflight"] = preflight

        if preflight["passed"] is not True:
            report["status"] = "rejected_preflight"
            report["failure_stage"] = stage
            report["benchmark_executed"] = False
            return report

        stage = "authorization"

        with authorize_candidate(
            registry,
            proposal,
            approval,
        ) as receipt:

            report["authorization"] = receipt

            if receipt["execution_authorized"] is not True:
                raise PermissionError(
                    "Authorization not established"
                )

            stage = "independent_correctness"

            for index, case in enumerate(
                independent_cases, start=1
            ):
                registry.verify(proposal)

                values = oracle_backend.generate_input(case)

                result = oracle_executor.execute_oracle(
                    proposal.candidate_path,
                    values,
                    case.size,
                    output / f"oracle-{index:02d}",
                )

                entry = {
                    "case": index,
                    "size": case.size,
                    "seed": case.seed,
                    "pattern": case.pattern,
                    "result": result,
                }

                report["independent_cases"].append(entry)

                if result.get("status") == "rejected_compilation":
                    if not (
                        result.get("candidate_sha256")
                        == proposal.candidate_sha256
                        and result.get("candidate_fault_established") is True
                        and result.get("compilation_failed") is True
                        and result.get("container_removed") is True
                        and result.get("source_integrity_verified") is True
                        and result.get("timed_out") is False
                        and result.get("output_limit_exceeded") is False
                        and result.get("exit_code") == 20
                        and result.get("stdout_bytes") == 0
                        and result.get("benchmark_executed") is False
                        and isinstance(result.get("diagnostic"), str)
                        and result["diagnostic"].strip()
                    ):
                        raise RuntimeError(
                            "Unverified compilation rejection"
                        )

                    report["status"] = "rejected_compilation"
                    report["failure_stage"] = "compilation"
                    report["benchmark_executed"] = False
                    report["compilation_failure"] = result
                    break

                if result["status"] != "completed":
                    raise RuntimeError(
                        result.get(
                            "error",
                            "Independent oracle failed",
                        )
                    )

                if result["candidate_sha256"] != (
                    proposal.candidate_sha256
                ):
                    raise ValueError(
                        "Oracle candidate hash mismatch"
                    )

                if result["container_removed"] is not True:
                    raise RuntimeError(
                        "Oracle cleanup not verified"
                    )

                if result["source_integrity_verified"] is not True:
                    raise RuntimeError(
                        "Oracle source integrity not verified"
                    )

                if result["timed_out"] is not False:
                    raise RuntimeError("Oracle timed out")

                if result["output_limit_exceeded"] is not False:
                    raise RuntimeError(
                        "Oracle output limit exceeded"
                    )

                correctness = result["correctness"]

                if (
                    correctness["passed"] is not True
                    or correctness["output_correct"] is not True
                    or correctness["input_unchanged"] is not True
                    or correctness["mismatches"] != 0
                    or correctness["elements_checked"]
                    != workload.output_elements(case.size)
                ):
                    report["status"] = (
                        "rejected_independent_correctness"
                    )
                    report["failure_stage"] = stage
                    report["benchmark_executed"] = False
                    break

            completed = [
                item["result"]["correctness"]
                for item in report["independent_cases"]
                if item["result"]["status"] == "completed"
            ]

            passed = sum(
                item["passed"] is True
                and item["output_correct"] is True
                and item["input_unchanged"] is True
                and item["mismatches"] == 0
                and item["elements_checked"]
                == workload.output_elements(entry["size"])
                for item, entry in zip(
                    completed,
                    report["independent_cases"],
                )
            )

            report["independent_correctness"] = {
                "planned_cases": workload.expected_independent_cases,
                "completed_cases": len(completed),
                "passed": passed,
                "failed": len(completed) - passed,
                "elements_checked": sum(
                    item["elements_checked"]
                    for item in completed
                ),
                "mismatches": sum(
                    item["mismatches"]
                    for item in completed
                ),
                "all_passed": (
                    passed == workload.expected_independent_cases
                ),
            }

            if report["independent_correctness"]["all_passed"] and report["status"] != "rejected_compilation":
                stage = "extended_evaluation"

                registry.verify(proposal)

                evaluation = real_evaluator.evaluate_proposal(
                    proposal
                )

                report["extended_evaluation"] = evaluation

                if evaluation["status"] != "completed":
                    raise RuntimeError(
                        "Extended evaluation did not complete"
                    )

                stage = "evaluation_contract"

                validated = validate_evaluation(
                    proposal,
                    evaluation,
                )

                decision = validated["decision"]

                correctness = evaluation["correctness"]

                if evaluation["benchmark_executed"] is not (
                    correctness["failed"] == 0
                ):
                    raise ValueError(
                        "Benchmark gate inconsistency"
                    )

                report["benchmark_executed"] = (
                    evaluation["benchmark_executed"]
                )

                report["decision"] = decision

                report["accepted"] = (
                    decision["accepted"] is True
                )

                if report["accepted"]:
                    report["status"] = (
                        "awaiting_confirmation"
                    )

                    report["confirmation_required"] = True

                    report["provisional_candidate"] = {
                        "candidate_id": record["candidate_id"],
                        "candidate_sha256":
                            proposal.candidate_sha256,
                        "candidate_path":
                            str(proposal.candidate_path),
                        "origin": record["origin"],
                    }

                elif correctness["failed"]:
                    report["status"] = (
                        "rejected_extended_correctness"
                    )
                    report["failure_stage"] = (
                        "extended_correctness"
                    )

                else:
                    report["status"] = (
                        "rejected_performance"
                    )
                    report["failure_stage"] = "performance"

            stage = "authorization_restoration"

        for key in (
            "authorization_revoked",
            "permanent_allowlist_unchanged",
            "source_integrity_verified",
        ):
            if receipt[key] is not True:
                raise RuntimeError(
                    f"Authorization verification failed: {key}"
                )

        if receipt["execution_authorized"] is not False:
            raise RuntimeError(
                "Execution authorization remains active"
            )

        registry.verify(proposal)

    except Exception as exc:
        report["status"] = "error"
        report["failure_stage"] = stage
        report["error"] = str(exc)
        report["accepted"] = False
        report["provisional_candidate"] = None
        report["confirmation_required"] = False

    finally:
        report["authorization"] = receipt

        report["wall_seconds"] = (
            time.monotonic() - start
        )

        report["selected_for_deployment"] = "baseline"

        with (output / "unified-report.json").open("x") as f:
            json.dump(report, f, indent=2)
            f.write("\n")

    return report
