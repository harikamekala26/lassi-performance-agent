"""Execution adapters for reviewed shared-kernel candidates."""

import hashlib
import json
import statistics

from pathlib import Path

from agent import shared_kernel_evaluator as ev
from agent import reviewed_kernel_source as auth

WORKLOADS = ("stencil", "reduction")
CONFIRMATION_SEEDS = (7, 21, 99)


def verify_candidate(workload, candidate, sha):
    if workload not in WORKLOADS:
        raise ValueError("Unsupported shared workload")

    candidate = Path(candidate)

    data = auth.authorize_reviewed_source(
        workload, candidate, sha
    )

    if hashlib.sha256(data).hexdigest() != sha:
        raise PermissionError("Candidate identity mismatch")

    return data


def reference_strategy(workload, reference):
    if reference.get("confirmed") is not True:
        raise ValueError("Unvalidated reference")

    strategy = reference["selected"]

    ev.trusted_source(workload, strategy)

    return strategy


def evaluate_shared(
    workload, candidate, sha, output, reference
):
    data = verify_candidate(workload, candidate, sha)
    strategy = reference_strategy(workload, reference)

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)

    report = {
        "workload": workload,
        "candidate_sha256": sha,
        "reference_strategy": strategy,
        "status": "started",
    }

    args = {
        "candidate_path": candidate,
        "approved_sha256": sha,
    }

    try:
        correctness = ev.evaluate_correctness(
            workload,
            "llm-reviewed",
            output / "correctness",
            **args,
        )

        report["correctness"] = correctness

        if correctness.get("candidate_sha256") != sha:
            raise RuntimeError("Correctness identity mismatch")

        if correctness.get("passed") is not True:
            report["status"] = "rejected_correctness"
        else:
            benchmark = ev.evaluate_performance(
                workload,
                "llm-reviewed",
                output / "benchmark",
                correctness,
                seed=42,
                reference_strategy=strategy,
                **args,
            )

            report["benchmark"] = benchmark

            if benchmark.get("candidate_sha256") != sha:
                raise RuntimeError("Benchmark identity mismatch")

            report["status"] = (
                "awaiting_confirmation"
                if benchmark.get("accepted") is True
                else "rejected_performance"
            )

        if verify_candidate(workload, candidate, sha) != data:
            raise RuntimeError("Source integrity failure")

    except Exception as exc:
        report["status"] = "error"
        report["error"] = str(exc)

    with (output / "adapter-report.json").open("x") as f:
        json.dump(report, f, indent=2)

    return report


def confirm_shared(
    workload, candidate, sha, output, result, reference
):
    data = verify_candidate(workload, candidate, sha)
    strategy = reference_strategy(workload, reference)

    if (
        result.get("candidate_sha256") != sha
        or result.get("status") != "awaiting_confirmation"
        or result.get("correctness", {}).get("passed") is not True
        or result.get("benchmark", {}).get("accepted") is not True
        or result.get("reference_strategy") != strategy
    ):
        raise ValueError("Invalid provisional evaluation")

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)

    report = {
        "workload": workload,
        "candidate_sha256": sha,
        "reference_strategy": strategy,
        "status": "started",
        "confirmed": False,
        "rounds": [],
    }

    args = {
        "candidate_path": candidate,
        "approved_sha256": sha,
    }

    try:
        for seed in CONFIRMATION_SEEDS:
            folder = output / f"seed-{seed}"
            folder.mkdir()

            correctness = ev.evaluate_correctness(
                workload,
                "llm-reviewed",
                folder / "correctness",
                **args,
            )

            round_report = {
                "seed": seed,
                "correctness": correctness,
            }

            report["rounds"].append(round_report)

            if correctness.get("candidate_sha256") != sha:
                raise RuntimeError("Correctness identity mismatch")

            if correctness.get("passed") is not True:
                report["status"] = "rejected_correctness"
                break

            benchmark = ev.evaluate_performance(
                workload,
                "llm-reviewed",
                folder / "benchmark",
                correctness,
                seed=seed,
                reference_strategy=strategy,
                **args,
            )

            round_report["benchmark"] = benchmark

            if benchmark.get("candidate_sha256") != sha:
                raise RuntimeError("Benchmark identity mismatch")

            if benchmark.get("accepted") is not True:
                report["status"] = "rejected_performance"
                break

        if report["status"] == "started":
            report["median_speedup"] = statistics.median(
                r["benchmark"]["speedup"]
                for r in report["rounds"]
            )
            report["status"] = "confirmed"
            report["confirmed"] = True

        if verify_candidate(workload, candidate, sha) != data:
            raise RuntimeError("Source integrity failure")

    except Exception as exc:
        report["status"] = "error"
        report["confirmed"] = False
        report.pop("median_speedup", None)
        report["error"] = str(exc)

    with (output / "confirmation-report.json").open("x") as f:
        json.dump(report, f, indent=2)

    return report
