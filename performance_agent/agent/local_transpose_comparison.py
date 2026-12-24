"""Direct paired comparison for approved transpose candidates."""

import hashlib
import json
import statistics

from pathlib import Path

from agent.local_transpose_adapter import (
    evaluate_transpose,
    verify_candidate,
)
from agent.scoped_authorization import approval_phrase
from agent.deterministic_generator import render_transpose
from agent.shared_kernel_evaluator import execute
from agent.separate_compilation import build_separate_command
from agent.matmul_evaluator import summarize_pairs


def digest(data):
    return hashlib.sha256(data).hexdigest()


def reference_source():

    return render_transpose({
        "id": "tile8-ji",
        "origin": "deterministic",
        "strategy": "tiled_loop_interchange",
        "parameters": {
            "tile_size": 8,
            "loop_order": "ji",
        },
    }).encode("utf-8")


def benchmark_runner(seed):

    if seed not in (7, 21, 42, 99):
        raise ValueError("Unsupported seed")

    path = (
        Path(__file__).resolve().parent.parent
        / "workloads/transpose/benchmark.cpp"
    )

    source = path.read_text()

    assert source.count("std::mt19937 rng(42);") == 1

    return source.replace(
        "std::mt19937 rng(42);",
        f"std::mt19937 rng({seed});",
    ).encode("utf-8")


def parse_benchmark(payload):

    lines = payload.decode("utf-8").splitlines()

    if len(lines) != 13:
        raise ValueError("Unexpected benchmark output")

    if lines[0] != "INITIAL_CORRECTNESS,PASS":
        raise ValueError("Initial correctness failed")

    if lines[1] != "trial,baseline_s,optimized_s,correct":
        raise ValueError("Invalid benchmark header")

    if lines[-1] != "FINAL_CORRECTNESS,PASS":
        raise ValueError("Final correctness failed")

    reference = []
    candidate = []

    for index, line in enumerate(lines[2:-1], 1):

        trial, ref, cand, verdict = line.split(",")

        if int(trial) != index or verdict != "PASS":
            raise ValueError("Invalid benchmark trial")

        reference.append(float(ref))
        candidate.append(float(cand))

    return summarize_pairs(reference, candidate)


def compare(
    candidate, sha, output, approval, seed=42
):

    data = verify_candidate(candidate, sha)

    if approval != approval_phrase(sha):
        raise PermissionError("Explicit approval required")

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)

    result = {
        "workload": "transpose",
        "candidate_sha256": sha,
        "reference_strategy": "tile8-ji",
        "confirmed": False,
        "seed": seed,
        "status": "started",
    }

    try:

        evaluation = evaluate_transpose(
            candidate,
            sha,
            output / "independent-evaluation",
            approval,
        )

        result["independent_evaluation"] = evaluation

        if evaluation["status"] == "error":
            raise RuntimeError(evaluation.get("error"))

        evidence = evaluation.get("evaluation", {})

        independent = evidence.get(
            "independent_correctness", {}
        )

        extended = evidence.get(
            "extended_evaluation", {}
        ).get("correctness", {})

        if (
            independent.get("all_passed") is not True
            or independent.get("completed_cases") != 13
            or independent.get("failed") != 0
            or extended.get("passed") != 240
            or extended.get("failed") != 0
        ):
            result["status"] = "rejected_correctness"

        else:

            verify_candidate(candidate, sha)

            reference = reference_source()

            if reference.count(b"void optimized(") != 1:
                raise RuntimeError("Reference ABI mismatch")

            # Rename only the trusted reference function
            # to match the existing benchmark runner.
            renamed = reference.replace(
                b"void optimized(",
                b"void baseline(",
                1,
            )

            result["reference_sha256"] = digest(reference)
            result["compiled_reference_sha256"] = digest(renamed)

            payload = execute(
                output / "direct-benchmark",
                {
                    "candidate.cpp": data,
                    "reference.cpp": renamed,
                    "runner.cpp": benchmark_runner(seed),
                },
                build_separate_command,
                16384,
            )

            benchmark = parse_benchmark(payload)

            benchmark["candidate_sha256"] = sha
            benchmark["reference_strategy"] = "tile8-ji"
            benchmark["reference_sha256"] = digest(reference)
            benchmark["seed"] = seed

            result["benchmark"] = benchmark

            result["status"] = (
                "awaiting_confirmation"
                if benchmark["accepted"] is True
                else "rejected_performance"
            )

        verify_candidate(candidate, sha)

    except Exception as exc:

        result["status"] = "error"
        result["error"] = repr(exc)

    finally:

        with (output / "comparison-report.json").open("x") as f:
            json.dump(result, f, indent=2)

    return result


def confirm(
    candidate, sha, output, approval, provisional
):

    verify_candidate(candidate, sha)

    if approval != approval_phrase(sha):
        raise PermissionError("Explicit approval required")

    if (
        provisional.get("candidate_sha256") != sha
        or provisional.get("status") != "awaiting_confirmation"
        or provisional.get("benchmark", {}).get("accepted")
        is not True
    ):
        raise ValueError("Invalid provisional result")

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)

    result = {
        "candidate_sha256": sha,
        "reference_strategy": "tile8-ji",
        "confirmed": False,
        "rounds": [],
        "status": "started",
    }

    try:

        for seed in (7, 21, 99):

            measured = compare(
                candidate,
                sha,
                output / f"seed-{seed}",
                approval,
                seed=seed,
            )

            result["rounds"].append(measured)

            if measured["status"] == "error":
                raise RuntimeError(measured.get("error"))

            if measured["status"] != "awaiting_confirmation":
                result["status"] = "confirmation_rejected"
                break

        else:

            result["median_speedup"] = statistics.median(
                r["benchmark"]["speedup"]
                for r in result["rounds"]
            )

            result["confirmed"] = True
            result["status"] = "confirmed"

    except Exception as exc:

        result["status"] = "error"
        result["confirmed"] = False
        result["error"] = repr(exc)

    finally:

        with (output / "confirmation-report.json").open("x") as f:
            json.dump(result, f, indent=2)

    return result
