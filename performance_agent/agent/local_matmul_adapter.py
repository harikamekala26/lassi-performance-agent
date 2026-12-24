"""Exact-source adapter for local matmul recovery."""

import hashlib
import json
import statistics

from pathlib import Path

from agent import matmul_evaluator as mm


def verify_candidate(candidate, sha):

    candidate = Path(candidate)

    if candidate.is_symlink() or not candidate.is_file():
        raise ValueError("Invalid candidate path")

    data = candidate.read_bytes()

    if not 0 < len(data) <= mm.MAX_SOURCE_BYTES:
        raise ValueError("Invalid candidate size")

    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError("Candidate hash mismatch")

    return data


def reference_strategy(reference):

    if reference.get("confirmed") is not True:
        raise ValueError("Unconfirmed reference")

    strategy = reference.get("selected")

    if strategy not in ("baseline", "loop_interchange"):
        raise ValueError("Unsupported matmul reference")

    return strategy


def evaluate_matmul(
    workload, candidate, sha, output, reference
):

    if workload != "matmul":
        raise ValueError("Unsupported workload")

    data = verify_candidate(candidate, sha)
    strategy = reference_strategy(reference)

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)

    original = mm.REVIEWED_LLM_HASH

    result = {
        "workload": workload,
        "candidate_sha256": sha,
        "reference_strategy": strategy,
        "status": "started",
        "confirmed": False,
    }

    try:
        mm.REVIEWED_LLM_HASH = sha

        correctness = mm.evaluate_correctness(
            candidate,
            output / "correctness",
            approved_sha256=sha,
        )

        if correctness["candidate_sha256"] != sha:
            raise RuntimeError("Correctness identity mismatch")

        result["correctness"] = correctness

        if correctness["passed"] is not True:

            result["status"] = "rejected_correctness"

        else:

            verify_candidate(candidate, sha)

            benchmark = mm.evaluate_performance(
                candidate,
                output / "benchmark",
                correctness,
                approved_sha256=sha,
                reference_strategy=strategy,
                seed=42,
            )

            if benchmark["candidate_sha256"] != sha:
                raise RuntimeError("Benchmark identity mismatch")

            result["benchmark"] = benchmark

            result["status"] = (
                "awaiting_confirmation"
                if benchmark["accepted"] is True
                else "rejected_performance"
            )

        if verify_candidate(candidate, sha) != data:
            raise RuntimeError("Candidate changed")

    except Exception as exc:

        result["status"] = "error"
        result["error"] = repr(exc)

    finally:

        mm.REVIEWED_LLM_HASH = original

        result["original_allowlist_restored"] = (
            mm.REVIEWED_LLM_HASH == original
        )

        with (output / "adapter-report.json").open("x") as f:
            json.dump(result, f, indent=2)

    return result


def confirm_matmul(
    workload, candidate, sha, output, result, reference
):

    if workload != "matmul":
        raise ValueError("Unsupported workload")

    verify_candidate(candidate, sha)

    strategy = reference_strategy(reference)

    if (
        result.get("candidate_sha256") != sha
        or result.get("status") != "awaiting_confirmation"
        or result.get("reference_strategy") != strategy
        or result.get("correctness", {}).get("passed") is not True
        or result.get("benchmark", {}).get("accepted") is not True
    ):
        raise ValueError("Invalid provisional result")

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)

    original = mm.REVIEWED_LLM_HASH

    confirmation = {
        "workload": workload,
        "candidate_sha256": sha,
        "reference_strategy": strategy,
        "rounds": [],
        "confirmed": False,
        "status": "started",
    }

    try:

        mm.REVIEWED_LLM_HASH = sha

        for seed in (7, 21, 99):

            verify_candidate(candidate, sha)

            folder = output / f"seed-{seed}"

            correctness = mm.evaluate_correctness(
                candidate,
                folder / "correctness",
                approved_sha256=sha,
            )

            if correctness["candidate_sha256"] != sha:
                raise RuntimeError("Correctness identity mismatch")

            record = {
                "seed": seed,
                "correctness": correctness,
            }

            confirmation["rounds"].append(record)

            if correctness["passed"] is not True:
                confirmation["status"] = "confirmation_rejected"
                break

            benchmark = mm.evaluate_performance(
                candidate,
                folder / "benchmark",
                correctness,
                approved_sha256=sha,
                reference_strategy=strategy,
                seed=seed,
            )

            if benchmark["candidate_sha256"] != sha:
                raise RuntimeError("Benchmark identity mismatch")

            record["benchmark"] = benchmark

            if benchmark["accepted"] is not True:
                confirmation["status"] = "confirmation_rejected"
                break

        else:

            confirmation["confirmed"] = True
            confirmation["status"] = "confirmed"

            confirmation["median_speedup"] = statistics.median(
                r["benchmark"]["speedup"]
                for r in confirmation["rounds"]
            )

        verify_candidate(candidate, sha)

    except Exception as exc:

        confirmation["status"] = "error"
        confirmation["confirmed"] = False
        confirmation["error"] = repr(exc)

    finally:

        mm.REVIEWED_LLM_HASH = original

        confirmation["original_allowlist_restored"] = (
            mm.REVIEWED_LLM_HASH == original
        )

        with (output / "confirmation-report.json").open("x") as f:
            json.dump(confirmation, f, indent=2)

    return confirmation
