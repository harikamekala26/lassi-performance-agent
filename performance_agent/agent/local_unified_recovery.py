"""Unified local recovery dispatch across four workloads."""

import hashlib
import json
import statistics

from pathlib import Path

from agent.local_recovery_controller import run_recovery
from agent.local_execution_adapter import (
    evaluate_shared,
    confirm_shared,
)
from agent.local_matmul_adapter import (
    evaluate_matmul,
    confirm_matmul,
)
from agent.local_transpose_comparison import (
    compare,
    reference_source,
)
from agent.scoped_authorization import approval_phrase


WORKLOADS = (
    "transpose",
    "matmul",
    "stencil",
    "reduction",
)

SEEDS = (7, 21, 99)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def snapshot(candidate, sha, folder):

    candidate = Path(candidate)

    if candidate.is_symlink() or not candidate.is_file():
        raise ValueError("Invalid candidate path")

    data = candidate.read_bytes()

    if not 0 < len(data) <= 256 * 1024:
        raise ValueError("Invalid candidate size")

    if digest(data) != sha:
        raise ValueError("Candidate identity mismatch")

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)

    target = folder / "candidate.cpp"

    with target.open("xb") as f:
        f.write(data)

    return target


def validate_reference(workload, reference):

    if workload not in WORKLOADS:
        raise ValueError("Unsupported workload")

    if reference.get("confirmed") is not True:
        raise ValueError("Unconfirmed reference")

    if workload == "transpose":

        if reference.get("selected") != "tile8-ji":
            raise ValueError(
                "Transpose currently requires tile8-ji"
            )

        expected = digest(reference_source())

        if reference.get("candidate_sha256") != expected:
            raise ValueError("Reference identity mismatch")


def normalize_transpose(raw):

    result = dict(raw)

    evidence = raw.get(
        "independent_evaluation", {}
    ).get("evaluation", {})

    independent = evidence.get(
        "independent_correctness", {}
    )

    extended = evidence.get(
        "extended_evaluation", {}
    ).get("correctness", {})

    passed = (
        independent.get("all_passed") is True
        and independent.get("completed_cases") == 13
        and independent.get("failed") == 0
        and extended.get("passed") == 240
        and extended.get("failed") == 0
    )

    executed = (
        independent.get("completed_cases", 0)
        + extended.get("passed", 0)
        + extended.get("failed", 0)
    )

    result["correctness"] = {
        "passed": passed,
        "executed_cases": executed,
        "expected_cases": 253,
        "records": [],
        "independent": independent,
        "extended": extended,
    }

    if raw["status"] == "rejected_correctness":

        # Do not fabricate individual failure records.
        # The aggregate evaluator does not always expose them.
        result["status"] = "error"
        result["error"] = (
            "Transpose correctness rejected; "
            "case-level feedback requires normalization"
        )

    if raw["status"] in (
        "awaiting_confirmation",
        "rejected_performance",
    ):

        if not passed:
            raise RuntimeError("Invalid correctness evidence")

        benchmark = raw["benchmark"]

        if benchmark["candidate_sha256"] != raw["candidate_sha256"]:
            raise RuntimeError("Benchmark identity mismatch")

    return result


def transpose_round(
    candidate, sha, output, reference, seed
):

    validate_reference("transpose", reference)

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)

    isolated = snapshot(
        candidate,
        sha,
        output / "source",
    )

    raw = compare(
        isolated,
        sha,
        output / "comparison",
        approval_phrase(sha),
        seed=seed,
    )

    result = normalize_transpose(raw)

    if digest(isolated.read_bytes()) != sha:
        raise RuntimeError("Snapshot changed")

    if digest(Path(candidate).read_bytes()) != sha:
        raise RuntimeError("Original candidate changed")

    with (output / "normalized-report.json").open("x") as f:
        json.dump(result, f, indent=2)

    return result


def evaluate(workload, candidate, sha, output, reference):

    validate_reference(workload, reference)

    if workload == "transpose":
        return transpose_round(
            candidate, sha, output, reference, 42
        )

    if workload == "matmul":
        return evaluate_matmul(
            workload, candidate, sha, output, reference
        )

    return evaluate_shared(
        workload, candidate, sha, output, reference
    )


def confirm_transpose(
    candidate, sha, output, provisional, reference
):

    validate_reference("transpose", reference)

    if (
        provisional.get("candidate_sha256") != sha
        or provisional.get("status") != "awaiting_confirmation"
        or provisional.get("correctness", {}).get("passed")
        is not True
        or provisional.get("benchmark", {}).get("accepted")
        is not True
        or provisional.get("reference_strategy") != "tile8-ji"
    ):
        raise ValueError("Invalid provisional result")

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)

    result = {
        "workload": "transpose",
        "candidate_sha256": sha,
        "reference_strategy": "tile8-ji",
        "confirmed": False,
        "rounds": [],
        "status": "started",
    }

    try:

        for seed in SEEDS:

            measured = transpose_round(
                candidate,
                sha,
                output / f"seed-{seed}",
                reference,
                seed,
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
        result["error"] = repr(exc)

    with (output / "confirmation-report.json").open("x") as f:
        json.dump(result, f, indent=2)

    return result


def confirm(
    workload, candidate, sha, output, provisional, reference
):

    validate_reference(workload, reference)

    if workload == "transpose":
        return confirm_transpose(
            candidate, sha, output, provisional, reference
        )

    if workload == "matmul":
        return confirm_matmul(
            workload, candidate, sha,
            output, provisional, reference
        )

    return confirm_shared(
        workload, candidate, sha,
        output, provisional, reference
    )


def run(
    workload,
    mode,
    output,
    baseline_source,
    deterministic_sources,
    generate,
    request_approval,
    reference,
    max_attempts=3,
):

    validate_reference(workload, reference)

    approved = set()

    def authorize(name, candidate, sha):

        response = request_approval(
            name, candidate, sha
        )

        if response == sha:

            if digest(Path(candidate).read_bytes()) != sha:
                raise RuntimeError("Candidate changed")

            approved.add((name, sha))

        return response

    def authorized_evaluate(
        name, candidate, sha, folder, ref
    ):

        if (name, sha) not in approved:
            raise PermissionError("Candidate not approved")

        return evaluate(
            name, candidate, sha, folder, ref
        )

    def authorized_confirm(
        name, candidate, sha, folder, provisional, ref
    ):

        if (name, sha) not in approved:
            raise PermissionError("Candidate not approved")

        return confirm(
            name, candidate, sha,
            folder, provisional, ref
        )

    return run_recovery(
        workload=workload,
        mode=mode,
        output=output,
        baseline_source=baseline_source,
        deterministic_sources=deterministic_sources,
        generate=generate,
        request_approval=authorize,
        evaluate=authorized_evaluate,
        confirm=authorized_confirm,
        reference=reference,
        max_attempts=max_attempts,
    )
