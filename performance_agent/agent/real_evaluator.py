import json
import hashlib

from pathlib import Path

from agent.workload import get_workload
from agent.evaluation_policy import (
    get_evaluation_policy,
    resolve_evaluation_policy,
)
from agent.sandbox_executor import execute_sandbox
from agent.evaluate_controls import (
    verify_correctness,
    read_timings,
)
from agent.acceptance import evaluate_candidate
from agent.evaluation_contract import (
    verify_candidate_identity,
    validate_evaluation,
)


ROOT = Path(__file__).resolve().parents[1]

# Compatibility alias for existing consumers.
TRUSTED_HASHES = (
    get_evaluation_policy("transpose").trusted_sources()
)

TRUSTED_CANDIDATES = (
    ROOT / "workloads" / "transpose" / "incorrect.cpp",
    ROOT / "workloads" / "transpose" / "candidates" / "tile8-ji.cpp",
)


def digest(content):
    return hashlib.sha256(content).hexdigest()


def trusted_candidate_hashes():
    return set(
        get_evaluation_policy("transpose").control_hashes
    )


def evaluate_proposal(proposal):
    if proposal.workload != "transpose":
        raise ValueError("Unsupported workload")

    workload = get_workload(proposal.workload)

    policy = resolve_evaluation_policy(workload)

    candidate_hash = verify_candidate_identity(proposal)

    candidate_source = proposal.candidate_path.read_bytes()

    if digest(candidate_source) != candidate_hash:
        raise ValueError("Candidate changed before evaluation")

    if candidate_hash not in trusted_candidate_hashes():
        raise ValueError(
            "Only trusted control fixtures are permitted"
        )

    output = proposal.candidate_path.parent / "evaluation"
    output.mkdir(exist_ok=False)

    snapshot = output / "source"
    snapshot.mkdir()

    expected_hashes = {}

    for filename, expected in policy.trusted_sources().items():
        content = (
            workload.source_dir / filename
        ).read_bytes()

        if digest(content) != expected:
            raise ValueError(
                f"Trusted source changed: {filename}"
            )

        (snapshot / filename).write_bytes(content)
        expected_hashes[filename] = expected

    (snapshot / "candidate.cpp").write_bytes(
        candidate_source
    )

    expected_hashes["candidate.cpp"] = candidate_hash

    result = {
        "workload": workload.name,
        "candidate_sha256": candidate_hash,
        "source_hashes": expected_hashes,
        "measurement_origin": "actual-docker-execution",
        "status": "started",
    }

    try:
        correctness_run = execute_sandbox(
            snapshot,
            "correctness",
            output / "correctness",
        )

        result["correctness_execution"] = correctness_run

        verify_execution(
            correctness_run,
            expected_hashes,
            allowed_exit_codes=(0, 1),
        )

        correctness = verify_correctness(
            output / "correctness" / "stdout.txt",
            correctness_run["exit_code"],
        )

        result["correctness"] = correctness

        if correctness["failed"]:
            result["decision"] = evaluate_candidate(
                False, [], []
            )

            result["benchmark_executed"] = False

        else:
            benchmark_run = execute_sandbox(
                snapshot,
                "benchmark",
                output / "benchmark",
            )

            result["benchmark_execution"] = benchmark_run

            verify_execution(
                benchmark_run,
                expected_hashes,
                allowed_exit_codes=(0,),
            )

            baseline, candidate = read_timings(
                output / "benchmark" / "stdout.txt"
            )

            result["baseline_samples_s"] = baseline
            result["candidate_samples_s"] = candidate

            result["decision"] = evaluate_candidate(
                True,
                baseline,
                candidate,
                min_improvement=workload.min_improvement,
            )

            result["benchmark_executed"] = True

        validated = validate_evaluation(
            proposal, result
        )

        result["decision"] = validated["decision"]
        result["contract_validated"] = True
        result["status"] = "completed"

    except Exception as exc:
        result["status"] = "error"
        result["error"] = str(exc)
        raise

    finally:
        with (output / "evaluation-report.json").open("x") as f:
            json.dump(result, f, indent=2)

    return result


def verify_execution(
    report,
    expected_hashes,
    allowed_exit_codes,
):
    if report["status"] not in (
        "completed",
        "execution_failed",
    ):
        raise RuntimeError("Sandbox execution error")

    if report["timed_out"]:
        raise RuntimeError("Sandbox execution timed out")

    if report["exit_code"] not in allowed_exit_codes:
        raise RuntimeError(
            f"Unexpected exit code: {report['exit_code']}"
        )

    if not report.get("source_integrity_verified"):
        raise RuntimeError("Source integrity not verified")

    if report["source_hashes"] != expected_hashes:
        raise RuntimeError("Execution source hash mismatch")
