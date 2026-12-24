import hashlib
from copy import deepcopy
from pathlib import Path

from agent.evaluation_contract import validate_evaluation
from agent.candidate_ranking import rank_candidates
from agent.workload import get_workload
from agent.correctness_provenance import (
    validate_independent_correctness,
)


SOURCE_NAMES = (
    "baseline.cpp",
    "correctness.cpp",
    "benchmark.cpp",
)


def require(condition, message):

    if not condition:
        raise ValueError(message)


def file_sha256(path):

    path = Path(path)

    require(
        path.is_file() and not path.is_symlink(),
        f"Invalid source file: {path}",
    )

    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_benchmark_provenance(
    proposal,
    report,
    baseline_source_dir,
    expected=None,
):

    require(
        report.get("experiment")
        == "unified-candidate-evaluation",
        "Unexpected evaluation report",
    )

    require(
        report.get("status") in (
            "awaiting_confirmation",
            "rejected_performance",
        ),
        "Expected completed benchmark evaluation",
    )

    require(
        proposal.workload == "transpose",
        "Unsupported workload",
    )

    workload = get_workload(proposal.workload)
    workload.require_pipeline_support()

    digest = proposal.candidate_sha256

    require(
        report["candidate_sha256"] == digest,
        "Candidate identity mismatch",
    )

    require(
        report["workload"] == proposal.workload,
        "Workload mismatch",
    )

    require(
        proposal.validated is False,
        "Unexpected proposal validation state",
    )

    require(
        file_sha256(proposal.candidate_path) == digest,
        "Candidate source changed",
    )

    registration = report["registration"]
    preflight = report["preflight"]
    receipt = report["authorization"]
    extended = report["extended_evaluation"]

    for section in (
        registration,
        preflight,
        receipt,
        extended,
    ):
        require(
            section["candidate_sha256"] == digest,
            "Cross-report candidate mismatch",
        )

    require(
        Path(registration["candidate_path"]).resolve()
        == Path(proposal.candidate_path).resolve(),
        "Registered candidate path mismatch",
    )

    require(
        Path(receipt["candidate_path"]).resolve()
        == Path(proposal.candidate_path).resolve(),
        "Authorized candidate path mismatch",
    )

    require(
        receipt["candidate_id"]
        == registration["candidate_id"],
        "Authorization candidate ID mismatch",
    )

    require(
        receipt["origin"] == registration["origin"],
        "Authorization origin mismatch",
    )

    require(
        preflight["passed"] is True,
        "Preflight did not pass",
    )

    for key in (
        "authorization_revoked",
        "permanent_allowlist_unchanged",
        "source_integrity_verified",
    ):
        require(
            receipt.get(key) is True,
            f"Authorization verification failed: {key}",
        )

    require(
        receipt["execution_authorized"] is False,
        "Execution authorization remains active",
    )

    require(
        extended["status"] == "completed",
        "Incomplete extended evaluation",
    )

    require(
        extended["measurement_origin"]
        == "actual-docker-execution",
        "Non-measured evaluation",
    )

    require(
        extended["contract_validated"] is True,
        "Evaluation contract not validated",
    )

    require(
        report["benchmark_executed"] is True
        and extended["benchmark_executed"] is True,
        "Benchmark not executed",
    )

    independent = report["independent_correctness"]

    require(
        independent["all_passed"] is True
        and independent["planned_cases"] == workload.expected_independent_cases
        and independent["completed_cases"] == workload.expected_independent_cases
        and independent["passed"] == workload.expected_independent_cases
        and independent["failed"] == 0
        and independent["mismatches"] == 0
        and independent["elements_checked"] == workload.expected_independent_elements,
        "Independent correctness gate failed",
    )

    require(
        len(report["independent_cases"]) == workload.expected_independent_cases,
        "Missing independent case evidence",
    )

    for entry in report["independent_cases"]:

        result = entry["result"]
        correctness = result["correctness"]

        require(
            result["status"] == "completed"
            and result["candidate_sha256"] == digest
            and result["container_removed"] is True
            and result["source_integrity_verified"] is True
            and result["timed_out"] is False
            and result["output_limit_exceeded"] is False,
            "Invalid independent execution evidence",
        )

        require(
            correctness["passed"] is True
            and correctness["output_correct"] is True
            and correctness["input_unchanged"] is True
            and correctness["mismatches"] == 0
            and correctness["elements_checked"]
            == workload.output_elements(entry["size"]),
            "Independent correctness evidence failed",
        )

    # Enforce the exact independent test sequence
    # and reconstruct aggregate correctness evidence.
    validate_independent_correctness(report)

    source_hashes = extended["source_hashes"]

    require(
        set(source_hashes)
        == set(SOURCE_NAMES) | {"candidate.cpp"},
        "Unexpected source manifest",
    )

    require(
        source_hashes["candidate.cpp"] == digest,
        "Benchmark candidate hash mismatch",
    )

    baseline_source_dir = Path(baseline_source_dir)

    for name in SOURCE_NAMES:

        require(
            file_sha256(baseline_source_dir / name)
            == source_hashes[name],
            f"Benchmark source changed: {name}",
        )

    validated = validate_evaluation(
        proposal,
        extended,
    )

    require(
        validated["decision"]
        == extended["decision"]
        == report["decision"],
        "Recomputed evaluation decision mismatch",
    )

    require(
        report["accepted"]
        is report["decision"]["accepted"],
        "Acceptance decision mismatch",
    )

    require(
        report["selected_for_deployment"] == "baseline",
        "Unexpected deployment selection",
    )

    if report["accepted"] is True:

        require(
            report["status"] == "awaiting_confirmation",
            "Invalid accepted status",
        )

        ranking = rank_candidates([report])

        require(
            ranking["eligible_candidates"] == 1,
            "Candidate is not eligible",
        )

        require(
            Path(
                report["provisional_candidate"]["candidate_path"]
            ).resolve()
            == Path(proposal.candidate_path).resolve(),
            "Provisional candidate path mismatch",
        )

    else:

        require(
            report["status"] == "rejected_performance"
            and report["confirmation_required"] is False
            and report["provisional_candidate"] is None,
            "Invalid performance rejection",
        )

    correctness_execution = extended["correctness_execution"]
    benchmark_execution = extended["benchmark_execution"]

    for execution in (
        correctness_execution,
        benchmark_execution,
    ):

        require(
            execution["status"] == "completed",
            "Incomplete execution",
        )

        require(
            execution["source_integrity_verified"] is True,
            "Execution source integrity failed",
        )

        require(
            execution["container_removed"] is True,
            "Execution container cleanup failed",
        )

        require(
            execution["platform"] == "linux/arm64",
            "Unexpected execution platform",
        )

        require(
            execution["docker_environment"][
                "local_endpoint_verified"
            ] is True,
            "Nonlocal Docker environment",
        )

    for key in (
        "image",
        "platform",
        "docker_environment",
    ):

        require(
            correctness_execution[key]
            == benchmark_execution[key],
            f"Execution environment mismatch: {key}",
        )

    fingerprint = {
        "workload": proposal.workload,
        "measurement_origin": extended["measurement_origin"],
        "source_hashes": {
            name: source_hashes[name]
            for name in SOURCE_NAMES
        },
        "image": benchmark_execution["image"],
        "platform": benchmark_execution["platform"],
        "docker_environment": deepcopy(
            benchmark_execution["docker_environment"]
        ),
        "target": deepcopy(preflight["target"]),
    }

    if expected is not None:

        require(
            fingerprint == expected,
            "Cross-candidate benchmark provenance mismatch",
        )

    return fingerprint
