import hashlib
import json

from pathlib import Path
from uuid import uuid4

from agent import real_evaluator, oracle_executor
from agent.candidate_registry import CandidateRegistry
from agent.generation import GenerationResult
from agent.local_docker import verify_local_docker
from agent.scoped_authorization import approval_phrase
from agent.static_preflight import inspect_candidate
from agent.unified_evaluator import (
    evaluate_registered_candidate,
)


GENERATION = Path(
    "runs/deterministic-generation-11d9a28968a9"
)

EXPECTED_SHA256 = (
    "a9df9c622241d8cc30b6b64415d553ef2"
    "e0857c0367bd88330225af471bb2b4c"
)


def sha256(path):
    return hashlib.sha256(
        path.read_bytes()
    ).hexdigest()


def main():

    summary = json.loads(
        (
            GENERATION / "generation-summary.json"
        ).read_text()
    )

    entry = next(
        item for item in summary["results"]
        if item["id"] == "interchange-ji"
    )

    original = Path(entry["candidate_path"])

    assert not original.is_symlink()
    assert original.is_file()

    assert entry["candidate_sha256"] == EXPECTED_SHA256
    assert sha256(original) == EXPECTED_SHA256

    metadata = json.loads(
        (
            original.parent / "generation-report.json"
        ).read_text()
    )

    assert metadata["candidate_sha256"] == EXPECTED_SHA256

    baseline = Path(
        "workloads/transpose/baseline.cpp"
    )

    baseline_hash = sha256(baseline)

    assert baseline_hash == summary["baseline_sha256"]

    original_evaluator = set(
        real_evaluator.trusted_candidate_hashes()
    )

    original_oracle = set(
        oracle_executor.trusted_candidate_hashes()
    )

    assert original_evaluator == original_oracle
    assert EXPECTED_SHA256 not in original_evaluator

    environment = verify_local_docker()

    preflight = inspect_candidate(
        original,
        EXPECTED_SHA256,
    )

    assert preflight["passed"] is True

    output = Path("runs") / (
        "unified-deterministic-" + uuid4().hex[:12]
    )

    output.mkdir(exist_ok=False)

    snapshot_dir = output / "candidate"
    snapshot_dir.mkdir(exist_ok=False)

    snapshot = snapshot_dir / "candidate.cpp"

    with snapshot.open("xb") as f:
        f.write(original.read_bytes())

    assert sha256(snapshot) == EXPECTED_SHA256

    proposal = GenerationResult(
        workload="transpose",
        hypothesis=metadata["hypothesis"],
        candidate_path=snapshot,
        candidate_sha256=EXPECTED_SHA256,
        generation_seconds=metadata[
            "generation_seconds"
        ],
        provider="deterministic-template-v1",
        validated=False,
    )

    registry = CandidateRegistry("transpose")

    registration = registry.register(
        proposal,
        "interchange-ji",
        "deterministic",
    )

    assert registration["status"] == "registered"

    print("\n===== CANDIDATE SOURCE =====")
    print(snapshot.read_text())

    print("\n===== EXPERIMENT REVIEW =====")
    print("Candidate: interchange-ji")
    print("SHA256:", EXPECTED_SHA256)
    print("Target: local Linux ARM64 Docker")
    print("Independent cases: 13")
    print("Extended correctness cases: 240")
    print("Benchmark trials: 10, if correctness passes")
    print("New LLM inference: disabled")
    print("Baseline modification: disabled")
    print("Permanent allowlist modification: disabled")
    print("Output directory:", output)

    print("\nRequired approval:")
    print(approval_phrase(EXPECTED_SHA256))

    approval = input("\nEnter approval: ").strip()

    if approval != approval_phrase(EXPECTED_SHA256):
        raise PermissionError(
            "Complete approval phrase required"
        )

    print("\n===== STARTING UNIFIED EVALUATION =====")

    result = evaluate_registered_candidate(
        registry,
        proposal,
        approval,
        output / "unified",
    )

    assert sha256(original) == EXPECTED_SHA256
    assert sha256(snapshot) == EXPECTED_SHA256
    assert sha256(baseline) == baseline_hash

    assert set(
        real_evaluator.trusted_candidate_hashes()
    ) == original_evaluator

    assert set(
        oracle_executor.trusted_candidate_hashes()
    ) == original_oracle

    assert result["selected_for_deployment"] == "baseline"

    report = {
        "experiment": "actual-unified-deterministic-evaluation",
        "status": result["status"],
        "candidate_id": "interchange-ji",
        "candidate_origin": "deterministic",
        "candidate_sha256": EXPECTED_SHA256,
        "original_candidate": str(original),
        "candidate_snapshot": str(snapshot),
        "docker_environment": environment,
        "baseline_sha256": baseline_hash,
        "baseline_unchanged": True,
        "original_candidate_unchanged": True,
        "candidate_snapshot_unchanged": True,
        "permanent_allowlist_unchanged": True,
        "new_inference_performed": False,
        "unified_report": str(
            output / "unified/unified-report.json"
        ),
        "unified_report_sha256": sha256(
            output / "unified/unified-report.json"
        ),
        "independent_correctness": result[
            "independent_correctness"
        ],
        "benchmark_executed": result[
            "benchmark_executed"
        ],
        "decision": result["decision"],
        "authorization": result["authorization"],
        "accepted": result["accepted"],
        "confirmation_required": result[
            "confirmation_required"
        ],
        "selected_for_deployment": "baseline",
        "failure_stage": result["failure_stage"],
        "error": result["error"],
        "wall_seconds": result["wall_seconds"],
    }

    with (output / "experiment-report.json").open("x") as f:
        json.dump(report, f, indent=2)
        f.write("\n")

    print("\n===== FINAL EXPERIMENT RESULT =====")
    print(json.dumps(report, indent=2))

    print("\nReport:", output / "experiment-report.json")

    if result["status"] == "error":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
