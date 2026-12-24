import hashlib
import json
import time

from pathlib import Path
from uuid import uuid4
from unittest.mock import patch

from agent import real_evaluator
from agent import oracle_executor

from agent.generation import GenerationResult

from agent.response_parser import extract_optimization

from agent.transpose_oracle import (
    TestCase,
    generate_input,
)

from agent.local_docker import verify_local_docker


ROOT = Path(__file__).resolve().parents[1]

RECOVERY = (
    ROOT / "runs/compiler-feedback-80ce11e7dc45"
)

EXPECTED_HASH = (
    'df63180eca1b761048bc28f2db599202e87a016e75c638a1a965c623993aae34'
)

EXPECTED_RESPONSE_HASH = (
    '844a61c761b5582b85763f956db60abecfb7a920c5473d4be33591ee5c6b1317'
)


def digest(content):
    return hashlib.sha256(content).hexdigest()


def main():

    original = RECOVERY / "generation/candidate.cpp"

    source = original.read_bytes()

    assert digest(source) == EXPECTED_HASH

    recovery_report = json.loads(
        (RECOVERY / "generation-summary.json").read_text()
    )

    assert recovery_report["candidate_sha256"] == (
        EXPECTED_HASH
    )

    assert recovery_report["compiled"] is False
    assert recovery_report["executed"] is False
    assert recovery_report["validated"] is False
    assert recovery_report["execution_authorized"] is False

    provider = RECOVERY / "provider/request-1"

    request = json.loads(
        (provider / "request.json").read_text()
    )

    raw_response = json.loads(
        (provider / "response.json").read_text()
    )

    inference = json.loads(
        (provider / "inference-report.json").read_text()
    )

    assert raw_response["model"] == "qwen2.5-coder:7b"
    assert raw_response["done"] is True
    assert raw_response["done_reason"] == "stop"
    assert inference["status"] == "completed"

    assert request["prompt"] == (
        RECOVERY / "generation/prompt.txt"
    ).read_text()

    assert raw_response["response"] == (
        RECOVERY / "generation/response.txt"
    ).read_text()

    recovery_report["model"] = raw_response["model"]

    response_path = (
        RECOVERY / "generation/response.txt"
    )

    response = response_path.read_bytes()

    assert digest(response) == EXPECTED_RESPONSE_HASH

    parsed = extract_optimization(
        response.decode()
    )

    assert parsed.source.strip() == source.decode().strip()

    original_trusted = (
        real_evaluator.trusted_candidate_hashes()
    )

    assert EXPECTED_HASH not in original_trusted

    environment = verify_local_docker()

    print("===== REVIEWED CANDIDATE =====")
    print(source.decode())

    print("\nCandidate SHA256:", EXPECTED_HASH)
    print("Model:", recovery_report["model"])
    print("Execution environment:", environment["context"])

    approval = input(
        "\nType APPROVE to execute this exact "
        "candidate locally: "
    )

    if approval != "APPROVE":
        print("Execution not authorized.")
        return

    run = ROOT / "runs" / (
        "compiler-feedback-evaluation-" + uuid4().hex[:12]
    )

    run.mkdir(exist_ok=False)

    candidate = run / "candidate.cpp"

    with candidate.open("xb") as f:
        f.write(source)

    assert digest(candidate.read_bytes()) == EXPECTED_HASH

    report = {
        "status": "started",
        "workload": "transpose",
        "model": recovery_report["model"],
        "candidate_origin": "actual-compiler-feedback-llm-generation",
        "experiment": "compiler-and-performance-feedback",
        "generation_run": str(RECOVERY),
        "previous_candidate_hashes": (
            recovery_report["previous_candidate_hashes"]
        ),
        "original_generation_seconds": (
            recovery_report["generation_seconds"]
        ),
        "candidate_sha256": EXPECTED_HASH,
        "original_response_sha256": EXPECTED_RESPONSE_HASH,
        "source_manually_modified": False,
        "authorization_scope": "single-evaluation-process",
        "execution_authorized": True,
        "new_inference_executed": False,
        "docker_environment": environment,
        "independent_cases": [],
        "benchmark_executed": False,
    }

    cases = [
        TestCase(0, 42, "random"),
        TestCase(1, 42, "random"),
        TestCase(2, 42, "asymmetric"),
        TestCase(7, 7, "negative"),
        TestCase(8, 21, "random"),
        TestCase(9, 99, "asymmetric"),
        TestCase(31, 42, "random"),
        TestCase(32, 7, "identity"),
        TestCase(33, 21, "asymmetric"),
        TestCase(127, 99, "negative"),
        TestCase(256, 42, "zero"),
        TestCase(512, 7, "asymmetric"),
        TestCase(2048, 42, "asymmetric"),
    ]

    authorized = original_trusted | {EXPECTED_HASH}

    def scoped_authorization():
        return set(authorized)

    start = time.monotonic()

    print("\nRUN:", run, flush=True)

    try:

        with patch.object(
            real_evaluator,
            "trusted_candidate_hashes",
            scoped_authorization,
        ), patch.object(
            oracle_executor,
            "trusted_candidate_hashes",
            scoped_authorization,
        ):

            print(
                "\n===== INDEPENDENT CORRECTNESS =====",
                flush=True,
            )

            for index, case in enumerate(cases, start=1):

                values = generate_input(case)

                result = oracle_executor.execute_oracle(
                    candidate=candidate,
                    values=values,
                    n=case.size,
                    output=(
                        run / "independent"
                        / f"case-{index:02d}"
                    ),
                )

                if result["status"] != "completed":
                    raise RuntimeError(
                        f"Oracle execution failed: {result}"
                    )

                assert result["candidate_sha256"] == EXPECTED_HASH
                assert result["container_removed"] is True
                assert result["source_integrity_verified"] is True
                assert result["timed_out"] is False
                assert result["output_limit_exceeded"] is False

                correctness = result["correctness"]

                report["independent_cases"].append({
                    "size": case.size,
                    "seed": case.seed,
                    "pattern": case.pattern,
                    "correctness": correctness,
                    "response_sha256": result["response_sha256"],
                })

                print(
                    f"[{index:02d}/{len(cases)}] "
                    f"size={case.size:<4} "
                    f"pattern={case.pattern:<12} "
                    f"passed={correctness['passed']} "
                    f"mismatches={correctness['mismatches']}",
                    flush=True,
                )

            records = report["independent_cases"]

            report["independent_summary"] = {
                "total_cases": len(records),
                "passed": sum(
                    r["correctness"]["passed"]
                    for r in records
                ),
                "failed": sum(
                    not r["correctness"]["passed"]
                    for r in records
                ),
                "elements_checked": sum(
                    r["correctness"]["elements_checked"]
                    for r in records
                ),
                "total_mismatches": sum(
                    r["correctness"]["mismatches"]
                    for r in records
                ),
            }

            print(json.dumps(
                report["independent_summary"],
                indent=2,
            ))

            if report["independent_summary"]["failed"]:

                report["decision"] = {
                    "accepted": False,
                    "selected": "baseline",
                    "reason": "Independent correctness gate failed",
                }

                report["status"] = "completed"

            else:

                print(
                    "\n===== EXTENDED CORRECTNESS "
                    "AND PERFORMANCE EVALUATION =====",
                    flush=True,
                )

                proposal = GenerationResult(
                    workload="transpose",
                    hypothesis=recovery_report["hypothesis"],
                    candidate_path=candidate,
                    candidate_sha256=EXPECTED_HASH,
                    generation_seconds=0.0,
                    provider="ollama-local-qwen2.5-coder-7b-compiler-feedback",
                    validated=False,
                )

                evaluation = (
                    real_evaluator.evaluate_proposal(
                        proposal
                    )
                )

                assert evaluation["status"] == "completed"
                assert evaluation["contract_validated"] is True
                assert evaluation["candidate_sha256"] == EXPECTED_HASH

                report["extended_correctness"] = (
                    evaluation["correctness"]
                )

                report["benchmark_executed"] = (
                    evaluation["benchmark_executed"]
                )

                report["decision"] = (
                    evaluation["decision"]
                )

                report["contract_validated"] = True

                report["status"] = "completed"

    except Exception as exc:

        report["status"] = "error"
        report["error"] = str(exc)

        raise

    finally:

        report["wall_seconds"] = (
            time.monotonic() - start
        )

        report["permanent_allowlist_unchanged"] = (
            real_evaluator.trusted_candidate_hashes()
            == original_trusted
            and oracle_executor.trusted_candidate_hashes()
            == original_trusted
        )

        report["original_candidate_unchanged"] = (
            digest(original.read_bytes()) == EXPECTED_HASH
        )

        report["authorization_revoked"] = (
            EXPECTED_HASH not in
            real_evaluator.trusted_candidate_hashes()
            and EXPECTED_HASH not in
            oracle_executor.trusted_candidate_hashes()
        )

        report["confirmation_required"] = (
            report.get("decision", {}).get("accepted")
            is True
        )

        report["selected_for_deployment"] = "baseline"

        with (run / "final-report.json").open("x") as f:
            json.dump(report, f, indent=2)

        print("\n===== FINAL EVALUATION REPORT =====")
        print(json.dumps(report, indent=2))

        print("\nREPORT:", run / "final-report.json")


if __name__ == "__main__":
    main()
