
"""Restricted, correctness-gated matmul evaluation."""

import hashlib
import json
import math
import statistics
import time

from pathlib import Path
from uuid import uuid4

from agent.matmul_backend import (
    MatmulCase,
    generate_inputs,
    render_candidate,
    PATTERNS,
)

from agent.matmul_protocol import (
    matmul_layout,
    encode_matmul_request,
    verify_matmul_response,
)

from agent.oracle_executor import (
    build_oracle_command,
    MAX_STDERR_BYTES,
    MAX_SOURCE_BYTES,
)

from agent.bounded_process import run_bounded
from agent.separate_compilation import build_separate_command

from agent.local_docker import (
    DOCKER_PREFIX,
    verify_local_docker,
)

ROOT = Path(__file__).resolve().parents[1]

RUNNERS = (
    ROOT / "workloads" / "matmul" / "evaluation"
)

ORACLE_SHA256 = "d2d0e8f027ab06467fd39624cd9d201585b28d6d608b7dec814da4149ea6f8e7"
BENCHMARK_SHA256 = "569faf512f1d79b1ce9ff8c1046e8b66474b7e3a178a8b0c00f6c3e698fe2307"

REVIEWED_LLM_HASH = (
    "a8febca070d9461c42fa539398db93fc5"
    "f8ee16069e247f2adcbe9ea19274d4f"
)

SIZES = (
    0, 1, 2, 7, 15, 16, 17,
    31, 32, 33, 63, 64, 65, 127,
)

SEEDS = (7, 21, 42, 99)

MIN_IMPROVEMENT = 0.05
MIN_PAIRED_WINS = 8
BENCHMARK_SIZE = 512


def digest(data):
    return hashlib.sha256(data).hexdigest()


def trusted_sources():

    sources = {
        "baseline": render_candidate("baseline"),
        "loop-interchange":
            render_candidate("loop_interchange"),
    }

    for tile in (16, 32, 64):
        sources[f"tile{tile}"] = render_candidate(
            "loop_tiling", tile
        )

    return {
        digest(source.encode()): name
        for name, source in sources.items()
    }


def read_candidate(path, approved_sha256=None):

    path = Path(path)

    if path.is_symlink() or not path.is_file():
        raise ValueError("Invalid candidate path")

    data = path.read_bytes()

    if not 0 < len(data) <= MAX_SOURCE_BYTES:
        raise ValueError("Invalid candidate size")

    sha = digest(data)

    if sha in trusted_sources():
        return data

    if (
        sha == REVIEWED_LLM_HASH
        and approved_sha256 == sha
    ):
        return data

    raise PermissionError(
        "Candidate is not a trusted template "
        "or the explicitly approved reviewed fixture"
    )


def load_runner(kind):

    if kind == "oracle":
        name = "oracle.cpp"
        expected = ORACLE_SHA256

    elif kind == "benchmark":
        name = "benchmark.cpp"
        expected = BENCHMARK_SHA256

    else:
        raise ValueError("Unknown runner")

    path = RUNNERS / name

    if path.is_symlink():
        raise ValueError("Runner symlink rejected")

    data = path.read_bytes()

    if digest(data) != expected:
        raise RuntimeError("Runner integrity mismatch")

    return data


def _execute(
    source_bytes,
    runner_bytes,
    request,
    output,
    max_stdout,
    reference_bytes=None,
):

    if not 0 < len(source_bytes) <= MAX_SOURCE_BYTES:
        raise ValueError("Invalid source size")

    environment = verify_local_docker()

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)

    source = output / "source"
    source.mkdir()

    cpp = source / "candidate.cpp"
    runner = source / "runner.cpp"
    request_path = output / "request.bin"

    cpp.write_bytes(source_bytes)
    runner.write_bytes(runner_bytes)
    request_path.write_bytes(request)

    reference_path = source / "reference.cpp"

    if reference_bytes is not None:

        if not 0 < len(reference_bytes) <= MAX_SOURCE_BYTES:
            raise ValueError("Invalid reference source size")

        reference_path.write_bytes(reference_bytes)

    container = (
        "matmul-backend-" + uuid4().hex[:16]
    )

    report = {
        "status": "started",
        "source_sha256": digest(source_bytes),
        "reference_sha256": (
            digest(reference_bytes)
            if reference_bytes is not None
            else None
        ),
        "separate_compilation": (
            reference_bytes is not None
        ),
        "runner_sha256": digest(runner_bytes),
        "request_sha256": digest(request),
        "docker_environment": environment,
        "measurement_origin": "actual-docker-execution",
        "container_removed": False,
        "source_integrity_verified": False,
    }

    started = time.monotonic()

    try:

        try:

            result = run_bounded(
                (
                    build_separate_command(
                        source, container
                    )
                    if reference_bytes is not None
                    else build_oracle_command(
                        source, container
                    )
                ),
                output / "stdout.bin",
                output / "stderr.txt",
                stdin_path=request_path,
                max_stdout_bytes=max_stdout,
                max_stderr_bytes=MAX_STDERR_BYTES,
                timeout=210,
            )

            report.update({
                "exit_code": result.exit_code,
                "timed_out": result.timed_out,
                "output_limit_exceeded":
                    result.output_limit_exceeded,
            })

        finally:

            run_bounded(
                [
                    *DOCKER_PREFIX,
                    "rm", "-f", container,
                ],
                output / "cleanup-out.txt",
                output / "cleanup-err.txt",
                timeout=30,
            )

            inspection = run_bounded(
                [
                    *DOCKER_PREFIX,
                    "ps", "-a",
                    "--format", "{{.Names}}",
                ],
                output / "inspection-out.txt",
                output / "inspection-err.txt",
                timeout=15,
            )

            remaining = (
                output / "inspection-out.txt"
            ).read_text().splitlines()

            report["container_removed"] = (
                inspection.exit_code == 0
                and not inspection.timed_out
                and not inspection.output_limit_exceeded
                and container not in remaining
            )

            if not report["container_removed"]:
                raise RuntimeError(
                    "Container cleanup not verified"
                )

        if (
            cpp.read_bytes() != source_bytes
            or runner.read_bytes() != runner_bytes
            or request_path.read_bytes() != request
            or (
                reference_bytes is not None
                and reference_path.read_bytes()
                    != reference_bytes
            )
        ):
            raise RuntimeError(
                "Source or request integrity failure"
            )

        report["source_integrity_verified"] = True

        diagnostic = (
            output / "stderr.txt"
        ).read_text(errors="replace")

        if (
            result.exit_code != 0
            or result.timed_out
            or result.output_limit_exceeded
            or diagnostic.splitlines().count(
                "SHREC_COMPILE_SUCCEEDED"
            ) != 1
            or "SHREC_COMPILE_FAILED" in diagnostic
        ):
            raise RuntimeError(
                "Sandbox execution failed:\n"
                + diagnostic
            )

        response = (
            output / "stdout.bin"
        ).read_bytes()

        report["status"] = "completed"
        report["response_sha256"] = digest(response)

        return response

    except Exception as exc:

        report["status"] = "error"
        report["error"] = str(exc)
        raise

    finally:

        report["wall_seconds"] = (
            time.monotonic() - started
        )

        (output / "execution-report.json").write_text(
            json.dumps(report, indent=2)
        )


def evaluate_correctness_individual(
    candidate_path,
    output,
    approved_sha256=None,
    cases=None,
):

    data = read_candidate(
        candidate_path, approved_sha256
    )

    runner = load_runner("oracle")

    if cases is None:
        cases = tuple(
            MatmulCase(n, seed, pattern)
            for n in SIZES
            for seed in SEEDS
            for pattern in PATTERNS
        )

    cases = tuple(cases)

    if not cases:
        raise ValueError("Empty correctness suite")

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)

    records = []

    for index, case in enumerate(cases):

        a, b = generate_inputs(case)

        request = encode_matmul_request(
            a, b, case.size
        )

        response = _execute(
            data,
            runner,
            request,
            output / f"case-{index:04d}",
            matmul_layout(
                case.size
            ).response_bytes,
        )

        verdict = verify_matmul_response(
            a, b, response, case.size
        )

        records.append({
            "size": case.size,
            "seed": case.seed,
            "pattern": case.pattern,
            "passed": verdict["passed"],
            "verdict": verdict,
        })

        if not verdict["passed"]:
            break

    report = {
        "candidate_sha256": digest(data),
        "expected_cases": len(cases),
        "executed_cases": len(records),
        "passed": (
            len(records) == len(cases)
            and all(r["passed"] for r in records)
        ),
        "elements_checked": sum(
            r["verdict"]["elements_checked"]
            for r in records
        ),
        "records": records,
    }

    (output / "correctness-report.json").write_text(
        json.dumps(report, indent=2)
    )

    return report


def evaluate_correctness(
    candidate_path,
    output,
    approved_sha256=None,
    cases=None,
):

    from agent.batched_correctness import evaluate_batch

    report = evaluate_batch(
        candidate_path,
        output,
        approved_sha256=approved_sha256,
        cases=cases,
    )

    if report["status"] == "error":

        raise RuntimeError(
            report.get("error", "Batch execution failed")
        )

    return report


def summarize_pairs(reference, candidate):

    if len(reference) != 10 or len(candidate) != 10:
        raise ValueError("Expected ten paired trials")

    if any(
        not math.isfinite(x) or x <= 0
        for x in [*reference, *candidate]
    ):
        raise ValueError("Invalid timing sample")

    bm = statistics.median(reference)
    cm = statistics.median(candidate)

    wins = sum(
        ct < bt
        for bt, ct in zip(reference, candidate)
    )

    improvement = 1 - cm / bm

    return {
        "reference_median_ms": bm * 1000,
        "candidate_median_ms": cm * 1000,
        "speedup": bm / cm,
        "improvement_percent": improvement * 100,
        "paired_wins": wins,
        "paired_trials": 10,
        "accepted": (
            improvement >= MIN_IMPROVEMENT
            and wins >= MIN_PAIRED_WINS
        ),
    }


def evaluate_performance(
    candidate_path,
    output,
    correctness,
    approved_sha256=None,
    reference_strategy="baseline",
    n=BENCHMARK_SIZE,
    seed=42,
):

    data = read_candidate(
        candidate_path, approved_sha256
    )

    expected_cases = [
        (size, seed_value, pattern)
        for size in SIZES
        for seed_value in SEEDS
        for pattern in PATTERNS
    ]

    observed_cases = [
        (r["size"], r["seed"], r["pattern"])
        for r in correctness.get("records", [])
    ]

    if (
        correctness.get("passed") is not True
        or correctness.get("candidate_sha256")
            != digest(data)
        or observed_cases != expected_cases
        or not all(
            r["passed"] is True
            and r["verdict"]["passed"] is True
            and r["verdict"]["a_unchanged"] is True
            and r["verdict"]["b_unchanged"] is True
            for r in correctness["records"]
        )
    ):
        raise PermissionError(
            "Complete correctness suite required"
        )

    if n not in (256, 512, 768):
        raise ValueError("Unsupported benchmark size")

    if reference_strategy not in (
        "baseline", "loop_interchange"
    ):
        raise ValueError("Unsupported reference")

    reference = render_candidate(
        reference_strategy
    ).encode()

    renamed = reference.replace(
        b"void matmul(",
        b"void baseline_matmul(",
        1,
    )

    if renamed == reference:
        raise RuntimeError("Reference rename failed")

    a, b = generate_inputs(
        MatmulCase(n, seed, "random")
    )

    request = encode_matmul_request(a, b, n)

    response = _execute(
        data,
        load_runner("benchmark"),
        request,
        output,
        16384,
        reference_bytes=renamed,
    )

    reference_samples = []
    candidate_samples = []

    rows = response.decode().splitlines()

    if len(rows) != 10:
        raise ValueError("Invalid benchmark output")

    for index, row in enumerate(rows):

        fields = row.split(",")

        if len(fields) != 3 or int(fields[0]) != index:
            raise ValueError("Invalid paired trial")

        reference_samples.append(float(fields[1]))
        candidate_samples.append(float(fields[2]))

    report = summarize_pairs(
        reference_samples, candidate_samples
    )

    report.update({
        "candidate_sha256": digest(data),
        "reference_sha256": digest(reference),
        "reference_strategy": reference_strategy,
        "size": n,
        "seed": seed,
        "reference_samples_s": reference_samples,
        "candidate_samples_s": candidate_samples,
        "correctness_checks": 24,
    })

    (
        Path(output) / "benchmark-report.json"
    ).write_text(json.dumps(report, indent=2))

    return report


def evaluate_candidate(
    candidate_path,
    output,
    approved_sha256=None,
    reference_strategy="baseline",
):

    output = Path(output)

    # Fail closed before creating execution artifacts.
    data = read_candidate(
        candidate_path, approved_sha256
    )

    output.mkdir(parents=True, exist_ok=False)

    snapshot = output / "candidate.cpp"
    snapshot.write_bytes(data)

    report = {
        "workload": "matmul",
        "candidate_sha256": digest(data),
        "status": "started",
        "accepted": False,
        "benchmark": None,
        "confirmed": False,
    }

    try:

        correctness = evaluate_correctness(
            snapshot,
            output / "correctness",
            approved_sha256,
        )

        report["correctness"] = correctness

        if not correctness["passed"]:

            report["status"] = "rejected_correctness"

        else:

            performance = evaluate_performance(
                snapshot,
                output / "benchmark",
                correctness,
                approved_sha256,
                reference_strategy,
            )

            report["benchmark"] = performance
            report["accepted"] = performance["accepted"]

            report["status"] = (
                "awaiting_confirmation"
                if performance["accepted"]
                else "rejected_performance"
            )

    except Exception as exc:

        report["status"] = "error"
        report["error"] = str(exc)
        report["accepted"] = False

    finally:

        (output / "evaluation-report.json").write_text(
            json.dumps(report, indent=2)
        )

    return report
