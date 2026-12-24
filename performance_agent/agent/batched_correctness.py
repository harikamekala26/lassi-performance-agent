
"""Compile-once matmul correctness batch executor."""

import hashlib
import json
import time

from pathlib import Path
from uuid import uuid4

from agent import matmul_evaluator as ev

from agent.matmul_backend import (
    MatmulCase,
    generate_inputs,
)

from agent.matmul_protocol import (
    matmul_layout,
    encode_matmul_request,
    verify_matmul_response,
)

from agent.oracle_executor import (
    build_oracle_command,
    MAX_STDERR_BYTES,
)

from agent.bounded_process import run_bounded

from agent.local_docker import (
    DOCKER_PREFIX,
    verify_local_docker,
)


MAX_CASES = 280
MAX_BATCH_BYTES = 32 * 1024 * 1024


def digest(data):
    return hashlib.sha256(data).hexdigest()


def default_cases():

    return tuple(
        MatmulCase(n, seed, pattern)
        for n in ev.SIZES
        for seed in ev.SEEDS
        for pattern in ev.PATTERNS
    )


def validate_cases(cases):

    cases = tuple(cases)

    if not 1 <= len(cases) <= MAX_CASES:
        raise ValueError("Invalid batch case count")

    keys = [
        (case.size, case.seed, case.pattern)
        for case in cases
    ]

    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate correctness case")

    input_bytes = 0
    output_bytes = 0

    for case in cases:

        layout = matmul_layout(case.size)

        input_bytes += layout.request_bytes
        output_bytes += layout.response_bytes

    if (
        input_bytes > MAX_BATCH_BYTES
        or output_bytes > MAX_BATCH_BYTES
    ):
        raise ValueError("Batch resource limit exceeded")

    return cases, input_bytes, output_bytes


def build_batch_command(source, container, count):

    if type(count) is not int:
        raise ValueError("Invalid batch count")

    if not 1 <= count <= MAX_CASES:
        raise ValueError("Invalid batch count")

    command = list(
        build_oracle_command(source, container)
    )

    original = command[-1]

    if not original.endswith("exec /tmp/program"):
        raise RuntimeError(
            "Unexpected trusted executor command"
        )

    # Filenames are generated from validated integer
    # indices, never supplied by candidate code.
    executions = []

    for index in range(count):

        executions.append(
            f"/tmp/program "
            f"< /src/requests/{index:04d}.bin "
            f"|| exit 30"
        )

    command[-1] = (
        original.removesuffix("exec /tmp/program")
        + "; ".join(executions)
    )

    return command


def split_responses(payload, cases):

    responses = []
    offset = 0

    for case in cases:

        length = matmul_layout(
            case.size
        ).response_bytes

        end = offset + length

        if end > len(payload):
            raise ValueError(
                "Truncated batch response"
            )

        responses.append(payload[offset:end])

        offset = end

    if offset != len(payload):
        raise ValueError(
            "Unexpected trailing response bytes"
        )

    return responses


def evaluate_batch(
    candidate_path,
    output,
    approved_sha256=None,
    cases=None,
):

    data = ev.read_candidate(
        candidate_path,
        approved_sha256,
    )

    runner = ev.load_runner("oracle")

    cases, input_bytes, output_bytes = (
        validate_cases(
            default_cases()
            if cases is None else cases
        )
    )

    environment = verify_local_docker()

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)

    source = output / "source"
    source.mkdir()

    requests = source / "requests"
    requests.mkdir()

    files = {
        source / "candidate.cpp": data,
        source / "runner.cpp": runner,
    }

    inputs = []

    for index, case in enumerate(cases):

        a, b = generate_inputs(case)

        request = encode_matmul_request(
            a, b, case.size
        )

        path = requests / f"{index:04d}.bin"

        files[path] = request

        inputs.append((a, b))

    for path, content in files.items():
        path.write_bytes(content)

    container = (
        "matmul-batch-" + uuid4().hex[:16]
    )

    command = build_batch_command(
        source, container, len(cases)
    )

    report = {
        "workload": "matmul",
        "status": "started",
        "passed": False,
        "candidate_sha256": digest(data),
        "runner_sha256": digest(runner),
        "expected_cases": len(cases),
        "executed_cases": 0,
        "elements_checked": 0,
        "records": [],
        "input_bytes": input_bytes,
        "expected_output_bytes": output_bytes,
        "docker_environment": environment,
        "measurement_origin":
            "actual-docker-execution",
        "container_removed": False,
        "source_integrity_verified": False,
        "compile_once": True,
        "container_count": 1,
    }

    started = time.monotonic()

    try:

        try:

            result = run_bounded(
                command,
                output / "stdout.bin",
                output / "stderr.txt",
                timeout=210,
                max_stdout_bytes=output_bytes,
                max_stderr_bytes=MAX_STDERR_BYTES,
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

        for path, expected in files.items():

            if path.read_bytes() != expected:
                raise RuntimeError(
                    "Batch source integrity failure"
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
                "Batch execution failed:\n"
                + diagnostic
            )

        payload = (
            output / "stdout.bin"
        ).read_bytes()

        if len(payload) != output_bytes:
            raise ValueError(
                "Batch output size mismatch"
            )

        responses = split_responses(
            payload, cases
        )

        for case, pair, response in zip(
            cases, inputs, responses
        ):

            a, b = pair

            verdict = verify_matmul_response(
                a, b, response, case.size
            )

            report["records"].append({
                "size": case.size,
                "seed": case.seed,
                "pattern": case.pattern,
                "passed": verdict["passed"],
                "verdict": verdict,
                "response_sha256": digest(response),
            })

        report["executed_cases"] = len(
            report["records"]
        )

        report["elements_checked"] = sum(
            r["verdict"]["elements_checked"]
            for r in report["records"]
        )

        report["passed"] = (
            report["executed_cases"] == len(cases)
            and all(
                r["passed"]
                for r in report["records"]
            )
        )

        report["status"] = (
            "completed"
            if report["passed"]
            else "rejected_correctness"
        )

        report["response_sha256"] = digest(payload)

    except Exception as exc:

        report["status"] = "error"
        report["passed"] = False
        report["error"] = str(exc)

    finally:

        report["wall_seconds"] = (
            time.monotonic() - started
        )

        (output / "correctness-report.json").write_text(
            json.dumps(report, indent=2)
        )

    return report
