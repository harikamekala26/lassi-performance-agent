import hashlib
import json
import re
import time

from pathlib import Path
from uuid import uuid4

from agent.bounded_process import run_bounded

from agent.local_docker import (
    DOCKER_PREFIX,
    verify_local_docker,
)

from agent.real_evaluator import (
    trusted_candidate_hashes,
)

from agent.sandbox_executor import IMAGE

from agent.oracle_protocol import (
    encode_request,
    verify_response,
    transpose_layout,
)


ROOT = Path(__file__).resolve().parents[1]

RUNNER = (
    ROOT
    / "workloads"
    / "transpose"
    / "oracle"
    / "runner.cpp"
)

RUNNER_SHA256 = (
    "57c3c46e43bb8f8cc77144530ab82cd78"
    "1731dde085c342f1040961a348feeff"
)

MAX_SOURCE_BYTES = 256 * 1024
MAX_STDERR_BYTES = 1024 * 1024


def digest(content):
    return hashlib.sha256(content).hexdigest()


def build_oracle_command(source, container_name):

    source = Path(source).resolve()

    return [
        *DOCKER_PREFIX,
        "run",
        "--rm",
        "-i",
        "--name", container_name,
        "--pull", "never",
        "--log-driver", "none",
        "--platform", "linux/arm64",
        "--network", "none",
        "--ipc", "none",
        "--read-only",
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
        "--memory", "1g",
        "--memory-swap", "1g",
        "--cpus", "1",
        "--pids-limit", "64",
        "--user", "65534:65534",
        "--ulimit", "core=0:0",
        "--ulimit", "nofile=128:128",
        "--ulimit", "fsize=67108864:67108864",
        "--tmpfs",
        "/tmp:rw,exec,nosuid,nodev,size=256m,mode=1777",
        "--mount",
        f"type=bind,source={source},target=/src,readonly",
        "--workdir", "/tmp",
        IMAGE,
        "timeout", "--kill-after=5s", "180s",
        "sh", "-c",
        (
            "g++ -std=c++17 -O3 "
            "/src/candidate.cpp "
            "/src/runner.cpp "
            "-o /tmp/program >&2 "
            "|| { printf '\\nSHREC_COMPILE_FAILED\\n' >&2; exit 20; }; "
            "printf 'SHREC_COMPILE_SUCCEEDED\\n' >&2; "
            "exec /tmp/program"
        ),
    ]


def execute_oracle(candidate, values, n, output):

    candidate = Path(candidate)
    output = Path(output)

    if candidate.is_symlink():
        raise ValueError("Candidate symlink rejected")

    candidate_source = candidate.read_bytes()
    candidate_hash = digest(candidate_source)

    if candidate_hash not in trusted_candidate_hashes():
        raise ValueError(
            "Only trusted control fixtures are permitted"
        )

    if not 0 < len(candidate_source) <= MAX_SOURCE_BYTES:
        raise ValueError("Invalid candidate source size")

    runner_source = RUNNER.read_bytes()

    if digest(runner_source) != RUNNER_SHA256:
        raise ValueError("Runner integrity mismatch")

    layout = transpose_layout(n)
    request = encode_request(values, n)

    environment = verify_local_docker()

    output.mkdir(parents=True, exist_ok=False)

    source = output / "source"
    source.mkdir()

    (source / "candidate.cpp").write_bytes(
        candidate_source
    )

    (source / "runner.cpp").write_bytes(
        runner_source
    )

    request_path = output / "request.bin"
    request_path.write_bytes(request)

    container_name = (
        "performance-oracle-" + uuid4().hex[:16]
    )

    command = build_oracle_command(
        source,
        container_name,
    )

    report = {
        "status": "started",
        "candidate_sha256": candidate_hash,
        "runner_sha256": RUNNER_SHA256,
        "request_sha256": digest(request),
        "matrix_size": n,
        "expected_output_bytes": layout.response_bytes,
        "container": container_name,
        "docker_environment": environment,
        "measurement_origin": "actual-docker-execution",
    }

    start = time.monotonic()

    try:

        try:

            result = run_bounded(
                command,
                output / "response.bin",
                output / "stderr.txt",
                stdin_path=request_path,
                max_stdout_bytes=layout.response_bytes,
                max_stderr_bytes=MAX_STDERR_BYTES,
                timeout=210,
            )

            report.update({
                "exit_code": result.exit_code,
                "timed_out": result.timed_out,
                "output_limit_exceeded":
                    result.output_limit_exceeded,
                "stdout_bytes": result.stdout_bytes,
                "stderr_bytes": result.stderr_bytes,
            })

        finally:

            cleanup = run_bounded(
                [
                    *DOCKER_PREFIX,
                    "rm", "-f", container_name,
                ],
                output / "cleanup-stdout.txt",
                output / "cleanup-stderr.txt",
                timeout=30,
            )

            report["cleanup_exit_code"] = (
                cleanup.exit_code
            )

            inspection = run_bounded(
                [
                    *DOCKER_PREFIX,
                    "ps", "-a",
                    "--format", "{{.Names}}",
                ],
                output / "inspection-stdout.txt",
                output / "inspection-stderr.txt",
                timeout=15,
            )

            remaining = (
                output / "inspection-stdout.txt"
            ).read_text().splitlines()

            report["container_removed"] = (
                inspection.exit_code == 0
                and not inspection.timed_out
                and not inspection.output_limit_exceeded
                and container_name not in remaining
            )

            if not report["container_removed"]:
                raise RuntimeError(
                    "Container cleanup not verified"
                )

        if result.timed_out:
            raise RuntimeError("Oracle execution timed out")

        if result.output_limit_exceeded:
            raise RuntimeError("Oracle output limit exceeded")

        if digest(
            (source / "candidate.cpp").read_bytes()
        ) != candidate_hash:
            raise RuntimeError("Candidate source changed")

        if digest(
            (source / "runner.cpp").read_bytes()
        ) != RUNNER_SHA256:
            raise RuntimeError("Runner source changed")

        if digest(
            request_path.read_bytes()
        ) != report["request_sha256"]:
            raise RuntimeError("Request changed")

        report["source_integrity_verified"] = True

        diagnostic = (
            output / "stderr.txt"
        ).read_text(errors="replace")

        lines = diagnostic.splitlines()

        compile_failed = (
            lines.count("SHREC_COMPILE_FAILED") == 1
            and "SHREC_COMPILE_SUCCEEDED" not in lines
            and lines[-1] == "SHREC_COMPILE_FAILED"
        )

        candidate_error = bool(re.search(
            r"(?m)^/src/candidate\.cpp:\d+(?::\d+)?: error:",
            diagnostic,
        ))

        ambiguous_error = bool(re.search(
            r"internal compiler error|fatal error:|"
            r"out of memory|killed signal|"
            r"undefined reference|"
            r"/src/runner\.cpp:\d+(?::\d+)?: error:",
            diagnostic,
            flags=re.IGNORECASE,
        ))

        report["compilation_failed"] = compile_failed

        if result.exit_code != 0:
            if (
                result.exit_code == 20
                and compile_failed
                and candidate_error
                and not ambiguous_error
                and result.stdout_bytes == 0
            ):
                report["status"] = "rejected_compilation"
                report["failure_stage"] = "compilation"
                report["candidate_fault_established"] = True
                report["diagnostic"] = diagnostic[-4000:]
                report["benchmark_executed"] = False
                return report

            raise RuntimeError(
                f"Oracle execution failed: {result.exit_code}"
            )

        if (
            lines.count("SHREC_COMPILE_SUCCEEDED") != 1
            or "SHREC_COMPILE_FAILED" in lines
        ):
            raise RuntimeError("Compilation phase not verified")

        payload = (
            output / "response.bin"
        ).read_bytes()

        report["response_sha256"] = digest(payload)

        report["correctness"] = verify_response(
            values,
            payload,
            n,
        )

        report["status"] = "completed"

    except Exception as exc:

        report["status"] = "error"
        report["error"] = str(exc)

    finally:

        report["wall_seconds"] = (
            time.monotonic() - start
        )

        with (output / "oracle-report.json").open("x") as f:
            json.dump(report, f, indent=2)

    return report
