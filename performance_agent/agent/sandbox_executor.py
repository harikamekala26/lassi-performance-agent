import hashlib
import json
import subprocess
import time

from pathlib import Path
from uuid import uuid4

from agent.bounded_process import run_bounded
from agent.local_docker import (
    DOCKER_PREFIX,
    verify_local_docker,
)


IMAGE = (
    "gcc@sha256:"
    "de5c5093e2ceb5c09901ed541ecab0660"
    "d1f01b7fd79587ad0294fa758a1690e"
)

ALLOWED_HARNESSES = {
    "correctness",
    "benchmark",
}

MAX_SOURCE_BYTES = 256 * 1024


def validate_source_directory(source_dir, harness):
    source = Path(source_dir)

    if harness not in ALLOWED_HARNESSES:
        raise ValueError("Unsupported harness")

    if not source.is_dir() or source.is_symlink():
        raise ValueError("Invalid source directory")

    expected = {
        "baseline.cpp",
        "candidate.cpp",
        "correctness.cpp",
        "benchmark.cpp",
    }

    actual = {
        path.name for path in source.iterdir()
    }

    if actual != expected:
        raise ValueError("Unexpected sandbox source files")

    hashes = {}

    for name in sorted(expected):
        path = source / name

        if path.is_symlink() or not path.is_file():
            raise ValueError("Invalid source file")

        content = path.read_bytes()

        if not content:
            raise ValueError("Empty source file")

        if len(content) > MAX_SOURCE_BYTES:
            raise ValueError("Source file exceeds size limit")

        hashes[name] = hashlib.sha256(
            content
        ).hexdigest()

    return hashes


def build_command(source, harness, container_name):
    validate_source_directory(source, harness)

    source = Path(source).resolve()

    return [
        *DOCKER_PREFIX, "run", "--rm",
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
        'g++ -std=c++17 -O3 '
        '/src/baseline.cpp /src/candidate.cpp '
        '"/src/$1.cpp" -o /tmp/program '
        '|| exit 20; /tmp/program',
        "sh", harness,
    ]


def execute_sandbox(source, harness, output):
    source = Path(source)
    output = Path(output)

    hashes_before = validate_source_directory(
        source, harness
    )

    container_name = (
        "performance-agent-" + uuid4().hex[:16]
    )

    command = build_command(
        source, harness, container_name
    )

    output.mkdir(parents=True, exist_ok=False)

    report = {
        "container": container_name,
        "harness": harness,
        "image": IMAGE,
        "platform": "linux/arm64",
        "source_hashes": hashes_before,
        "command": command,
        "status": "started",
        "exit_code": None,
        "timed_out": False,
    }

    report["output_limit_exceeded"] = False
    report["stdout_bytes"] = 0
    report["stderr_bytes"] = 0

    start = time.monotonic()

    try:
        report["docker_environment"] = verify_local_docker()

        try:
            result = run_bounded(
                command,
                output / "stdout.txt",
                output / "stderr.txt",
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

            report["cleanup_exit_code"] = cleanup.exit_code

            inspection = run_bounded(
                [
                    *DOCKER_PREFIX,
                    "ps", "-a",
                    "--filter", f"name=^{container_name}$",
                    "--format", "{{.Names}}",
                ],
                output / "cleanup-check-stdout.txt",
                output / "cleanup-check-stderr.txt",
                timeout=15,
            )

            remaining = (
                output / "cleanup-check-stdout.txt"
            ).read_text().strip()

            report["container_removed"] = (
                inspection.exit_code == 0
                and not remaining
            )

            if not report["container_removed"]:
                raise RuntimeError(
                    "Container cleanup could not be verified"
                )

        if report["output_limit_exceeded"]:
            raise RuntimeError(
                "Sandbox output limit exceeded"
            )

        hashes_after = validate_source_directory(
            source, harness
        )

        if hashes_after != hashes_before:
            raise RuntimeError("Source integrity violation")

        report["source_integrity_verified"] = True

        report["status"] = (
            "completed"
            if report["exit_code"] == 0
            else "execution_failed"
        )

    except Exception as exc:
        report["status"] = "error"
        report["error"] = str(exc)

    finally:
        report["wall_seconds"] = (
            time.monotonic() - start
        )

        with (output / "execution-report.json").open("x") as f:
            json.dump(report, f, indent=2)

    return report
