import json

from pathlib import Path

import pytest

from agent.bounded_process import ProcessResult
from agent import sandbox_executor


@pytest.fixture
def source(tmp_path):
    directory = tmp_path / "source"
    directory.mkdir()

    for name in (
        "baseline.cpp",
        "candidate.cpp",
        "correctness.cpp",
        "benchmark.cpp",
    ):
        (directory / name).write_text("// fixture\n")

    return directory


def mock_environment(monkeypatch):
    monkeypatch.setattr(
        sandbox_executor,
        "verify_local_docker",
        lambda: {
            "context": "desktop-linux",
            "local_endpoint_verified": True,
        },
    )


def mock_execution(
    monkeypatch,
    output_exceeded=False,
    timed_out=False,
    remaining_container=False,
):
    calls = []

    def fake_run(command, stdout, stderr, timeout):
        calls.append(command)

        stdout = Path(stdout)
        stderr = Path(stderr)

        stdout.write_text("")
        stderr.write_text("")

        assert command[:3] == [
            "docker", "--context", "desktop-linux"
        ]

        operation = command[3]

        if operation == "run":
            return ProcessResult(
                exit_code=(
                    125 if output_exceeded
                    else 124 if timed_out
                    else 0
                ),
                timed_out=timed_out,
                output_limit_exceeded=output_exceeded,
                stdout_bytes=0,
                stderr_bytes=0,
            )

        if operation == "ps" and remaining_container:
            stdout.write_text("remaining-container\n")

        return ProcessResult(
            exit_code=0,
            timed_out=False,
            output_limit_exceeded=False,
            stdout_bytes=stdout.stat().st_size,
            stderr_bytes=0,
        )

    monkeypatch.setattr(
        sandbox_executor,
        "run_bounded",
        fake_run,
    )

    return calls


def test_pinned_context(source):
    command = sandbox_executor.build_command(
        source, "correctness", "test-container"
    )

    assert command[:4] == [
        "docker", "--context", "desktop-linux", "run"
    ]


def test_container_logging_disabled(source):
    command = sandbox_executor.build_command(
        source, "correctness", "test-container"
    )

    index = command.index("--log-driver")
    assert command[index + 1] == "none"


def test_successful_execution(
    source, tmp_path, monkeypatch
):
    mock_environment(monkeypatch)
    calls = mock_execution(monkeypatch)

    result = sandbox_executor.execute_sandbox(
        source, "correctness", tmp_path / "output"
    )

    assert result["status"] == "completed"
    assert result["container_removed"] is True
    assert result["source_integrity_verified"] is True

    assert [call[3] for call in calls] == [
        "run", "rm", "ps"
    ]


def test_output_limit_rejected(
    source, tmp_path, monkeypatch
):
    mock_environment(monkeypatch)

    calls = mock_execution(
        monkeypatch,
        output_exceeded=True,
    )

    result = sandbox_executor.execute_sandbox(
        source, "correctness", tmp_path / "output"
    )

    assert result["status"] == "error"
    assert result["output_limit_exceeded"] is True
    assert result["container_removed"] is True

    assert [call[3] for call in calls] == [
        "run", "rm", "ps"
    ]


def test_timeout_cleanup(
    source, tmp_path, monkeypatch
):
    mock_environment(monkeypatch)

    mock_execution(
        monkeypatch,
        timed_out=True,
    )

    result = sandbox_executor.execute_sandbox(
        source, "correctness", tmp_path / "output"
    )

    assert result["timed_out"] is True
    assert result["exit_code"] == 124
    assert result["container_removed"] is True


def test_cleanup_failure_rejected(
    source, tmp_path, monkeypatch
):
    mock_environment(monkeypatch)

    mock_execution(
        monkeypatch,
        remaining_container=True,
    )

    result = sandbox_executor.execute_sandbox(
        source, "correctness", tmp_path / "output"
    )

    assert result["status"] == "error"
    assert result["container_removed"] is False


def test_invalid_environment(
    source, tmp_path, monkeypatch
):
    def reject():
        raise RuntimeError("Unexpected Docker endpoint")

    monkeypatch.setattr(
        sandbox_executor,
        "verify_local_docker",
        reject,
    )

    calls = mock_execution(monkeypatch)

    result = sandbox_executor.execute_sandbox(
        source, "correctness", tmp_path / "output"
    )

    assert result["status"] == "error"
    assert calls == []
