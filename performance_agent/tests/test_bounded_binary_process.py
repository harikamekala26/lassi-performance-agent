import sys

import pytest

from agent.bounded_process import run_bounded


def test_binary_input_output(tmp_path):

    payload = bytes(range(256)) * 100

    request = tmp_path / "request.bin"
    request.write_bytes(payload)

    stdout = tmp_path / "response.bin"
    stderr = tmp_path / "stderr.txt"

    result = run_bounded(
        [
            sys.executable,
            "-c",
            "import sys; "
            "sys.stdout.buffer.write("
            "sys.stdin.buffer.read())",
        ],
        stdout,
        stderr,
        stdin_path=request,
        max_stdout_bytes=len(payload),
        max_stderr_bytes=1024,
    )

    assert result.exit_code == 0
    assert stdout.read_bytes() == payload
    assert not result.output_limit_exceeded


def test_independent_stdout_limit(tmp_path):

    result = run_bounded(
        [
            sys.executable,
            "-c",
            "import sys; "
            "sys.stdout.buffer.write(b'x' * 4096)",
        ],
        tmp_path / "stdout",
        tmp_path / "stderr",
        max_stdout_bytes=2048,
        max_stderr_bytes=1024,
    )

    assert result.output_limit_exceeded
    assert result.stdout_bytes == 2048


def test_independent_stderr_limit(tmp_path):

    result = run_bounded(
        [
            sys.executable,
            "-c",
            "import sys; "
            "sys.stderr.buffer.write(b'x' * 4096)",
        ],
        tmp_path / "stdout",
        tmp_path / "stderr",
        max_stdout_bytes=8192,
        max_stderr_bytes=1024,
    )

    assert result.output_limit_exceeded
    assert result.stderr_bytes == 1024


def test_empty_binary_output(tmp_path):

    result = run_bounded(
        [sys.executable, "-c", "pass"],
        tmp_path / "stdout",
        tmp_path / "stderr",
        max_stdout_bytes=0,
    )

    assert result.exit_code == 0
    assert result.stdout_bytes == 0


def test_unexpected_output_for_empty_matrix(tmp_path):

    result = run_bounded(
        [sys.executable, "-c", "print('unexpected')"],
        tmp_path / "stdout",
        tmp_path / "stderr",
        max_stdout_bytes=0,
    )

    assert result.output_limit_exceeded
    assert result.stdout_bytes == 0


def test_invalid_stream_limit(tmp_path):

    with pytest.raises(ValueError):

        run_bounded(
            [sys.executable, "-c", "pass"],
            tmp_path / "stdout",
            tmp_path / "stderr",
            max_stdout_bytes=-1,
        )


def test_large_binary_transfer(tmp_path):

    payload = bytes(range(256)) * 8192

    request = tmp_path / "request.bin"
    request.write_bytes(payload)

    stdout = tmp_path / "response.bin"

    result = run_bounded(
        [
            sys.executable,
            "-c",
            "import sys; "
            "sys.stdout.buffer.write("
            "sys.stdin.buffer.read())",
        ],
        stdout,
        tmp_path / "stderr",
        stdin_path=request,
        max_stdout_bytes=len(payload),
        max_stderr_bytes=1024,
    )

    assert result.exit_code == 0
    assert result.stdout_bytes == len(payload)
    assert stdout.read_bytes() == payload
