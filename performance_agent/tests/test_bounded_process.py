import sys

import pytest

from agent.bounded_process import run_bounded


def execute(tmp_path, code, **kwargs):

    stdout = tmp_path / "stdout.txt"
    stderr = tmp_path / "stderr.txt"

    result = run_bounded(
        [sys.executable, "-c", code],
        stdout,
        stderr,
        **kwargs,
    )

    return result, stdout, stderr


def test_normal_execution(tmp_path):

    result, stdout, stderr = execute(
        tmp_path,
        "print('hello')",
    )

    assert result.exit_code == 0
    assert not result.timed_out
    assert not result.output_limit_exceeded
    assert stdout.read_text() == "hello\n"
    assert stderr.read_bytes() == b""


def test_stderr_capture(tmp_path):

    result, stdout, stderr = execute(
        tmp_path,
        "import sys; print('error', file=sys.stderr)",
    )

    assert result.exit_code == 0
    assert stderr.read_text() == "error\n"


def test_nonzero_exit(tmp_path):

    result, _, _ = execute(
        tmp_path,
        "raise SystemExit(7)",
    )

    assert result.exit_code == 7


def test_timeout(tmp_path):

    result, _, _ = execute(
        tmp_path,
        "import time; time.sleep(10)",
        timeout=0.2,
    )

    assert result.timed_out
    assert result.exit_code == 124


def test_stdout_limit(tmp_path):

    result, stdout, _ = execute(
        tmp_path,
        "print('x' * 100000)",
        max_output_bytes=1024,
    )

    assert result.output_limit_exceeded
    assert result.exit_code == 125
    assert stdout.stat().st_size == 1024


def test_stderr_limit(tmp_path):

    result, _, stderr = execute(
        tmp_path,
        "import sys; print('x' * 100000, file=sys.stderr)",
        max_output_bytes=1024,
    )

    assert result.output_limit_exceeded
    assert stderr.stat().st_size == 1024


def test_exact_output_limit(tmp_path):

    result, stdout, _ = execute(
        tmp_path,
        "import sys; sys.stdout.write('x' * 1024)",
        max_output_bytes=1024,
    )

    assert result.exit_code == 0
    assert not result.output_limit_exceeded
    assert stdout.stat().st_size == 1024


def test_invalid_timeout(tmp_path):

    with pytest.raises(ValueError):
        execute(
            tmp_path,
            "print('hello')",
            timeout=0,
        )


def test_invalid_output_limit(tmp_path):

    with pytest.raises(ValueError):
        execute(
            tmp_path,
            "print('hello')",
            max_output_bytes=0,
        )
