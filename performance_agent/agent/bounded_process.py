import selectors
import subprocess
import time

from dataclasses import dataclass
from pathlib import Path
from contextlib import nullcontext


MAX_OUTPUT_BYTES = 1024 * 1024


@dataclass(frozen=True)
class ProcessResult:
    exit_code: int
    timed_out: bool
    output_limit_exceeded: bool
    stdout_bytes: int
    stderr_bytes: int


def run_bounded(
    command,
    stdout_path,
    stderr_path,
    timeout=210,
    max_output_bytes=MAX_OUTPUT_BYTES,
    stdin_path=None,
    max_stdout_bytes=None,
    max_stderr_bytes=None,
):
    if timeout <= 0:
        raise ValueError("Invalid timeout")

    if max_output_bytes <= 0:
        raise ValueError("Invalid output limit")

    limits = {
        "stdout": (
            max_output_bytes
            if max_stdout_bytes is None
            else max_stdout_bytes
        ),
        "stderr": (
            max_output_bytes
            if max_stderr_bytes is None
            else max_stderr_bytes
        ),
    }

    for limit in limits.values():
        if type(limit) is not int or limit < 0:
            raise ValueError("Invalid stream limit")

    deadline = time.monotonic() + timeout

    counts = {
        "stdout": 0,
        "stderr": 0,
    }

    timed_out = False
    output_limit_exceeded = False

    with Path(stdout_path).open("xb") as stdout:
        with Path(stderr_path).open("xb") as stderr:

            input_context = (
                Path(stdin_path).open("rb")
                if stdin_path is not None
                else nullcontext(subprocess.DEVNULL)
            )

            with input_context as input_stream:
                process = subprocess.Popen(
                    command,
                    stdin=input_stream,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    shell=False,
                )

            try:
                with selectors.DefaultSelector() as selector:

                    selector.register(
                        process.stdout,
                        selectors.EVENT_READ,
                        ("stdout", stdout),
                    )

                    selector.register(
                        process.stderr,
                        selectors.EVENT_READ,
                        ("stderr", stderr),
                    )

                    while selector.get_map():

                        remaining = (
                            deadline - time.monotonic()
                        )

                        if remaining <= 0:
                            timed_out = True
                            break

                        events = selector.select(
                            timeout=min(remaining, 0.2)
                        )

                        for key, _ in events:

                            stream_name, destination = key.data

                            chunk = key.fileobj.read1(65536)

                            if not chunk:
                                selector.unregister(
                                    key.fileobj
                                )
                                continue

                            available = (
                                limits[stream_name]
                                - counts[stream_name]
                            )

                            allowed = chunk[:available]

                            destination.write(allowed)

                            counts[stream_name] += len(
                                allowed
                            )

                            if len(chunk) > available:
                                output_limit_exceeded = True
                                break

                        if output_limit_exceeded:
                            break

                if not timed_out and not output_limit_exceeded:
                    try:
                        process.wait(
                            timeout=max(
                                0.001,
                                deadline - time.monotonic(),
                            )
                        )
                    except subprocess.TimeoutExpired:
                        timed_out = True

            finally:
                if process.poll() is None:
                    process.kill()

                process.wait()

                process.stdout.close()
                process.stderr.close()

    return ProcessResult(
        exit_code=(
            124 if timed_out
            else 125 if output_limit_exceeded
            else process.returncode
        ),
        timed_out=timed_out,
        output_limit_exceeded=output_limit_exceeded,
        stdout_bytes=counts["stdout"],
        stderr_bytes=counts["stderr"],
    )
