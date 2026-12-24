
"""Shared isolated compilation command builder."""

from pathlib import Path

from agent.oracle_executor import build_oracle_command


COMPILE_COMMAND = (
    "g++ -std=c++17 -O3 "
    "-c /src/candidate.cpp "
    "-o /tmp/candidate.o >&2 && "
    "g++ -std=c++17 -O3 "
    "-c /src/reference.cpp "
    "-o /tmp/reference.o >&2 && "
    "g++ -std=c++17 -O3 "
    "-c /src/runner.cpp "
    "-o /tmp/runner.o >&2 && "
    "g++ /tmp/candidate.o "
    "/tmp/reference.o /tmp/runner.o "
    "-o /tmp/program >&2"
)


def build_separate_command(source, container_name):

    source = Path(source)

    if source.is_symlink() or not source.is_dir():
        raise ValueError("Invalid source directory")

    for name in (
        "candidate.cpp",
        "reference.cpp",
        "runner.cpp",
    ):

        path = source / name

        if path.is_symlink() or not path.is_file():
            raise ValueError(
                f"Invalid source file: {name}"
            )

    command = list(
        build_oracle_command(
            source, container_name
        )
    )

    original = command[-1]

    expected = (
        "g++ -std=c++17 -O3 "
        "/src/candidate.cpp /src/runner.cpp "
        "-o /tmp/program >&2"
    )

    if (
        not original.startswith(expected)
        or original.count(expected) != 1
        or not original.endswith("exec /tmp/program")
    ):
        raise RuntimeError(
            "Unexpected trusted executor command"
        )

    command[-1] = original.replace(
        expected,
        COMPILE_COMMAND,
        1,
    )

    return command
