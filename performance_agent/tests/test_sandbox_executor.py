import pytest

from agent.sandbox_executor import (
    validate_source_directory,
    build_command,
    MAX_SOURCE_BYTES,
)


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
        (directory / name).write_text(
            "// Trusted test fixture\n"
        )

    return directory


def test_valid_source_directory(source):
    hashes = validate_source_directory(
        source, "correctness"
    )

    assert len(hashes) == 4
    assert all(
        len(value) == 64
        for value in hashes.values()
    )


def test_missing_source(source):
    (source / "candidate.cpp").unlink()

    with pytest.raises(ValueError):
        validate_source_directory(
            source, "correctness"
        )


def test_unexpected_file(source):
    (source / "extra.txt").write_text("unexpected")

    with pytest.raises(ValueError):
        validate_source_directory(
            source, "correctness"
        )


def test_symlink_rejected(source):
    candidate = source / "candidate.cpp"
    candidate.unlink()

    candidate.symlink_to(
        source / "baseline.cpp"
    )

    with pytest.raises(ValueError):
        validate_source_directory(
            source, "correctness"
        )


def test_empty_source(source):
    (source / "candidate.cpp").write_text("")

    with pytest.raises(ValueError):
        validate_source_directory(
            source, "correctness"
        )


def test_oversized_source(source):
    (source / "candidate.cpp").write_text(
        "x" * (MAX_SOURCE_BYTES + 1)
    )

    with pytest.raises(ValueError):
        validate_source_directory(
            source, "correctness"
        )


def test_invalid_harness(source):
    with pytest.raises(ValueError):
        build_command(
            source, "unknown", "test-container"
        )


def test_network_disabled(source):
    command = build_command(
        source, "correctness", "test-container"
    )

    assert command[
        command.index("--network") + 1
    ] == "none"


def test_read_only_filesystem(source):
    command = build_command(
        source, "correctness", "test-container"
    )

    assert "--read-only" in command

    mount = command[
        command.index("--mount") + 1
    ]

    assert mount.endswith(",readonly")


def test_unprivileged_execution(source):
    command = build_command(
        source, "correctness", "test-container"
    )

    assert command[
        command.index("--user") + 1
    ] == "65534:65534"

    assert command[
        command.index("--cap-drop") + 1
    ] == "ALL"

    assert "no-new-privileges" in command
    assert "--privileged" not in command


def test_resource_limits(source):
    command = build_command(
        source, "correctness", "test-container"
    )

    assert command[
        command.index("--memory") + 1
    ] == "1g"

    assert command[
        command.index("--cpus") + 1
    ] == "1"

    assert command[
        command.index("--pids-limit") + 1
    ] == "64"


def test_ipc_disabled(source):
    command = build_command(
        source, "correctness", "test-container"
    )

    assert command[
        command.index("--ipc") + 1
    ] == "none"


def test_image_pull_disabled(source):
    command = build_command(
        source, "benchmark", "test-container"
    )

    assert command[
        command.index("--pull") + 1
    ] == "never"
