
import pytest

from agent.oracle_executor import build_oracle_command

from agent.separate_compilation import (
    build_separate_command,
)


def make_sources(path):

    for name in (
        "candidate.cpp",
        "reference.cpp",
        "runner.cpp",
    ):
        (path / name).write_text("// fixture")

    return path


def test_separate_compilation(tmp_path):

    source = make_sources(tmp_path)

    command = build_separate_command(
        source, "test-container"
    )

    script = command[-1]

    assert "-c /src/candidate.cpp" in script
    assert "-c /src/reference.cpp" in script
    assert "-c /src/runner.cpp" in script

    assert "/tmp/candidate.o" in script
    assert "/tmp/reference.o" in script
    assert "/tmp/runner.o" in script

    assert script.endswith("exec /tmp/program")

    assert "SHREC_COMPILE_FAILED" in script
    assert "SHREC_COMPILE_SUCCEEDED" in script


def test_sandbox_configuration_preserved(tmp_path):

    source = make_sources(tmp_path)

    old = build_oracle_command(
        source, "test-container"
    )

    new = build_separate_command(
        source, "test-container"
    )

    assert list(old[:-1]) == new[:-1]


@pytest.mark.parametrize(
    "name",
    [
        "candidate.cpp",
        "reference.cpp",
        "runner.cpp",
    ],
)
def test_missing_source_rejected(tmp_path, name):

    source = make_sources(tmp_path)

    (source / name).unlink()

    with pytest.raises(ValueError):

        build_separate_command(
            source, "test-container"
        )


@pytest.mark.parametrize(
    "name",
    [
        "candidate.cpp",
        "reference.cpp",
        "runner.cpp",
    ],
)
def test_symlink_rejected(tmp_path, name):

    source = make_sources(tmp_path)

    original = source / name
    original.unlink()

    target = source / "target.cpp"
    target.write_text("// target")

    original.symlink_to(target)

    with pytest.raises(ValueError):

        build_separate_command(
            source, "test-container"
        )
