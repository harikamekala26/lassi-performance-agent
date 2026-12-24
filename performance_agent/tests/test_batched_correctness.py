
import pytest

from agent import batched_correctness as batch
from agent.matmul_backend import MatmulCase
from agent.matmul_protocol import matmul_layout
from agent.oracle_executor import build_oracle_command


def test_default_suite():

    cases, inputs, outputs = batch.validate_cases(
        batch.default_cases()
    )

    assert len(cases) == 280
    assert inputs > 0
    assert outputs == 646340 * 24


def test_empty_batch_rejected():

    with pytest.raises(ValueError):
        batch.validate_cases([])


def test_duplicate_case_rejected():

    case = MatmulCase(7, 42, "random")

    with pytest.raises(ValueError):
        batch.validate_cases([case, case])


def test_batch_resource_limit():

    with pytest.raises(ValueError):
        batch.validate_cases([
            MatmulCase(1024, 42, "random"),
            MatmulCase(1024, 7, "random"),
        ])


@pytest.mark.parametrize(
    "count", [0, -1, 281, True, 1.5]
)
def test_invalid_count(tmp_path, count):

    with pytest.raises(ValueError):

        batch.build_batch_command(
            tmp_path, "test", count
        )


def test_docker_restrictions_preserved(tmp_path):

    old = build_oracle_command(
        tmp_path, "test"
    )

    new = batch.build_batch_command(
        tmp_path, "test", 3
    )

    assert list(old[:-1]) == new[:-1]

    assert new[-1].count(
        "g++ -std=c++17"
    ) == 1

    for index in range(3):

        assert (
            f"/src/requests/{index:04d}.bin"
            in new[-1]
        )


def test_response_boundaries():

    cases = (
        MatmulCase(0, 42, "random"),
        MatmulCase(1, 42, "random"),
        MatmulCase(7, 42, "random"),
    )

    expected = [
        bytes([index]) *
        matmul_layout(case.size).response_bytes
        for index, case in enumerate(cases)
    ]

    assert batch.split_responses(
        b"".join(expected), cases
    ) == expected


@pytest.mark.parametrize("delta", [-1, 1])
def test_invalid_response_size(delta):

    cases = (
        MatmulCase(7, 42, "random"),
    )

    size = matmul_layout(7).response_bytes

    with pytest.raises(ValueError):

        batch.split_responses(
            bytes(size + delta),
            cases,
        )


def test_unknown_candidate_blocked(tmp_path):

    candidate = tmp_path / "unknown.cpp"
    candidate.write_text("unknown")

    with pytest.raises(PermissionError):

        batch.evaluate_batch(
            candidate,
            tmp_path / "execution",
        )

    assert not (
        tmp_path / "execution"
    ).exists()
