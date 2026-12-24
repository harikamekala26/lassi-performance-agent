
import pytest

from agent import matmul_evaluator as ev
from agent.matmul_backend import render_candidate


def test_runner_integrity():
    assert ev.digest(
        ev.load_runner("oracle")
    ) == ev.ORACLE_SHA256

    assert ev.digest(
        ev.load_runner("benchmark")
    ) == ev.BENCHMARK_SHA256


def test_trusted_templates():
    assert len(ev.trusted_sources()) == 5


def test_unknown_candidate_rejected(tmp_path):

    path = tmp_path / "unknown.cpp"
    path.write_text("unknown source")

    with pytest.raises(PermissionError):
        ev.read_candidate(path)


def test_hash_is_not_general_authorization(tmp_path):

    path = tmp_path / "unknown.cpp"
    path.write_text("unknown source")

    with pytest.raises(PermissionError):
        ev.read_candidate(
            path, ev.digest(path.read_bytes())
        )


def test_trusted_candidate(tmp_path):

    path = tmp_path / "candidate.cpp"
    path.write_text(
        render_candidate("loop_interchange")
    )

    assert ev.read_candidate(path) == path.read_bytes()


def test_symlink_rejected(tmp_path):

    path = tmp_path / "candidate.cpp"
    path.write_text(render_candidate("baseline"))

    link = tmp_path / "link.cpp"
    link.symlink_to(path)

    with pytest.raises(ValueError):
        ev.read_candidate(link)


@pytest.mark.parametrize(
    "reference,candidate,accepted",
    [
        ([2.0]*10, [1.0]*10, True),
        ([1.0]*10, [2.0]*10, False),
        ([1.0]*10, [0.98]*10, False),
        ([1.0]*10, [1.0]*10, False),
        ([2.0]*10, [1.0]*8+[3.0]*2, True),
        ([2.0]*10, [1.0]*7+[3.0]*3, False),
    ],
)
def test_acceptance(reference, candidate, accepted):

    result = ev.summarize_pairs(
        reference, candidate
    )

    assert result["accepted"] is accepted


@pytest.mark.parametrize(
    "value", [0.0, -1.0, float("inf"), float("nan")]
)
def test_invalid_timing(value):

    with pytest.raises(ValueError):
        ev.summarize_pairs(
            [1.0]*10, [value]*10
        )


def test_wrong_trial_count():

    with pytest.raises(ValueError):
        ev.summarize_pairs([1.0], [0.5])


def test_correctness_failure_blocks_benchmark(
    tmp_path, monkeypatch
):

    path = tmp_path / "candidate.cpp"
    path.write_text(render_candidate("baseline"))

    monkeypatch.setattr(
        ev,
        "evaluate_correctness",
        lambda *args, **kwargs: {"passed": False},
    )

    def forbidden(*args, **kwargs):
        pytest.fail("Benchmark must not execute")

    monkeypatch.setattr(
        ev, "evaluate_performance", forbidden
    )

    result = ev.evaluate_candidate(
        path, tmp_path / "evaluation"
    )

    assert result["status"] == "rejected_correctness"
    assert result["accepted"] is False
    assert result["benchmark"] is None


def test_incomplete_correctness_blocks_benchmark(
    tmp_path
):

    path = tmp_path / "candidate.cpp"
    path.write_text(render_candidate("baseline"))

    with pytest.raises(PermissionError):

        ev.evaluate_performance(
            path,
            tmp_path / "benchmark",
            {
                "passed": True,
                "candidate_sha256":
                    ev.digest(path.read_bytes()),
                "records": [],
            },
        )


def test_evaluation_error_is_not_acceptance(
    tmp_path, monkeypatch
):

    path = tmp_path / "candidate.cpp"
    path.write_text(render_candidate("baseline"))

    def fail(*args, **kwargs):
        raise RuntimeError("Infrastructure failure")

    monkeypatch.setattr(
        ev, "evaluate_correctness", fail
    )

    result = ev.evaluate_candidate(
        path, tmp_path / "evaluation"
    )

    assert result["status"] == "error"
    assert result["accepted"] is False
    assert result["confirmed"] is False
