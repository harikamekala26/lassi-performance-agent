
import pytest

from agent import matmul_evaluator as ev
from agent import batched_correctness as batch


def test_default_correctness_dispatch(monkeypatch):

    calls = []

    def fake(*args, **kwargs):

        calls.append((args, kwargs))

        return {
            "status": "completed",
            "passed": True,
        }

    monkeypatch.setattr(
        batch, "evaluate_batch", fake
    )

    report = ev.evaluate_correctness(
        "candidate.cpp",
        "output",
        approved_sha256="fixture",
    )

    assert report["passed"]
    assert len(calls) == 1

    assert calls[0][1]["approved_sha256"] == "fixture"


def test_batch_failure_propagates(monkeypatch):

    monkeypatch.setattr(
        batch,
        "evaluate_batch",
        lambda *args, **kwargs: {
            "status": "error",
            "passed": False,
            "error": "Infrastructure failure",
        },
    )

    with pytest.raises(
        RuntimeError,
        match="Infrastructure failure",
    ):

        ev.evaluate_correctness(
            "candidate.cpp",
            "output",
        )


def test_correctness_rejection_preserved(monkeypatch):

    monkeypatch.setattr(
        batch,
        "evaluate_batch",
        lambda *args, **kwargs: {
            "status": "rejected_correctness",
            "passed": False,
        },
    )

    report = ev.evaluate_correctness(
        "candidate.cpp",
        "output",
    )

    assert report["passed"] is False

    assert report["status"] == "rejected_correctness"


def test_individual_evaluator_preserved():

    assert callable(
        ev.evaluate_correctness_individual
    )
