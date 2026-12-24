import hashlib
import pytest

from agent import local_execution_adapter as a

SOURCE = b"void reduction() {}"
SHA = hashlib.sha256(SOURCE).hexdigest()

REFERENCE = {
    "selected": "baseline",
    "confirmed": True,
}


@pytest.fixture
def candidate(tmp_path, monkeypatch):
    path = tmp_path / "candidate.cpp"
    path.write_bytes(SOURCE)

    def authorize(workload, candidate, sha):
        assert workload == "reduction"
        assert sha == SHA
        return candidate.read_bytes()

    monkeypatch.setattr(
        a.auth, "authorize_reviewed_source", authorize
    )

    return path


def correctness(*args, **kwargs):
    return {
        "candidate_sha256": SHA,
        "passed": True,
    }


def benchmark(*args, **kwargs):
    return {
        "candidate_sha256": SHA,
        "accepted": True,
        "speedup": 2.0,
    }


def test_evaluate(tmp_path, candidate, monkeypatch):
    monkeypatch.setattr(
        a.ev, "evaluate_correctness", correctness
    )
    monkeypatch.setattr(
        a.ev, "evaluate_performance", benchmark
    )

    report = a.evaluate_shared(
        "reduction", candidate, SHA,
        tmp_path / "evaluation", REFERENCE
    )

    assert report["status"] == "awaiting_confirmation"


def test_correctness_rejection(
    tmp_path, candidate, monkeypatch
):
    monkeypatch.setattr(
        a.ev, "evaluate_correctness",
        lambda *args, **kwargs: {
            "candidate_sha256": SHA,
            "passed": False,
        }
    )

    report = a.evaluate_shared(
        "reduction", candidate, SHA,
        tmp_path / "evaluation", REFERENCE
    )

    assert report["status"] == "rejected_correctness"


def test_performance_rejection(
    tmp_path, candidate, monkeypatch
):
    monkeypatch.setattr(
        a.ev, "evaluate_correctness", correctness
    )
    monkeypatch.setattr(
        a.ev, "evaluate_performance",
        lambda *args, **kwargs: {
            "candidate_sha256": SHA,
            "accepted": False,
            "speedup": 0.8,
        }
    )

    report = a.evaluate_shared(
        "reduction", candidate, SHA,
        tmp_path / "evaluation", REFERENCE
    )

    assert report["status"] == "rejected_performance"


def test_confirmation(tmp_path, candidate, monkeypatch):
    seeds = []

    def measured(*args, **kwargs):
        seeds.append(kwargs["seed"])
        return benchmark()

    monkeypatch.setattr(
        a.ev, "evaluate_correctness", correctness
    )
    monkeypatch.setattr(
        a.ev, "evaluate_performance", measured
    )

    result = a.evaluate_shared(
        "reduction", candidate, SHA,
        tmp_path / "evaluation", REFERENCE
    )

    report = a.confirm_shared(
        "reduction", candidate, SHA,
        tmp_path / "confirmation",
        result, REFERENCE
    )

    assert report["confirmed"] is True
    assert report["median_speedup"] == 2.0
    assert seeds == [42, 7, 21, 99]


def test_unvalidated_reference():
    with pytest.raises(ValueError):
        a.reference_strategy(
            "reduction",
            {"selected": "baseline", "confirmed": False}
        )


def test_unsupported_workload(candidate):
    with pytest.raises(ValueError):
        a.verify_candidate("matmul", candidate, SHA)


def test_identity_mismatch(candidate):
    candidate.write_bytes(b"changed")

    with pytest.raises(PermissionError):
        a.verify_candidate("reduction", candidate, SHA)


def test_evaluation_identity_mismatch(
    tmp_path, candidate, monkeypatch
):
    monkeypatch.setattr(
        a.ev, "evaluate_correctness",
        lambda *args, **kwargs: {
            "candidate_sha256": "wrong",
            "passed": True,
        }
    )

    report = a.evaluate_shared(
        "reduction", candidate, SHA,
        tmp_path / "evaluation", REFERENCE
    )

    assert report["status"] == "error"


def test_invalid_confirmation(tmp_path, candidate):
    with pytest.raises(ValueError):
        a.confirm_shared(
            "reduction", candidate, SHA,
            tmp_path / "confirmation",
            {"status": "rejected_performance"},
            REFERENCE
        )
