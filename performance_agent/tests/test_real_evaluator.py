import pytest

from agent.real_evaluator import (
    verify_execution,
    trusted_candidate_hashes,
)


HASHES = {
    "candidate.cpp": "test-hash",
}


def valid_report():
    return {
        "status": "completed",
        "timed_out": False,
        "exit_code": 0,
        "source_integrity_verified": True,
        "source_hashes": HASHES.copy(),
    }


def test_valid_execution():
    verify_execution(
        valid_report(), HASHES, (0,)
    )


def test_correctness_failure_exit_allowed():
    report = valid_report()
    report["status"] = "execution_failed"
    report["exit_code"] = 1

    verify_execution(
        report, HASHES, (0, 1)
    )


def test_benchmark_failure_rejected():
    report = valid_report()
    report["exit_code"] = 1

    with pytest.raises(RuntimeError):
        verify_execution(report, HASHES, (0,))


def test_timeout_rejected():
    report = valid_report()
    report["timed_out"] = True

    with pytest.raises(RuntimeError):
        verify_execution(report, HASHES, (0,))


def test_integrity_failure_rejected():
    report = valid_report()
    report["source_integrity_verified"] = False

    with pytest.raises(RuntimeError):
        verify_execution(report, HASHES, (0,))


def test_source_hash_mismatch():
    report = valid_report()
    report["source_hashes"] = {
        "candidate.cpp": "different"
    }

    with pytest.raises(RuntimeError):
        verify_execution(report, HASHES, (0,))


def test_execution_error_rejected():
    report = valid_report()
    report["status"] = "error"

    with pytest.raises(RuntimeError):
        verify_execution(report, HASHES, (0,))


def test_trusted_candidate_hashes():
    hashes = trusted_candidate_hashes()

    assert len(hashes) == 2
    assert all(len(value) == 64 for value in hashes)
