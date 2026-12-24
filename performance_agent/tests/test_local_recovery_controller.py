import hashlib
import pytest

from agent.local_recovery_controller import run_recovery

BASELINE = "void reduction() { int x = 0; }"
CANDIDATE = "void reduction() { int x = 1; }"
OTHER = "void reduction() { int x = 2; }"


def approved(workload, candidate, sha):
    assert hashlib.sha256(candidate.read_bytes()).hexdigest() == sha
    return sha


def forbidden(*args, **kwargs):
    raise AssertionError("Unexpected callback")


def reference():
    return {
        "selected": "baseline",
        "confirmed": True,
    }


def invoke(tmp_path, **overrides):
    kwargs = {
        "workload": "reduction",
        "mode": "llm-only",
        "output": tmp_path / "run",
        "baseline_source": BASELINE,
        "deterministic_sources": {},
        "generate": lambda context: CANDIDATE,
        "request_approval": approved,
        "evaluate": forbidden,
        "confirm": forbidden,
        "reference": reference(),
        "max_attempts": 3,
    }

    kwargs.update(overrides)

    return run_recovery(**kwargs)


def benchmark(accepted):
    return {
        "speedup": 2.0 if accepted else 0.8,
        "accepted": accepted,
        "reference_strategy": "baseline",
        "reference_median_ms": 2.0,
        "candidate_median_ms": 1.0 if accepted else 2.5,
        "paired_wins": 10 if accepted else 0,
        "paired_trials": 10,
    }


def evaluated(workload, candidate, sha, output, reference):
    return {
        "candidate_sha256": sha,
        "status": "awaiting_confirmation",
        "correctness": {"passed": True},
        "benchmark": benchmark(True),
    }


def confirmed(workload, candidate, sha, output, result, reference):
    return {
        "candidate_sha256": sha,
        "status": "confirmed",
        "confirmed": True,
    }


def test_deterministic_reference(tmp_path):
    report = invoke(
        tmp_path,
        mode="deterministic-only",
        generate=forbidden,
        request_approval=forbidden,
    )
    assert report["model_calls"] == 0
    assert report["status"] == "reference_retained"


def test_duplicate_budget(tmp_path):
    report = invoke(
        tmp_path,
        generate=lambda context: BASELINE,
        request_approval=forbidden,
    )
    assert report["model_calls"] == 3
    assert report["status"] == "reference_retained"
    assert all(
        a["status"] == "rejected_duplicate"
        for a in report["attempts"]
    )


def test_approval_required(tmp_path):
    report = invoke(
        tmp_path,
        request_approval=lambda *args: None,
    )
    assert report["status"] == "approval_required"
    assert report["model_calls"] == 1
    assert not report["attempts"][0]["kernel_execution_authorized"]


def test_wrong_hash(tmp_path):
    report = invoke(
        tmp_path,
        request_approval=lambda *args: "0" * 64,
    )
    assert report["status"] == "approval_required"


def test_confirmed_candidate(tmp_path):
    report = invoke(
        tmp_path,
        evaluate=evaluated,
        confirm=confirmed,
    )
    assert report["confirmed"] is True
    assert report["selected"] == "llm-reviewed"
    assert report["model_calls"] == 1


def test_confirmation_rejected(tmp_path):
    def reject(workload, candidate, sha, output, result, reference):
        return {
            "candidate_sha256": sha,
            "status": "rejected_performance",
            "confirmed": False,
        }

    report = invoke(
        tmp_path,
        evaluate=evaluated,
        confirm=reject,
    )
    assert report["status"] == "reference_retained"
    assert report["selected"] == "baseline"


def test_compiler_feedback_recovery(tmp_path):
    def generate(context):
        if context["attempt"] == 1:
            return CANDIDATE

        assert context["feedback"]["status"] == "rejected_compilation"
        assert context["parent_source"] == CANDIDATE

        return OTHER

    def evaluate(workload, candidate, sha, output, reference):
        if candidate.read_text() == CANDIDATE:
            return {
                "candidate_sha256": sha,
                "status": "rejected_compilation",
                "diagnostic": "missing declaration",
            }

        return evaluated(
            workload, candidate, sha, output, reference
        )

    report = invoke(
        tmp_path,
        generate=generate,
        evaluate=evaluate,
        confirm=confirmed,
    )
    assert report["model_calls"] == 2
    assert report["confirmed"] is True


def test_performance_feedback(tmp_path):
    def generate(context):
        if context["attempt"] == 1:
            return CANDIDATE

        assert context["feedback"]["evidence"]["speedup"] == 0.8
        return OTHER

    def evaluate(workload, candidate, sha, output, reference):
        return {
            "candidate_sha256": sha,
            "status": "rejected_performance",
            "benchmark": benchmark(False),
        }

    report = invoke(
        tmp_path,
        generate=generate,
        evaluate=evaluate,
        max_attempts=2,
    )
    assert report["status"] == "reference_retained"
    assert report["model_calls"] == 2


def test_source_mutation(tmp_path):
    def mutate(workload, candidate, sha):
        candidate.write_text(OTHER)
        return sha

    report = invoke(
        tmp_path,
        request_approval=mutate,
    )
    assert report["status"] == "error"
    assert report["selected"] == "baseline"


def test_evaluation_hash_mismatch(tmp_path):
    report = invoke(
        tmp_path,
        evaluate=lambda *args: {
            "candidate_sha256": "wrong",
            "status": "awaiting_confirmation",
        },
    )
    assert report["status"] == "error"


def test_generation_error(tmp_path):
    def fail(context):
        raise RuntimeError("Provider unavailable")

    report = invoke(tmp_path, generate=fail)
    assert report["status"] == "error"
    assert report["model_calls"] == 1


def test_invalid_generation(tmp_path):
    report = invoke(
        tmp_path,
        generate=lambda context: "",
        max_attempts=2,
    )
    assert report["model_calls"] == 2
    assert report["status"] == "reference_retained"


def test_llm_only_no_deterministic_hints(tmp_path):
    with pytest.raises(ValueError):
        invoke(
            tmp_path,
            deterministic_sources={"optimized": OTHER},
        )


def test_hybrid_deterministic_duplicate(tmp_path):
    report = invoke(
        tmp_path,
        mode="hybrid",
        deterministic_sources={"optimized": CANDIDATE},
        request_approval=forbidden,
    )
    assert report["model_calls"] == 3
    assert report["status"] == "reference_retained"


def test_unvalidated_reference(tmp_path):
    with pytest.raises(ValueError):
        invoke(
            tmp_path,
            reference={
                "selected": "baseline",
                "confirmed": False,
            },
        )


@pytest.mark.parametrize("budget", [0, -1, 11, True, 1.5])
def test_invalid_budget(tmp_path, budget):
    with pytest.raises(ValueError):
        invoke(tmp_path, max_attempts=budget)


def test_infrastructure_error_stops(tmp_path):
    def evaluate(workload, candidate, sha, output, reference):
        return {
            "candidate_sha256": sha,
            "status": "error",
            "error": "Docker unavailable",
        }

    report = invoke(tmp_path, evaluate=evaluate)
    assert report["status"] == "error"
    assert report["model_calls"] == 1


def test_confirmation_identity_mismatch(tmp_path):
    report = invoke(
        tmp_path,
        evaluate=evaluated,
        confirm=lambda *args: {
            "candidate_sha256": "wrong",
            "status": "confirmed",
            "confirmed": True,
        },
    )
    assert report["status"] == "error"
    assert report["selected"] == "baseline"
