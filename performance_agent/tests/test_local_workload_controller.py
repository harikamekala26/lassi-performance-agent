
import pytest

from agent import local_workload_controller as ctl


@pytest.mark.parametrize("workload", ctl.WORKLOADS)
@pytest.mark.parametrize("mode", ctl.MODES)
def test_valid_request(workload, mode):

    ctl.validate_request(workload, mode)


def test_invalid_workload():

    with pytest.raises(ValueError):
        ctl.validate_request(
            "unknown", "hybrid"
        )


def test_invalid_mode():

    with pytest.raises(ValueError):
        ctl.validate_request(
            "matmul", "unknown"
        )


@pytest.mark.parametrize(
    "workload", ["stencil", "reduction"]
)
def test_deterministic_strategies(workload):

    strategies = ctl.candidate_strategies(
        workload, "deterministic-only"
    )

    assert len(strategies) == 3
    assert "baseline" not in strategies
    assert "llm-reviewed" not in strategies


@pytest.mark.parametrize(
    "workload", ["stencil", "reduction"]
)
def test_llm_strategies(workload):

    assert ctl.candidate_strategies(
        workload, "llm-only"
    ) == ("llm-reviewed",)


@pytest.mark.parametrize(
    "workload", ["stencil", "reduction"]
)
def test_hybrid_strategies(workload):

    strategies = ctl.candidate_strategies(
        workload, "hybrid"
    )

    assert len(strategies) == 4
    assert strategies[-1] == "llm-reviewed"


def test_missing_review():

    with pytest.raises(PermissionError):
        ctl.review_arguments(
            "llm-reviewed", None, None
        )


def test_review_arguments():

    assert ctl.review_arguments(
        "llm-reviewed", "candidate.cpp", "sha"
    ) == {
        "candidate_path": "candidate.cpp",
        "approved_sha256": "sha",
    }


def test_deterministic_arguments():

    assert ctl.review_arguments(
        "combined", None, None
    ) == {}


def test_matmul_dispatch(monkeypatch):

    monkeypatch.setattr(
        ctl.mm,
        "search",
        lambda **kwargs: kwargs,
    )

    result = ctl.search(
        "matmul",
        "hybrid",
        "output",
        approved_sha256="sha",
    )

    assert result["mode"] == "hybrid"
    assert result["output"] == "output"


def test_transpose_dispatch(monkeypatch):

    monkeypatch.setattr(
        ctl,
        "optimize_hybrid",
        lambda **kwargs: kwargs,
    )

    result = ctl.search(
        "transpose",
        "hybrid",
        "output",
        baseline_source="source",
    )

    assert result["workload_name"] == "transpose"
    assert result["output_dir"] == "output"


@pytest.mark.parametrize(
    "workload", ["stencil", "reduction"]
)
def test_shared_dispatch(workload, monkeypatch):

    monkeypatch.setattr(
        ctl,
        "search_shared",
        lambda *args, **kwargs: args,
    )

    assert ctl.search(
        workload, "hybrid", "output"
    ) == (workload, "hybrid", "output")


def test_confirmation_workload_mismatch():

    with pytest.raises(ValueError):

        ctl.confirm(
            "stencil",
            {"workload": "reduction"},
            "output",
        )


def test_rank_rejects_failed_candidate():

    assert ctl.rank_shared([
        {
            "status": "rejected_correctness",
            "correctness": {"passed": False},
            "benchmark": None,
        }
    ]) == []


def test_rank_uses_latency():

    def record(sha, latency):

        return {
            "status": "awaiting_confirmation",
            "candidate_sha256": sha,
            "correctness": {"passed": True},
            "benchmark": {
                "accepted": True,
                "candidate_median_ms": latency,
                "paired_wins": 10,
            },
        }

    result = ctl.rank_shared([
        record("a", 2.0),
        record("b", 1.0),
    ])

    assert result[0]["candidate_sha256"] == "b"


def test_missing_candidate_before_execution(tmp_path):

    output = tmp_path / "output"

    with pytest.raises(PermissionError):

        ctl.search_shared(
            "stencil",
            "hybrid",
            output,
        )

    assert not output.exists()


def test_deterministic_rejects_review(tmp_path):

    output = tmp_path / "output"

    with pytest.raises(ValueError):

        ctl.search_shared(
            "reduction",
            "deterministic-only",
            output,
            approved_sha256="sha",
        )

    assert not output.exists()
