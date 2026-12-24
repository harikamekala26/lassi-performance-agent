import json
import pytest

from agent import local_ollama_provider as p

BASELINE = "void reduction() {}"
CANDIDATE = "void reduction() { int x = 1; }"


def context(**overrides):
    result = {
        "workload": "reduction",
        "mode": "llm-only",
        "attempt": 1,
        "baseline_source": BASELINE,
        "deterministic_sources": {},
        "reference": {
            "selected": "baseline",
            "confirmed": True,
        },
        "parent_source": None,
        "feedback": None,
    }
    result.update(overrides)
    return result


def response(text=None, **overrides):
    if text is None:
        text = (
            p.FENCE + "cpp" + chr(10)
            + CANDIDATE + chr(10)
            + p.FENCE
        )

    result = {
        "response": text,
        "done": True,
        "done_reason": "stop",
        "prompt_eval_count": 100,
        "eval_count": 20,
    }

    result.update(overrides)
    return result


def test_valid_candidate():
    assert p.extract_candidate(response()) == (
        CANDIDATE + chr(10)
    )


@pytest.mark.parametrize("text", [
    "",
    "plain source",
    "explanation",
    p.FENCE + "python" + chr(10) + "x" + p.FENCE,
    "before " + p.FENCE + "cpp" + chr(10)
    + CANDIDATE + chr(10) + p.FENCE,
])
def test_invalid_format(text):
    assert p.extract_candidate(response(text)) == ""


def test_truncated_response():
    assert p.extract_candidate(
        response(done_reason="length")
    ) == ""


def test_incomplete_response():
    assert p.extract_candidate(
        response(done=False)
    ) == ""


def test_multiple_blocks():
    text = response()["response"]
    assert p.extract_candidate(
        response(text + chr(10) + text)
    ) == ""


def test_llm_only_prompt():
    prompt = p.build_prompt(context())
    assert BASELINE in prompt
    assert "DETERMINISTIC IMPLEMENTATIONS" not in prompt
    assert "REFERENCE EVIDENCE" not in prompt


def test_llm_only_rejects_hints():
    with pytest.raises(ValueError):
        p.build_prompt(context(
            deterministic_sources={"combined": CANDIDATE}
        ))


def test_llm_only_rejects_optimized_reference():
    with pytest.raises(ValueError):
        p.build_prompt(context(
            reference={"selected": "combined"}
        ))


def test_hybrid_prompt():
    prompt = p.build_prompt(context(
        mode="hybrid",
        deterministic_sources={"combined": CANDIDATE},
    ))
    assert CANDIDATE in prompt
    assert "REFERENCE EVIDENCE" in prompt


def test_recovery_prompt():
    prompt = p.build_prompt(context(
        parent_source=CANDIDATE,
        feedback={"status": "rejected_compilation"},
    ))
    assert "PREVIOUS CANDIDATE" in prompt
    assert "rejected_compilation" in prompt


def test_invalid_workload():
    with pytest.raises(ValueError):
        p.build_prompt(context(workload="unknown"))


def test_invalid_mode():
    with pytest.raises(ValueError):
        p.build_prompt(context(mode="deterministic-only"))


def test_model_identity(monkeypatch):
    monkeypatch.setattr(
        p, "request_json",
        lambda *args: {
            "models": [{
                "name": p.MODEL,
                "digest": p.MODEL_DIGEST,
            }]
        },
    )
    assert p.verify_model()["digest"] == p.MODEL_DIGEST


def test_wrong_digest(monkeypatch):
    monkeypatch.setattr(
        p, "request_json",
        lambda *args: {
            "models": [{
                "name": p.MODEL,
                "digest": "wrong",
            }]
        },
    )
    with pytest.raises(RuntimeError):
        p.verify_model()


def test_missing_model(monkeypatch):
    monkeypatch.setattr(
        p, "request_json",
        lambda *args: {"models": []},
    )
    with pytest.raises(RuntimeError):
        p.verify_model()


def test_provider_artifacts(tmp_path, monkeypatch):
    calls = []

    def request(endpoint, payload=None):
        calls.append(endpoint)

        if endpoint == "/api/tags":
            return {
                "models": [{
                    "name": p.MODEL,
                    "digest": p.MODEL_DIGEST,
                }]
            }

        assert payload["options"]["seed"] == 43
        assert payload["stream"] is False
        return response()

    monkeypatch.setattr(p, "request_json", request)

    output = tmp_path / "provider"
    generate = p.make_provider(output)

    candidate = generate(context())

    folder = output / "attempt-1"

    report = json.loads(
        (folder / "generation-report.json").read_text()
    )

    assert candidate == CANDIDATE + chr(10)
    assert report["kernel_executed"] is False
    assert report["status"] == "awaiting_static_review"
    assert report["candidate_sha256"] == p.sha256(
        candidate.encode("utf-8")
    )
    assert calls.count("/api/generate") == 1
    assert (folder / "request.json").is_file()
    assert (folder / "response.json").is_file()


def test_invalid_endpoint():
    with pytest.raises(ValueError):
        p.request_json("/unsupported")
