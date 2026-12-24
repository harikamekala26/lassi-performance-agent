import json
import io

import pytest

from agent.ollama_provider import (
    OllamaConfig,
    OllamaProvider,
    MODEL,
    ENDPOINT,
)


def valid_response():
    return {
        "model": MODEL,
        "done": True,
        "done_reason": "stop",
        "response": "Generated response",
        "prompt_eval_count": 100,
        "prompt_eval_duration": 1000000000,
        "eval_count": 50,
        "eval_duration": 2500000000,
        "load_duration": 1000000000,
    }


def mock_response(monkeypatch, result):
    class FakeOpener:
        def open(self, request, timeout):
            assert request.full_url == ENDPOINT

            payload = json.loads(request.data)

            assert payload["model"] == MODEL
            assert payload["stream"] is False
            assert payload["keep_alive"] == 0

            return io.BytesIO(
                json.dumps(result).encode()
            )

    monkeypatch.setattr(
        "agent.ollama_provider.urllib.request.build_opener",
        lambda *args: FakeOpener(),
    )


def test_default_config():
    config = OllamaConfig()

    assert config.context_length == 8192
    assert config.max_tokens == 2048
    assert config.model == MODEL


@pytest.mark.parametrize("kwargs", [
    {"temperature": -1},
    {"temperature": 2},
    {"top_p": 0},
    {"context_length": 32768},
    {"max_tokens": 4096},
    {"context_length": 1024, "max_tokens": 2048},
    {"timeout": 0},
    {"model": "unknown-model"},
])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        OllamaConfig(**kwargs)


def test_successful_generation(tmp_path, monkeypatch):
    mock_response(monkeypatch, valid_response())

    provider = OllamaProvider(tmp_path / "provider")

    assert provider("Test prompt") == "Generated response"

    report = json.loads(
        (
            provider.output
            / "request-1"
            / "inference-report.json"
        ).read_text()
    )

    assert report["status"] == "completed"
    assert report["generation_tokens_per_second"] == 20


def test_empty_prompt(tmp_path):
    provider = OllamaProvider(tmp_path / "provider")

    with pytest.raises(ValueError):
        provider(" ")


def test_incomplete_generation(tmp_path, monkeypatch):
    result = valid_response()
    result["done"] = False

    mock_response(monkeypatch, result)

    provider = OllamaProvider(tmp_path / "provider")

    with pytest.raises(RuntimeError):
        provider("Test prompt")


def test_truncated_generation(tmp_path, monkeypatch):
    result = valid_response()
    result["done_reason"] = "length"

    mock_response(monkeypatch, result)

    provider = OllamaProvider(tmp_path / "provider")

    with pytest.raises(RuntimeError):
        provider("Test prompt")


def test_empty_response(tmp_path, monkeypatch):
    result = valid_response()
    result["response"] = ""

    mock_response(monkeypatch, result)

    provider = OllamaProvider(tmp_path / "provider")

    with pytest.raises(ValueError):
        provider("Test prompt")


def test_wrong_model(tmp_path, monkeypatch):
    result = valid_response()
    result["model"] = "unexpected"

    mock_response(monkeypatch, result)

    provider = OllamaProvider(tmp_path / "provider")

    with pytest.raises(ValueError):
        provider("Test prompt")


def test_multiple_requests(tmp_path, monkeypatch):
    mock_response(monkeypatch, valid_response())

    provider = OllamaProvider(tmp_path / "provider")

    provider("First prompt")
    provider("Second prompt")

    assert (provider.output / "request-1").is_dir()
    assert (provider.output / "request-2").is_dir()
