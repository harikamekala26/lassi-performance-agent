import json
import pytest

from agent.optimization_prompt import (
    build_optimization_prompt,
)
from agent.response_parser import extract_optimization
from agent.generation import generate_candidate


BASELINE = """
void baseline() {}
"""

RESPONSE = """
HYPOTHESIS:
Improve memory locality.

OPTIMIZED_CODE:
void optimized() {}
"""


def test_prompt_contains_source():
    prompt = build_optimization_prompt(
        "transpose", BASELINE
    )
    assert BASELINE in prompt


def test_prompt_contains_feedback():
    prompt = build_optimization_prompt(
        "transpose",
        BASELINE,
        feedback={"best_candidate": "tile8-ji"},
    )
    assert "tile8-ji" in prompt


def test_prompt_contains_profile():
    prompt = build_optimization_prompt(
        "transpose",
        BASELINE,
        baseline_profile={"median_s": 0.035},
    )
    assert "0.035" in prompt


def test_prompt_contains_constraints():
    prompt = build_optimization_prompt(
        "transpose", BASELINE
    )
    assert "2048" in prompt
    assert "linux/arm64" in prompt
    assert "GCC 12.3.0" in prompt


def test_empty_baseline():
    with pytest.raises(ValueError):
        build_optimization_prompt("transpose", "")


def test_parse_response():
    proposal = extract_optimization(RESPONSE)
    assert proposal.hypothesis == "Improve memory locality."
    assert proposal.source == "void optimized() {}"


def test_parse_reasoning_block():
    response = (
        "<think>Internal reasoning</think>\n"
        + RESPONSE
    )
    assert extract_optimization(response).source == \
        "void optimized() {}"


def test_parse_code_fence():
    response = RESPONSE.replace(
        "void optimized() {}",
        "```cpp\nvoid optimized() {}\n```",
    )
    assert extract_optimization(response).source == \
        "void optimized() {}"


@pytest.mark.parametrize("response", [
    "",
    "invalid response",
    "<think>unfinished",
    "HYPOTHESIS:\nTest",
    "OPTIMIZED_CODE:\nvoid optimized() {}",
    RESPONSE + "\nOPTIMIZED_CODE:\nvoid optimized() {}",
    RESPONSE.replace("void optimized()", "void baseline()"),
    RESPONSE + "\nint main() {}",
    RESPONSE.replace(
        "void optimized() {}",
        "```cpp\nvoid optimized() {}",
    ),
])
def test_invalid_response(response):
    with pytest.raises(ValueError):
        extract_optimization(response)


def test_generation_success(tmp_path):
    output = tmp_path / "generation"

    result = generate_candidate(
        workload_name="transpose",
        baseline_source=BASELINE,
        output_dir=output,
        generate=lambda prompt: RESPONSE,
        provider="mock",
    )

    assert result.candidate_path.exists()
    assert result.provider == "mock"
    assert not result.validated
    assert len(result.candidate_sha256) == 64

    report = json.loads(
        (output / "generation-report.json").read_text()
    )

    assert report["status"] == "generated"
    assert not report["validated"]


def test_generation_failure(tmp_path):
    output = tmp_path / "failed"

    with pytest.raises(ValueError):
        generate_candidate(
            workload_name="transpose",
            baseline_source=BASELINE,
            output_dir=output,
            generate=lambda prompt: "invalid",
            provider="mock",
        )

    report = json.loads(
        (output / "generation-report.json").read_text()
    )

    assert report["status"] == "failed"
    assert not (output / "candidate.cpp").exists()


def test_existing_output_rejected(tmp_path):
    with pytest.raises(FileExistsError):
        generate_candidate(
            workload_name="transpose",
            baseline_source=BASELINE,
            output_dir=tmp_path,
            generate=lambda prompt: RESPONSE,
            provider="mock",
        )
