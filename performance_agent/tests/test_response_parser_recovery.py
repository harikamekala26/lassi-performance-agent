from pathlib import Path

import pytest

from agent.response_parser import extract_optimization


PREFIX = (
    "HYPOTHESIS:\nImprove cache locality.\n"
    "OPTIMIZED_CODE:\n"
)

CODE = "void optimized() {}"


def test_trailing_explanation():
    response = (
        PREFIX
        + "```cpp\n"
        + CODE
        + "\n```\n\nAdditional explanation."
    )

    proposal = extract_optimization(response)

    assert proposal.source == CODE
    assert "Additional explanation" not in proposal.source


def test_missing_closing_fence():
    response = PREFIX + "```cpp\n" + CODE

    with pytest.raises(ValueError):
        extract_optimization(response)


def test_multiple_code_blocks():
    response = (
        PREFIX
        + "```cpp\n"
        + CODE
        + "\n```\n"
        + "```cpp\n"
        + CODE
        + "\n```"
    )

    with pytest.raises(ValueError):
        extract_optimization(response)


def test_extra_opening_fence():
    response = (
        PREFIX
        + "```cpp\n"
        + CODE
        + "\n```\n```cpp\n"
    )

    with pytest.raises(ValueError):
        extract_optimization(response)


def test_nested_fence():
    response = (
        PREFIX
        + "```cpp\n"
        + "```cpp\n"
        + CODE
        + "\n```"
    )

    with pytest.raises(ValueError):
        extract_optimization(response)


def test_actual_ollama_response():
    fixture = (
        Path(__file__).parent
        / "fixtures"
        / "ollama_transpose_trailing_text.txt"
    )

    proposal = extract_optimization(
        fixture.read_text()
    )

    assert "void optimized(" in proposal.source
    assert "tile_size = 32" in proposal.source
    assert "This optimized version" not in proposal.source
    assert "```" not in proposal.source
    assert proposal.source.endswith("}")
