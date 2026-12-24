import re
from dataclasses import dataclass


@dataclass(frozen=True)
class OptimizationProposal:
    hypothesis: str
    source: str


def extract_optimization(response):
    if not isinstance(response, str):
        raise ValueError("Response must be text")

    response = response.strip()

    if not response:
        raise ValueError("Empty model response")

    if "</think>" in response:
        response = response.rsplit("</think>", 1)[1].strip()

    if "<think>" in response:
        raise ValueError("Unclosed reasoning block")

    hypothesis_markers = list(re.finditer(
        r"(?m)^HYPOTHESIS:\s*$",
        response,
    ))

    code_markers = list(re.finditer(
        r"(?m)^OPTIMIZED_CODE:\s*$",
        response,
    ))

    if len(hypothesis_markers) != 1:
        raise ValueError("Expected one hypothesis marker")

    if len(code_markers) != 1:
        raise ValueError("Expected one code marker")

    hypothesis_marker = hypothesis_markers[0]
    code_marker = code_markers[0]

    if hypothesis_marker.start() >= code_marker.start():
        raise ValueError("Invalid marker order")

    hypothesis = response[
        hypothesis_marker.end():code_marker.start()
    ].strip()

    source = response[code_marker.end():].strip()

    if source.startswith("```"):
        lines = source.splitlines()

        if lines[0] not in (
            "```", "```cpp", "```c++"
        ):
            raise ValueError("Unsupported code fence")

        closing_fences = [
            index
            for index, line in enumerate(lines[1:], start=1)
            if line.strip() == "```"
        ]

        if not closing_fences:
            raise ValueError("Unclosed code fence")

        if len(closing_fences) != 1:
            raise ValueError("Multiple closing code fences")

        closing_index = closing_fences[0]

        trailing_text = "\n".join(
            lines[closing_index + 1:]
        ).strip()

        if "```" in trailing_text:
            raise ValueError("Unexpected additional code fence")

        source = "\n".join(
            lines[1:closing_index]
        ).strip()

    if "```" in source:
        raise ValueError("Unexpected code fence")

    if not hypothesis:
        raise ValueError("Empty optimization hypothesis")

    if not source:
        raise ValueError("Empty optimized source")

    if not re.search(r"\bvoid\s+optimized\s*\(", source):
        raise ValueError("Missing optimized function")

    if re.search(r"\bmain\s*\(", source):
        raise ValueError("Unexpected main function")

    return OptimizationProposal(
        hypothesis=hypothesis,
        source=source,
    )
