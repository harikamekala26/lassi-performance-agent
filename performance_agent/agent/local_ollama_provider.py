"""Local-only, bounded Ollama generation adapter."""

import hashlib
import json
import re
import time
import urllib.request

from pathlib import Path

MODEL = "qwen2.5-coder:7b"

MODEL_DIGEST = (
    "dae161e27b0e90dd1856c8bb3209201fd"
    "6736d8eb66298e75ed87571486f4364"
)

BASE_URL = "http://127.0.0.1:11434"

MAX_RESPONSE_BYTES = 2 * 1024 * 1024
MAX_SOURCE_BYTES = 256 * 1024

FENCE = chr(96) * 3


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        raise RuntimeError("HTTP redirects prohibited")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def request_json(endpoint, payload=None):
    if endpoint not in ("/api/tags", "/api/generate"):
        raise ValueError("Unsupported Ollama endpoint")

    opener = urllib.request.build_opener(
        urllib.request.ProxyHandler({}),
        NoRedirect(),
    )

    data = (
        json.dumps(payload).encode("utf-8")
        if payload is not None else None
    )

    request = urllib.request.Request(
        BASE_URL + endpoint,
        data=data,
        headers={"Content-Type": "application/json"},
    )

    with opener.open(request, timeout=300) as response:
        raw = response.read(MAX_RESPONSE_BYTES + 1)

    if len(raw) > MAX_RESPONSE_BYTES:
        raise RuntimeError("Ollama response exceeds limit")

    result = json.loads(raw)

    if not isinstance(result, dict):
        raise RuntimeError("Invalid Ollama response")

    if result.get("error"):
        raise RuntimeError(str(result["error"]))

    return result


def verify_model():
    result = request_json("/api/tags")

    for model in result.get("models", []):
        if model.get("name") == MODEL:
            actual = model.get("digest", "")

            if actual != MODEL_DIGEST:
                raise RuntimeError("Model digest mismatch")

            return {
                "model": MODEL,
                "digest": actual,
                "endpoint": BASE_URL,
            }

    raise RuntimeError("Required local model not installed")


def build_prompt(context):
    workload = context["workload"]
    mode = context["mode"]

    if workload not in (
        "transpose", "matmul", "stencil", "reduction"
    ):
        raise ValueError("Unsupported workload")

    if mode not in ("llm-only", "hybrid"):
        raise ValueError("Invalid generation mode")

    deterministic = context.get(
        "deterministic_sources", {}
    )

    if mode == "llm-only" and deterministic:
        raise ValueError("Deterministic hints prohibited")

    reference = context.get("reference", {})

    if (
        mode == "llm-only"
        and reference.get("selected") != "baseline"
    ):
        raise ValueError("Invalid LLM-only reference")

    sections = [
        "Optimize the supplied C++17 kernel.",
        "Workload: " + workload,
        "Preserve the exact function signature and semantics.",
        "Preserve integer arithmetic, boundary behavior, "
        "input immutability, and valid size handling.",
        "Use portable single-threaded C++17.",
        "Do not use external dependencies, inline assembly, "
        "hardware intrinsics, networking, filesystem access, "
        "process creation, or additional entry points.",
        "Return exactly one fenced cpp code block.",
        "Do not include explanatory prose.",
        "BASELINE SOURCE:",
        context["baseline_source"],
    ]

    if mode == "hybrid":
        sections.append("DETERMINISTIC IMPLEMENTATIONS:")

        for name, source in sorted(deterministic.items()):
            sections.extend([name, source])

        sections.extend([
            "REFERENCE EVIDENCE:",
            json.dumps(reference, sort_keys=True),
        ])

    parent = context.get("parent_source")

    if parent is not None:
        sections.extend([
            "PREVIOUS CANDIDATE:",
            parent,
        ])

    feedback = context.get("feedback")

    if feedback is not None:
        sections.extend([
            "PREVIOUS EVALUATION FEEDBACK:",
            json.dumps(feedback, sort_keys=True),
            "Address the observed failure and propose "
            "a distinct implementation.",
        ])

    return chr(10).join(sections)


def extract_candidate(response):
    if response.get("done") is not True:
        return ""

    if response.get("done_reason") != "stop":
        return ""

    text = response.get("response")

    if not isinstance(text, str):
        return ""

    pattern = (
        r"\s*" + FENCE
        + r"(?:cpp|c\+\+)\s*\n"
        + r"([\s\S]+?)\n"
        + FENCE + r"\s*"
    )

    match = re.fullmatch(pattern, text)

    if match is None:
        return ""

    candidate = match.group(1).strip() + chr(10)

    if FENCE in candidate:
        return ""

    if chr(0) in candidate:
        return ""

    if len(candidate.encode("utf-8")) > MAX_SOURCE_BYTES:
        return ""

    return candidate


def make_provider(output):
    """Create a generation callback for run_recovery."""

    identity = verify_model()

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)

    with (output / "model-identity.json").open("x") as f:
        json.dump(identity, f, indent=2)

    def generate(context):
        attempt = context["attempt"]

        if type(attempt) is not int or not 1 <= attempt <= 10:
            raise ValueError("Invalid attempt")

        if verify_model() != identity:
            raise RuntimeError("Model identity changed")

        folder = output / f"attempt-{attempt}"
        folder.mkdir(exist_ok=False)

        prompt = build_prompt(context)

        payload = {
            "model": MODEL,
            "prompt": prompt,
            "stream": False,
            "options": {
                "num_ctx": 8192,
                "num_predict": 2048,
                "temperature": 0.2,
                "seed": 42 + attempt,
            },
        }

        with (folder / "prompt.txt").open("x") as f:
            f.write(prompt)

        with (folder / "request.json").open("x") as f:
            json.dump(payload, f, indent=2)

        started = time.monotonic()

        response = request_json(
            "/api/generate", payload
        )

        elapsed = time.monotonic() - started

        with (folder / "response.json").open("x") as f:
            json.dump(response, f, indent=2)

        if verify_model() != identity:
            raise RuntimeError("Model identity changed")

        candidate = extract_candidate(response)

        if candidate:
            with (folder / "candidate.cpp").open("x") as f:
                f.write(candidate)

        report = {
            "workload": context["workload"],
            "mode": context["mode"],
            "attempt": attempt,
            "model": MODEL,
            "model_digest": MODEL_DIGEST,
            "seed": 42 + attempt,
            "prompt_sha256": sha256(
                prompt.encode("utf-8")
            ),
            "candidate_sha256": (
                sha256(candidate.encode("utf-8"))
                if candidate else None
            ),
            "prompt_tokens": response.get(
                "prompt_eval_count"
            ),
            "generated_tokens": response.get(
                "eval_count"
            ),
            "inference_seconds": elapsed,
            "done_reason": response.get("done_reason"),
            "status": (
                "awaiting_static_review"
                if candidate
                else "rejected_generation_format"
            ),
            "kernel_executed": False,
        }

        with (folder / "generation-report.json").open("x") as f:
            json.dump(report, f, indent=2)

        return candidate

    return generate
