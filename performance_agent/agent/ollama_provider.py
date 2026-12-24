from agent.prompt_budget import PromptBudget

import json
import time
import urllib.request

from dataclasses import dataclass
from pathlib import Path


ENDPOINT = "http://127.0.0.1:11434/api/generate"
MODEL = "qwen2.5-coder:7b"

MAX_RESPONSE_BYTES = 2 * 1024 * 1024


@dataclass(frozen=True)
class OllamaConfig:
    model: str = MODEL
    temperature: float = 0.2
    top_p: float = 0.9
    context_length: int = 8192
    max_tokens: int = 2048
    seed: int = 42
    timeout: int = 300

    def __post_init__(self):
        if self.model != MODEL:
            raise ValueError("Unsupported local model")

        if not 0 <= self.temperature <= 1:
            raise ValueError("Invalid temperature")

        if not 0 < self.top_p <= 1:
            raise ValueError("Invalid top_p")

        if not 1024 <= self.context_length <= 8192:
            raise ValueError("Invalid context length")

        if not 1 <= self.max_tokens <= 2048:
            raise ValueError("Invalid generation limit")

        if self.max_tokens >= self.context_length:
            raise ValueError("Invalid token budget")

        if not 1 <= self.timeout <= 600:
            raise ValueError("Invalid timeout")


class OllamaProvider:

    def __init__(self, output_dir, config=None):
        self.config = config or OllamaConfig()

        self.output = Path(output_dir)
        self.output.mkdir(
            parents=True,
            exist_ok=False,
        )

        self.requests = 0

    def prompt_budget(self):

        return PromptBudget(
            context_tokens=self.config.context_length,
            generation_reserve=self.config.max_tokens,
            safety_margin=512,
            estimated_bytes_per_token=2,
        )

    def __call__(self, prompt):
        if not isinstance(prompt, str):
            raise ValueError("Prompt must be text")

        if not prompt.strip():
            raise ValueError("Empty prompt")

        budget = self.prompt_budget()

        if not budget.fits(prompt):

            raise ValueError(
                "Prompt exceeds provider estimated input budget"
            )

        self.requests += 1

        output = self.output / (
            f"request-{self.requests}"
        )

        output.mkdir(exist_ok=False)

        payload = {
            "model": self.config.model,
            "prompt": prompt,
            "stream": False,

            # Unload model after generation to reduce
            # interference with CPU benchmarking.
            "keep_alive": 0,

            "options": {
                "temperature":
                    self.config.temperature,
                "top_p":
                    self.config.top_p,
                "num_ctx":
                    self.config.context_length,
                "num_predict":
                    self.config.max_tokens,
                "seed":
                    self.config.seed,
            },
        }

        (output / "request.json").write_text(
            json.dumps(payload, indent=2)
        )

        request = urllib.request.Request(
            ENDPOINT,
            data=json.dumps(payload).encode(),
            headers={
                "Content-Type": "application/json"
            },
            method="POST",
        )

        # Explicitly disable proxy use.
        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({})
        )

        report = {
            "model": self.config.model,
            "endpoint": ENDPOINT,
            "status": "started",
            "prompt_budget": {
                "context_tokens": budget.context_tokens,
                "generation_reserve":
                    budget.generation_reserve,
                "safety_margin": budget.safety_margin,
                "input_token_budget":
                    budget.input_token_budget,
                "maximum_prompt_bytes":
                    budget.maximum_prompt_bytes,
                "prompt_bytes":
                    len(prompt.encode("utf-8")),
                "estimated_prompt_tokens":
                    budget.estimate_tokens(prompt),
                "exact_token_count_available": False,
            },
        }

        start = time.monotonic()

        try:
            with opener.open(
                request,
                timeout=self.config.timeout,
            ) as response:

                raw = response.read(
                    MAX_RESPONSE_BYTES + 1
                )

            if len(raw) > MAX_RESPONSE_BYTES:
                raise ValueError(
                    "Response exceeds size limit"
                )

            result = json.loads(raw)

            (output / "response.json").write_text(
                json.dumps(result, indent=2)
            )

            if result.get("model") != self.config.model:
                raise ValueError("Unexpected model")

            if result.get("done") is not True:
                raise RuntimeError(
                    "Inference did not complete"
                )

            if result.get("done_reason") != "stop":
                raise RuntimeError(
                    "Generation did not stop normally"
                )

            text = result.get("response")

            if not isinstance(text, str):
                raise ValueError("Invalid response")

            if not text.strip():
                raise ValueError("Empty model response")

            prompt_seconds = (
                result.get(
                    "prompt_eval_duration", 0
                ) / 1e9
            )

            generation_seconds = (
                result.get(
                    "eval_duration", 0
                ) / 1e9
            )

            prompt_tokens = result.get(
                "prompt_eval_count", 0
            )

            generated_tokens = result.get(
                "eval_count", 0
            )

            report.update({
                "status": "completed",
                "done_reason": result["done_reason"],
                "prompt_tokens": prompt_tokens,
                "generated_tokens": generated_tokens,

                "load_seconds":
                    result.get("load_duration", 0) / 1e9,

                "prompt_processing_seconds":
                    prompt_seconds,

                "generation_seconds":
                    generation_seconds,

                "prompt_tokens_per_second": (
                    prompt_tokens / prompt_seconds
                    if prompt_seconds > 0 else None
                ),

                "generation_tokens_per_second": (
                    generated_tokens / generation_seconds
                    if generation_seconds > 0 else None
                ),
            })

            return text

        except Exception as exc:
            report.update({
                "status": "failed",
                "error": str(exc),
            })

            raise

        finally:
            report["wall_seconds"] = (
                time.monotonic() - start
            )

            with (
                output / "inference-report.json"
            ).open("x") as f:
                json.dump(report, f, indent=2)
