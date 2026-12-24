import hashlib
import json
import time

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from agent.optimization_prompt import (
    build_optimization_prompt,
    SUPPORTED_PROMPT_WORKLOADS,
)
from agent.workload import get_workload
from agent.response_parser import extract_optimization

from agent.prompt_budget import (
    PromptBudget,
    build_budgeted_prompt,
)


@dataclass(frozen=True)
class GenerationResult:
    workload: str
    hypothesis: str
    candidate_path: Path
    candidate_sha256: str
    generation_seconds: float
    provider: str
    validated: bool = False


def generate_candidate(
    workload_name,
    baseline_source,
    output_dir,
    generate: Callable[[str], str],
    provider,
    feedback=None,
    baseline_profile=None,
):
    workload = get_workload(workload_name)
    workload.require_pipeline_support()

    if workload_name not in SUPPORTED_PROMPT_WORKLOADS:
        raise ValueError("Unsupported generation workload")

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)

    metadata = {
        "workload": workload_name,
        "provider": provider,
        "status": "started",
        "validated": False,
        "prompt_sha256": None,
        "prompt_budget": None,
        "failure_stage": None,
    }

    start = time.monotonic()

    try:

        metadata["failure_stage"] = "prompt_budget"

        budget_factory = getattr(
            generate,
            "prompt_budget",
            None,
        )

        budget = (
            budget_factory()
            if callable(budget_factory)
            else PromptBudget()
        )

        if not isinstance(budget, PromptBudget):
            raise ValueError("Invalid provider prompt budget")

        if (
            isinstance(feedback, dict)
            and "planner_guidance" in feedback
            and "previous_attempts" in feedback
        ):

            budgeted = build_budgeted_prompt(
                workload_name=workload_name,
                baseline_source=baseline_source,
                feedback=feedback,
                baseline_profile=baseline_profile,
                budget=budget,
            )

            prompt = budgeted["prompt"]

            budget_report = budgeted["budget_report"]

        else:

            # Preserve compatibility with initial generation
            # and older feedback formats.

            prompt = build_optimization_prompt(
                workload_name=workload_name,
                baseline_source=baseline_source,
                feedback=feedback,
                baseline_profile=baseline_profile,
            )

            budget_report = {
                "status": (
                    "within_estimated_budget"
                    if budget.fits(prompt)
                    else "budget_exceeded"
                ),
                "estimation_method":
                    "utf8-byte-ratio-heuristic",
                "exact_token_count_available": False,
                "context_tokens": budget.context_tokens,
                "generation_reserve":
                    budget.generation_reserve,
                "safety_margin": budget.safety_margin,
                "input_token_budget":
                    budget.input_token_budget,
                "maximum_prompt_bytes":
                    budget.maximum_prompt_bytes,
                "original_prompt_bytes":
                    len(prompt.encode("utf-8")),
                "final_prompt_bytes":
                    len(prompt.encode("utf-8")),
                "original_estimated_tokens":
                    budget.estimate_tokens(prompt),
                "final_estimated_tokens":
                    budget.estimate_tokens(prompt),
                "prompt_sha256": hashlib.sha256(
                    prompt.encode("utf-8")
                ).hexdigest(),
                "compaction_actions": [],
                "inference_performed": False,
                "execution_authorized": False,
            }

        metadata["prompt_budget"] = budget_report

        with (
            output / "prompt-budget-report.json"
        ).open("x") as f:

            json.dump(
                budget_report,
                f,
                indent=2,
                allow_nan=False,
            )

        if not budget.fits(prompt):
            raise ValueError(
                "Prompt exceeds estimated input budget"
            )

        metadata["prompt_sha256"] = hashlib.sha256(
            prompt.encode("utf-8")
        ).hexdigest()

        if (
            metadata["prompt_sha256"]
            != budget_report["prompt_sha256"]
        ):
            raise ValueError("Prompt budget hash mismatch")

        with (
            output / "prompt.txt"
        ).open("x", encoding="utf-8") as f:

            f.write(prompt)

        metadata["failure_stage"] = "inference"

        start = time.monotonic()

        response = generate(prompt)

        metadata["failure_stage"] = "response_validation"

        metadata["generation_seconds"] = (
            time.monotonic() - start
        )

        if not isinstance(response, str):
            raise ValueError("Generator must return text")

        (output / "response.txt").write_text(response)

        proposal = extract_optimization(response)

        candidate = output / "candidate.cpp"
        candidate.write_text(proposal.source)

        candidate_hash = hashlib.sha256(
            candidate.read_bytes()
        ).hexdigest()

        metadata.update({
            "status": "generated",
            "failure_stage": None,
            "hypothesis": proposal.hypothesis,
            "candidate_sha256": candidate_hash,
        })

        return GenerationResult(
            workload=workload_name,
            hypothesis=proposal.hypothesis,
            candidate_path=candidate,
            candidate_sha256=candidate_hash,
            generation_seconds=metadata["generation_seconds"],
            provider=provider,
        )

    except Exception as exc:
        metadata.update({
            "status": "failed",
            "error": str(exc),
        })
        raise

    finally:
        with (output / "generation-report.json").open("x") as f:
            json.dump(metadata, f, indent=2)
