import hashlib
import json

from copy import deepcopy
from dataclasses import dataclass

from agent.optimization_prompt import (
    build_optimization_prompt,
)


class PromptBudgetExceeded(ValueError):
    pass


@dataclass(frozen=True)
class PromptBudget:

    context_tokens: int = 8192
    generation_reserve: int = 2048
    safety_margin: int = 512
    estimated_bytes_per_token: int = 2

    def __post_init__(self):

        for value in (
            self.context_tokens,
            self.generation_reserve,
            self.safety_margin,
            self.estimated_bytes_per_token,
        ):
            if type(value) is not int or value <= 0:
                raise ValueError(
                    "Invalid prompt budget parameter"
                )

        if self.input_token_budget <= 0:
            raise ValueError(
                "No available input token budget"
            )

    @property
    def input_token_budget(self):

        return (
            self.context_tokens
            - self.generation_reserve
            - self.safety_margin
        )

    @property
    def maximum_prompt_bytes(self):

        return (
            self.input_token_budget
            * self.estimated_bytes_per_token
        )

    def estimate_tokens(self, prompt):

        if not isinstance(prompt, str):
            raise ValueError("Prompt must be text")

        size = len(prompt.encode("utf-8"))

        return (
            size + self.estimated_bytes_per_token - 1
        ) // self.estimated_bytes_per_token

    def fits(self, prompt):

        return (
            self.estimate_tokens(prompt)
            <= self.input_token_budget
        )


TIMING_FIELDS = (
    "baseline_median_s",
    "candidate_median_s",
    "speedup",
    "improvement_pct",
    "paired_wins",
    "paired_trials",
    "paired_win_rate",
    "win_rate",
    "improvement_gate_passed",
    "consistency_gate_passed",
)


def compact_timing(timing):

    if not isinstance(timing, dict):
        raise ValueError("Invalid timing evidence")

    return {
        key: deepcopy(timing[key])
        for key in TIMING_FIELDS
        if key in timing
    }


def compact_feedback(feedback):

    if not isinstance(feedback, dict):
        raise ValueError("Invalid feedback context")

    context = deepcopy(feedback)

    guidance = context.get("planner_guidance", {})

    outcomes = guidance.get(
        "measured_outcomes", []
    )

    for outcome in outcomes:

        if "timing" in outcome:

            outcome["timing"] = compact_timing(
                outcome["timing"]
            )

    history = context.get(
        "previous_attempts", []
    )

    for entry in history:

        evidence = entry.get("evidence", {})

        if "timing" in evidence:

            evidence["timing"] = compact_timing(
                evidence["timing"]
            )

    json.dumps(context, allow_nan=False)

    return context


def build_budgeted_prompt(
    workload_name,
    baseline_source,
    feedback,
    baseline_profile=None,
    budget=None,
):

    budget = budget or PromptBudget()

    if not isinstance(budget, PromptBudget):
        raise ValueError("Invalid budget configuration")

    original = deepcopy(feedback)

    context = compact_feedback(feedback)

    actions = []

    def render(current):

        return build_optimization_prompt(
            workload_name=workload_name,
            baseline_source=baseline_source,
            feedback=current,
            baseline_profile=baseline_profile,
        )

    original_prompt = render(original)

    prompt = render(context)

    if prompt != original_prompt:

        actions.append(
            "compacted_repeated_timing_fields"
        )

    history = context.get(
        "previous_attempts", []
    )

    # Remove older source implementations first.
    # Keep their hashes and failure evidence.

    for entry in history[:-1]:

        if budget.fits(prompt):
            break

        if entry.get("candidate_source") is not None:

            entry["candidate_source"] = None

            entry["candidate_source_omitted"] = True

            actions.append({
                "action": "omit_older_candidate_source",
                "attempt": entry["attempt"],
            })

            prompt = render(context)

    # Remove the latest candidate source only if
    # the remaining prompt still exceeds the budget.

    if not budget.fits(prompt) and history:

        latest = history[-1]

        if latest.get("candidate_source") is not None:

            latest["candidate_source"] = None

            latest["candidate_source_omitted"] = True

            actions.append({
                "action": "omit_latest_candidate_source",
                "attempt": latest["attempt"],
            })

            prompt = render(context)

    # Never silently remove correctness evidence,
    # measured outcomes or candidate identities.

    if not budget.fits(prompt):

        raise PromptBudgetExceeded(
            "Required prompt content exceeds "
            "the estimated input budget: "
            f"{budget.estimate_tokens(prompt)} > "
            f"{budget.input_token_budget}"
        )

    report = {

        "status": "within_estimated_budget",

        "estimation_method": (
            "utf8-byte-ratio-heuristic"
        ),

        "exact_token_count_available": False,

        "context_tokens": budget.context_tokens,

        "generation_reserve": (
            budget.generation_reserve
        ),

        "safety_margin": budget.safety_margin,

        "input_token_budget": (
            budget.input_token_budget
        ),

        "maximum_prompt_bytes": (
            budget.maximum_prompt_bytes
        ),

        "original_prompt_bytes": len(
            original_prompt.encode("utf-8")
        ),

        "final_prompt_bytes": len(
            prompt.encode("utf-8")
        ),

        "original_estimated_tokens": (
            budget.estimate_tokens(original_prompt)
        ),

        "final_estimated_tokens": (
            budget.estimate_tokens(prompt)
        ),

        "prompt_sha256": hashlib.sha256(
            prompt.encode("utf-8")
        ).hexdigest(),

        "compaction_actions": actions,

        "inference_performed": False,

        "execution_authorized": False,
    }

    return {
        "prompt": prompt,
        "feedback": context,
        "budget_report": report,
    }
