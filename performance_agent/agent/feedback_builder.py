import json
import re

from copy import deepcopy


SUPPORTED_STAGES = (
    "generation",
    "duplicate",
    "preflight",
    "compilation",
    "correctness",
    "performance",
    "infrastructure",
)

MAX_DIAGNOSTIC_CHARS = 4000
MAX_FINDINGS = 12
MAX_HISTORY = 10


STAGE_REQUIREMENTS = {
    "generation": [
        "Follow the required response format.",
        "Return a complete standalone implementation.",
    ],
    "duplicate": [
        "Do not repeat the previous implementation.",
        "Propose a meaningfully different transformation.",
    ],
    "preflight": [
        "Remove all reported prohibited constructs.",
        "Respect the target architecture and compiler.",
        "Use only supported portable C++ constructs.",
    ],
    "compilation": [
        "Resolve the reported compiler diagnostics.",
        "Include all required standard headers.",
        "Preserve the required function signature.",
    ],
    "correctness": [
        "Analyze the reported failing cases.",
        "Preserve exact output semantics.",
        "Preserve the original input contents.",
        "Handle empty and non-divisible dimensions.",
    ],
    "performance": [
        "Analyze the measured performance results.",
        "Propose a meaningfully different optimization.",
        "Preserve all previously verified semantics.",
        "Do not claim unmeasured improvements.",
    ],
    "infrastructure": [],
}


def bounded_text(value):

    if not isinstance(value, str):
        raise ValueError("Diagnostic must be text")

    return value[:MAX_DIAGNOSTIC_CHARS]


def validate_hash(value):

    if not isinstance(value, str):
        raise ValueError("Invalid candidate hash")

    if not re.fullmatch(r"[a-f0-9]{64}", value):
        raise ValueError("Invalid candidate hash")


def build_failure_feedback(
    attempt,
    stage,
    evidence,
    candidate_sha256=None,
    candidate_source=None,
):

    if type(attempt) is not int or attempt < 1:
        raise ValueError("Invalid attempt number")

    if stage not in SUPPORTED_STAGES:
        raise ValueError("Unsupported failure stage")

    if not isinstance(evidence, dict):
        raise ValueError("Evidence must be a dictionary")

    if candidate_sha256 is not None:
        validate_hash(candidate_sha256)

    if stage not in ("generation", "infrastructure"):

        if candidate_sha256 is None:
            raise ValueError("Candidate hash required")

    if candidate_source is not None:

        if not isinstance(candidate_source, str):
            raise ValueError("Invalid candidate source")

        if len(candidate_source.encode("utf-8")) > 256 * 1024:
            raise ValueError("Candidate source too large")

        import hashlib

        digest = hashlib.sha256(
            candidate_source.encode("utf-8")
        ).hexdigest()

        if digest != candidate_sha256:
            raise ValueError("Candidate source hash mismatch")

    feedback = {
        "attempt": attempt,
        "failure_stage": stage,
        "candidate_sha256": candidate_sha256,
        "candidate_source": candidate_source,
        "accepted": False,
        "retry_recommended": stage != "infrastructure",
        "candidate_fault_established": (
            stage in (
                "duplicate",
                "preflight",
                "compilation",
                "correctness",
                "performance",
            )
        ),
        "requirements": list(
            STAGE_REQUIREMENTS[stage]
        ),
        "evidence": {},
        "execution_authorized": False,
    }

    if stage == "preflight":

        findings = evidence.get("findings")

        if not isinstance(findings, list) or not findings:
            raise ValueError("Missing preflight findings")

        unique = {}

        for item in findings:

            if not isinstance(item, dict):
                raise ValueError("Invalid finding")

            category = item.get("category")
            token = item.get("evidence")
            line = item.get("line")

            if not isinstance(category, str):
                raise ValueError("Invalid finding category")

            if not isinstance(token, str):
                raise ValueError("Invalid finding evidence")

            if type(line) is not int or line < 1:
                raise ValueError("Invalid finding line")

            key = (category, token)

            if key not in unique:

                unique[key] = {
                    "category": category,
                    "evidence": token,
                    "first_line": line,
                    "occurrences": 0,
                }

            unique[key]["occurrences"] += 1

        summarized = list(unique.values())

        feedback["evidence"] = {
            "total_findings": len(findings),
            "unique_findings": len(summarized),
            "findings": summarized[:MAX_FINDINGS],
            "findings_truncated": (
                len(summarized) > MAX_FINDINGS
            ),
        }

    elif stage == "performance":

        timing = evidence.get("timing")

        if not isinstance(timing, dict):
            raise ValueError("Missing performance measurements")

        required = (
            "baseline_median_s",
            "candidate_median_s",
            "speedup",
            "improvement_pct",
            "paired_wins",
            "paired_trials",
        )

        if any(key not in timing for key in required):
            raise ValueError("Incomplete performance measurements")

        feedback["evidence"] = {
            "timing": deepcopy(timing),
            "reason": bounded_text(
                evidence.get("reason", "")
            ),
            "minimum_improvement_pct": 5.0,
            "minimum_paired_win_rate": 0.8,
        }

    elif stage == "correctness":

        if not evidence:
            raise ValueError("Missing correctness evidence")

        feedback["evidence"] = deepcopy(evidence)

    elif stage == "duplicate":

        previous = evidence.get("previous_candidate_sha256")

        validate_hash(previous)

        if previous != candidate_sha256:
            raise ValueError("Duplicate hash mismatch")

        feedback["evidence"] = {
            "previous_candidate_sha256": previous,
        }

    else:

        diagnostic = evidence.get("diagnostic")

        if not isinstance(diagnostic, str) or not diagnostic.strip():
            raise ValueError("Missing failure diagnostic")

        feedback["evidence"] = {
            "diagnostic": bounded_text(diagnostic),
            "diagnostic_truncated": (
                len(diagnostic) > MAX_DIAGNOSTIC_CHARS
            ),
        }

    # Reject non-serializable or non-finite report values.
    json.dumps(feedback, allow_nan=False)

    return feedback


def build_feedback_context(
    guidance,
    history,
    max_history=3,
):

    if not isinstance(guidance, dict):
        raise ValueError("Invalid planner guidance")

    if not isinstance(history, list):
        raise ValueError("Invalid feedback history")

    if (
        type(max_history) is not int
        or not 1 <= max_history <= MAX_HISTORY
    ):
        raise ValueError("Invalid history budget")

    previous_hashes = []
    previous_attempt = 0

    for item in history:

        if not isinstance(item, dict):
            raise ValueError("Invalid history entry")

        attempt = item.get("attempt")

        if type(attempt) is not int or attempt <= previous_attempt:
            raise ValueError("History must be chronological")

        previous_attempt = attempt

        if item.get("failure_stage") not in SUPPORTED_STAGES:
            raise ValueError("Invalid history failure stage")

        digest = item.get("candidate_sha256")

        if digest is not None:

            validate_hash(digest)

            if digest not in previous_hashes:
                previous_hashes.append(digest)

    result = {
        "planner_guidance": deepcopy(guidance),
        "previous_attempts": deepcopy(
            history[-max_history:]
        ),
        "previous_candidate_hashes": previous_hashes,
        "total_previous_attempts": len(history),
        "history_truncated": len(history) > max_history,
        "execution_authorized": False,
        "retry_recommended": (
            not history
            or history[-1]["retry_recommended"]
        ),
    }

    json.dumps(result, allow_nan=False)

    return result
