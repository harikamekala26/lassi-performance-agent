"""Bridge approved transpose sources to the existing evaluator."""

import hashlib
import json
import inspect

from pathlib import Path

from agent.generation import GenerationResult
from agent.candidate_registry import CandidateRegistry
from agent.static_preflight import inspect_candidate
from agent.scoped_authorization import approval_phrase
from agent.unified_evaluator import evaluate_registered_candidate


def verify_candidate(candidate, sha):

    candidate = Path(candidate)

    if candidate.is_symlink() or not candidate.is_file():
        raise ValueError("Invalid candidate path")

    data = candidate.read_bytes()

    if not 0 < len(data) <= 256 * 1024:
        raise ValueError("Invalid candidate size")

    if hashlib.sha256(data).hexdigest() != sha:
        raise ValueError("Candidate hash mismatch")

    return data


def evaluate_transpose(
    candidate, sha, output, approval,
):

    data = verify_candidate(candidate, sha)

    if approval != approval_phrase(sha):
        raise PermissionError("Explicit approval required")

    candidate = Path(candidate).resolve()
    output = Path(output)

    preflight = inspect_candidate(candidate, sha)

    if preflight["candidate_sha256"] != sha:
        raise RuntimeError("Preflight identity mismatch")

    output.mkdir(parents=True, exist_ok=False)

    result = {
        "workload": "transpose",
        "candidate_sha256": sha,
        "reference_strategy": "baseline",
        "confirmed": False,
        "preflight": preflight,
        "status": "started",
    }

    try:

        if preflight["passed"] is not True:

            result["status"] = "rejected_preflight"

        else:

            fields = {
                "workload": "transpose",
                "candidate_path": candidate,
                "candidate_sha256": sha,
                "provider": "local-reviewed-source",
                "hypothesis": "Evaluate saved transpose candidate",
                "generation_seconds": 0.0,
                "validated": False,
            }

            signature = inspect.signature(GenerationResult)

            required = {
                name
                for name, parameter in signature.parameters.items()
                if parameter.default is inspect.Parameter.empty
                and parameter.kind not in (
                    inspect.Parameter.VAR_POSITIONAL,
                    inspect.Parameter.VAR_KEYWORD,
                )
            }

            missing = required - set(fields)

            if missing:
                raise RuntimeError(
                    "Unsupported GenerationResult fields: "
                    + str(sorted(missing))
                )

            proposal = GenerationResult(**{
                name: value
                for name, value in fields.items()
                if name in signature.parameters
            })

            registry = CandidateRegistry("transpose")

            registration = registry.register(
                proposal,
                candidate_id="local-reviewed",
                origin="llm",
            )

            result["registration"] = registration

            evaluation = evaluate_registered_candidate(
                registry,
                proposal,
                approval,
                output / "unified",
            )

            registry.verify(proposal)

            result["evaluation"] = evaluation
            result["status"] = evaluation["status"]

            if evaluation["status"] == "error":
                result["error"] = evaluation.get("error")

        if verify_candidate(candidate, sha) != data:
            raise RuntimeError("Candidate changed")

    except Exception as exc:

        result["status"] = "error"
        result["error"] = repr(exc)

    finally:

        with (output / "adapter-report.json").open("x") as f:
            json.dump(result, f, indent=2)

    return result
