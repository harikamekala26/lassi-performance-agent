import json
from pathlib import Path

from agent.generation import generate_candidate
from agent.workload import get_workload


def optimize(
    workload_name,
    baseline_source,
    output_dir,
    generate,
    evaluate,
    provider,
    feedback=None,
    baseline_profile=None,
    max_attempts=3,
):
    if not isinstance(max_attempts, int):
        raise ValueError("Attempt limit must be an integer")

    if not 1 <= max_attempts <= 10:
        raise ValueError("Invalid attempt limit")

    get_workload(workload_name)

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)

    history = []
    seen_hashes = set()

    report = {
        "workload": workload_name,
        "provider": provider,
        "max_attempts": max_attempts,
        "selected": "baseline",
        "confirmed": False,
        "provisional_candidate": None,
        "attempts": history,
    }

    for attempt in range(1, max_attempts + 1):
        attempt_dir = output / f"attempt-{attempt}"

        current = {
            "attempt": attempt,
            "status": "started",
            "accepted": False,
        }

        try:
            proposal = generate_candidate(
                workload_name=workload_name,
                baseline_source=baseline_source,
                output_dir=attempt_dir,
                generate=generate,
                provider=provider,
                feedback={
                    "previous_experiments": feedback,
                    "current_attempts": history,
                },
                baseline_profile=baseline_profile,
            )

            current.update({
                "hypothesis": proposal.hypothesis,
                "candidate_sha256": proposal.candidate_sha256,
                "generation_seconds": proposal.generation_seconds,
                "candidate_path": str(proposal.candidate_path),
            })

        except Exception as exc:
            current.update({
                "status": "generation_failed",
                "reason": str(exc),
            })

            history.append(current)
            continue

        if proposal.candidate_sha256 in seen_hashes:
            current.update({
                "status": "duplicate_candidate",
                "reason": "Identical candidate already evaluated",
            })

            history.append(current)
            continue

        seen_hashes.add(proposal.candidate_sha256)

        try:
            result = evaluate(proposal)

            if (
                result["candidate_sha256"]
                != proposal.candidate_sha256
            ):
                raise ValueError("Evaluation hash mismatch")

            decision = result["decision"]

            current.update({
                "status": "evaluated",
                "correctness": result["correctness"],
                "decision": decision,
                "accepted": decision["accepted"],
                "reason": decision["reason"],
            })

        except Exception as exc:
            current.update({
                "status": "evaluation_failed",
                "reason": str(exc),
            })

        history.append(current)

        if current["accepted"]:
            report["provisional_candidate"] = {
                "attempt": attempt,
                "path": current["candidate_path"],
                "sha256": current["candidate_sha256"],
            }

            break

    report["attempts_used"] = len(history)

    report["confirmation_required"] = (
        report["provisional_candidate"] is not None
    )

    report["status"] = (
        "awaiting_confirmation"
        if report["confirmation_required"]
        else "baseline_retained"
    )

    with (output / "pipeline-report.json").open("x") as f:
        json.dump(report, f, indent=2)

    return report
