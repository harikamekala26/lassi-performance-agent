"""Persistent approval and isolated evaluation checkpoints."""

import hashlib
import json
import uuid

from pathlib import Path
from datetime import datetime, timezone

from agent.local_unified_recovery import (
    evaluate,
    confirm,
    snapshot,
    validate_reference,
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def save(path, value):

    with Path(path).open("x") as f:
        json.dump(value, f, indent=2)


def load(path):

    path = Path(path)

    if path.is_symlink() or not path.is_file():
        raise ValueError("Invalid checkpoint file")

    return json.loads(path.read_text())


def prepare(workload, candidate, sha, output, reference):

    validate_reference(workload, reference)

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)

    saved = snapshot(
        candidate, sha, output / "source"
    )

    checkpoint = {
        "version": 1,
        "workload": workload,
        "candidate_sha256": sha,
        "candidate_file": "source/candidate.cpp",
        "reference": reference,
        "status": "approval_required",
        "created_at": timestamp(),
    }

    save(output / "checkpoint.json", checkpoint)

    return checkpoint


def read_checkpoint(output):

    output = Path(output)

    checkpoint = load(output / "checkpoint.json")

    if checkpoint.get("version") != 1:
        raise ValueError("Unsupported checkpoint")

    if checkpoint.get("candidate_file") != "source/candidate.cpp":
        raise ValueError("Invalid candidate location")

    candidate = output / "source/candidate.cpp"

    if candidate.is_symlink() or not candidate.is_file():
        raise ValueError("Invalid candidate")

    if digest(candidate.read_bytes()) != checkpoint["candidate_sha256"]:
        raise ValueError("Checkpoint source changed")

    validate_reference(
        checkpoint["workload"],
        checkpoint["reference"],
    )

    return checkpoint, candidate


def approve(output, response):

    output = Path(output)

    checkpoint, candidate = read_checkpoint(output)

    sha = checkpoint["candidate_sha256"]

    if response != sha:
        raise PermissionError("Exact hash approval required")

    approval = {
        "workload": checkpoint["workload"],
        "candidate_sha256": sha,
        "checkpoint_sha256": digest(
            (output / "checkpoint.json").read_bytes()
        ),
        "approved_at": timestamp(),
        "scope": "local-sandboxed-evaluation-and-confirmation",
    }

    save(output / "approval.json", approval)

    return approval


def resume(output):

    output = Path(output)

    checkpoint, candidate = read_checkpoint(output)

    approval = load(output / "approval.json")

    sha = checkpoint["candidate_sha256"]
    workload = checkpoint["workload"]
    reference = checkpoint["reference"]

    if (
        approval.get("candidate_sha256") != sha
        or approval.get("workload") != workload
        or approval.get("checkpoint_sha256") != digest(
            (output / "checkpoint.json").read_bytes()
        )
        or approval.get("scope")
        != "local-sandboxed-evaluation-and-confirmation"
    ):
        raise PermissionError("Invalid approval evidence")

    final_path = output / "final-report.json"

    if final_path.exists():

        previous = load(final_path)

        if previous.get("candidate_sha256") != sha:
            raise ValueError("Saved result identity mismatch")

        return previous

    execution = output / (
        "execution-" + uuid.uuid4().hex[:12]
    )

    execution.mkdir(exist_ok=False)

    result = {
        "workload": workload,
        "candidate_sha256": sha,
        "reference": reference,
        "selected": reference["selected"],
        "confirmed": False,
        "status": "started",
        "execution_directory": str(execution),
        "additional_model_calls": 0,
    }

    try:

        isolated = snapshot(
            candidate, sha, execution / "source"
        )

        measured = evaluate(
            workload,
            isolated,
            sha,
            execution / "evaluation",
            reference,
        )

        result["evaluation"] = measured

        if measured.get("candidate_sha256") != sha:
            raise RuntimeError("Evaluation identity mismatch")

        result["status"] = measured["status"]

        if measured["status"] == "error":
            raise RuntimeError(measured.get("error"))

        if measured["status"] == "awaiting_confirmation":

            if (
                measured.get("correctness", {}).get("passed")
                is not True
                or measured.get("benchmark", {}).get("accepted")
                is not True
            ):
                raise RuntimeError("Invalid acceptance evidence")

            confirmed = confirm(
                workload,
                isolated,
                sha,
                execution / "confirmation",
                measured,
                reference,
            )

            result["confirmation"] = confirmed

            if confirmed.get("candidate_sha256") != sha:
                raise RuntimeError("Confirmation identity mismatch")

            if confirmed["status"] == "error":
                raise RuntimeError(confirmed.get("error"))

            result["status"] = confirmed["status"]

            if (
                confirmed["status"] == "confirmed"
                and confirmed["confirmed"] is True
            ):
                result["confirmed"] = True
                result["selected"] = "llm-reviewed"

        read_checkpoint(output)

    except Exception as exc:

        result["status"] = "error"
        result["error"] = repr(exc)
        result["confirmed"] = False
        result["selected"] = reference["selected"]

    result["completed_at"] = timestamp()

    save(execution / "execution-report.json", result)

    if result["status"] != "error":
        save(final_path, result)

    return result
