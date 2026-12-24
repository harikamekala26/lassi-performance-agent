import hashlib
import re

from copy import deepcopy
from pathlib import Path

from agent.generation import GenerationResult


MAX_SOURCE_BYTES = 256 * 1024

VALID_ORIGINS = {
    "deterministic",
    "llm",
}


class CandidateRegistry:

    def __init__(self, workload_name):

        if not isinstance(workload_name, str):
            raise ValueError("Invalid workload")

        if not workload_name.strip():
            raise ValueError("Empty workload")

        self.workload_name = workload_name
        self._records = {}
        self._ids = set()

    def register(self, proposal, candidate_id, origin):

        if not isinstance(proposal, GenerationResult):
            raise ValueError("Invalid generation result")

        if proposal.workload != self.workload_name:
            raise ValueError("Workload mismatch")

        if proposal.validated is not False:
            raise ValueError("Unexpected validation status")

        if origin not in VALID_ORIGINS:
            raise ValueError("Invalid candidate origin")

        if not isinstance(candidate_id, str):
            raise ValueError("Invalid candidate ID")

        if not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}",
            candidate_id,
        ):
            raise ValueError("Invalid candidate ID")

        if candidate_id in self._ids:
            raise ValueError("Candidate ID already registered")

        path = Path(proposal.candidate_path)

        if path.is_symlink():
            raise ValueError("Candidate symlink rejected")

        if not path.is_file():
            raise ValueError("Candidate source missing")

        if not 0 < path.stat().st_size <= MAX_SOURCE_BYTES:
            raise ValueError("Invalid candidate source size")

        content = path.read_bytes()

        if not 0 < len(content) <= MAX_SOURCE_BYTES:
            raise ValueError("Invalid candidate source size")

        digest = hashlib.sha256(content).hexdigest()

        if digest != proposal.candidate_sha256:
            raise ValueError("Candidate source hash mismatch")

        if digest in self._records:

            original = self._records[digest]

            self._ids.add(candidate_id)

            return {
                "status": "duplicate",
                "candidate_id": candidate_id,
                "candidate_sha256": digest,
                "origin": origin,
                "duplicate_of": original["candidate_id"],
                "original_origin": original["origin"],
                "execution_authorized": False,
            }

        record = {
            "status": "registered",
            "candidate_id": candidate_id,
            "candidate_sha256": digest,
            "candidate_path": str(path.resolve()),
            "workload": proposal.workload,
            "origin": origin,
            "provider": proposal.provider,
            "hypothesis": proposal.hypothesis,
            "generation_seconds": proposal.generation_seconds,
            "validated": False,
            "execution_authorized": False,
        }

        self._records[digest] = record
        self._ids.add(candidate_id)

        return deepcopy(record)

    def verify(self, proposal):

        digest = proposal.candidate_sha256

        if digest not in self._records:
            raise ValueError("Candidate not registered")

        record = self._records[digest]

        if proposal.workload != self.workload_name:
            raise ValueError("Workload mismatch")

        path = Path(proposal.candidate_path)

        if path.is_symlink():
            raise ValueError("Candidate symlink rejected")

        if not path.is_file():
            raise ValueError("Candidate source missing")

        if str(path.resolve()) != record["candidate_path"]:
            raise ValueError("Candidate path mismatch")

        if not 0 < path.stat().st_size <= MAX_SOURCE_BYTES:
            raise ValueError("Invalid candidate source size")

        content = path.read_bytes()

        if not 0 < len(content) <= MAX_SOURCE_BYTES:
            raise ValueError("Invalid candidate source size")

        actual = hashlib.sha256(content).hexdigest()

        if actual != digest:
            raise ValueError("Registered candidate changed")

        return deepcopy(record)

    def snapshot(self):

        return {
            "workload": self.workload_name,
            "unique_candidates": len(self._records),
            "registered_ids": len(self._ids),
            "candidate_hashes": list(self._records),
            "records": deepcopy(
                list(self._records.values())
            ),
            "execution_authorized": False,
        }
