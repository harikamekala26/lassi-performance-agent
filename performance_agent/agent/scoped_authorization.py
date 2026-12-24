import hashlib
import re

from contextlib import contextmanager
from pathlib import Path
from threading import Lock
from unittest.mock import patch

from agent import real_evaluator, oracle_executor
from agent.candidate_registry import CandidateRegistry
from agent.evaluation_policy import get_evaluation_policy
from agent.workload_oracle import get_oracle
from agent.static_preflight import inspect_candidate


_AUTHORIZATION_LOCK = Lock()


def approval_phrase(candidate_sha256):

    if not isinstance(candidate_sha256, str):
        raise ValueError("Invalid candidate hash")

    if not re.fullmatch(
        r"[a-f0-9]{64}",
        candidate_sha256,
    ):
        raise ValueError("Invalid candidate hash")

    return "APPROVE " + candidate_sha256


def verify_approval(candidate_sha256, approval):

    if approval != approval_phrase(candidate_sha256):
        raise PermissionError(
            "Explicit candidate approval required"
        )


@contextmanager
def authorize_candidate(
    registry,
    proposal,
    approval,
):

    if not isinstance(registry, CandidateRegistry):
        raise ValueError("Invalid candidate registry")

    if not _AUTHORIZATION_LOCK.acquire(blocking=False):
        raise RuntimeError(
            "Another authorization scope is active"
        )

    try:

        record = registry.verify(proposal)

        # Authorization requires both implemented evaluation
        # and independent correctness policies.
        policy = get_evaluation_policy(proposal.workload)

        get_oracle(proposal.workload)

        if record["workload"] != policy.workload:
            raise ValueError("Authorization workload mismatch")

        # Current execution entry points remain transpose-only.
        if policy.workload != "transpose":
            raise ValueError("Unsupported authorization backend")

        digest = record["candidate_sha256"]

        verify_approval(digest, approval)

        preflight = inspect_candidate(
            proposal.candidate_path,
            digest,
        )

        if preflight["passed"] is not True:
            raise PermissionError(
                "Candidate failed static preflight"
            )

        if preflight["candidate_sha256"] != digest:
            raise ValueError(
                "Preflight candidate identity mismatch"
            )

        original_evaluator_callable = (
            real_evaluator.trusted_candidate_hashes
        )
        original_oracle_callable = (
            oracle_executor.trusted_candidate_hashes
        )

        original_evaluator = set(
            real_evaluator.trusted_candidate_hashes()
        )

        original_oracle = set(
            oracle_executor.trusted_candidate_hashes()
        )

        if original_evaluator != original_oracle:
            raise RuntimeError(
                "Trusted candidate policies differ"
            )

        if original_evaluator != set(policy.control_hashes):
            raise RuntimeError(
                "Trusted candidate policy integrity mismatch"
            )

        authorized = frozenset(
            original_evaluator | {digest}
        )

        receipt = {
            "candidate_id": record["candidate_id"],
            "candidate_sha256": digest,
            "candidate_path": record["candidate_path"],
            "origin": record["origin"],
            "authorization_scope":
                "single-process-sequential-evaluation",
            "approval_method":
                "explicit-full-hash-approval",
            "preflight_passed": True,
            "execution_authorized": False,
            "authorization_revoked": False,
            "permanent_allowlist_unchanged": None,
            "source_integrity_verified": None,
        }

        def scoped_hashes():
            return set(authorized)

        try:

            with patch.object(
                real_evaluator,
                "trusted_candidate_hashes",
                scoped_hashes,
            ), patch.object(
                oracle_executor,
                "trusted_candidate_hashes",
                scoped_hashes,
            ):

                registry.verify(proposal)

                receipt["execution_authorized"] = True

                yield receipt

        finally:

            receipt["execution_authorized"] = False

            receipt["execution_authorized"] = None
            receipt["authorization_revoked"] = False
            receipt["permanent_allowlist_unchanged"] = None

            evaluator_restored = (
                real_evaluator.trusted_candidate_hashes
                is original_evaluator_callable
                and
                set(
                    real_evaluator.trusted_candidate_hashes()
                ) == original_evaluator
            )

            oracle_restored = (
                oracle_executor.trusted_candidate_hashes
                is original_oracle_callable
                and
                set(
                    oracle_executor.trusted_candidate_hashes()
                ) == original_oracle
            )

            receipt["authorization_revoked"] = (
                evaluator_restored and oracle_restored
            )

            receipt["permanent_allowlist_unchanged"] = (
                evaluator_restored and oracle_restored
            )

            if not receipt["authorization_revoked"]:
                raise RuntimeError(
                    "Authorization restoration failed"
                )

            receipt["execution_authorized"] = False

            registry.verify(proposal)

            actual = hashlib.sha256(
                Path(
                    proposal.candidate_path
                ).read_bytes()
            ).hexdigest()

            receipt["source_integrity_verified"] = (
                actual == digest
            )

            if actual != digest:
                raise RuntimeError(
                    "Authorized candidate source changed"
                )

    finally:

        _AUTHORIZATION_LOCK.release()
