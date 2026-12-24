import hashlib

from dataclasses import replace

import pytest

from agent import real_evaluator, oracle_executor
from agent.candidate_registry import CandidateRegistry
from agent.generation import GenerationResult
from agent.scoped_authorization import (
    approval_phrase,
    authorize_candidate,
)


VALID_SOURCE = """
#include <cstdint>
#include <vector>

using Matrix = std::vector<int64_t>;

void optimized(const Matrix& A, Matrix& B, int n) {
    for (int j = 0; j < n; ++j)
        for (int i = 0; i < n; ++i)
            B[j * n + i] = A[i * n + j];
}
"""


def make_candidate(
    tmp_path,
    source=VALID_SOURCE,
    name="candidate.cpp",
    candidate_id="candidate-1",
    registry=None,
):

    path = tmp_path / name

    path.write_text(source)

    proposal = GenerationResult(
        workload="transpose",
        hypothesis="Authorization test",
        candidate_path=path,
        candidate_sha256=hashlib.sha256(
            path.read_bytes()
        ).hexdigest(),
        generation_seconds=0.0,
        provider="test-fixture",
        validated=False,
    )

    if registry is None:
        registry = CandidateRegistry("transpose")

    registry.register(
        proposal,
        candidate_id,
        "deterministic",
    )

    return registry, proposal


def policies():

    return (
        set(real_evaluator.trusted_candidate_hashes()),
        set(oracle_executor.trusted_candidate_hashes()),
    )


def test_approval_phrase():

    digest = "a" * 64

    assert approval_phrase(digest) == (
        "APPROVE " + digest
    )


@pytest.mark.parametrize(
    "digest",
    ["", "abc", "g" * 64, None, "A" * 64],
)
def test_invalid_hash(digest):

    with pytest.raises(ValueError):

        approval_phrase(digest)


def test_scoped_authorization(tmp_path):

    registry, proposal = make_candidate(tmp_path)

    original = policies()

    digest = proposal.candidate_sha256

    assert digest not in original[0]
    assert digest not in original[1]

    with authorize_candidate(
        registry,
        proposal,
        approval_phrase(digest),
    ) as receipt:

        assert receipt["execution_authorized"] is True

        assert policies()[0] == original[0] | {digest}
        assert policies()[1] == original[1] | {digest}

    assert policies() == original

    assert receipt["execution_authorized"] is False
    assert receipt["authorization_revoked"] is True
    assert receipt["permanent_allowlist_unchanged"] is True
    assert receipt["source_integrity_verified"] is True


@pytest.mark.parametrize(
    "approval",
    [None, "", "APPROVE", "yes", "APPROVE " + "b" * 64],
)
def test_invalid_approval(tmp_path, approval):

    registry, proposal = make_candidate(tmp_path)

    original = policies()

    with pytest.raises(PermissionError):

        with authorize_candidate(
            registry,
            proposal,
            approval,
        ):
            pytest.fail("Unauthorized scope entered")

    assert policies() == original


def test_preflight_rejection(tmp_path):

    registry, proposal = make_candidate(
        tmp_path,
        source=VALID_SOURCE + "\nint main() { return 0; }\n",
    )

    original = policies()

    with pytest.raises(
        PermissionError,
        match="preflight",
    ):

        with authorize_candidate(
            registry,
            proposal,
            approval_phrase(proposal.candidate_sha256),
        ):
            pytest.fail("Rejected candidate authorized")

    assert policies() == original


def test_modified_source(tmp_path):

    registry, proposal = make_candidate(tmp_path)

    proposal.candidate_path.write_text("modified")

    original = policies()

    with pytest.raises(ValueError, match="changed"):

        with authorize_candidate(
            registry,
            proposal,
            approval_phrase(proposal.candidate_sha256),
        ):
            pytest.fail("Modified source authorized")

    assert policies() == original


def test_unregistered_candidate(tmp_path):

    _, proposal = make_candidate(tmp_path)

    registry = CandidateRegistry("transpose")

    original = policies()

    with pytest.raises(ValueError, match="not registered"):

        with authorize_candidate(
            registry,
            proposal,
            approval_phrase(proposal.candidate_sha256),
        ):
            pytest.fail("Unregistered source authorized")

    assert policies() == original


def test_revocation_after_exception(tmp_path):

    registry, proposal = make_candidate(tmp_path)

    original = policies()

    receipt = None

    with pytest.raises(
        RuntimeError,
        match="Synthetic evaluation failure",
    ):

        with authorize_candidate(
            registry,
            proposal,
            approval_phrase(proposal.candidate_sha256),
        ) as receipt:

            raise RuntimeError(
                "Synthetic evaluation failure"
            )

    assert policies() == original

    assert receipt["execution_authorized"] is False
    assert receipt["authorization_revoked"] is True


def test_nested_authorization_rejected(tmp_path):

    registry, proposal = make_candidate(tmp_path)

    approval = approval_phrase(
        proposal.candidate_sha256
    )

    original = policies()

    with authorize_candidate(
        registry,
        proposal,
        approval,
    ):

        with pytest.raises(
            RuntimeError,
            match="scope is active",
        ):

            with authorize_candidate(
                registry,
                proposal,
                approval,
            ):
                pytest.fail("Nested scope entered")

    assert policies() == original


def test_mutation_inside_scope(tmp_path):

    registry, proposal = make_candidate(tmp_path)

    original = policies()

    with pytest.raises(ValueError, match="changed"):

        with authorize_candidate(
            registry,
            proposal,
            approval_phrase(proposal.candidate_sha256),
        ) as receipt:

            proposal.candidate_path.write_text("modified")

    assert policies() == original

    assert receipt["execution_authorized"] is False
    assert receipt["authorization_revoked"] is True


def test_registry_does_not_grant_permission(tmp_path):

    registry, proposal = make_candidate(tmp_path)

    original = policies()

    with authorize_candidate(
        registry,
        proposal,
        approval_phrase(proposal.candidate_sha256),
    ):

        record = registry.verify(proposal)

        assert record["execution_authorized"] is False

    assert policies() == original


def test_policy_mismatch_rejected(tmp_path, monkeypatch):

    registry, proposal = make_candidate(tmp_path)

    original = policies()

    monkeypatch.setattr(
        oracle_executor,
        "trusted_candidate_hashes",
        lambda: original[1] | {"c" * 64},
    )

    with pytest.raises(
        RuntimeError,
        match="policies differ",
    ):

        with authorize_candidate(
            registry,
            proposal,
            approval_phrase(proposal.candidate_sha256),
        ):
            pytest.fail("Mismatched policy authorized")


def test_lock_released_after_rejection(tmp_path):

    registry, proposal = make_candidate(tmp_path)

    original = policies()

    with pytest.raises(PermissionError):

        with authorize_candidate(
            registry,
            proposal,
            "INVALID",
        ):
            pytest.fail("Invalid approval accepted")

    with authorize_candidate(
        registry,
        proposal,
        approval_phrase(proposal.candidate_sha256),
    ) as receipt:

        assert receipt["execution_authorized"] is True

    assert policies() == original


def test_path_substitution_rejected(tmp_path):

    registry, proposal = make_candidate(tmp_path)

    replacement = tmp_path / "replacement.cpp"

    replacement.write_bytes(
        proposal.candidate_path.read_bytes()
    )

    substituted = replace(
        proposal,
        candidate_path=replacement,
    )

    original = policies()

    with pytest.raises(ValueError, match="path mismatch"):

        with authorize_candidate(
            registry,
            substituted,
            approval_phrase(proposal.candidate_sha256),
        ):
            pytest.fail("Substituted source authorized")

    assert policies() == original
