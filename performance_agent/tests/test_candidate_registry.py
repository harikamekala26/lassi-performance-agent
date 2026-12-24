import hashlib

from dataclasses import replace

import pytest

from agent.candidate_registry import (
    CandidateRegistry,
    MAX_SOURCE_BYTES,
)
from agent.generation import GenerationResult


def make_proposal(
    tmp_path,
    name="candidate.cpp",
    source="void optimized() {}",
):

    path = tmp_path / name

    path.write_text(source)

    return GenerationResult(
        workload="transpose",
        hypothesis="Test hypothesis",
        candidate_path=path,
        candidate_sha256=hashlib.sha256(
            path.read_bytes()
        ).hexdigest(),
        generation_seconds=0.01,
        provider="test-fixture",
        validated=False,
    )


def test_register(tmp_path):

    registry = CandidateRegistry("transpose")
    proposal = make_proposal(tmp_path)

    result = registry.register(
        proposal, "candidate-1", "deterministic"
    )

    assert result["status"] == "registered"
    assert result["candidate_sha256"] == (
        proposal.candidate_sha256
    )
    assert result["execution_authorized"] is False
    assert result["validated"] is False


def test_cross_origin_duplicate(tmp_path):

    registry = CandidateRegistry("transpose")

    first = make_proposal(tmp_path, "first.cpp")
    second = make_proposal(tmp_path, "second.cpp")

    registry.register(
        first, "deterministic-1", "deterministic"
    )

    result = registry.register(
        second, "llm-1", "llm"
    )

    assert result["status"] == "duplicate"
    assert result["duplicate_of"] == "deterministic-1"
    assert result["original_origin"] == "deterministic"

    snapshot = registry.snapshot()

    assert snapshot["unique_candidates"] == 1
    assert snapshot["registered_ids"] == 2


def test_distinct_sources(tmp_path):

    registry = CandidateRegistry("transpose")

    first = make_proposal(tmp_path, "first.cpp")

    second = make_proposal(
        tmp_path,
        "second.cpp",
        "void optimized() { int x = 1; }",
    )

    registry.register(first, "first", "llm")
    registry.register(second, "second", "llm")

    assert registry.snapshot()["unique_candidates"] == 2


def test_duplicate_id(tmp_path):

    registry = CandidateRegistry("transpose")
    proposal = make_proposal(tmp_path)

    registry.register(proposal, "first", "llm")

    with pytest.raises(ValueError, match="already registered"):

        registry.register(proposal, "first", "llm")


def test_hash_mismatch(tmp_path):

    registry = CandidateRegistry("transpose")
    proposal = make_proposal(tmp_path)

    proposal.candidate_path.write_text("modified")

    with pytest.raises(ValueError, match="hash mismatch"):

        registry.register(proposal, "first", "llm")


def test_verify_registered(tmp_path):

    registry = CandidateRegistry("transpose")
    proposal = make_proposal(tmp_path)

    record = registry.register(
        proposal, "first", "llm"
    )

    assert registry.verify(proposal) == record


def test_modified_after_registration(tmp_path):

    registry = CandidateRegistry("transpose")
    proposal = make_proposal(tmp_path)

    registry.register(proposal, "first", "llm")

    proposal.candidate_path.write_text("modified")

    with pytest.raises(ValueError, match="candidate changed"):

        registry.verify(proposal)


def test_unregistered_candidate(tmp_path):

    registry = CandidateRegistry("transpose")
    proposal = make_proposal(tmp_path)

    with pytest.raises(ValueError, match="not registered"):

        registry.verify(proposal)


def test_path_substitution(tmp_path):

    registry = CandidateRegistry("transpose")

    first = make_proposal(tmp_path, "first.cpp")
    second = make_proposal(tmp_path, "second.cpp")

    registry.register(first, "first", "llm")

    with pytest.raises(ValueError, match="path mismatch"):

        registry.verify(second)


def test_symlink_rejected(tmp_path):

    registry = CandidateRegistry("transpose")
    proposal = make_proposal(tmp_path)

    link = tmp_path / "link.cpp"
    link.symlink_to(proposal.candidate_path)

    proposal = replace(
        proposal,
        candidate_path=link,
    )

    with pytest.raises(ValueError, match="symlink"):

        registry.register(proposal, "first", "llm")


def test_missing_source(tmp_path):

    registry = CandidateRegistry("transpose")
    proposal = make_proposal(tmp_path)

    proposal.candidate_path.unlink()

    with pytest.raises(ValueError, match="missing"):

        registry.register(proposal, "first", "llm")


def test_oversized_source(tmp_path):

    registry = CandidateRegistry("transpose")

    proposal = make_proposal(
        tmp_path,
        source="x" * (MAX_SOURCE_BYTES + 1),
    )

    with pytest.raises(ValueError, match="source size"):

        registry.register(proposal, "first", "llm")


def test_empty_source(tmp_path):

    registry = CandidateRegistry("transpose")
    proposal = make_proposal(tmp_path, source="")

    with pytest.raises(ValueError, match="source size"):

        registry.register(proposal, "first", "llm")


def test_workload_mismatch(tmp_path):

    registry = CandidateRegistry("transpose")

    proposal = replace(
        make_proposal(tmp_path),
        workload="matmul",
    )

    with pytest.raises(ValueError, match="Workload mismatch"):

        registry.register(proposal, "first", "llm")


def test_validated_proposal_rejected(tmp_path):

    registry = CandidateRegistry("transpose")

    proposal = replace(
        make_proposal(tmp_path),
        validated=True,
    )

    with pytest.raises(ValueError, match="validation status"):

        registry.register(proposal, "first", "llm")


def test_invalid_origin(tmp_path):

    registry = CandidateRegistry("transpose")
    proposal = make_proposal(tmp_path)

    with pytest.raises(ValueError, match="origin"):

        registry.register(proposal, "first", "unknown")


@pytest.mark.parametrize(
    "candidate_id",
    ["", "../candidate", "a/b", "a b", None],
)
def test_invalid_candidate_id(tmp_path, candidate_id):

    registry = CandidateRegistry("transpose")
    proposal = make_proposal(tmp_path)

    with pytest.raises(ValueError, match="candidate ID"):

        registry.register(proposal, candidate_id, "llm")


def test_snapshot_isolation(tmp_path):

    registry = CandidateRegistry("transpose")
    proposal = make_proposal(tmp_path)

    registry.register(proposal, "first", "llm")

    snapshot = registry.snapshot()

    snapshot["records"][0]["execution_authorized"] = True
    snapshot["candidate_hashes"].clear()

    fresh = registry.snapshot()

    assert fresh["records"][0]["execution_authorized"] is False
    assert len(fresh["candidate_hashes"]) == 1


def test_record_isolation(tmp_path):

    registry = CandidateRegistry("transpose")
    proposal = make_proposal(tmp_path)

    record = registry.register(
        proposal, "first", "llm"
    )

    record["execution_authorized"] = True

    assert registry.verify(
        proposal
    )["execution_authorized"] is False
