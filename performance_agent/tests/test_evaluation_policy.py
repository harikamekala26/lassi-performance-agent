from dataclasses import replace
from types import SimpleNamespace

import pytest

from agent import real_evaluator, oracle_executor

from agent.workload import get_workload

from agent.evaluation_policy import (
    EvaluationPolicy,
    EVALUATION_POLICIES,
    get_evaluation_policy,
    resolve_evaluation_policy,
)

from agent.candidate_registry import CandidateRegistry

from agent.scoped_authorization import authorize_candidate


def test_transpose_policy_identity():

    policy = get_evaluation_policy("transpose")

    assert policy.workload == "transpose"

    assert policy.trusted_sources()["baseline.cpp"] == (
        get_workload("transpose").baseline_sha256
    )


def test_original_source_manifest_preserved():

    policy = get_evaluation_policy("transpose")

    assert policy.trusted_sources() == {
        "baseline.cpp":
            "3672086a5c84e238d460c1e946de9a060"
            "e01dbc854285c59cef85c6d6cded01d",
        "correctness.cpp":
            "859ec46ff5490b6b5b2fbc60868bda9c8"
            "c79aa7c809e0fcd3bafce49164951f4",
        "benchmark.cpp":
            "45df1e4dd93b1ae5db642b0e65166e87"
            "d410efc0be8e06babc23a728e916c940",
    }


def test_original_control_hashes_preserved():

    expected = {
        "ef8c919b64c24d4457c4a2c58b6905b323"
        "b0a8f6260b518d93f1f217afa2c03a",

        "f2ecf0317ec7cc7a8d19f918f2b19986"
        "e182e9c3ccd9c57f65f8fdfc845655ae",
    }

    assert real_evaluator.trusted_candidate_hashes() == expected

    assert oracle_executor.trusted_candidate_hashes() == expected


def test_policy_registry_immutable():

    with pytest.raises(TypeError):
        EVALUATION_POLICIES["matmul"] = None


def test_source_manifest_copy():

    policy = get_evaluation_policy("transpose")

    manifest = policy.trusted_sources()

    manifest["baseline.cpp"] = "0" * 64

    assert policy.trusted_sources()["baseline.cpp"] != (
        "0" * 64
    )


def test_control_hash_copy():

    original = real_evaluator.trusted_candidate_hashes()

    modified = real_evaluator.trusted_candidate_hashes()

    modified.add("0" * 64)

    assert real_evaluator.trusted_candidate_hashes() == original


@pytest.mark.parametrize(
    "name",
    ["matmul", "stencil", "reduction"],
)
def test_disabled_policy_rejected(name):

    with pytest.raises(ValueError, match="Unsupported"):
        get_evaluation_policy(name)


def test_unknown_policy_rejected():

    with pytest.raises(ValueError, match="Unknown"):
        get_evaluation_policy("unknown")


def test_baseline_contract_mismatch():

    workload = replace(
        get_workload("transpose"),
        baseline_sha256="0" * 64,
    )

    with pytest.raises(ValueError, match="baseline contract"):
        resolve_evaluation_policy(workload)


def test_missing_backend_rejected():

    workload = replace(
        get_workload("transpose"),
        name="synthetic",
    )

    with pytest.raises(ValueError, match="No evaluation policy"):
        resolve_evaluation_policy(workload)


def test_missing_source_manifest():

    policy = get_evaluation_policy("transpose")

    with pytest.raises(ValueError, match="Incomplete"):
        replace(
            policy,
            source_hashes=policy.source_hashes[:-1],
        )


def test_duplicate_source_manifest():

    policy = get_evaluation_policy("transpose")

    with pytest.raises(ValueError, match="Duplicate"):
        replace(
            policy,
            source_hashes=(
                policy.source_hashes
                + (policy.source_hashes[0],)
            ),
        )


def test_invalid_source_digest():

    policy = get_evaluation_policy("transpose")

    with pytest.raises(ValueError, match="SHA256"):
        replace(
            policy,
            source_hashes=(
                ("baseline.cpp", "invalid"),
                *policy.source_hashes[1:],
            ),
        )


def test_mutable_control_policy_rejected():

    policy = get_evaluation_policy("transpose")

    with pytest.raises(ValueError, match="immutable"):
        replace(
            policy,
            control_hashes=set(policy.control_hashes),
        )


def test_empty_control_policy_rejected():

    policy = get_evaluation_policy("transpose")

    with pytest.raises(ValueError, match="Missing trusted"):
        replace(
            policy,
            control_hashes=frozenset(),
        )


@pytest.mark.parametrize(
    "name",
    ["matmul", "stencil", "reduction"],
)
def test_unsupported_extended_evaluation_rejected(name):

    proposal = SimpleNamespace(workload=name)

    with pytest.raises(ValueError, match="Unsupported"):
        real_evaluator.evaluate_proposal(proposal)


@pytest.mark.parametrize(
    "name",
    ["matmul", "stencil", "reduction"],
)
def test_unsupported_authorization_rejected(
    name, monkeypatch
):

    registry = CandidateRegistry(name)

    proposal = SimpleNamespace(workload=name)

    monkeypatch.setattr(
        registry,
        "verify",
        lambda _: {"workload": name},
    )

    original_real = real_evaluator.trusted_candidate_hashes

    original_oracle = oracle_executor.trusted_candidate_hashes

    with pytest.raises(ValueError, match="Unsupported"):
        with authorize_candidate(
            registry,
            proposal,
            "unused",
        ):
            pytest.fail("Unsupported authorization granted")

    assert (
        real_evaluator.trusted_candidate_hashes
        is original_real
    )

    assert (
        oracle_executor.trusted_candidate_hashes
        is original_oracle
    )
