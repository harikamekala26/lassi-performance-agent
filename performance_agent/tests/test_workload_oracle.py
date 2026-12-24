from dataclasses import replace

import pytest

from agent.workload import get_workload

from agent.transpose_oracle import (
    TestCase as OracleCase,
    generate_input,
    reference_transpose,
    compare_output,
    encode_values,
)

from agent.workload_oracle import (
    get_oracle,
    resolve_oracle,
    ORACLE_BACKENDS,
)


def test_transpose_backend_identity():

    backend = get_oracle("transpose")

    assert backend.workload == "transpose"
    assert backend.input_count == 1
    assert backend.output_rank == 2

    assert backend.generate_input is generate_input
    assert backend.reference_output is reference_transpose
    assert backend.compare_output is compare_output


@pytest.mark.parametrize("n", [0, 1, 2, 7, 32])
@pytest.mark.parametrize(
    "pattern",
    ["random", "zero", "identity", "negative", "asymmetric"],
)
def test_transpose_input_compatibility(n, pattern):

    case = OracleCase(n, 42, pattern)
    backend = get_oracle("transpose")

    assert backend.generate_input(case) == generate_input(case)


@pytest.mark.parametrize("n", [0, 1, 2, 7, 32])
def test_reference_compatibility(n):

    values = list(range(n * n))
    backend = get_oracle("transpose")

    expected = reference_transpose(values, n)

    assert backend.reference_output(values, n) == expected

    payload = encode_values(expected)

    assert backend.compare_output(
        values, payload, n
    ) == compare_output(values, payload, n)


@pytest.mark.parametrize("n", [1, 2, 7])
def test_incorrect_output_detection(n):

    values = list(range(n * n))
    backend = get_oracle("transpose")

    expected = backend.reference_output(values, n)
    expected[0] += 1

    result = backend.compare_output(
        values, encode_values(expected), n
    )

    assert result["passed"] is False
    assert result["mismatches"] == 1
    assert result["first_mismatch"]["index"] == 0


@pytest.mark.parametrize(
    "name", ["matmul", "stencil", "reduction"]
)
def test_disabled_workloads_rejected(name):

    with pytest.raises(ValueError):
        get_oracle(name)


@pytest.mark.parametrize(
    "changes",
    [
        {"pipeline_supported": False},
        {"input_count": 2},
        {"output_rank": 0},
    ],
)
def test_contract_mismatch(changes):

    workload = replace(
        get_workload("transpose"),
        **changes,
    )

    with pytest.raises(ValueError):
        resolve_oracle(workload)


def test_missing_backend_rejected():

    workload = replace(
        get_workload("transpose"),
        name="matmul",
    )

    with pytest.raises(ValueError, match="No oracle backend"):
        resolve_oracle(workload)


def test_backend_registry_immutable():

    with pytest.raises(TypeError):
        ORACLE_BACKENDS["matmul"] = ORACLE_BACKENDS["transpose"]


def test_backend_immutable():

    backend = get_oracle("transpose")

    with pytest.raises(AttributeError):
        backend.input_count = 2


def test_workload_identity_mismatch(monkeypatch):

    import agent.workload_oracle as dispatch

    workload = get_workload("transpose")

    monkeypatch.setattr(
        dispatch,
        "get_workload",
        lambda name: workload,
    )

    with pytest.raises(ValueError, match="identity mismatch"):
        dispatch.get_oracle("matmul")


def test_protocol_uses_oracle_dispatch(monkeypatch):

    import agent.oracle_protocol as protocol

    backend = get_oracle("transpose")
    calls = []

    def comparator(values, payload, n):
        calls.append(n)
        return compare_output(values, payload, n)

    replacement = replace(
        backend,
        compare_output=comparator,
    )

    monkeypatch.setattr(
        protocol,
        "get_oracle",
        lambda name: replacement,
    )

    values = [1, 2, 3, 4]

    payload = (
        encode_values([1, 3, 2, 4])
        + encode_values(values)
    )

    assert protocol.verify_response(
        values, payload, 2
    )["passed"] is True

    assert calls == [2]
