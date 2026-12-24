import struct

from dataclasses import replace

import pytest

from agent.workload import get_workload

from agent.oracle_protocol import (
    protocol_layout,
    transpose_layout,
    encode_request,
    decode_response,
    verify_response,
    MAX_INPUT_BYTES,
    MAX_OUTPUT_BYTES,
)


@pytest.mark.parametrize(
    "name,inputs,rank",
    [
        ("transpose", 1, 2),
        ("matmul", 2, 2),
        ("stencil", 1, 2),
        ("reduction", 1, 0),
    ],
)
@pytest.mark.parametrize("n", [0, 1, 7, 32, 2048])
def test_workload_wire_layout(name, inputs, rank, n):
    workload = get_workload(name)
    layout = protocol_layout(workload, n)

    assert layout.input_count == inputs
    assert layout.input_elements == n * n
    assert layout.output_elements == n ** rank

    assert layout.request_bytes == (
        4 + 8 * inputs * n * n
    )

    assert layout.response_bytes == (
        8 * (n ** rank + inputs * n * n)
    )


@pytest.mark.parametrize("n", [0, 1, 7, 32])
def test_transpose_wire_compatibility(n):
    values = list(range(n * n))

    expected = (
        struct.pack("<I", n)
        + struct.pack(
            "<" + "q" * len(values),
            *values,
        )
    )

    assert encode_request(values, n) == expected

    output = [
        values[j * n + i]
        for i in range(n)
        for j in range(n)
    ]

    output_bytes = struct.pack(
        "<" + "q" * len(output),
        *output,
    )

    input_bytes = expected[4:]
    payload = output_bytes + input_bytes

    decoded = decode_response(payload, n)

    assert decoded["output"] == output_bytes
    assert decoded["input_after"] == input_bytes

    result = verify_response(values, payload, n)

    assert result["passed"] is True
    assert result["elements_checked"] == n * n


def test_transpose_maximum_protocol_limits():
    layout = transpose_layout(2048)

    assert layout.request_bytes == MAX_INPUT_BYTES
    assert layout.response_bytes == MAX_OUTPUT_BYTES

    assert layout.request_bytes == 33554436
    assert layout.response_bytes == 67108864


@pytest.mark.parametrize("n", [-1, 2049])
def test_invalid_protocol_dimension(n):
    with pytest.raises(ValueError):
        protocol_layout(
            get_workload("transpose"),
            n,
        )


@pytest.mark.parametrize("length", [0, 63, 65])
def test_malformed_response_rejected(length):
    with pytest.raises(ValueError):
        decode_response(bytes(length), 2)


def test_invalid_input_length():
    with pytest.raises(ValueError):
        encode_request([1, 2, 3], 2)


def test_input_mutation_rejected():
    values = [1, 2, 3, 4]

    payload = struct.pack(
        "<8q",
        1, 3, 2, 4,
        1, 2, 3, 99,
    )

    result = verify_response(values, payload, 2)

    assert result["output_correct"] is True
    assert result["input_unchanged"] is False
    assert result["passed"] is False


def test_incorrect_output_rejected():
    values = [1, 2, 3, 4]

    payload = struct.pack(
        "<8q",
        1, 2, 3, 4,
        1, 2, 3, 4,
    )

    result = verify_response(values, payload, 2)

    assert result["output_correct"] is False
    assert result["input_unchanged"] is True
    assert result["passed"] is False


@pytest.mark.parametrize(
    "name",
    ["matmul", "stencil", "reduction"],
)
def test_layout_does_not_enable_execution(name):
    workload = get_workload(name)

    protocol_layout(workload, 7)

    assert workload.pipeline_supported is False

    with pytest.raises(ValueError):
        workload.require_pipeline_support()


@pytest.mark.parametrize(
    "changes",
    [
        {"pipeline_supported": False},
        {"input_count": 2},
        {"output_rank": 0},
    ],
)
def test_transpose_contract_mismatch(monkeypatch, changes):
    import agent.oracle_protocol as protocol

    workload = replace(
        get_workload("transpose"),
        **changes,
    )

    monkeypatch.setattr(
        protocol,
        "get_workload",
        lambda name: workload,
    )

    with pytest.raises(ValueError):
        protocol.transpose_layout(7)


def test_wrong_workload_identity(monkeypatch):
    import agent.oracle_protocol as protocol

    workload = replace(
        get_workload("transpose"),
        name="matmul",
    )

    monkeypatch.setattr(
        protocol,
        "get_workload",
        lambda name: workload,
    )

    with pytest.raises(
        ValueError,
        match="Transpose protocol contract mismatch",
    ):
        protocol.transpose_layout(7)
