import struct

import pytest

from agent.matmul_backend import (
    MatmulCase,
    generate_inputs,
    reference_matmul,
)
from agent.matmul_protocol import (
    matmul_layout,
    encode_matmul_request,
    decode_matmul_response,
    verify_matmul_response,
)
from agent.transpose_oracle import encode_values
from agent.workload import get_workload


def make_response(c, a, b):
    return (
        encode_values(c)
        + encode_values(a)
        + encode_values(b)
    )


@pytest.mark.parametrize("n", [0, 1, 2, 7, 16, 32, 127, 512])
def test_layout(n):
    layout = matmul_layout(n)

    assert layout.input_count == 2
    assert layout.request_bytes == 4 + 16*n*n
    assert layout.response_bytes == 24*n*n


@pytest.mark.parametrize("n", [0, 1, 2, 7, 15, 16, 17, 31, 32, 33])
@pytest.mark.parametrize("seed", [7, 21, 42, 99])
@pytest.mark.parametrize(
    "pattern",
    ["random", "zero", "identity", "negative", "asymmetric"],
)
def test_protocol_roundtrip(n, seed, pattern):
    a, b = generate_inputs(
        MatmulCase(n, seed, pattern)
    )

    request = encode_matmul_request(a, b, n)

    assert request == (
        struct.pack("<I", n)
        + encode_values(a)
        + encode_values(b)
    )

    c = reference_matmul(a, b, n)
    payload = make_response(c, a, b)

    decoded = decode_matmul_response(payload, n)

    assert decoded["output"] == c
    assert decoded["a_after"] == a
    assert decoded["b_after"] == b

    result = verify_matmul_response(a, b, payload, n)

    assert result["passed"]
    assert result["elements_checked"] == n*n
    assert result["input_unchanged"]


@pytest.mark.parametrize("target", ["output", "a", "b"])
def test_corruption_rejected(target):
    a = [1, 2, 3, 4]
    b = [5, 6, 7, 8]
    c = reference_matmul(a, b, 2)

    aa, bb, cc = list(a), list(b), list(c)

    if target == "output":
        cc[0] += 1
    elif target == "a":
        aa[0] += 1
    else:
        bb[0] += 1

    result = verify_matmul_response(
        a, b, make_response(cc, aa, bb), 2
    )

    assert not result["passed"]

    assert result["output_correct"] == (target != "output")
    assert result["a_unchanged"] == (target != "a")
    assert result["b_unchanged"] == (target != "b")


@pytest.mark.parametrize("delta", [-1, 1, 8])
def test_invalid_response_length(delta):
    payload = bytes(96 + delta)

    with pytest.raises(ValueError):
        decode_matmul_response(payload, 2)


@pytest.mark.parametrize(
    "n",
    [-1, True, 1.5, 2048, 2049],
)
def test_invalid_or_oversized_dimension(n):
    with pytest.raises(ValueError):
        matmul_layout(n)


@pytest.mark.parametrize(
    "a,b",
    [
        ([1], []),
        ([9], [1]),
        ([1], [-9]),
        ([True], [1]),
        ([1], [1.0]),
    ],
)
def test_invalid_inputs(a, b):
    with pytest.raises(ValueError):
        encode_matmul_request(a, b, 1)


def test_matmul_remains_disabled():
    assert not get_workload("matmul").pipeline_supported


def test_transpose_remains_enabled():
    assert get_workload("transpose").pipeline_supported
