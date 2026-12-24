import struct

import pytest

from agent.transpose_oracle import encode_values

from agent.oracle_protocol import (
    encode_request,
    decode_response,
    verify_response,
    MAX_INPUT_BYTES,
    MAX_OUTPUT_BYTES,
)


def test_request_encoding():

    request = encode_request(
        [1, 2, 3, 4],
        2,
    )

    assert request[:4] == struct.pack("<I", 2)

    assert request[4:] == encode_values(
        [1, 2, 3, 4]
    )

    assert len(request) == 36


def test_empty_request():

    assert encode_request([], 0) == b"\x00" * 4


def test_invalid_request_length():

    with pytest.raises(ValueError):
        encode_request([1, 2], 2)


def test_response_decoding():

    output = encode_values([1, 3, 2, 4])
    original = encode_values([1, 2, 3, 4])

    response = decode_response(
        output + original,
        2,
    )

    assert response["output"] == output
    assert response["input_after"] == original


def test_correct_response():

    values = [1, 2, 3, 4]

    payload = encode_values(
        [1, 3, 2, 4]
    ) + encode_values(values)

    result = verify_response(
        values,
        payload,
        2,
    )

    assert result["passed"] is True
    assert result["output_correct"] is True
    assert result["input_unchanged"] is True
    assert result["mismatches"] == 0


def test_incorrect_output():

    values = [1, 2, 3, 4]

    payload = encode_values(
        values
    ) + encode_values(values)

    result = verify_response(
        values,
        payload,
        2,
    )

    assert result["passed"] is False
    assert result["output_correct"] is False
    assert result["input_unchanged"] is True
    assert result["mismatches"] == 2


def test_input_mutation():

    values = [1, 2, 3, 4]

    payload = (
        encode_values([1, 3, 2, 4])
        + encode_values([99, 2, 3, 4])
    )

    result = verify_response(
        values,
        payload,
        2,
    )

    assert result["passed"] is False
    assert result["output_correct"] is True
    assert result["input_unchanged"] is False


def test_truncated_response():

    with pytest.raises(ValueError):
        decode_response(b"\x00" * 63, 2)


def test_extra_response_bytes():

    with pytest.raises(ValueError):
        decode_response(b"\x00" * 65, 2)


def test_empty_response():

    result = verify_response([], b"", 0)

    assert result["passed"] is True
    assert result["elements_checked"] == 0


def test_invalid_dimension():

    with pytest.raises(ValueError):
        encode_request([], 2049)


def test_protocol_limits():

    assert MAX_INPUT_BYTES == 33554436
    assert MAX_OUTPUT_BYTES == 67108864
