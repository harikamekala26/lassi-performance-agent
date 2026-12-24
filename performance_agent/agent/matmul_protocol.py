"""Two-input matmul protocol. Does not authorize execution."""

import struct

from agent.workload import get_workload
from agent.oracle_protocol import (
    protocol_layout,
    MAX_INPUT_BYTES,
    MAX_OUTPUT_BYTES,
)
from agent.transpose_oracle import (
    encode_values,
    decode_values,
)
from agent.matmul_backend import (
    validate_inputs,
    reference_matmul,
    compare_output,
)


def matmul_layout(n):
    workload = get_workload("matmul")
    layout = protocol_layout(workload, n)

    if (
        workload.name != "matmul"
        or layout.input_count != 2
        or workload.output_rank != 2
    ):
        raise ValueError("Matmul protocol contract mismatch")

    if layout.request_bytes > MAX_INPUT_BYTES:
        raise ValueError("Matmul request exceeds protocol limit")

    if layout.response_bytes > MAX_OUTPUT_BYTES:
        raise ValueError("Matmul response exceeds protocol limit")

    return layout


def encode_matmul_request(a, b, n):
    layout = matmul_layout(n)
    validate_inputs(a, b, n)

    payload = (
        struct.pack("<I", n)
        + encode_values(a)
        + encode_values(b)
    )

    if len(payload) != layout.request_bytes:
        raise ValueError("Matmul request layout mismatch")

    return payload


def decode_matmul_response(payload, n):
    layout = matmul_layout(n)

    if len(payload) != layout.response_bytes:
        raise ValueError("Invalid matmul response length")

    output_end = layout.output_bytes
    a_end = output_end + layout.input_bytes

    return {
        "output": decode_values(
            payload[:output_end],
            layout.output_elements,
        ),
        "a_after": decode_values(
            payload[output_end:a_end],
            layout.input_elements,
        ),
        "b_after": decode_values(
            payload[a_end:],
            layout.input_elements,
        ),
    }


def verify_matmul_response(a, b, payload, n):
    validate_inputs(a, b, n)
    response = decode_matmul_response(payload, n)

    expected = reference_matmul(a, b, n)
    correctness = compare_output(
        expected,
        response["output"],
    )

    a_unchanged = response["a_after"] == list(a)
    b_unchanged = response["b_after"] == list(b)

    return {
        "passed": (
            correctness["passed"]
            and a_unchanged
            and b_unchanged
        ),
        "output_correct": correctness["passed"],
        "input_unchanged": a_unchanged and b_unchanged,
        "a_unchanged": a_unchanged,
        "b_unchanged": b_unchanged,
        "elements_checked": correctness["elements_checked"],
        "correctness": correctness,
    }
