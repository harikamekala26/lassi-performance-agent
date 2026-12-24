import struct
from dataclasses import dataclass
from agent.workload import get_workload
from agent.workload_oracle import get_oracle

from agent.transpose_oracle import (
    validate_size,
    encode_values,
    decode_values,
)


DIMENSION_BYTES = 4
ELEMENT_BYTES = 8
MAX_SIZE = 2048

MAX_INPUT_BYTES = (
    DIMENSION_BYTES
    + MAX_SIZE * MAX_SIZE * ELEMENT_BYTES
)

MAX_OUTPUT_BYTES = (
    2 * MAX_SIZE * MAX_SIZE * ELEMENT_BYTES
)



@dataclass(frozen=True)
class ProtocolLayout:
    input_count: int
    input_elements: int
    output_elements: int

    @property
    def input_bytes(self):
        return self.input_elements * ELEMENT_BYTES

    @property
    def output_bytes(self):
        return self.output_elements * ELEMENT_BYTES

    @property
    def request_bytes(self):
        return (
            DIMENSION_BYTES
            + self.input_count * self.input_bytes
        )

    @property
    def response_bytes(self):
        return (
            self.output_bytes
            + self.input_count * self.input_bytes
        )


def protocol_layout(workload, n):
    """Calculate wire sizes without authorizing execution."""
    validate_size(n)

    if workload.input_count not in (1, 2):
        raise ValueError("Unsupported protocol input count")

    if workload.output_rank not in (0, 2):
        raise ValueError("Unsupported protocol output rank")

    return ProtocolLayout(
        input_count=workload.input_count,
        input_elements=n * n,
        output_elements=workload.output_elements(n),
    )


def transpose_layout(n):
    workload = get_workload("transpose")
    workload.require_pipeline_support()

    layout = protocol_layout(workload, n)

    if (
        workload.name != "transpose"
        or layout.input_count != 1
        or workload.output_rank != 2
    ):
        raise ValueError("Transpose protocol contract mismatch")

    return layout


def encode_request(values, n):

    layout = transpose_layout(n)

    if len(values) != layout.input_elements:
        raise ValueError("Invalid input length")

    payload = (
        struct.pack("<I", n)
        + encode_values(values)
    )

    if len(payload) != layout.request_bytes:
        raise ValueError("Request layout mismatch")

    if len(payload) > MAX_INPUT_BYTES:
        raise ValueError("Input exceeds protocol limit")

    return payload


def decode_response(payload, n):

    layout = transpose_layout(n)

    matrix_bytes = layout.output_bytes

    expected_bytes = layout.response_bytes

    if expected_bytes > MAX_OUTPUT_BYTES:
        raise ValueError("Output exceeds protocol limit")

    if len(payload) != expected_bytes:
        raise ValueError(
            f"Invalid response length: "
            f"expected {expected_bytes}, "
            f"received {len(payload)}"
        )

    return {
        "output": payload[:matrix_bytes],
        "input_after": payload[matrix_bytes:],
    }


def verify_response(values, payload, n):

    response = decode_response(payload, n)

    correctness = get_oracle("transpose").compare_output(
        values,
        response["output"],
        n,
    )

    input_after = decode_values(
        response["input_after"],
        transpose_layout(n).input_elements,
    )

    input_unchanged = input_after == values

    return {
        "passed": (
            correctness["passed"]
            and input_unchanged
        ),
        "output_correct": correctness["passed"],
        "input_unchanged": input_unchanged,
        "elements_checked":
            correctness["elements_checked"],
        "mismatches":
            correctness["mismatches"],
        "first_mismatch":
            correctness["first_mismatch"],
    }
