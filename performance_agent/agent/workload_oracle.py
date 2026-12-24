from dataclasses import dataclass
from types import MappingProxyType
from typing import Callable

from agent.workload import get_workload

from agent.transpose_oracle import (
    TestCase,
    generate_input,
    reference_transpose,
    compare_output,
)


@dataclass(frozen=True)
class OracleBackend:
    workload: str
    input_count: int
    output_rank: int
    generate_input: Callable
    reference_output: Callable
    compare_output: Callable


ORACLE_BACKENDS = MappingProxyType({
    "transpose": OracleBackend(
        workload="transpose",
        input_count=1,
        output_rank=2,
        generate_input=generate_input,
        reference_output=reference_transpose,
        compare_output=compare_output,
    ),
})


def resolve_oracle(workload):

    workload.require_pipeline_support()

    backend = ORACLE_BACKENDS.get(workload.name)

    if backend is None:
        raise ValueError(
            f"No oracle backend for {workload.name}"
        )

    if (
        backend.workload != workload.name
        or backend.input_count != workload.input_count
        or backend.output_rank != workload.output_rank
    ):
        raise ValueError("Oracle backend contract mismatch")

    return backend


def get_oracle(workload_name):

    workload = get_workload(workload_name)

    if workload.name != workload_name:
        raise ValueError("Oracle workload identity mismatch")

    return resolve_oracle(workload)
