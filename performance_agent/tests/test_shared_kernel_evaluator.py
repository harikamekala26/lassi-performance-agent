
import pytest

from agent import shared_kernel_evaluator as ev
from agent import stencil_reduction_backend as be


@pytest.mark.parametrize("workload",be.WORKLOADS)
@pytest.mark.parametrize("n",[0,1,2,7,17,65])
@pytest.mark.parametrize("pattern",be.PATTERNS)
def test_protocol(workload,n,pattern):

    values = be.generate_input(
        be.KernelCase(workload,n,42,pattern)
    )

    expected = be.reference_output(
        workload,values,n
    )

    request = ev.encode_request(
        workload,values,n
    )

    assert len(request)==4+8*len(values)

    payload = ev.encode_values(
        expected+values
    )

    assert len(payload)==ev.response_size(
        workload,n
    )

    assert ev.verify_response(
        workload,values,n,payload
    )["passed"]


@pytest.mark.parametrize("workload",be.WORKLOADS)
def test_corrupt_output(workload):

    values = [1]*be.input_count(workload,7)

    expected = be.reference_output(
        workload,values,7
    )

    expected[0]+=1

    result = ev.verify_response(
        workload,values,7,
        ev.encode_values(expected+values)
    )

    assert not result["passed"]


@pytest.mark.parametrize("workload",be.WORKLOADS)
def test_input_mutation(workload):

    values = [1]*be.input_count(workload,7)

    expected = be.reference_output(
        workload,values,7
    )

    modified = list(values)
    modified[0]+=1

    result = ev.verify_response(
        workload,values,7,
        ev.encode_values(expected+modified)
    )

    assert not result["passed"]
    assert not result["input_unchanged"]


@pytest.mark.parametrize("workload",be.WORKLOADS)
def test_suite(workload):

    assert len(ev.default_cases(workload))==320


@pytest.mark.parametrize("workload",be.WORKLOADS)
def test_invalid_payload(workload):

    with pytest.raises(ValueError):

        ev.verify_response(
            workload,[1],1,b""
        )


@pytest.mark.parametrize("workload",be.WORKLOADS)
def test_incomplete_correctness(workload,tmp_path):

    with pytest.raises(PermissionError):

        ev.evaluate_performance(
            workload,"baseline",
            tmp_path/"benchmark",{}
        )


@pytest.mark.parametrize("workload",be.WORKLOADS)
def test_runner_generation(workload):

    assert b"int main()" in ev.runner_source(
        workload
    )

    assert b"baseline_kernel" in ev.runner_source(
        workload,benchmark=True
    )


def test_unknown_strategy():

    with pytest.raises(ValueError):
        ev.trusted_source("stencil","unknown")
