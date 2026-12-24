
import pytest

from agent import stencil_reduction_backend as be


@pytest.mark.parametrize(
    "workload", be.WORKLOADS
)
@pytest.mark.parametrize(
    "size",
    [0,1,2,3,7,8,9,15,16,17,31,32,33,63,64,65]
)
@pytest.mark.parametrize(
    "pattern", be.PATTERNS
)
def test_reference(workload, size, pattern):

    case = be.KernelCase(
        workload, size, 42, pattern
    )

    values = be.generate_input(case)
    original = list(values)

    output = be.reference_output(
        workload, values, size
    )

    assert len(values) == be.input_count(
        workload, size
    )

    assert len(output) == be.output_count(
        workload, size
    )

    assert values == original

    if workload == "reduction":

        assert output == [sum(values)]

    else:

        for i in range(size):

            for j in range(size):

                p = i*size+j

                if (
                    i in (0,size-1)
                    or j in (0,size-1)
                ):

                    assert output[p] == values[p]

                else:

                    expected = sum(
                        values[k]
                        for k in (
                            p,p-size,p+size,p-1,p+1
                        )
                    )

                    assert output[p] == expected


def test_known_stencil():

    values = list(range(9))

    assert be.reference_output(
        "stencil", values, 3
    ) == [0,1,2,3,20,5,6,7,8]


def test_empty_reduction():

    assert be.reference_output(
        "reduction", [], 0
    ) == [0]


@pytest.mark.parametrize(
    "workload", be.WORKLOADS
)
def test_candidates(workload):

    candidates = be.trusted_candidates(workload)

    assert len(candidates) == 4
    assert len(set(candidates.values())) == 4

    for source in candidates.values():

        assert 'extern "C"' in source
        assert f"void {workload}(" in source


@pytest.mark.parametrize(
    "size", [-1, True, 1.5, 2049]
)
def test_invalid_stencil_size(size):

    with pytest.raises(ValueError):
        be.validate_size("stencil", size)


@pytest.mark.parametrize(
    "size", [-1, True, 1.5, 1048577]
)
def test_invalid_reduction_size(size):

    with pytest.raises(ValueError):
        be.validate_size("reduction", size)


@pytest.mark.parametrize(
    "values", [[9], [True], [1.0], []]
)
def test_invalid_input(values):

    with pytest.raises(ValueError):

        be.reference_output(
            "reduction", values, 1
        )


@pytest.mark.parametrize(
    "actual",
    [[2], [], [1.0], [True], [1,2]]
)
def test_incorrect_output(actual):

    assert not be.compare_output(
        [1], actual
    )["passed"]


def test_correct_output():

    assert be.compare_output(
        [1,2,3], [1,2,3]
    )["passed"]


def test_invalid_strategy():

    with pytest.raises(ValueError):

        be.render_candidate(
            "stencil", "unknown"
        )
