
import pytest

from agent.matmul_backend import (
    MatmulCase,
    generate_inputs,
    reference_matmul,
    compare_output,
    candidate_configs,
    render_candidate,
    validate_size,
)


@pytest.mark.parametrize(
    "n", [0, 1, 2, 7, 15, 16, 17, 31, 32, 33]
)
@pytest.mark.parametrize(
    "pattern",
    ["random", "zero", "identity", "negative", "asymmetric"]
)
def test_reference(n, pattern):

    case = MatmulCase(n, 42, pattern)

    a, b = generate_inputs(case)

    before_a = a[:]
    before_b = b[:]

    result = reference_matmul(a, b, n)

    assert len(result) == n*n

    assert a == before_a
    assert b == before_b

    if pattern == "zero":
        assert result == [0]*(n*n)

    if pattern == "identity":
        assert result == a

    expected = [
        sum(
            a[i*n+k]*b[k*n+j]
            for k in range(n)
        )
        for i in range(n)
        for j in range(n)
    ]

    assert result == expected


def test_known_matrix():

    assert reference_matmul(
        [1,2,3,4],
        [5,6,7,8],
        2,
    ) == [19,22,43,50]


def test_input_reproducibility():

    case = MatmulCase(17, 42, "random")

    assert generate_inputs(case) == generate_inputs(case)


def test_shape_rejection():

    with pytest.raises(ValueError):
        reference_matmul([1], [1], 2)


def test_overflow_domain_rejection():

    with pytest.raises(ValueError):
        reference_matmul([2**63], [1], 1)


def test_exact_match():

    assert compare_output([1,2], [1,2])["passed"]


def test_wrong_output():

    result = compare_output([1,2], [1,3])

    assert not result["passed"]
    assert result["first_mismatch"] == 1


def test_wrong_output_shape():

    assert not compare_output([1,2], [1])["passed"]


def test_non_integer_output():

    assert not compare_output([1], [1.0])["passed"]


@pytest.mark.parametrize("n", [-1, 2049, True, 1.5])
def test_invalid_size(n):

    with pytest.raises(ValueError):
        validate_size(n)


def test_candidate_configs():

    configs = candidate_configs()

    assert len(configs) == 4

    assert configs[0]["strategy"] == "loop_interchange"

    assert [
        c["tile_size"] for c in configs[1:]
    ] == [16,32,64]


@pytest.mark.parametrize("tile", [0, -1, 257, True])
def test_invalid_tile(tile):

    with pytest.raises(ValueError):
        render_candidate("loop_tiling", tile)


def test_duplicate_tiles():

    with pytest.raises(ValueError):
        candidate_configs((16,16))


def test_unknown_strategy():

    with pytest.raises(ValueError):
        render_candidate("unknown")


def test_unique_candidate_sources():

    sources = [
        render_candidate(**config)
        for config in candidate_configs()
    ]

    assert len(set(sources)) == 4


@pytest.mark.parametrize("tile", [16,32,64])
def test_tile_specialization(tile):

    source = render_candidate("loop_tiling", tile)

    assert f"constexpr int T = {tile};" in source

    assert "TILE_VALUE" not in source
