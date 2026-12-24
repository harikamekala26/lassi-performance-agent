import pytest

from agent.transpose_oracle import (
    TestCase as OracleCase,
    build_cases,
    generate_input,
    reference_transpose,
    encode_values,
    decode_values,
    compare_output,
)


def test_known_transpose():

    assert reference_transpose(
        [1, 2, 3, 4, 5, 6, 7, 8, 9],
        3,
    ) == [
        1, 4, 7,
        2, 5, 8,
        3, 6, 9,
    ]


def test_empty_matrix():

    assert reference_transpose([], 0) == []


def test_single_element():

    assert reference_transpose([-7], 1) == [-7]


def test_negative_size():

    with pytest.raises(ValueError):
        reference_transpose([], -1)


def test_invalid_input_length():

    with pytest.raises(ValueError):
        reference_transpose([1, 2], 2)


def test_binary_roundtrip():

    values = [
        0, 1, -1,
        -(2**63),
        2**63 - 1,
    ]

    assert decode_values(
        encode_values(values),
        len(values),
    ) == values


def test_invalid_output_length():

    with pytest.raises(ValueError):
        decode_values(b"abc", 1)


def test_out_of_range_integer():

    with pytest.raises(ValueError):
        encode_values([2**63])


def test_correct_output():

    result = compare_output(
        [1, 2, 3, 4],
        encode_values([1, 3, 2, 4]),
        2,
    )

    assert result["passed"] is True
    assert result["mismatches"] == 0
    assert result["elements_checked"] == 4
    assert result["first_mismatch"] is None


def test_incorrect_output():

    result = compare_output(
        [1, 2, 3, 4],
        encode_values([1, 2, 3, 4]),
        2,
    )

    assert result["passed"] is False
    assert result["mismatches"] == 2

    assert result["first_mismatch"] == {
        "index": 1,
        "row": 0,
        "column": 1,
        "expected": 3,
        "actual": 2,
    }


@pytest.mark.parametrize(
    "pattern",
    [
        "random",
        "zero",
        "identity",
        "negative",
        "asymmetric",
    ],
)
def test_input_patterns(pattern):

    case = OracleCase(
        size=7,
        seed=42,
        pattern=pattern,
    )

    values = generate_input(case)

    assert len(values) == 49

    assert values == generate_input(case)

    if pattern == "zero":
        assert all(v == 0 for v in values)

    elif pattern == "negative":
        assert all(v < 0 for v in values)

    elif pattern == "identity":
        assert sum(values) == 7

    elif pattern == "asymmetric":
        assert values == list(range(49))


def test_unsupported_pattern():

    with pytest.raises(ValueError):
        generate_input(
            OracleCase(2, 42, "unknown")
        )


def test_case_coverage():

    cases = build_cases(
        sizes=[
            0, 1, 2, 3, 7, 16,
            31, 64, 127, 256, 512, 2048,
        ],
        seeds=[42, 7, 21, 99],
    )

    assert len(cases) == 240
    assert len(set(cases)) == 240


def test_oversized_matrix():

    with pytest.raises(ValueError):
        reference_transpose([], 2049)


def test_extra_output_rejected():

    with pytest.raises(ValueError):
        compare_output(
            [1],
            encode_values([1, 2]),
            1,
        )
