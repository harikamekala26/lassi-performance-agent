import random
import struct

from dataclasses import dataclass
from itertools import product


PATTERNS = (
    "random",
    "zero",
    "identity",
    "negative",
    "asymmetric",
)

MAX_SIZE = 2048

INT64_MIN = -(2**63)
INT64_MAX = 2**63 - 1


@dataclass(frozen=True)
class TestCase:
    size: int
    seed: int
    pattern: str


def validate_size(n):

    if type(n) is not int:
        raise ValueError("Invalid matrix size")

    if not 0 <= n <= MAX_SIZE:
        raise ValueError("Matrix size out of range")


def generate_input(case):

    n = case.size

    validate_size(n)

    if case.pattern not in PATTERNS:
        raise ValueError("Unsupported input pattern")

    rng = random.Random(case.seed)

    count = n * n

    if case.pattern == "random":
        return [
            rng.randint(-100, 100)
            for _ in range(count)
        ]

    if case.pattern == "zero":
        return [0] * count

    if case.pattern == "identity":
        return [
            int(i == j)
            for i in range(n)
            for j in range(n)
        ]

    if case.pattern == "negative":
        return [
            rng.randint(-100, -1)
            for _ in range(count)
        ]

    return list(range(count))


def reference_transpose(values, n):

    validate_size(n)

    if len(values) != n * n:
        raise ValueError("Invalid input length")

    return [
        values[i * n + j]
        for j in range(n)
        for i in range(n)
    ]


def encode_values(values):

    for value in values:

        if type(value) is not int:
            raise ValueError("Invalid integer value")

        if not INT64_MIN <= value <= INT64_MAX:
            raise ValueError("Value outside int64 range")

    return struct.pack(
        f"<{len(values)}q",
        *values,
    )


def decode_values(payload, count):

    if type(count) is not int or count < 0:
        raise ValueError("Invalid element count")

    if count > MAX_SIZE * MAX_SIZE:
        raise ValueError("Element count exceeds limit")

    if len(payload) != count * 8:
        raise ValueError("Invalid output byte length")

    return list(
        struct.unpack(
            f"<{count}q",
            payload,
        )
    )


def compare_output(values, actual_payload, n):

    expected = reference_transpose(values, n)

    actual = decode_values(
        actual_payload,
        n * n,
    )

    mismatches = 0
    first_mismatch = None

    for index, (want, got) in enumerate(
        zip(expected, actual)
    ):

        if want != got:

            mismatches += 1

            if first_mismatch is None:

                first_mismatch = {
                    "index": index,
                    "row": index // n,
                    "column": index % n,
                    "expected": want,
                    "actual": got,
                }

    return {
        "passed": mismatches == 0,
        "elements_checked": n * n,
        "mismatches": mismatches,
        "first_mismatch": first_mismatch,
    }


def build_cases(sizes, seeds):

    cases = []

    for n, seed, pattern in product(
        sizes, seeds, PATTERNS
    ):

        validate_size(n)

        cases.append(
            TestCase(
                size=n,
                seed=seed,
                pattern=pattern,
            )
        )

    return cases
