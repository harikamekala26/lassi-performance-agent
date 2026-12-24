
"""Matrix multiplication candidate generation and reference oracle."""

from dataclasses import dataclass
import random


STRATEGIES = (
    "baseline",
    "loop_interchange",
    "loop_tiling",
)

PATTERNS = (
    "random",
    "zero",
    "identity",
    "negative",
    "asymmetric",
)


@dataclass(frozen=True)
class MatmulCase:
    size: int
    seed: int
    pattern: str


def validate_size(n):
    if type(n) is not int or not 0 <= n <= 2048:
        raise ValueError("Invalid matrix size")


def generate_inputs(case):
    n = case.size
    validate_size(n)

    if case.pattern not in PATTERNS:
        raise ValueError("Unsupported input pattern")

    rng = random.Random(case.seed)

    a = []
    b = []

    for i in range(n):
        for j in range(n):

            x = rng.randint(-8, 8)
            y = rng.randint(-8, 8)

            if case.pattern == "zero":
                x = 0

            elif case.pattern == "identity":
                y = int(i == j)

            elif case.pattern == "negative":
                x = -1 - (i+j) % 7
                y = -1 - (2*i+j) % 5

            elif case.pattern == "asymmetric":
                x = (3*i+j) % 17 - 8
                y = (i+5*j) % 13 - 6

            a.append(x)
            b.append(y)

    return a, b


def validate_inputs(a, b, n):
    validate_size(n)

    if len(a) != n*n or len(b) != n*n:
        raise ValueError("Matrix shape mismatch")

    for values in (a, b):
        if any(
            type(x) is not int or abs(x) > 8
            for x in values
        ):
            raise ValueError("Invalid matrix element")


def reference_matmul(a, b, n):
    validate_inputs(a, b, n)

    # Independent reference: row-column dot products.
    columns = [
        b[j::n]
        for j in range(n)
    ]

    result = []

    for i in range(n):
        row = a[i*n:(i+1)*n]

        for column in columns:
            result.append(
                sum(x*y for x, y in zip(row, column))
            )

    return result


def compare_output(expected, actual):
    if len(expected) != len(actual):
        return {
            "passed": False,
            "reason": "shape_mismatch",
            "elements_checked": 0,
        }

    mismatches = [
        i for i, (x, y) in enumerate(zip(expected, actual))
        if type(y) is not int or x != y
    ]

    return {
        "passed": not mismatches,
        "elements_checked": len(expected),
        "mismatch_count": len(mismatches),
        "first_mismatch": (
            mismatches[0] if mismatches else None
        ),
    }


def candidate_configs(tile_sizes=(16, 32, 64)):
    configs = [
        {
            "strategy": "loop_interchange",
            "tile_size": None,
        }
    ]

    for tile in tile_sizes:
        if type(tile) is not int or not 1 <= tile <= 256:
            raise ValueError("Invalid tile size")

        configs.append({
            "strategy": "loop_tiling",
            "tile_size": tile,
        })

    if len(set(tile_sizes)) != len(tile_sizes):
        raise ValueError("Duplicate tile size")

    return configs


def render_candidate(strategy, tile_size=None):

    if strategy not in STRATEGIES:
        raise ValueError("Unsupported matmul strategy")

    if strategy == "loop_tiling":
        if (
            type(tile_size) is not int
            or not 1 <= tile_size <= 256
        ):
            raise ValueError("Invalid tile size")

    elif tile_size is not None:
        raise ValueError("Unexpected tile size")

    header = """
#include <algorithm>
#include <cstdint>

extern "C" void matmul(
    const int64_t* A,
    const int64_t* B,
    int64_t* C,
    int n
) {
"""

    if strategy == "baseline":

        body = """
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < n; ++j) {
            int64_t sum = 0;
            for (int k = 0; k < n; ++k)
                sum += A[i*n+k] * B[k*n+j];
            C[i*n+j] = sum;
        }
"""

    elif strategy == "loop_interchange":

        body = """
    if (n == 0) return;
    std::fill(C, C+n*n, int64_t(0));

    for (int i = 0; i < n; ++i)
        for (int k = 0; k < n; ++k) {
            const int64_t a = A[i*n+k];

            for (int j = 0; j < n; ++j)
                C[i*n+j] += a * B[k*n+j];
        }
"""

    else:

        body = """
    if (n == 0) return;
    constexpr int T = TILE_VALUE;
    std::fill(C, C+n*n, int64_t(0));

    for (int ii = 0; ii < n; ii += T)
        for (int kk = 0; kk < n; kk += T)
            for (int jj = 0; jj < n; jj += T)
                for (int i = ii;
                     i < std::min(ii+T,n); ++i)
                    for (int k = kk;
                         k < std::min(kk+T,n); ++k) {
                        const int64_t a = A[i*n+k];

                        for (int j = jj;
                             j < std::min(jj+T,n); ++j)
                            C[i*n+j] += a * B[k*n+j];
                    }
""".replace("TILE_VALUE", str(tile_size))

    return header + body + "}\n"
