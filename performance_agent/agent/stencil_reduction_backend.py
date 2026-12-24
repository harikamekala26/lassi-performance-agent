
"""Reference implementations and trusted kernel templates."""

import random

from dataclasses import dataclass


WORKLOADS = ("stencil", "reduction")

PATTERNS = (
    "random",
    "zero",
    "negative",
    "asymmetric",
    "constant",
)

STRATEGIES = {
    "stencil": (
        "baseline",
        "tiling",
        "unrolling",
        "combined",
    ),
    "reduction": (
        "baseline",
        "accumulators",
        "unrolling",
        "combined",
    ),
}

HEADER = """#include <algorithm>
#include <cstdint>
"""


@dataclass(frozen=True)
class KernelCase:

    workload: str
    size: int
    seed: int
    pattern: str


def validate_size(workload, n):

    if workload not in WORKLOADS:
        raise ValueError("Unknown workload")

    limit = (
        2048 if workload == "stencil"
        else 1048576
    )

    if type(n) is not int or not 0 <= n <= limit:
        raise ValueError("Invalid workload size")

    return n


def input_count(workload, n):

    validate_size(workload, n)

    return n*n if workload == "stencil" else n


def output_count(workload, n):

    validate_size(workload, n)

    return n*n if workload == "stencil" else 1


def generate_input(case):

    count = input_count(
        case.workload, case.size
    )

    if case.pattern not in PATTERNS:
        raise ValueError("Unknown input pattern")

    if type(case.seed) is not int:
        raise ValueError("Invalid seed")

    rng = random.Random(case.seed)

    if case.pattern == "random":

        return [
            rng.randint(-8, 8)
            for _ in range(count)
        ]

    if case.pattern == "zero":
        return [0] * count

    if case.pattern == "constant":
        return [3] * count

    if case.pattern == "negative":

        return [
            -1 - i % 7
            for i in range(count)
        ]

    return [
        (3*i + i//7) % 17 - 8
        for i in range(count)
    ]


def validate_input(workload, values, n):

    if len(values) != input_count(workload, n):
        raise ValueError("Input length mismatch")

    if any(
        type(v) is not int or abs(v) > 8
        for v in values
    ):
        raise ValueError("Invalid input value")


def reference_output(workload, values, n):

    validate_input(workload, values, n)

    if workload == "reduction":
        return [sum(values)]

    # Boundary convention: copy boundary cells.
    # Interior: center + north + south + west + east.

    output = list(values)

    for i in range(1, n-1):

        for j in range(1, n-1):

            index = i*n+j

            output[index] = (
                values[index]
                + values[index-n]
                + values[index+n]
                + values[index-1]
                + values[index+1]
            )

    return output


def compare_output(expected, actual):

    if len(expected) != len(actual):

        return {
            "passed": False,
            "elements_checked": 0,
            "reason": "shape_mismatch",
        }

    mismatches = [
        i for i, (a, b)
        in enumerate(zip(expected, actual))
        if type(b) is not int or a != b
    ]

    return {
        "passed": not mismatches,
        "elements_checked": len(expected),
        "mismatch_count": len(mismatches),
        "first_mismatch": (
            mismatches[0]
            if mismatches else None
        ),
    }


STENCIL_SIGNATURE = """
extern "C" void stencil(
    const int64_t* A,
    int64_t* B,
    int n
) {
    if (n <= 0) return;
    std::copy(A, A+n*n, B);
"""

STENCIL_CELL = """
    const int p = i*n+j;
    B[p] = A[p] + A[p-n] + A[p+n]
         + A[p-1] + A[p+1];
"""

STENCIL_UNROLL = """
    for (; j+3 < end; j+=4) {
        for (int u=0; u<4; ++u) {
            const int p=i*n+j+u;
            B[p]=A[p]+A[p-n]+A[p+n]
                +A[p-1]+A[p+1];
        }
    }

    for (; j<end; ++j) {
        const int p=i*n+j;
        B[p]=A[p]+A[p-n]+A[p+n]
            +A[p-1]+A[p+1];
    }
"""


def render_stencil(strategy):

    if strategy == "baseline":

        body = """
        for (int i=1; i<n-1; ++i) {
            for (int j=1; j<n-1; ++j) {
        """ + STENCIL_CELL + """
            }
        }
        """

    elif strategy == "tiling":

        body = """
        constexpr int T=32;

        for (int ii=1; ii<n-1; ii+=T) {
            for (int jj=1; jj<n-1; jj+=T) {
                for (
                    int i=ii;
                    i<std::min(ii+T,n-1);
                    ++i
                ) {
                    for (
                        int j=jj;
                        j<std::min(jj+T,n-1);
                        ++j
                    ) {
        """ + STENCIL_CELL + """
                    }
                }
            }
        }
        """

    elif strategy == "unrolling":

        body = """
        for (int i=1; i<n-1; ++i) {
            int j=1;
            const int end=n-1;
        """ + STENCIL_UNROLL + """
        }
        """

    elif strategy == "combined":

        body = """
        constexpr int T=32;

        for (int ii=1; ii<n-1; ii+=T) {
            for (int jj=1; jj<n-1; jj+=T) {
                for (
                    int i=ii;
                    i<std::min(ii+T,n-1);
                    ++i
                ) {
                    int j=jj;
                    const int end=
                        std::min(jj+T,n-1);
        """ + STENCIL_UNROLL + """
                }
            }
        }
        """

    else:

        raise ValueError("Unknown stencil strategy")

    return (
        HEADER
        + STENCIL_SIGNATURE
        + body
        + "\n}\n"
    )


REDUCTION_SIGNATURE = """
extern "C" void reduction(
    const int64_t* A,
    int64_t* B,
    int n
) {
"""


def render_reduction(strategy):

    if strategy == "baseline":

        body = """
        int64_t sum=0;

        for (int i=0; i<n; ++i)
            sum+=A[i];

        B[0]=sum;
        """

    elif strategy == "accumulators":

        body = """
        int64_t s0=0,s1=0,s2=0,s3=0;
        int i=0;

        for (; i+3<n; i+=4) {
            s0+=A[i];
            s1+=A[i+1];
            s2+=A[i+2];
            s3+=A[i+3];
        }

        int64_t sum=s0+s1+s2+s3;

        for (; i<n; ++i)
            sum+=A[i];

        B[0]=sum;
        """

    elif strategy == "unrolling":

        body = """
        int64_t sum=0;
        int i=0;

        for (; i+7<n; i+=8) {
            sum+=A[i]+A[i+1]+A[i+2]+A[i+3]
                +A[i+4]+A[i+5]+A[i+6]+A[i+7];
        }

        for (; i<n; ++i)
            sum+=A[i];

        B[0]=sum;
        """

    elif strategy == "combined":

        body = """
        int64_t s0=0,s1=0,s2=0,s3=0;
        int i=0;

        for (; i+7<n; i+=8) {
            s0+=A[i]+A[i+4];
            s1+=A[i+1]+A[i+5];
            s2+=A[i+2]+A[i+6];
            s3+=A[i+3]+A[i+7];
        }

        int64_t sum=s0+s1+s2+s3;

        for (; i<n; ++i)
            sum+=A[i];

        B[0]=sum;
        """

    else:

        raise ValueError("Unknown reduction strategy")

    return (
        HEADER
        + REDUCTION_SIGNATURE
        + body
        + "\n}\n"
    )


def render_candidate(workload, strategy):

    if workload not in WORKLOADS:
        raise ValueError("Unknown workload")

    if strategy not in STRATEGIES[workload]:
        raise ValueError("Unknown strategy")

    if workload == "stencil":
        return render_stencil(strategy)

    return render_reduction(strategy)


def trusted_candidates(workload):

    if workload not in WORKLOADS:
        raise ValueError("Unknown workload")

    return {
        strategy: render_candidate(
            workload, strategy
        )
        for strategy in STRATEGIES[workload]
    }
