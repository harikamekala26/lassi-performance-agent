import hashlib

import pytest

from agent.static_preflight import (
    inspect_source,
    inspect_candidate,
)


VALID_SOURCE = """
#include <cstdint>
#include <vector>

using Matrix = std::vector<int64_t>;

void optimized(
    const Matrix& A,
    Matrix& B,
    int n
) {
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            B[j*n+i] = A[i*n+j];
        }
    }
}
"""


def categories(report):

    return {
        item["category"]
        for item in report["findings"]
    }


def test_portable_candidate():

    report = inspect_source(VALID_SOURCE)

    assert report["passed"] is True
    assert report["findings"] == []


def test_no_execution_authorization():

    report = inspect_source(VALID_SOURCE)

    assert report["execution_authorized"] is False
    assert report["compiled"] is False
    assert report["executed"] is False
    assert report["security_proof"] is False


@pytest.mark.parametrize(
    "header",
    [
        "immintrin.h",
        "xmmintrin.h",
        "emmintrin.h",
        "avx2intrin.h",
        "x86intrin.h",
    ],
)
def test_x86_headers(header):

    report = inspect_source(
        f"#include <{header}>\n" + VALID_SOURCE
    )

    assert report["passed"] is False

    assert "architecture_mismatch" in categories(
        report
    )


@pytest.mark.parametrize(
    "header",
    [
        "arm_neon.h",
        "arm_sve.h",
        "arm_acle.h",
    ],
)
def test_arm_intrinsics_prohibited(header):

    report = inspect_source(
        f"#include <{header}>\n" + VALID_SOURCE
    )

    assert report["passed"] is False

    assert "prohibited_intrinsics" in categories(
        report
    )


@pytest.mark.parametrize(
    "statement, category",
    [
        (
            "_mm256_loadu_si256(ptr);",
            "prohibited_intrinsics",
        ),
        (
            "__m256i x;",
            "prohibited_intrinsics",
        ),
        (
            "vld1q_s64(ptr);",
            "prohibited_intrinsics",
        ),
        (
            "__builtin_ia32_test();",
            "prohibited_intrinsics",
        ),
        (
            'asm("nop");',
            "prohibited_inline_assembly",
        ),
        (
            '__asm__("nop");',
            "prohibited_inline_assembly",
        ),
        (
            'system("test");',
            "prohibited_operation",
        ),
        (
            'fopen("test", "r");',
            "prohibited_operation",
        ),
        (
            "int main() { return 0; }",
            "prohibited_entrypoint",
        ),
        (
            "#pragma omp parallel for",
            "prohibited_parallelism",
        ),
        (
            '#pragma GCC target("avx2")',
            "prohibited_compiler_directive",
        ),
    ],
)
def test_prohibited_constructs(statement, category):

    report = inspect_source(
        VALID_SOURCE + "\n" + statement
    )

    assert report["passed"] is False
    assert category in categories(report)


@pytest.mark.parametrize(
    "header",
    [
        "<fstream>",
        "<thread>",
        "<cstdlib>",
        "<unistd.h>",
        '"local.h"',
    ],
)
def test_unsupported_headers(header):

    report = inspect_source(
        f"#include {header}\n" + VALID_SOURCE
    )

    assert report["passed"] is False

    assert "unsupported_header" in categories(
        report
    )


def test_comments_do_not_trigger_rejection():

    source = (
        "// _mm256_loadu_si256\n"
        "/* #include <immintrin.h> */\n"
        + VALID_SOURCE
    )

    assert inspect_source(source)["passed"] is True


def test_string_literal_not_treated_as_operation():

    source = VALID_SOURCE + (
        '\nconst char* note = "system(test)";'
    )

    assert inspect_source(source)["passed"] is True


def test_missing_entrypoint():

    report = inspect_source(
        "void unrelated() {}"
    )

    assert "missing_entrypoint" in categories(
        report
    )


def test_source_hash():

    report = inspect_source(VALID_SOURCE)

    assert report["candidate_sha256"] == (
        hashlib.sha256(
            VALID_SOURCE.encode()
        ).hexdigest()
    )


def test_candidate_file(tmp_path):

    candidate = tmp_path / "candidate.cpp"

    candidate.write_text(VALID_SOURCE)

    digest = hashlib.sha256(
        candidate.read_bytes()
    ).hexdigest()

    report = inspect_candidate(
        candidate,
        digest,
    )

    assert report["passed"] is True


def test_candidate_hash_mismatch(tmp_path):

    candidate = tmp_path / "candidate.cpp"

    candidate.write_text(VALID_SOURCE)

    with pytest.raises(
        ValueError,
        match="hash mismatch",
    ):

        inspect_candidate(
            candidate,
            "0" * 64,
        )


def test_candidate_symlink(tmp_path):

    original = tmp_path / "original.cpp"

    original.write_text(VALID_SOURCE)

    link = tmp_path / "candidate.cpp"

    link.symlink_to(original)

    with pytest.raises(
        ValueError,
        match="symlink",
    ):

        inspect_candidate(
            link,
            "0" * 64,
        )


@pytest.mark.parametrize(
    "source",
    ["", "   ", None, 123],
)
def test_invalid_source(source):

    with pytest.raises(ValueError):

        inspect_source(source)


def test_oversized_source():

    with pytest.raises(
        ValueError,
        match="source limit",
    ):

        inspect_source(
            "x" * (256 * 1024 + 1)
        )
