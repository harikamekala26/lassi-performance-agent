
from agent.cpp_fingerprint import (
    fingerprint,
    find_duplicate,
)


def test_formatting_duplicate():

    assert fingerprint(
        "int x = 1;"
    ) == fingerprint(
        "int   x=1 ;"
    )


def test_comments_ignored():

    assert fingerprint(
        "int x=1; // comment"
    ) == fingerprint(
        "int /* comment */ x=1;"
    )


def test_operator_change_detected():

    assert fingerprint(
        "x += 1;"
    ) != fingerprint(
        "x -= 1;"
    )


def test_constant_change_detected():

    assert fingerprint(
        "int x=8;"
    ) != fingerprint(
        "int x=16;"
    )


def test_string_content_preserved():

    assert fingerprint(
        'const char* s="a b";'
    ) != fingerprint(
        'const char* s="ab";'
    )


def test_duplicate_identification():

    assert find_duplicate(
        "int x = 1;",
        {"baseline": "int x=1;"}
    ) == "baseline"


def test_distinct_candidate():

    assert find_duplicate(
        "int x=2;",
        {"baseline": "int x=1;"}
    ) is None


def test_token_boundaries():

    assert fingerprint(
        "a + +b"
    ) != fingerprint(
        "a++b"
    )


def test_preprocessor_boundaries():

    assert fingerprint(
        "#define X 1\nint x=X;"
    ) != fingerprint(
        "#define X 1 int x=X;"
    )
