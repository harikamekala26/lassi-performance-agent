import json

from dataclasses import replace

import pytest

from agent.target_profile import (
    LOCAL_ARM64,
    get_target,
)


def test_default_target():

    target = get_target()

    assert target.architecture == "aarch64"
    assert target.platform == "linux/arm64"
    assert target.compiler == "GCC 12.3.0"


def test_portable_constraints():

    target = get_target()

    assert target.portable_cpp_only is True
    assert target.allow_intrinsics is False
    assert target.allow_inline_assembly is False


def test_compiler_flags():

    target = get_target()

    assert target.compiler_flags == (
        "-std=c++17",
        "-O3",
    )


def test_serialization():

    target = get_target()

    data = json.loads(
        json.dumps(target.to_dict())
    )

    assert data["architecture"] == "aarch64"

    assert data["compiler_flags"] == [
        "-std=c++17",
        "-O3",
    ]


def test_unknown_target():

    with pytest.raises(ValueError):
        get_target("unknown-target")


@pytest.mark.parametrize(
    "changes",
    [
        {"name": ""},
        {"architecture": "unknown"},
        {"platform": ""},
        {"compiler": ""},
        {"threads": 0},
        {"threads": 2},
        {"threads": True},
        {"compiler_flags": ()},
        {"compiler_flags": ["-std=c++17"]},
        {"compiler_flags": ("-O3",)},
        {"compiler_flags": ("-std=c++17", 123)},
        {"allow_intrinsics": True},
        {"allow_inline_assembly": True},
        {"portable_cpp_only": "true"},
        {"hardware_counters_available": 1},
    ],
)
def test_invalid_target(changes):

    with pytest.raises(ValueError):
        replace(LOCAL_ARM64, **changes)
