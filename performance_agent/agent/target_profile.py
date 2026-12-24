from dataclasses import asdict, dataclass
from typing import Tuple


@dataclass(frozen=True)
class TargetProfile:

    name: str
    architecture: str
    platform: str
    compiler: str
    compiler_flags: Tuple[str, ...]
    threads: int = 1
    portable_cpp_only: bool = True
    allow_intrinsics: bool = False
    allow_inline_assembly: bool = False
    hardware_counters_available: bool = False

    def __post_init__(self):

        if not self.name.strip():
            raise ValueError("Missing target name")

        if self.architecture not in (
            "aarch64",
            "x86_64",
        ):
            raise ValueError("Unsupported architecture")

        if not self.platform.strip():
            raise ValueError("Missing platform")

        if not self.compiler.strip():
            raise ValueError("Missing compiler")

        if type(self.threads) is not int:
            raise ValueError("Invalid thread count")

        if self.threads != 1:
            raise ValueError(
                "Only single-threaded evaluation is supported"
            )

        if not isinstance(self.compiler_flags, tuple):
            raise ValueError(
                "Compiler flags must be a tuple"
            )

        if not self.compiler_flags:
            raise ValueError("Missing compiler flags")

        for flag in self.compiler_flags:

            if not isinstance(flag, str) or not flag.strip():
                raise ValueError("Invalid compiler flag")

        if "-std=c++17" not in self.compiler_flags:
            raise ValueError("C++17 is required")

        for name in (
            "portable_cpp_only",
            "allow_intrinsics",
            "allow_inline_assembly",
            "hardware_counters_available",
        ):

            if type(getattr(self, name)) is not bool:
                raise ValueError(
                    f"Invalid boolean field: {name}"
                )

        if self.portable_cpp_only:

            if self.allow_intrinsics:
                raise ValueError(
                    "Portable mode prohibits intrinsics"
                )

            if self.allow_inline_assembly:
                raise ValueError(
                    "Portable mode prohibits inline assembly"
                )

    def to_dict(self):

        result = asdict(self)

        result["compiler_flags"] = list(
            self.compiler_flags
        )

        return result


LOCAL_ARM64 = TargetProfile(
    name="local-arm64-docker",
    architecture="aarch64",
    platform="linux/arm64",
    compiler="GCC 12.3.0",
    compiler_flags=(
        "-std=c++17",
        "-O3",
    ),
)


TARGETS = {
    LOCAL_ARM64.name: LOCAL_ARM64,
}


def get_target(name="local-arm64-docker"):

    if name not in TARGETS:
        raise ValueError(
            f"Unknown target: {name}"
        )

    return TARGETS[name]
