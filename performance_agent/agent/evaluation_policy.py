from dataclasses import dataclass
from types import MappingProxyType

from agent.workload import get_workload


@dataclass(frozen=True)
class EvaluationPolicy:

    workload: str
    source_hashes: tuple
    control_hashes: frozenset

    def __post_init__(self):

        if not self.workload:
            raise ValueError("Missing policy workload")

        if not isinstance(self.source_hashes, tuple):
            raise ValueError("Source hashes must be immutable")

        if not isinstance(self.control_hashes, frozenset):
            raise ValueError("Control hashes must be immutable")

        if not self.control_hashes:
            raise ValueError("Missing trusted control hashes")

        for entry in self.source_hashes:
            if not isinstance(entry, tuple) or len(entry) != 2:
                raise ValueError("Invalid source hash entry")

        names = tuple(
            name for name, _ in self.source_hashes
        )

        if len(names) != len(set(names)):
            raise ValueError("Duplicate trusted source")

        if set(names) != {
            "baseline.cpp",
            "correctness.cpp",
            "benchmark.cpp",
        }:
            raise ValueError("Incomplete trusted source manifest")

        for digest in (
            tuple(value for _, value in self.source_hashes)
            + tuple(self.control_hashes)
        ):
            if (
                not isinstance(digest, str)
                or len(digest) != 64
                or any(
                    c not in "0123456789abcdef"
                    for c in digest
                )
            ):
                raise ValueError("Invalid trusted SHA256")

    def trusted_sources(self):

        return dict(self.source_hashes)


EVALUATION_POLICIES = MappingProxyType({

    "transpose": EvaluationPolicy(

        workload="transpose",

        source_hashes=(

            (
                "baseline.cpp",
                "3672086a5c84e238d460c1e946de9a060"
                "e01dbc854285c59cef85c6d6cded01d",
            ),

            (
                "correctness.cpp",
                "859ec46ff5490b6b5b2fbc60868bda9c8"
                "c79aa7c809e0fcd3bafce49164951f4",
            ),

            (
                "benchmark.cpp",
                "45df1e4dd93b1ae5db642b0e65166e87"
                "d410efc0be8e06babc23a728e916c940",
            ),

        ),

        control_hashes=frozenset({

            "ef8c919b64c24d4457c4a2c58b6905b323"
            "b0a8f6260b518d93f1f217afa2c03a",

            "f2ecf0317ec7cc7a8d19f918f2b19986"
            "e182e9c3ccd9c57f65f8fdfc845655ae",

        }),

    ),

})


def resolve_evaluation_policy(workload):

    workload.require_pipeline_support()

    policy = EVALUATION_POLICIES.get(workload.name)

    if policy is None:
        raise ValueError(
            f"No evaluation policy for {workload.name}"
        )

    if policy.workload != workload.name:
        raise ValueError("Evaluation policy identity mismatch")

    if (
        policy.trusted_sources()["baseline.cpp"]
        != workload.baseline_sha256
    ):
        raise ValueError("Evaluation baseline contract mismatch")

    return policy


def get_evaluation_policy(workload_name):

    workload = get_workload(workload_name)

    if workload.name != workload_name:
        raise ValueError("Evaluation workload identity mismatch")

    return resolve_evaluation_policy(workload)
