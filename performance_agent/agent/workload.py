from dataclasses import dataclass
from pathlib import Path
from typing import Tuple


ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Workload:
    name: str
    description: str
    source_dir: Path
    data_type: str
    correctness_sizes: Tuple[int, ...]
    benchmark_size: int
    seeds: Tuple[int, ...] = (42, 7, 21, 99)
    warmups: int = 2
    repeats: int = 10
    min_improvement: float = 0.05
    output_rank: int = 2
    input_count: int = 1
    baseline_sha256: str = ""
    correctness_patterns: Tuple[str, ...] = ()
    optimization_strategies: Tuple[str, ...] = ()
    pipeline_supported: bool = False
    independent_cases: Tuple[Tuple[int, int, str], ...] = ()

    def __post_init__(self):
        if not self.name:
            raise ValueError("Missing workload name")

        if not self.correctness_sizes:
            raise ValueError("Missing correctness sizes")

        if any(n < 0 for n in self.correctness_sizes):
            raise ValueError("Negative correctness size")

        if self.benchmark_size <= 0:
            raise ValueError("Invalid benchmark size")

        if self.benchmark_size not in self.correctness_sizes:
            raise ValueError(
                "Benchmark size must be covered by correctness tests"
            )

        if not self.seeds:
            raise ValueError("Missing test seeds")

        if self.repeats < 5:
            raise ValueError("At least five timing samples required")

        if self.warmups < 0:
            raise ValueError("Invalid warmup count")

        if not 0 <= self.min_improvement < 1:
            raise ValueError("Invalid improvement threshold")

        if type(self.output_rank) is not int or self.output_rank not in (0, 2):
            raise ValueError("Invalid output rank")

        if type(self.input_count) is not int or self.input_count not in (1, 2):
            raise ValueError("Invalid input count")

        if type(self.pipeline_supported) is not bool:
            raise ValueError("Invalid pipeline support flag")

        if self.baseline_sha256:
            if (
                not isinstance(self.baseline_sha256, str)
                or len(self.baseline_sha256) != 64
                or any(
                    c not in "0123456789abcdef"
                    for c in self.baseline_sha256
                )
            ):
                raise ValueError("Invalid baseline SHA256")

        for values in (
            self.correctness_patterns,
            self.optimization_strategies,
        ):
            if not isinstance(values, tuple):
                raise ValueError("Expected immutable contract entries")

            if any(
                not isinstance(value, str) or not value.strip()
                for value in values
            ):
                raise ValueError("Invalid contract entry")

            if len(set(values)) != len(values):
                raise ValueError("Duplicate contract entry")

        if not isinstance(self.independent_cases, tuple):
            raise ValueError("Independent cases must be immutable")

        for case in self.independent_cases:
            if not isinstance(case, tuple) or len(case) != 3:
                raise ValueError("Invalid independent case")

            size, seed, pattern = case

            if type(size) is not int or size < 0:
                raise ValueError("Invalid independent dimension")

            if type(seed) is not int or seed < 0:
                raise ValueError("Invalid independent seed")

            if (
                not isinstance(pattern, str)
                or pattern not in self.correctness_patterns
            ):
                raise ValueError("Invalid independent pattern")

        if len(set(self.independent_cases)) != len(self.independent_cases):
            raise ValueError("Duplicate independent case")

        if self.pipeline_supported and not self.independent_cases:
            raise ValueError("Missing independent correctness cases")

        if self.pipeline_supported and not (
            self.baseline_sha256
            and self.correctness_patterns
            and self.optimization_strategies
        ):
            raise ValueError("Incomplete enabled workload contract")

    def output_elements(self, size):
        if type(size) is not int or size < 0:
            raise ValueError("Invalid output dimension")

        return size ** self.output_rank

    def require_pipeline_support(self):
        if not self.pipeline_supported:
            raise ValueError(
                f"Unsupported pipeline workload: {self.name}"
            )

    @property
    def expected_independent_cases(self):
        self.require_pipeline_support()

        return len(self.independent_cases)

    @property
    def expected_independent_elements(self):
        self.require_pipeline_support()

        return sum(
            self.output_elements(size)
            for size, _, _ in self.independent_cases
        )

    @property
    def expected_extended_cases(self):
        self.require_pipeline_support()

        return (
            len(self.correctness_sizes)
            * len(self.seeds)
            * len(self.correctness_patterns)
        )

    @property
    def expected_extended_elements(self):
        self.require_pipeline_support()

        return (
            sum(
                self.output_elements(size)
                for size in self.correctness_sizes
            )
            * len(self.seeds)
            * len(self.correctness_patterns)
        )

    @property
    def baseline(self):
        return self.source_dir / "baseline.cpp"

    @property
    def correctness(self):
        return self.source_dir / "correctness.cpp"

    @property
    def benchmark(self):
        return self.source_dir / "benchmark.cpp"

    def validate_files(self):
        missing = [
            str(path)
            for path in (
                self.baseline,
                self.correctness,
                self.benchmark,
            )
            if not path.is_file()
        ]

        if missing:
            raise FileNotFoundError(
                "Missing workload files: " + ", ".join(missing)
            )


WORKLOADS = {
    "matmul": Workload(
        name="matmul",
        description="Dense integer matrix multiplication",
        source_dir=ROOT / "workloads" / "matmul",
        data_type="int64_t",
        correctness_sizes=(
            0, 1, 2, 3, 7, 16, 31, 64, 127, 128, 256, 512
        ),
        benchmark_size=512,
        input_count=2,
    ),
    "transpose": Workload(
        name="transpose",
        description="Row-major matrix transpose",
        source_dir=ROOT / "workloads" / "transpose",
        data_type="int64_t",
        correctness_sizes=(
            0, 1, 2, 3, 7, 16, 31, 64, 127, 256, 512, 2048
        ),
        benchmark_size=2048,
        baseline_sha256=(
            "3672086a5c84e238d460c1e946de9a060"
            "e01dbc854285c59cef85c6d6cded01d"
        ),
        correctness_patterns=(
            "random",
            "zero",
            "identity",
            "negative",
            "asymmetric",
        ),
        optimization_strategies=(
            "loop_interchange",
            "loop_tiling",
            "tiled_loop_interchange",
        ),
        independent_cases=(
            (0, 42, "random"),
            (1, 42, "random"),
            (2, 42, "asymmetric"),
            (7, 7, "negative"),
            (8, 21, "random"),
            (9, 99, "asymmetric"),
            (31, 42, "random"),
            (32, 7, "identity"),
            (33, 21, "asymmetric"),
            (127, 99, "negative"),
            (256, 42, "zero"),
            (512, 7, "asymmetric"),
            (2048, 42, "asymmetric"),
        ),
        pipeline_supported=True,
    ),
    "stencil": Workload(
        name="stencil",
        description="Two-dimensional five-point stencil",
        source_dir=ROOT / "workloads" / "stencil",
        data_type="int64_t",
        correctness_sizes=(
            0, 1, 2, 3, 7, 16, 31, 64, 127, 256, 1024
        ),
        benchmark_size=1024,
    ),
    "reduction": Workload(
        name="reduction",
        description="Integer array summation",
        source_dir=ROOT / "workloads" / "reduction",
        data_type="int64_t",
        correctness_sizes=(
            0, 1, 2, 3, 7, 31, 127, 1024, 65536, 1048576
        ),
        benchmark_size=1048576,
        output_rank=0,
    ),
}


def get_workload(name: str) -> Workload:
    if name not in WORKLOADS:
        raise ValueError(f"Unknown workload: {name}")

    return WORKLOADS[name]
