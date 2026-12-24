import json

from agent.workload import get_workload


SUPPORTED_PROMPT_WORKLOADS = frozenset({
    "transpose",
})


def build_optimization_prompt(
    workload_name,
    baseline_source,
    feedback=None,
    baseline_profile=None,
):
    workload = get_workload(workload_name)
    workload.require_pipeline_support()

    if workload_name not in SUPPORTED_PROMPT_WORKLOADS:
        raise ValueError("Unsupported prompt workload")

    if not baseline_source.strip():
        raise ValueError("Empty baseline source")

    constraints = {
        "workload": workload.name,
        "description": workload.description,
        "data_type": workload.data_type,
        "correctness_sizes": workload.correctness_sizes,
        "correctness_seeds": workload.seeds,
        "benchmark_size": workload.benchmark_size,
        "warmups": workload.warmups,
        "repeats": workload.repeats,
        "minimum_improvement_pct":
            workload.min_improvement * 100,
        "minimum_paired_win_rate_pct": 80,
        "platform": "linux/arm64",
        "compiler": "GCC 12.3.0",
        "compiler_flags": "-std=c++17 -O3",
        "threads": 1,
    }

    return f"""
You are optimizing a C++ computational kernel.

Your task is to propose one performance optimization
that preserves the original program's behavior.

WORKLOAD CONSTRAINTS:
{json.dumps(constraints, indent=2)}

BASELINE SOURCE:
{baseline_source}

BASELINE PROFILE:
{json.dumps(baseline_profile, indent=2)}

PREVIOUS OPTIMIZATION RESULTS:
{json.dumps(feedback, indent=2)}

REQUIREMENTS:
1. Preserve the original computation exactly.
2. Preserve input and output types and dimensions.
3. Preserve input data without modification.
4. Support all listed correctness sizes, including zero.
5. Handle dimensions that are not multiples of tile sizes.
6. Use single-threaded C++17.
7. Do not introduce external library dependencies.
8. Do not include a main function.
9. Rename the implementation function to optimized.
10. Return a complete compilable implementation.
11. Do not modify the benchmark or correctness harness.
12. Do not use file access, networking or subprocesses.
13. Use previous results to avoid repeating failed strategies.
14. Distinguish measured evidence from optimization hypotheses.
15. Do not claim a speedup before benchmarking.

Propose a meaningful optimization beyond the existing
baseline. If previous results are available, explain how
the new strategy differs from previous attempts.

Return exactly this format:

HYPOTHESIS:
Explain the proposed optimization and why it may improve
performance on the specified workload.

OPTIMIZED_CODE:
Provide the complete C++ implementation.
""".strip()
