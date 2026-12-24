import hashlib
import json
import time

from pathlib import Path

from agent.generation import GenerationResult
from agent.source_analyzer import analyze_source
from agent.static_preflight import inspect_source
from agent.target_profile import get_target
from agent.workload import get_workload


def render_transpose(configuration):

    if not isinstance(configuration, dict):
        raise ValueError("Invalid configuration")

    if configuration.get("origin") != "deterministic":
        raise ValueError("Invalid candidate origin")

    strategy = configuration.get("strategy")
    parameters = configuration.get("parameters")

    if not isinstance(parameters, dict):
        raise ValueError("Invalid parameters")

    order = parameters.get("loop_order")

    if order not in ("ij", "ji"):
        raise ValueError("Unsupported loop order")

    header = (
        "#include <algorithm>\n"
        "#include <cstdint>\n"
        "#include <vector>\n\n"
        "using Matrix = std::vector<int64_t>;\n\n"
        "void optimized(const Matrix& A, Matrix& B, int n) {\n"
    )

    if strategy == "loop_interchange":

        if order != "ji":
            raise ValueError("Invalid interchange order")

        if set(parameters) != {"loop_order"}:
            raise ValueError("Unexpected parameters")

        if configuration.get("id") != "interchange-ji":
            raise ValueError("Candidate ID mismatch")

        body = (
            "    for (int j = 0; j < n; ++j) {\n"
            "        for (int i = 0; i < n; ++i) {\n"
            "            B[j*n+i] = A[i*n+j];\n"
            "        }\n"
            "    }\n"
        )

    elif strategy in (
        "loop_tiling",
        "tiled_loop_interchange",
    ):

        if set(parameters) != {
            "tile_size",
            "loop_order",
        }:
            raise ValueError("Unexpected parameters")

        size = parameters.get("tile_size")

        if type(size) is not int or not 1 <= size <= 256:
            raise ValueError("Invalid tile size")

        expected_strategy = (
            "loop_tiling"
            if order == "ij"
            else "tiled_loop_interchange"
        )

        if strategy != expected_strategy:
            raise ValueError("Strategy and loop order mismatch")

        if configuration.get("id") != f"tile{size}-{order}":
            raise ValueError("Candidate ID mismatch")

        body = (
            f"    constexpr int tile = {size};\n"
            "    for (int ii = 0; ii < n; ii += tile) {\n"
            "        for (int jj = 0; jj < n; jj += tile) {\n"
            "            const int i_end = std::min(ii + tile, n);\n"
            "            const int j_end = std::min(jj + tile, n);\n"
        )

        if order == "ij":

            body += (
                "            for (int i = ii; i < i_end; ++i) {\n"
                "                for (int j = jj; j < j_end; ++j) {\n"
            )

        else:

            body += (
                "            for (int j = jj; j < j_end; ++j) {\n"
                "                for (int i = ii; i < i_end; ++i) {\n"
            )

        body += (
            "                    B[j*n+i] = A[i*n+j];\n"
            "                }\n"
            "            }\n"
            "        }\n"
            "    }\n"
        )

    else:

        raise ValueError("Unsupported transformation")

    return header + body + "}\n"


def generate_deterministic_candidate(
    workload_name,
    baseline_source,
    configuration,
    output_dir,
    target=None,
):

    start = time.perf_counter()

    if target is None:
        target = get_target()

    analysis = analyze_source(
        workload_name,
        baseline_source,
    )

    if analysis["status"] != "analyzed":
        raise ValueError("Unsupported baseline source")

    workload = get_workload(workload_name)
    workload.require_pipeline_support()

    renderer = DETERMINISTIC_RENDERERS.get(workload_name)

    if renderer is None:
        raise ValueError("Unsupported workload renderer")

    if not isinstance(configuration, dict):
        raise ValueError("Invalid configuration")

    if configuration.get("strategy") not in (
        workload.optimization_strategies
    ):
        raise ValueError("Strategy not enabled for workload")

    source = renderer(configuration)

    preflight = inspect_source(
        source,
        target=target,
    )

    if not preflight["passed"]:
        raise ValueError("Generated source failed preflight")

    digest = hashlib.sha256(
        source.encode("utf-8")
    ).hexdigest()

    assert digest == preflight["candidate_sha256"]

    output = Path(output_dir)

    output.mkdir(
        parents=True,
        exist_ok=False,
    )

    candidate = output / "candidate.cpp"

    with candidate.open("xb") as f:
        f.write(source.encode("utf-8"))

    strategy = configuration["strategy"]

    hypothesis = (
        f"Apply {strategy} using "
        f"{configuration['parameters']} "
        "to explore memory locality. "
        "Performance requires measurement."
    )

    elapsed = time.perf_counter() - start

    report = {
        "status": "generated",
        "workload": workload_name,
        "provider": "deterministic-template-v1",
        "candidate_origin": "deterministic",
        "configuration": configuration,
        "baseline_sha256": analysis["source_sha256"],
        "candidate_sha256": digest,
        "candidate_path": str(candidate),
        "hypothesis": hypothesis,
        "generation_seconds": elapsed,
        "target": target.to_dict(),
        "preflight": preflight,
        "compiled": False,
        "executed": False,
        "validated": False,
        "execution_authorized": False,
        "performance_measured": False,
    }

    with (output / "generation-report.json").open("x") as f:
        json.dump(report, f, indent=2)

    return GenerationResult(
        workload=workload_name,
        hypothesis=hypothesis,
        candidate_path=candidate,
        candidate_sha256=digest,
        generation_seconds=elapsed,
        provider="deterministic-template-v1",
        validated=False,
    )


DETERMINISTIC_RENDERERS = {
    "transpose": render_transpose,
}
