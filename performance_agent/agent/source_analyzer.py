import hashlib

from agent.workload import get_workload


# Compatibility alias for existing consumers.
TRANSPOSE_BASELINE_SHA256 = get_workload(
    "transpose"
).baseline_sha256


def analyze_source(
    workload_name,
    source,
    dimension=None,
):

    workload = get_workload(workload_name)

    if not isinstance(source, str):
        raise ValueError("Source must be text")

    if not source.strip():
        raise ValueError("Empty source")

    if dimension is None:
        dimension = workload.benchmark_size

    if type(dimension) is not int or dimension < 0:
        raise ValueError("Invalid dimension")

    source_hash = hashlib.sha256(
        source.encode()
    ).hexdigest()

    result = {
        "workload": workload_name,
        "source_sha256": source_hash,
        "dimension": dimension,
        "analysis_origin": "static-source-analysis",
        "hardware_counters_available": False,
        "measured_performance": False,
        "status": "unsupported_source",
        "observations": [],
        "optimization_hypotheses": [],
    }

    if not workload.pipeline_supported:
        return result

    if source_hash != workload.baseline_sha256:
        return result

    handler = SOURCE_ANALYZERS.get(workload_name)

    if handler is None:
        return result

    result = handler(result, dimension)

    allowed = set(workload.optimization_strategies)

    result["optimization_hypotheses"] = [
        hypothesis
        for hypothesis in result["optimization_hypotheses"]
        if hypothesis["strategy"] in allowed
    ]

    return result


def analyze_transpose(result, dimension):

    element_bytes = 8

    result.update({

        "status": "analyzed",

        "analysis_method": (
            "verified-baseline-specific-analysis"
        ),

        "matrix_layout": "row-major",

        "element_size_bytes": element_bytes,

        "loop_order": ["i", "j"],

        "inner_loop_variable": "j",

        "input_access": "A[i*n+j]",

        "output_access": "B[j*n+i]",

        "input_read_stride_bytes": element_bytes,

        "output_write_stride_bytes": (
            dimension * element_bytes
        ),

        "matrix_bytes": (
            dimension * dimension * element_bytes
        ),

        "minimum_logical_data_bytes": (
            2 * dimension * dimension * element_bytes
        ),

        "observations": [
            "Input reads are contiguous in the inner loop.",
            "Output writes are strided in the inner loop.",
            "Each output element has a unique destination.",
            "Transpose iterations have no accumulation dependency.",
        ],

        "optimization_hypotheses": [
            {
                "strategy": "loop_interchange",
                "expected_effect": (
                    "Trade contiguous input reads for "
                    "contiguous output writes."
                ),
                "requires_measurement": True,
            },
            {
                "strategy": "loop_tiling",
                "expected_effect": (
                    "Improve locality by processing "
                    "smaller matrix regions."
                ),
                "requires_measurement": True,
            },
            {
                "strategy": "tiled_loop_interchange",
                "expected_effect": (
                    "Explore read and write locality "
                    "within bounded matrix tiles."
                ),
                "requires_measurement": True,
            },
        ],
    })

    return result


# Explicit implementation dispatch.
# Registry metadata alone cannot enable an analyzer.
SOURCE_ANALYZERS = {
    "transpose": analyze_transpose,
}
