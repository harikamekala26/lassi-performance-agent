from agent.source_analyzer import analyze_source
from agent.target_profile import get_target
from agent.workload import get_workload


DEFAULT_TILE_SIZES = (8, 16, 32, 64)

SUPPORTED_MODES = (
    "llm-only",
    "deterministic-only",
    "hybrid",
)


def build_plan(
    workload_name,
    baseline_source,
    target=None,
    mode="hybrid",
    tile_sizes=DEFAULT_TILE_SIZES,
    max_llm_attempts=3,
):

    if target is None:
        target = get_target()

    if mode not in SUPPORTED_MODES:
        raise ValueError("Unsupported planning mode")

    if (
        type(max_llm_attempts) is not int
        or not 1 <= max_llm_attempts <= 10
    ):
        raise ValueError("Invalid LLM attempt budget")

    if not isinstance(tile_sizes, tuple):
        raise ValueError("Tile sizes must be a tuple")

    if not tile_sizes or len(tile_sizes) > 8:
        raise ValueError("Invalid tile search space")

    for size in tile_sizes:

        if type(size) is not int:
            raise ValueError("Invalid tile size")

        if not 1 <= size <= 256:
            raise ValueError("Tile size outside supported range")

    if len(set(tile_sizes)) != len(tile_sizes):
        raise ValueError("Duplicate tile sizes")

    analysis = analyze_source(
        workload_name,
        baseline_source,
    )

    plan = {
        "workload": workload_name,
        "mode": mode,
        "source_sha256": analysis["source_sha256"],
        "target": target.to_dict(),
        "source_analysis": analysis,
        "status": "planned",
        "deterministic_candidates": [],
        "llm_guidance": None,
        "llm_attempt_budget": 0,
        "selected_candidate": None,
        "performance_measured": False,
        "execution_authorized": False,
    }

    if analysis["status"] != "analyzed":

        plan["status"] = "unsupported_source"

        return plan

    workload = get_workload(workload_name)
    workload.require_pipeline_support()

    handler = CANDIDATE_PLANNERS.get(workload_name)

    if handler is None:
        plan["status"] = "unsupported_source"
        return plan

    if mode in ("deterministic-only", "hybrid"):

        plan["deterministic_candidates"] = handler(
            tile_sizes,
            workload.optimization_strategies,
        )

    if mode in ("llm-only", "hybrid"):

        plan["llm_attempt_budget"] = max_llm_attempts

        plan["llm_guidance"] = {
            "source_observations": (
                analysis["observations"]
            ),
            "optimization_hypotheses": (
                analysis["optimization_hypotheses"]
            ),
            "target_constraints": target.to_dict(),
            "requirements": [
                "Preserve exact workload semantics.",
                "Preserve input matrix contents.",
                "Handle empty and partial tiles.",
                "Include required standard headers.",
                "Respect all target constraints.",
                "Explain the proposed memory access changes.",
                "Avoid claiming unmeasured performance.",
                "Return a complete standalone function.",
            ],
            "hardware_counters_available": (
                target.hardware_counters_available
            ),
            "handwritten_results_disclosed": False,
        }

    plan["candidate_budget"] = {
        "deterministic": len(
            plan["deterministic_candidates"]
        ),
        "llm": plan["llm_attempt_budget"],
        "maximum_total": (
            len(plan["deterministic_candidates"])
            + plan["llm_attempt_budget"]
        ),
    }

    return plan


def plan_transpose(tile_sizes, allowed_strategies):

    candidates = [
        {
            "id": "interchange-ji",
            "origin": "deterministic",
            "strategy": "loop_interchange",
            "parameters": {
                "loop_order": "ji",
            },
            "requires_measurement": True,
        },
    ]

    for size in sorted(tile_sizes):

        for order in ("ij", "ji"):

            candidates.append({
                "id": f"tile{size}-{order}",
                "origin": "deterministic",
                "strategy": (
                    "loop_tiling"
                    if order == "ij"
                    else "tiled_loop_interchange"
                ),
                "parameters": {
                    "tile_size": size,
                    "loop_order": order,
                },
                "requires_measurement": True,
            })


    allowed = set(allowed_strategies)

    return [
        candidate
        for candidate in candidates
        if candidate["strategy"] in allowed
    ]


CANDIDATE_PLANNERS = {
    "transpose": plan_transpose,
}
