
"""Restricted matmul search and confirmation controller."""

import json
import math
import statistics
import time

from pathlib import Path

from agent import matmul_evaluator as ev
from agent.matmul_backend import render_candidate


MODES = (
    "deterministic-only",
    "llm-only",
    "hybrid",
)


def deterministic_candidates():

    return {
        "loop-interchange":
            render_candidate("loop_interchange"),
        "tile16":
            render_candidate("loop_tiling", 16),
        "tile32":
            render_candidate("loop_tiling", 32),
        "tile64":
            render_candidate("loop_tiling", 64),
    }


def validate_correctness(report, candidate_sha):

    expected = [
        (n, seed, pattern)
        for n in ev.SIZES
        for seed in ev.SEEDS
        for pattern in ev.PATTERNS
    ]

    records = report.get("records", [])

    observed = [
        (r["size"], r["seed"], r["pattern"])
        for r in records
    ]

    if (
        report.get("passed") is not True
        or report.get("candidate_sha256")
            != candidate_sha
        or report.get("expected_cases") != len(expected)
        or report.get("executed_cases") != len(expected)
        or observed != expected
    ):
        raise ValueError(
            "Incomplete or mismatched correctness report"
        )

    elements = 0

    for record in records:

        verdict = record["verdict"]
        count = record["size"] ** 2

        if (
            record["passed"] is not True
            or verdict["passed"] is not True
            or verdict["output_correct"] is not True
            or verdict["a_unchanged"] is not True
            or verdict["b_unchanged"] is not True
            or verdict["elements_checked"] != count
        ):
            raise ValueError("Invalid correctness verdict")

        elements += count

    if report["elements_checked"] != elements:
        raise ValueError("Incorrect element count")

    return True


def validate_benchmark(report, candidate_sha):

    if report["candidate_sha256"] != candidate_sha:
        raise ValueError("Candidate identity mismatch")

    if report["size"] != ev.BENCHMARK_SIZE:
        raise ValueError("Benchmark size mismatch")

    recomputed = ev.summarize_pairs(
        report["reference_samples_s"],
        report["candidate_samples_s"],
    )

    for key, value in recomputed.items():

        if isinstance(value, bool):

            if report[key] is not value:
                raise ValueError(
                    f"Invalid benchmark gate: {key}"
                )

        elif not math.isclose(
            report[key], value,
            rel_tol=1e-12,
            abs_tol=1e-12,
        ):
            raise ValueError(
                f"Invalid benchmark metric: {key}"
            )

    return recomputed


def rank_candidates(records):

    seen = set()
    eligible = []

    for record in records:

        sha = record["candidate_sha256"]

        if sha in seen:
            raise ValueError(
                "Duplicate evaluated candidate"
            )

        seen.add(sha)

        if record["status"] != "awaiting_confirmation":
            continue

        if record["accepted"] is not True:
            raise ValueError(
                "Inconsistent acceptance status"
            )

        validate_correctness(
            record["correctness"], sha
        )

        benchmark = validate_benchmark(
            record["benchmark"], sha
        )

        expected_reference = ev.digest(
            render_candidate("baseline").encode()
        )

        if (
            record["benchmark"]["reference_sha256"]
                != expected_reference
            or record["benchmark"]["reference_strategy"]
                != "baseline"
        ):
            raise ValueError(
                "Inconsistent ranking baseline"
            )

        if not benchmark["accepted"]:
            raise ValueError(
                "Candidate failed performance gates"
            )

        eligible.append(record)

    # All candidates use the same workload and reference.
    # Rank primarily by candidate latency to reduce
    # sensitivity to variation in baseline timings.
    return sorted(
        eligible,
        key=lambda r: (
            r["benchmark"]["candidate_median_ms"],
            -r["benchmark"]["paired_wins"],
            r["candidate_sha256"],
        ),
    )


def search(
    output,
    mode="deterministic-only",
    reviewed_candidate=None,
    approved_sha256=None,
):

    if mode not in MODES:
        raise ValueError("Unsupported search mode")

    if mode == "deterministic-only":
        if reviewed_candidate is not None:
            raise ValueError(
                "LLM candidate supplied in deterministic mode"
            )

    reviewed_data = None

    if mode in ("llm-only", "hybrid"):

        if reviewed_candidate is None:
            raise ValueError(
                "Reviewed LLM candidate required"
            )

        reviewed_data = ev.read_candidate(
            reviewed_candidate,
            approved_sha256,
        )

        if ev.digest(reviewed_data) != ev.REVIEWED_LLM_HASH:
            raise PermissionError(
                "Only reviewed LLM fixture is supported"
            )

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)

    started = time.monotonic()

    sources = {}

    if mode in ("deterministic-only", "hybrid"):

        sources.update({
            name: source.encode()
            for name, source
            in deterministic_candidates().items()
        })

    if reviewed_data is not None:
        sources["llm-reviewed"] = reviewed_data

    report = {
        "workload": "matmul",
        "mode": mode,
        "mode_scope": "fixed-candidate-evaluation",
        "status": "started",
        "evaluations": [],
        "duplicates": [],
        "ranking": [],
        "selected": "baseline",
        "confirmed": False,
        "live_llm_generation": False,
    }

    seen = set()

    try:

        for name, data in sources.items():

            sha = ev.digest(data)

            if sha in seen:

                report["duplicates"].append({
                    "name": name,
                    "candidate_sha256": sha,
                })

                continue

            seen.add(sha)

            folder = output / name
            folder.mkdir(exist_ok=False)

            candidate = folder / "candidate.cpp"
            candidate.write_bytes(data)

            result = ev.evaluate_candidate(
                candidate,
                folder / "evaluation",
                approved_sha256=approved_sha256,
            )

            result["name"] = name
            result["candidate_path"] = str(
                candidate.resolve()
            )

            if result["candidate_sha256"] != sha:
                raise RuntimeError(
                    "Evaluation identity mismatch"
                )

            if candidate.read_bytes() != data:
                raise RuntimeError(
                    "Candidate source changed"
                )

            report["evaluations"].append(result)

            print(
                name,
                "|", result["status"],
                "|",
                (
                    result["benchmark"]["speedup"]
                    if result.get("benchmark")
                    else None
                ),
                flush=True,
            )

            if result["status"] == "error":
                raise RuntimeError(
                    result.get("error", "Evaluation failed")
                )

        ranked = rank_candidates(
            report["evaluations"]
        )

        report["ranking"] = [
            {
                "name": r["name"],
                "candidate_sha256":
                    r["candidate_sha256"],
                "candidate_median_ms":
                    r["benchmark"]["candidate_median_ms"],
                "speedup":
                    r["benchmark"]["speedup"],
            }
            for r in ranked
        ]

        report["status"] = (
            "awaiting_confirmation"
            if ranked else "baseline_retained"
        )

    except Exception as exc:

        report["status"] = "error"
        report["error"] = str(exc)

    finally:

        report["wall_seconds"] = (
            time.monotonic() - started
        )

        (output / "search-report.json").write_text(
            json.dumps(report, indent=2)
        )

    return report


def confirm(
    search_report,
    output,
    approved_sha256=None,
):

    if (
        search_report.get("workload") != "matmul"
        or search_report.get("status")
            != "awaiting_confirmation"
        or search_report.get("confirmed") is not False
        or search_report.get("selected") != "baseline"
    ):
        raise ValueError(
            "Search is not awaiting confirmation"
        )

    ranked = rank_candidates(
        search_report["evaluations"]
    )

    if not ranked:
        raise ValueError("No eligible candidate")

    winner = ranked[0]

    sha = winner["candidate_sha256"]

    data = ev.read_candidate(
        winner["candidate_path"],
        approved_sha256,
    )

    if ev.digest(data) != sha:
        raise ValueError("Winner identity mismatch")

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)

    snapshot = output / "candidate.cpp"
    snapshot.write_bytes(data)

    report = {
        "workload": "matmul",
        "candidate_sha256": sha,
        "provisional_winner": winner["name"],
        "selected": "baseline",
        "confirmed": False,
        "status": "started",
        "rounds": [],
    }

    try:

        for index, seed in enumerate(
            (7, 21, 99), 1
        ):

            folder = output / f"round-{index}"
            folder.mkdir(exist_ok=False)

            # Fresh correctness evidence per round.
            correctness = ev.evaluate_correctness(
                snapshot,
                folder / "correctness",
                approved_sha256,
            )

            if not correctness["passed"]:

                report["status"] = (
                    "rejected_correctness"
                )
                break

            validate_correctness(
                correctness, sha
            )

            benchmark = ev.evaluate_performance(
                snapshot,
                folder / "benchmark",
                correctness,
                approved_sha256,
                reference_strategy="baseline",
                seed=seed,
            )

            metrics = validate_benchmark(
                benchmark, sha
            )

            report["rounds"].append({
                "round": index,
                "seed": seed,
                "correctness_cases":
                    correctness["executed_cases"],
                "benchmark": benchmark,
            })

            print(
                "Round", index,
                "| speedup:",
                round(metrics["speedup"], 4),
                "| accepted:",
                metrics["accepted"],
                flush=True,
            )

            if not metrics["accepted"]:

                report["status"] = (
                    "rejected_performance"
                )
                break

        if (
            len(report["rounds"]) == 3
            and all(
                r["benchmark"]["accepted"]
                for r in report["rounds"]
            )
        ):

            report["confirmed"] = True
            report["selected"] = winner["name"]
            report["status"] = "confirmed"

            report["median_speedup"] = (
                statistics.median(
                    r["benchmark"]["speedup"]
                    for r in report["rounds"]
                )
            )

        if snapshot.read_bytes() != data:
            raise RuntimeError(
                "Winner snapshot changed"
            )

    except Exception as exc:

        report["status"] = "error"
        report["error"] = str(exc)
        report["confirmed"] = False
        report["selected"] = "baseline"

    finally:

        (output / "confirmation-report.json").write_text(
            json.dumps(report, indent=2)
        )

    return report
