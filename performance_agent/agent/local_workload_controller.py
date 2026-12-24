
"""Common local optimization controller.

Existing workload evaluators remain responsible for
correctness, restricted execution and benchmarking.
"""

import json
import statistics
import time

from pathlib import Path

from agent import matmul_controller as mm
from agent import shared_kernel_evaluator as ev
from agent import stencil_reduction_backend as be

from agent.hybrid_optimizer import optimize_hybrid
from agent.winner_confirmation import confirm_winner

WORKLOADS = (
    "transpose",
    "matmul",
    "stencil",
    "reduction",
)

MODES = (
    "deterministic-only",
    "llm-only",
    "hybrid",
)

CONFIRMATION_SEEDS = (7, 21, 99)


def validate_request(workload, mode):

    if workload not in WORKLOADS:
        raise ValueError("Unsupported workload")

    if mode not in MODES:
        raise ValueError("Unsupported optimization mode")


def candidate_strategies(workload, mode):

    validate_request(workload, mode)

    if workload not in be.WORKLOADS:
        raise ValueError("Shared evaluator workload required")

    strategies = []

    if mode in ("deterministic-only", "hybrid"):

        strategies.extend(
            name
            for name in be.trusted_candidates(workload)
            if name != "baseline"
        )

    if mode in ("llm-only", "hybrid"):

        strategies.append("llm-reviewed")

    return tuple(strategies)


def review_arguments(strategy, candidate, sha):

    if strategy == "llm-reviewed":

        if candidate is None or sha is None:
            raise PermissionError(
                "Reviewed candidate and hash required"
            )

        return {
            "candidate_path": candidate,
            "approved_sha256": sha,
        }

    return {}


def rank_shared(records):

    eligible = [
        record for record in records
        if record["status"] == "awaiting_confirmation"
        and record["correctness"]["passed"] is True
        and record["benchmark"]["accepted"] is True
    ]

    return sorted(
        eligible,
        key=lambda record: (
            record["benchmark"]["candidate_median_ms"],
            -record["benchmark"]["paired_wins"],
            record["candidate_sha256"],
        ),
    )


def search_shared(
    workload,
    mode,
    output,
    reviewed_candidate=None,
    approved_sha256=None,
):

    strategies = candidate_strategies(workload, mode)

    if mode == "deterministic-only":

        if (
            reviewed_candidate is not None
            or approved_sha256 is not None
        ):
            raise ValueError(
                "Review arguments in deterministic mode"
            )

    sources = {}

    # Validate all source identities before execution.

    for strategy in strategies:

        kwargs = review_arguments(
            strategy,
            reviewed_candidate,
            approved_sha256,
        )

        sources[strategy] = ev.resolve_candidate(
            workload, strategy, **kwargs
        )

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)

    started = time.monotonic()

    report = {
        "workload": workload,
        "mode": mode,
        "mode_scope": "fixed-candidate-evaluation",
        "status": "started",
        "selected": "baseline",
        "confirmed": False,
        "live_llm_generation": False,
        "evaluations": [],
        "duplicates": [],
        "ranking": [],
    }

    seen = {
        ev.digest(
            ev.trusted_source(workload, "baseline")
        )
    }

    try:

        for strategy, source in sources.items():

            sha = ev.digest(source)

            if sha in seen:

                report["duplicates"].append({
                    "strategy": strategy,
                    "candidate_sha256": sha,
                })

                continue

            seen.add(sha)

            folder = output / strategy
            folder.mkdir()

            candidate = folder / "candidate.cpp"
            candidate.write_bytes(source)

            kwargs = review_arguments(
                strategy, candidate, sha
            )

            correctness = ev.evaluate_correctness(
                workload,
                strategy,
                folder / "correctness",
                **kwargs,
            )

            if correctness["candidate_sha256"] != sha:
                raise RuntimeError(
                    "Correctness source mismatch"
                )

            record = {
                "strategy": strategy,
                "candidate_path": str(candidate.resolve()),
                "candidate_sha256": sha,
                "correctness": correctness,
                "benchmark": None,
                "status": "rejected_correctness",
            }

            report["evaluations"].append(record)

            if correctness["passed"] is True:

                benchmark = ev.evaluate_performance(
                    workload,
                    strategy,
                    folder / "benchmark",
                    correctness,
                    **kwargs,
                )

                if benchmark["candidate_sha256"] != sha:
                    raise RuntimeError(
                        "Benchmark source mismatch"
                    )

                record["benchmark"] = benchmark

                record["status"] = (
                    "awaiting_confirmation"
                    if benchmark["accepted"]
                    else "rejected_performance"
                )

            if candidate.read_bytes() != source:
                raise RuntimeError(
                    "Candidate source changed"
                )

            print(
                workload,
                strategy,
                record["status"],
                flush=True,
            )

        ranked = rank_shared(report["evaluations"])

        report["ranking"] = [
            {
                "strategy": record["strategy"],
                "candidate_sha256":
                    record["candidate_sha256"],
                "speedup":
                    record["benchmark"]["speedup"],
            }
            for record in ranked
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


def confirm_shared(
    search_report,
    output,
    approved_sha256=None,
):

    workload = search_report["workload"]

    if workload not in be.WORKLOADS:
        raise ValueError("Unsupported workload")

    if (
        search_report["status"]
            != "awaiting_confirmation"
        or search_report["confirmed"] is not False
        or search_report["selected"] != "baseline"
    ):
        raise ValueError(
            "Search is not awaiting confirmation"
        )

    ranked = rank_shared(
        search_report["evaluations"]
    )

    if not ranked:
        raise ValueError("No eligible candidate")

    winner = ranked[0]

    strategy = winner["strategy"]
    sha = winner["candidate_sha256"]

    kwargs = review_arguments(
        strategy,
        winner["candidate_path"],
        approved_sha256,
    )

    source = ev.resolve_candidate(
        workload, strategy, **kwargs
    )

    if ev.digest(source) != sha:
        raise PermissionError("Winner hash mismatch")

    original = Path(winner["candidate_path"])

    if original.is_symlink():
        raise PermissionError("Winner symlink rejected")

    if original.read_bytes() != source:
        raise PermissionError("Winner source mismatch")

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)

    snapshot = output / "candidate.cpp"
    snapshot.write_bytes(source)

    kwargs = review_arguments(
        strategy, snapshot, approved_sha256
    )

    report = {
        "workload": workload,
        "mode": search_report["mode"],
        "candidate_sha256": sha,
        "provisional_winner": strategy,
        "selected": "baseline",
        "confirmed": False,
        "status": "started",
        "rounds": [],
    }

    try:

        for index, seed in enumerate(
            CONFIRMATION_SEEDS, 1
        ):

            folder = output / f"round-{index}"
            folder.mkdir()

            correctness = ev.evaluate_correctness(
                workload,
                strategy,
                folder / "correctness",
                **kwargs,
            )

            if correctness["candidate_sha256"] != sha:
                raise RuntimeError(
                    "Confirmation source mismatch"
                )

            if correctness["passed"] is not True:

                report["status"] = (
                    "rejected_correctness"
                )

                break

            benchmark = ev.evaluate_performance(
                workload,
                strategy,
                folder / "benchmark",
                correctness,
                seed=seed,
                **kwargs,
            )

            if benchmark["candidate_sha256"] != sha:
                raise RuntimeError(
                    "Benchmark source mismatch"
                )

            report["rounds"].append({
                "round": index,
                "seed": seed,
                "correctness_cases":
                    correctness["executed_cases"],
                "benchmark": benchmark,
            })

            print(
                workload,
                "confirmation", index,
                "| speedup:", benchmark["speedup"],
                "| accepted:", benchmark["accepted"],
                flush=True,
            )

            if benchmark["accepted"] is not True:

                report["status"] = (
                    "rejected_performance"
                )

                break

        if (
            len(report["rounds"]) == 3
            and all(
                item["benchmark"]["accepted"]
                for item in report["rounds"]
            )
        ):

            report["status"] = "confirmed"
            report["selected"] = strategy
            report["confirmed"] = True

            report["median_speedup"] = (
                statistics.median(
                    item["benchmark"]["speedup"]
                    for item in report["rounds"]
                )
            )

        if snapshot.read_bytes() != source:
            raise RuntimeError(
                "Winner snapshot changed"
            )

    except Exception as exc:

        report["status"] = "error"
        report["error"] = str(exc)
        report["selected"] = "baseline"
        report["confirmed"] = False

        report.pop("median_speedup", None)

    finally:

        (output / "confirmation-report.json").write_text(
            json.dumps(report, indent=2)
        )

    return report


def search(workload, mode, output, **kwargs):

    validate_request(workload, mode)

    if workload == "transpose":

        return optimize_hybrid(
            workload_name=workload,
            mode=mode,
            output_dir=output,
            **kwargs,
        )

    if workload == "matmul":

        return mm.search(
            output=output,
            mode=mode,
            **kwargs,
        )

    return search_shared(
        workload, mode, output, **kwargs
    )


def confirm(
    workload,
    search_report,
    output,
    **kwargs,
):

    if workload not in WORKLOADS:
        raise ValueError("Unsupported workload")

    if search_report.get("workload") != workload:
        raise ValueError("Search workload mismatch")

    if workload == "transpose":

        return confirm_winner(
            search_report,
            output,
            **kwargs,
        )

    if workload == "matmul":

        return mm.confirm(
            search_report,
            output,
            **kwargs,
        )

    return confirm_shared(
        search_report,
        output,
        **kwargs,
    )
