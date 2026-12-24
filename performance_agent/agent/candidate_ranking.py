from copy import deepcopy
from math import isfinite

from agent.workload import get_workload


def rank_candidates(reports):

    if not isinstance(reports, list):
        raise ValueError("Expected evaluation reports")

    eligible = []
    excluded = []
    seen = set()
    ranking_workload = None

    for report in reports:

        if not isinstance(report, dict):
            raise ValueError("Invalid evaluation report")

        if report.get("experiment") != (
            "unified-candidate-evaluation"
        ):
            raise ValueError("Unexpected report type")

        workload_name = report.get("workload")

        if not isinstance(workload_name, str):
            raise ValueError("Missing workload identity")

        if workload_name != "transpose":
            raise ValueError("Unsupported ranking workload")

        workload = get_workload(workload_name)
        workload.require_pipeline_support()

        if ranking_workload is None:
            ranking_workload = workload_name
        elif ranking_workload != workload_name:
            raise ValueError("Mixed workload ranking")

        digest = report["candidate_sha256"]

        if digest in seen:
            raise ValueError("Duplicate evaluation hash")

        seen.add(digest)

        if report.get("selected_for_deployment") != "baseline":
            raise ValueError("Unexpected deployment selection")

        registration = report.get("registration") or {}

        entry = {
            "candidate_id": registration.get("candidate_id"),
            "candidate_sha256": digest,
            "origin": registration.get("origin"),
            "status": report.get("status"),
        }

        if report.get("status") != "awaiting_confirmation":

            if report.get("accepted") is not False:
                raise ValueError("Inconsistent rejection")

            excluded.append(entry)
            continue

        if report.get("accepted") is not True:
            raise ValueError("Invalid acceptance")

        if report.get("confirmation_required") is not True:
            raise ValueError("Missing confirmation requirement")

        if registration.get("candidate_sha256") != digest:
            raise ValueError("Registration hash mismatch")

        if entry["origin"] not in ("deterministic", "llm"):
            raise ValueError("Invalid candidate origin")

        if not entry["candidate_id"]:
            raise ValueError("Missing candidate ID")

        preflight = report["preflight"]

        if preflight["passed"] is not True:
            raise ValueError("Preflight not passed")

        if preflight["candidate_sha256"] != digest:
            raise ValueError("Preflight hash mismatch")

        independent = report["independent_correctness"]

        if (
            independent["all_passed"] is not True
            or independent["passed"] != workload.expected_independent_cases
            or independent["completed_cases"] != workload.expected_independent_cases
            or independent["planned_cases"] != workload.expected_independent_cases
            or independent["failed"] != 0
            or independent["mismatches"] != 0
            or independent["elements_checked"] != workload.expected_independent_elements
        ):
            raise ValueError("Independent correctness not passed")

        extended = report["extended_evaluation"]

        if extended["candidate_sha256"] != digest:
            raise ValueError("Extended evaluation hash mismatch")

        if extended.get("contract_validated") is not True:
            raise ValueError("Evaluation contract not validated")

        correctness = extended["correctness"]

        if (
            correctness["passed"] != workload.expected_extended_cases
            or correctness["failed"] != 0
            or correctness["elements_checked"] != workload.expected_extended_elements
        ):
            raise ValueError("Extended correctness not passed")

        if (
            report.get("benchmark_executed") is not True
            or extended.get("benchmark_executed") is not True
        ):
            raise ValueError("Benchmark not executed")

        receipt = report["authorization"]

        if receipt["candidate_sha256"] != digest:
            raise ValueError("Authorization hash mismatch")

        for key in (
            "authorization_revoked",
            "permanent_allowlist_unchanged",
            "source_integrity_verified",
        ):
            if receipt.get(key) is not True:
                raise ValueError(
                    f"Authorization verification failed: {key}"
                )

        if receipt.get("execution_authorized") is not False:
            raise ValueError("Authorization remains active")

        decision = report["decision"]

        if decision != extended["decision"]:
            raise ValueError("Decision mismatch")

        if decision["accepted"] is not True:
            raise ValueError("Decision not accepted")

        timing = decision["timing"]

        for key in (
            "baseline_median_s",
            "candidate_median_s",
            "speedup",
            "improvement_pct",
            "win_rate",
        ):
            value = timing[key]

            if type(value) not in (int, float):
                raise ValueError("Invalid timing value")

            if not isfinite(value):
                raise ValueError("Nonfinite timing value")

        baseline = timing["baseline_median_s"]
        candidate = timing["candidate_median_s"]

        if baseline <= 0 or candidate <= 0:
            raise ValueError("Invalid median latency")

        expected_speedup = baseline / candidate
        expected_improvement = (1 - candidate / baseline) * 100

        if abs(timing["speedup"] - expected_speedup) > 1e-9:
            raise ValueError("Speedup mismatch")

        if abs(
            timing["improvement_pct"] - expected_improvement
        ) > 1e-9:
            raise ValueError("Improvement mismatch")

        wins = timing["paired_wins"]
        trials = timing["paired_trials"]

        if (
            type(wins) is not int
            or type(trials) is not int
            or trials != 10
            or not 0 <= wins <= trials
        ):
            raise ValueError("Invalid paired trials")

        if abs(timing["win_rate"] - wins / trials) > 1e-9:
            raise ValueError("Win rate mismatch")

        if (
            expected_improvement < 5.0
            or timing["win_rate"] < 0.8
            or timing["improvement_gate_passed"] is not True
            or timing["consistency_gate_passed"] is not True
        ):
            raise ValueError("Performance gates not passed")

        provisional = report["provisional_candidate"]

        if (
            provisional["candidate_sha256"] != digest
            or provisional["candidate_id"] != entry["candidate_id"]
            or provisional["origin"] != entry["origin"]
        ):
            raise ValueError("Provisional candidate mismatch")

        entry.update({
            "candidate_path": provisional["candidate_path"],
            "timing": deepcopy(timing),
            "measurement_origin": extended.get(
                "measurement_origin"
            ),
            "confirmation_required": True,
        })

        eligible.append(entry)

    eligible.sort(
        key=lambda item: (
            -item["timing"]["speedup"],
            -item["timing"]["win_rate"],
            item["candidate_sha256"],
        )
    )

    for index, entry in enumerate(eligible, start=1):
        entry["rank"] = index

    return {
        "evaluated_candidates": len(reports),
        "eligible_candidates": len(eligible),
        "excluded_candidates": len(excluded),
        "ranking": eligible,
        "excluded": excluded,
        "provisional_winner": (
            deepcopy(eligible[0]) if eligible else None
        ),
        "confirmation_required": bool(eligible),
        "confirmed": False,
        "selected_for_deployment": "baseline",
        "execution_authorized": False,
    }
