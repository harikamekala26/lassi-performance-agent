import json
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from uuid import uuid4

from agent.evaluate_controls import (
    ROOT,
    SOURCE,
    CANDIDATES,
    digest,
    evaluate,
)

SEARCH = (
    ROOT / "runs"
    / "transpose-search-20261206-145546-aa4ff6e2"
    / "search-report.json"
)

CONFIRMATION_ROUNDS = 3


def main():
    search = json.loads(SEARCH.read_text())

    winner = search["provisional_winner"]

    if not winner:
        raise ValueError("No eligible candidate")

    if not search["confirmation_required"]:
        raise ValueError("Confirmation not required")

    if search["completed"] != search["evaluated"]:
        raise ValueError("Incomplete search")

    original = next(
        result for result in search["results"]
        if result["candidate"] == winner
    )

    if not original["decision"]["accepted"]:
        raise ValueError("Winner was not eligible")

    manifest = json.loads(
        (CANDIDATES / "manifest.json").read_text()
    )

    entry = next(
        item for item in manifest
        if item["name"] == winner
    )

    expected_hashes = original["source_hashes"]

    assert entry["sha256"] == expected_hashes["candidate.cpp"]

    assert digest(
        CANDIDATES / entry["source"]
    ) == expected_hashes["candidate.cpp"]

    for filename in (
        "baseline.cpp",
        "correctness.cpp",
        "benchmark.cpp",
    ):
        if digest(SOURCE / filename) != expected_hashes[filename]:
            raise ValueError(
                f"Source changed since search: {filename}"
            )

    run_id = (
        "transpose-confirmation-"
        + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        + "-"
        + uuid4().hex[:8]
    )

    run = ROOT / "runs" / run_id
    run.mkdir(exist_ok=False)

    print("RUN ID:", run_id, flush=True)
    print("CANDIDATE:", winner, flush=True)

    results = []

    for round_id in range(1, CONFIRMATION_ROUNDS + 1):
        print(
            f"\n===== ROUND {round_id} =====",
            flush=True,
        )

        round_dir = run / f"round-{round_id}"
        round_dir.mkdir(exist_ok=False)

        result = evaluate(entry, round_dir)

        if result["source_hashes"] != expected_hashes:
            raise ValueError("Confirmation source mismatch")

        results.append(result)

        decision = result.get("decision", {})
        timing = decision.get("timing") or {}

        print("Status:", result["status"])
        print("Correctness:", result.get("correctness"))
        print("Speedup:", timing.get("speedup"))
        print("Improvement %:", timing.get("improvement_pct"))
        print("Paired wins:", timing.get("paired_wins"))
        print("Accepted:", decision.get("accepted"))
        print("Error:", result.get("error"), flush=True)

    accepted_rounds = sum(
        r.get("decision", {}).get("accepted", False)
        for r in results
    )

    confirmed = (
        accepted_rounds == CONFIRMATION_ROUNDS
    )

    speedups = [
        r["decision"]["timing"]["speedup"]
        for r in results
        if r.get("decision", {}).get("timing")
    ]

    summary = {
        "run_id": run_id,
        "search_report": str(SEARCH),
        "candidate": winner,
        "candidate_sha256": entry["sha256"],
        "confirmation_rounds": CONFIRMATION_ROUNDS,
        "accepted_rounds": accepted_rounds,
        "confirmed": confirmed,
        "selected": winner if confirmed else "baseline",
        "speedups": speedups,
        "median_round_speedup": (
            median(speedups) if speedups else None
        ),
        "minimum_round_speedup": (
            min(speedups) if speedups else None
        ),
        "maximum_round_speedup": (
            max(speedups) if speedups else None
        ),
        "results": results,
    }

    report = run / "confirmation-report.json"

    with report.open("x") as f:
        json.dump(summary, f, indent=2)

    print("\n===== CONFIRMATION SUMMARY =====")

    for key, value in summary.items():
        if key != "results":
            print(f"{key}: {value}")

    print("REPORT:", report)


if __name__ == "__main__":
    main()
