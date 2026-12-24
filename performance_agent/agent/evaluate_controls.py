import csv
import hashlib
import json
import subprocess
import shutil
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
from uuid import uuid4

from agent.acceptance import evaluate_candidate
from agent.workload import get_workload


ROOT = Path(__file__).resolve().parents[1]
WORKLOAD = get_workload("transpose")
SOURCE = WORKLOAD.source_dir
CANDIDATES = SOURCE / "candidates"

IMAGE = (
    "gcc@sha256:"
    "de5c5093e2ceb5c09901ed541ecab0660"
    "d1f01b7fd79587ad0294fa758a1690e"
)

PATTERNS = (
    "random", "zero", "identity",
    "negative", "asymmetric"
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def execute(source, harness, output):
    name = "transpose-" + uuid4().hex[:12]

    command = [
        "docker", "run", "--rm",
        "--name", name,
        "--pull", "never",
        "--platform", "linux/arm64",
        "--network", "none",
        "--read-only",
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
        "--memory", "1g",
        "--memory-swap", "1g",
        "--cpus", "1",
        "--pids-limit", "64",
        "--user", "65534:65534",
        "--ulimit", "core=0:0",
        "--ulimit", "fsize=67108864:67108864",
        "--tmpfs",
        "/tmp:rw,exec,nosuid,nodev,size=256m,mode=1777",
        "--mount",
        f"type=bind,source={source},target=/src,readonly",
        "--workdir", "/tmp",
        IMAGE,
        "timeout", "--kill-after=5s", "180s",
        "sh", "-c",
        'g++ -std=c++17 -O3 '
        '/src/baseline.cpp /src/candidate.cpp '
        '"/src/$1.cpp" -o /tmp/program '
        '|| exit 20; /tmp/program',
        "sh", harness,
    ]

    with (output / f"{harness}-stdout.txt").open("x") as stdout:
        with (output / f"{harness}-stderr.txt").open("x") as stderr:
            try:
                result = subprocess.run(
                    command,
                    stdout=stdout,
                    stderr=stderr,
                    timeout=210,
                )
                status = result.returncode
            except subprocess.TimeoutExpired:
                subprocess.run(
                    ["docker", "rm", "-f", name],
                    capture_output=True,
                    timeout=30,
                )
                status = 124

    (output / f"{harness}-exit.txt").write_text(
        str(status)
    )

    return status


def verify_correctness(path, status):
    if status not in (0, 1):
        raise RuntimeError(
            f"Correctness execution failed: {status}"
        )

    lines = path.read_text().splitlines()

    if not lines or lines[0] != "size,seed,pattern,status":
        raise ValueError("Missing correctness header")

    expected = set(product(
        WORKLOAD.correctness_sizes,
        WORKLOAD.seeds,
        PATTERNS,
    ))

    observed = set()
    passed = 0
    failed = 0

    for line in lines[1:-3]:
        n, seed, pattern, result = line.split(",")
        key = (int(n), int(seed), pattern)

        if key in observed:
            raise ValueError("Duplicate correctness case")

        if result not in ("PASS", "FAIL"):
            raise ValueError("Invalid correctness result")

        observed.add(key)
        passed += result == "PASS"
        failed += result == "FAIL"

    if observed != expected:
        raise ValueError("Incorrect test coverage")

    elements = sum(n * n for n, _, _ in expected)

    summary = [
        f"TOTAL_PASSED,{passed}",
        f"TOTAL_FAILED,{failed}",
        f"ELEMENTS_CHECKED,{elements}",
    ]

    if lines[-3:] != summary:
        raise ValueError("Incorrect correctness summary")

    if status != (0 if failed == 0 else 1):
        raise ValueError("Exit status mismatch")

    return {
        "passed": passed,
        "failed": failed,
        "elements_checked": elements,
    }


def read_timings(path):
    lines = path.read_text().splitlines()

    if lines[0] != "INITIAL_CORRECTNESS,PASS":
        raise ValueError("Initial correctness failed")

    if lines[-1] != "FINAL_CORRECTNESS,PASS":
        raise ValueError("Final correctness failed")

    rows = list(csv.DictReader(lines[1:-1]))

    if len(rows) != WORKLOAD.repeats:
        raise ValueError("Incorrect timing sample count")

    for i, row in enumerate(rows, start=1):
        if int(row["trial"]) != i:
            raise ValueError("Invalid trial number")

        if row["correct"] != "PASS":
            raise ValueError("Benchmark correctness failed")

    return (
        [float(row["baseline_s"]) for row in rows],
        [float(row["optimized_s"]) for row in rows],
    )


def evaluate(entry, run):
    name = entry["name"]
    candidate = CANDIDATES / entry["source"]

    if digest(candidate) != entry["sha256"]:
        raise ValueError("Candidate hash mismatch")

    output = run / name
    output.mkdir(exist_ok=False)

    snapshot = output / "source"
    snapshot.mkdir()

    for filename in (
        "baseline.cpp",
        "correctness.cpp",
        "benchmark.cpp",
    ):
        shutil.copyfile(
            SOURCE / filename,
            snapshot / filename,
        )

    shutil.copyfile(
        candidate,
        snapshot / "candidate.cpp",
    )

    hashes = {
        path.name: digest(path)
        for path in snapshot.glob("*.cpp")
    }

    if hashes["candidate.cpp"] != entry["sha256"]:
        raise ValueError("Snapshot hash mismatch")

    report = {
        "candidate": name,
        "tile": entry["tile"],
        "order": entry["order"],
        "origin": entry["origin"],
        "source_hashes": hashes,
        "compiler_image": IMAGE,
        "platform": "linux/arm64",
        "compiler_flags": "-std=c++17 -O3",
    }

    try:
        status = execute(
            snapshot, "correctness", output
        )

        correctness = verify_correctness(
            output / "correctness-stdout.txt",
            status,
        )

        report["correctness"] = correctness

        if correctness["failed"]:
            decision = evaluate_candidate(
                False, [], []
            )
        else:
            status = execute(
                snapshot, "benchmark", output
            )

            if status != 0:
                raise RuntimeError(
                    f"Benchmark failed: {status}"
                )

            baseline, optimized = read_timings(
                output / "benchmark-stdout.txt"
            )

            report["baseline_samples_s"] = baseline
            report["candidate_samples_s"] = optimized

            decision = evaluate_candidate(
                True,
                baseline,
                optimized,
                min_improvement=WORKLOAD.min_improvement,
            )

        report["decision"] = decision
        report["status"] = "completed"

    except Exception as exc:
        report["status"] = "error"
        report["error"] = str(exc)

    with (output / "report.json").open("x") as f:
        json.dump(report, f, indent=2)

    return report


def main():
    WORKLOAD.validate_files()

    manifest = json.loads(
        (CANDIDATES / "manifest.json").read_text()
    )

    expected_names = {
        f"tile{tile}-{order}"
        for tile in (8, 16, 32, 64)
        for order in ("ij", "ji")
    }

    if (
        len(manifest) != 8
        or {e["name"] for e in manifest} != expected_names
    ):
        raise ValueError("Invalid candidate manifest")

    for entry in manifest:
        if entry["source"] != entry["name"] + ".cpp":
            raise ValueError("Invalid candidate source")

        if entry["origin"] != "handwritten-template":
            raise ValueError("Unexpected candidate origin")

        if digest(CANDIDATES / entry["source"]) != entry["sha256"]:
            raise ValueError("Manifest hash mismatch")

    run_id = (
        "transpose-search-"
        + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        + "-"
        + uuid4().hex[:8]
    )

    run = ROOT / "runs" / run_id
    run.mkdir(exist_ok=False)

    print("RUN ID:", run_id, flush=True)

    results = []

    for entry in manifest:
        print(
            "\nEVALUATING:", entry["name"],
            flush=True,
        )

        result = evaluate(entry, run)
        results.append(result)

        decision = result.get("decision", {})
        timing = decision.get("timing") or {}

        print("Status:", result["status"])
        print("Correctness:", result.get("correctness"))
        print("Speedup:", timing.get("speedup"))
        print("Improvement %:", timing.get("improvement_pct"))
        print("Accepted:", decision.get("accepted"))
        print("Reason:", decision.get("reason"))
        print("Error:", result.get("error"), flush=True)

    eligible = [
        result for result in results
        if result.get("decision", {}).get("accepted")
    ]

    best = max(
        eligible,
        key=lambda result:
            result["decision"]["timing"]["speedup"],
        default=None,
    )

    summary = {
        "run_id": run_id,
        "workload": WORKLOAD.name,
        "evaluated": len(results),
        "completed": sum(
            r["status"] == "completed" for r in results
        ),
        "eligible": len(eligible),
        "provisional_winner": (
            best["candidate"] if best else None
        ),
        "selected": "baseline",
        "confirmation_required": best is not None,
        "results": results,
    }

    with (run / "search-report.json").open("x") as f:
        json.dump(summary, f, indent=2)

    print("\n===== SEARCH SUMMARY =====")
    print("Evaluated:", summary["evaluated"])
    print("Completed:", summary["completed"])
    print("Eligible:", summary["eligible"])
    print("Provisional winner:", summary["provisional_winner"])
    print("Selected:", summary["selected"])
    print("Confirmation required:", summary["confirmation_required"])
    print("REPORT:", run / "search-report.json")


if __name__ == "__main__":
    main()
