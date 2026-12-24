import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tarfile
import tempfile


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]

sys.path.insert(0, str(REPO))

from lassi.core.performance_adapter import PerformanceEngine


def read_json(path):
    return json.loads(path.read_text())


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verify(data, expected, name):
    if digest(data) != expected:
        raise RuntimeError(f"Hash mismatch: {name}")


def stage_sources(workload, target, manifest):
    folder = HERE / workload

    candidates = {
        "prefix_sum": [
            "det-unroll-4",
            "det-unroll-8",
            "det-no-zero-init",
        ],
        "matmul": [
            "det-loop-interchange",
            "det-column-blocking",
            "det-cache-tiling",
        ],
    }[workload]

    baseline = (
        "prefix_sum.cpp"
        if workload == "prefix_sum"
        else "baseline.cpp"
    )

    files = {
        "baseline.cpp": folder / "source" / baseline,
        "lassi_io.h": folder / "source" / "lassi_io.h",
    }

    files.update({
        f"{name}.cpp": folder / "reviewed-sources" / f"{name}.cpp"
        for name in candidates
    })

    target.mkdir()

    for name in ["benchmark.py", *files]:
        path = folder / "benchmark-sources" / name
        data = path.read_bytes()

        verify(
            data,
            manifest[str(path.relative_to(HERE))],
            name,
        )

        if name in files and data != files[name].read_bytes():
            raise RuntimeError(f"Source review mismatch: {name}")

        (target / name).write_bytes(data)


def stage_inputs(workload, target, manifest):
    if workload == "prefix_sum":
        folder = "evaluation-inputs"
        names = [
            "65536-random.bin",
            "1048576-random.bin",
        ]
    else:
        folder = "inputs"
        names = [
            f"{size}x{size}x{size}-positive/{name}.bin"
            for size in (256, 640)
            for name in ("a", "b")
        ]

    target.mkdir()

    with tarfile.open(HERE / "fixtures.tar.gz", "r:gz") as archive:
        for name in names:
            key = f"{workload}/{folder}/{name}"
            member = archive.getmember(key)

            if not member.isfile():
                raise RuntimeError(f"Invalid fixture: {key}")

            data = archive.extractfile(member).read()
            verify(data, manifest[key], key)

            path = target / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)


def run_benchmark(image, source, inputs, output):
    output.mkdir()

    subprocess.run([
        "docker", "run", "--rm",
        "--pull=never",
        "--network=none",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--read-only",
        "--memory=2g",
        "--cpus=2",
        "--pids-limit=128",
        "--tmpfs", "/tmp:rw,exec,nosuid,nodev,size=1g",
        "--user", f"{os.getuid()}:{os.getgid()}",
        "-e", "HOME=/tmp",
        "-e", "OMP_NUM_THREADS=1",
        "-v", f"{source}:/src:ro",
        "-v", f"{inputs}:/inputs:ro",
        "-v", f"{output}:/results:rw",
        image,
        "python3", "/src/benchmark.py",
    ], check=True, timeout=900)


def summarize(workload, raw, engine):
    result_folder = {
        "prefix_sum": "lassi-prefix-sum",
        "matmul": "lassi-matmul",
    }[workload]

    historical = read_json(
        REPO / "performance_agent" / "results"
        / result_folder / "benchmark-results"
        / "raw-benchmark.json"
    )

    previous = {
        (record["candidate"], record["size"]): record
        for record in historical
    }

    summaries = []

    for record in raw:
        key = record["candidate"], record["size"]
        pairs = record["pairs"]

        old_hashes = {
            p["output_sha256"]
            for p in previous[key]["pairs"]
        }

        new_hashes = {
            p["output_sha256"]
            for p in pairs
        }

        if len(pairs) != 20 or new_hashes != old_hashes:
            raise RuntimeError(f"Output or measurement mismatch: {key}")

        baseline = [p["baseline_s"] for p in pairs]
        candidate = [p["candidate_s"] for p in pairs]

        decision = engine.evaluate(True, baseline, candidate)

        speedup = (
            statistics.median(baseline)
            / statistics.median(candidate)
        )

        result = {
            "candidate": key[0],
            "size": key[1],
            "pairs": len(pairs),
            "historical_output_match": True,
            "speedup": speedup,
            "decision": decision,
            "confirmed": False,
            "selected": "baseline",
        }

        summaries.append(result)

        print(
            f"{key[0]:24} {key[1]:8} "
            f"{speedup:.3f}x | "
            f"accepted={decision['accepted']}",
            flush=True,
        )

    return summaries


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    output = args.output.resolve()
    output.mkdir(exist_ok=False)

    source_manifest = {
        record["path"]: record["sha256"]
        for record in read_json(HERE / "source-manifest.json")
    }

    fixture_manifest = {
        record["path"]: record["sha256"]
        for record in read_json(HERE / "fixture-manifest.json")
    }

    image = json.loads(subprocess.check_output([
        "docker", "image", "inspect", "gcc:12.3.0"
    ]))[0]

    engine = PerformanceEngine()

    report = {
        "image": image["Id"],
        "architecture": image["Architecture"],
        "cpu_limit": 2,
        "workloads": {},
    }

    for workload in ("prefix_sum", "matmul"):
        print(f"\nRunning {workload}", flush=True)

        with tempfile.TemporaryDirectory(dir=output) as temp:
            temp = Path(temp)

            stage_sources(
                workload, temp / "source", source_manifest
            )

            stage_inputs(
                workload, temp / "inputs", fixture_manifest
            )

            result_dir = output / workload

            run_benchmark(
                image["Id"],
                temp / "source",
                temp / "inputs",
                result_dir,
            )

            raw = read_json(result_dir / "raw-benchmark.json")

            report["workloads"][workload] = summarize(
                workload, raw, engine
            )

        (output / "replay-summary.json").write_text(
            json.dumps(report, indent=2) + "\n"
        )

    print(f"\nResults: {output}")


if __name__ == "__main__":
    main()
