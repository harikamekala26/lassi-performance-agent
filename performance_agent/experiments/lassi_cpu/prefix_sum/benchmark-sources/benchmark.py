import subprocess
import time
import hashlib
import json
from pathlib import Path

names = [
    "baseline",
    "det-unroll-4",
    "det-unroll-8",
    "det-no-zero-init",
]

for name in names:
    subprocess.run([
        "g++", "-std=c++17", "-O3", "-fopenmp",
        "-I/src", f"/src/{name}.cpp",
        "-o", f"/tmp/{name}",
    ], check=True, timeout=60)

    print("COMPILED:", name, flush=True)

def measure(name, input_path):
    output = Path("/tmp/output.bin")

    if output.exists():
        output.unlink()

    start = time.perf_counter_ns()

    subprocess.run(
        [f"/tmp/{name}", str(input_path), str(output)],
        check=True,
        timeout=10,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )

    elapsed = (time.perf_counter_ns() - start) / 1e9

    if not output.is_file() or output.is_symlink():
        raise RuntimeError("Invalid benchmark output")

    if output.stat().st_size != input_path.stat().st_size:
        raise RuntimeError("Unexpected output size")

    digest = hashlib.sha256(output.read_bytes()).hexdigest()

    return elapsed, digest

results = []

for size in (65536, 1048576):

    input_path = Path(f"/inputs/{size}-random.bin")

    for candidate in names[1:]:

        pairs = []

        for index in range(22):

            order = (
                ["baseline", candidate]
                if index % 2 == 0
                else [candidate, "baseline"]
            )

            measurements = {
                name: measure(name, input_path)
                for name in order
            }

            baseline = measurements["baseline"]
            optimized = measurements[candidate]

            if baseline[1] != optimized[1]:
                raise RuntimeError("Benchmark output mismatch")

            if index >= 2:
                pairs.append({
                    "pair": index - 2,
                    "baseline_s": baseline[0],
                    "candidate_s": optimized[0],
                    "output_sha256": optimized[1],
                })

        results.append({
            "candidate": candidate,
            "size": size,
            "pairs": pairs,
        })

        print(
            "BENCHMARK COMPLETE:",
            candidate, size,
            flush=True,
        )

Path("/results/raw-benchmark.json").write_text(
    json.dumps(results, indent=2)
)
