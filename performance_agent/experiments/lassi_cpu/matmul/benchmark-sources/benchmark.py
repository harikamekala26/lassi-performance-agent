import json
import time
import hashlib
import subprocess
from pathlib import Path

candidates = [
    "det-loop-interchange",
    "det-column-blocking",
    "det-cache-tiling",
]

programs = ["baseline"] + candidates

for name in programs:

    subprocess.run(
        [
            "g++",
            "-std=c++17",
            "-O3",
            "-fopenmp",
            "-ffp-contract=off",
            "-I/src",
            f"/src/{name}.cpp",
            "-o",
            f"/tmp/{name}",
        ],
        check=True,
        timeout=60,
    )

    print("COMPILED:", name, flush=True)

def measure(program, case):

    output = Path("/tmp/output.bin")

    output.unlink(missing_ok=True)

    start = time.perf_counter_ns()

    subprocess.run(
        [
            f"/tmp/{program}",
            f"/inputs/{case}/a.bin",
            f"/inputs/{case}/b.bin",
            str(output),
        ],
        check=True,
        timeout=15,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )

    elapsed = (
        time.perf_counter_ns() - start
    ) / 1e9

    assert output.is_file()
    assert not output.is_symlink()

    digest = hashlib.sha256(
        output.read_bytes()
    ).hexdigest()

    return elapsed, digest

results = []

for size in (256, 640):

    case = f"{size}x{size}x{size}-positive"

    for candidate in candidates:

        pairs = []
        warmups = []

        print(
            "\nBENCHMARK:",
            candidate,
            "| size:", size,
            flush=True,
        )

        for index in range(22):

            if index % 2 == 0:
                baseline_s, baseline_hash = measure(
                    "baseline", case
                )

                candidate_s, candidate_hash = measure(
                    candidate, case
                )
            else:
                candidate_s, candidate_hash = measure(
                    candidate, case
                )

                baseline_s, baseline_hash = measure(
                    "baseline", case
                )

            assert baseline_hash == candidate_hash, (
                candidate, case, index
            )

            record = {
                "pair": index,
                "baseline_s": baseline_s,
                "candidate_s": candidate_s,
                "output_sha256": candidate_hash,
            }

            if index < 2:
                warmups.append(record)
                continue

            pairs.append(record)

            print(
                f"PAIR {index - 1:02d}/20",
                f"| baseline={baseline_s * 1000:.3f} ms",
                f"| candidate={candidate_s * 1000:.3f} ms",
                flush=True,
            )

        results.append({
            "candidate": candidate,
            "size": size,
            "case": case,
            "warmups": warmups,
            "pairs": pairs,
        })

        Path(
            "/results/raw-benchmark.json"
        ).write_text(
            json.dumps(results, indent=2)
        )

print("\nBENCHMARK COMPLETE", flush=True)
