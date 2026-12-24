
"""Restricted evaluation for stencil and reduction."""

import hashlib
import json
import struct
import time

from pathlib import Path
from uuid import uuid4

from agent import stencil_reduction_backend as be
from agent.batched_correctness import build_batch_command
from agent.separate_compilation import build_separate_command
from agent.bounded_process import run_bounded
from agent.matmul_evaluator import summarize_pairs
from agent.local_docker import (
    DOCKER_PREFIX,
    verify_local_docker,
)

MAX_BYTES = 32 * 1024 * 1024

SIZES = (
    0,1,2,3,7,8,9,15,16,17,
    31,32,33,63,64,65,
)

SEEDS = (7,21,42,99)

BENCHMARK_SIZES = {
    "stencil": 1024,
    "reduction": 1048576,
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encode_values(values):
    return struct.pack(
        f"<{len(values)}q", *values
    )


def decode_values(payload, count):

    if len(payload) != count * 8:
        raise ValueError("Invalid payload length")

    return list(
        struct.unpack(f"<{count}q", payload)
    )


def encode_request(workload, values, n):

    be.validate_input(workload, values, n)

    return (
        struct.pack("<I", n)
        + encode_values(values)
    )


def response_size(workload, n):

    return 8 * (
        be.input_count(workload, n)
        + be.output_count(workload, n)
    )


def verify_response(workload, values, n, payload):

    if len(payload) != response_size(workload, n):
        raise ValueError("Response size mismatch")

    count = be.output_count(workload, n)

    output = decode_values(
        payload[:count*8], count
    )

    input_after = decode_values(
        payload[count*8:], len(values)
    )

    expected = be.reference_output(
        workload, values, n
    )

    correctness = be.compare_output(
        expected, output
    )

    unchanged = input_after == list(values)

    return {
        "passed": (
            correctness["passed"] and unchanged
        ),
        "output_correct": correctness["passed"],
        "input_unchanged": unchanged,
        "elements_checked":
            correctness["elements_checked"],
        "correctness": correctness,
    }


def default_cases(workload):

    return tuple(
        be.KernelCase(workload,n,seed,pattern)
        for n in SIZES
        for seed in SEEDS
        for pattern in be.PATTERNS
    )


def trusted_source(workload, strategy):

    return be.render_candidate(
        workload, strategy
    ).encode()


COMMON = r"""
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <vector>

extern "C" void kernel(
    const int64_t*, int64_t*, int
);

bool read_exact(void* ptr, size_t bytes) {
    if (bytes == 0) return true;
    return bool(std::cin.read(
        static_cast<char*>(ptr), bytes
    ));
}

bool write_exact(const void* ptr, size_t bytes) {
    if (bytes == 0) return true;
    return bool(std::cout.write(
        static_cast<const char*>(ptr), bytes
    ));
}
"""


def runner_source(workload, benchmark=False):

    if workload not in be.WORKLOADS:
        raise ValueError("Unknown workload")

    stencil = workload == "stencil"

    limit = 2048 if stencil else 1048576

    count = (
        "size_t(n)*n" if stencil else "size_t(n)"
    )

    out = "count" if stencil else "1"

    main = f"""
int main() {{
    uint32_t raw_n=0;

    if (!read_exact(&raw_n,4)) return 10;
    if (raw_n>{limit}) return 11;

    int n=static_cast<int>(raw_n);

    size_t count={count};
    size_t out_count={out};

    std::vector<int64_t> A(
        std::max<size_t>(count,1),0
    );

    if (!read_exact(
        A.data(),count*sizeof(int64_t)
    )) return 12;

    if (std::cin.peek()!=EOF) return 13;

    std::vector<int64_t> B(
        std::max<size_t>(out_count,1),-54321
    );
"""

    if not benchmark:

        return (
            COMMON + main + r"""
    kernel(A.data(),B.data(),n);

    if (!write_exact(
        B.data(),out_count*sizeof(int64_t)
    )) return 14;

    if (!write_exact(
        A.data(),count*sizeof(int64_t)
    )) return 15;

    std::cout.flush();
    return std::cout ? 0 : 16;
}
"""
        ).encode()

    reference = (
        r"""
    std::vector<int64_t> expected=A;

    for (int i=1;i<n-1;++i) {
        for (int j=1;j<n-1;++j) {
            int p=i*n+j;
            expected[p]=A[p]+A[p-n]+A[p+n]
                       +A[p-1]+A[p+1];
        }
    }
"""
        if stencil else
        r"""
    int64_t sum=0;

    for (size_t i=0;i<count;++i)
        sum+=A[i];

    std::vector<int64_t> expected{sum};
"""
    )

    return (
        COMMON
        + r"""
extern "C" void baseline_kernel(
    const int64_t*,int64_t*,int
);
"""
        + main
        + reference
        + r"""
    const auto original=A;

    auto measure = [&](bool baseline) {
        A=original;
        std::fill(B.begin(),B.end(),-54321);

        auto start=
            std::chrono::steady_clock::now();

        if (baseline)
            baseline_kernel(A.data(),B.data(),n);
        else
            kernel(A.data(),B.data(),n);

        auto stop=
            std::chrono::steady_clock::now();

        if (A!=original) return -1.0;

        for (size_t i=0;i<out_count;++i)
            if (B[i]!=expected[i]) return -1.0;

        return std::chrono::duration<double>(
            stop-start
        ).count();
    };

    std::cout<<std::setprecision(17);

    for (int i=-2;i<10;++i) {
        double b,c;

        if (i%2==0) {
            b=measure(true);
            c=measure(false);
        } else {
            c=measure(false);
            b=measure(true);
        }

        if (b<=0 || c<=0) return 40;

        if (i>=0)
            std::cout<<i<<","<<b<<","<<c<<"\n";
    }

    return 0;
}
"""
    ).encode()


def rename_kernel(source, workload, name):

    old = f"void {workload}(".encode()
    new = f"void {name}(".encode()

    if source.count(old) != 1:
        raise ValueError("Unexpected kernel signature")

    return source.replace(old,new,1)


def execute(output, files, command_builder,
            max_stdout, request=None):

    environment = verify_local_docker()

    output = Path(output)
    output.mkdir(parents=True,exist_ok=False)

    source = output / "source"
    source.mkdir()

    snapshots = {}

    for name,data in files.items():

        path = source / name
        path.parent.mkdir(
            parents=True,exist_ok=True
        )

        path.write_bytes(data)
        snapshots[path] = data

    request_path = None

    if request is not None:

        request_path = output / "request.bin"
        request_path.write_bytes(request)
        snapshots[request_path] = request

    container = (
        "shared-kernel-" + uuid4().hex[:16]
    )

    command = command_builder(source,container)

    started = time.monotonic()

    try:

        result = run_bounded(
            command,
            output / "stdout.bin",
            output / "stderr.txt",
            stdin_path=request_path,
            timeout=210,
            max_stdout_bytes=max_stdout,
            max_stderr_bytes=1048576,
        )

    finally:

        run_bounded(
            [*DOCKER_PREFIX,"rm","-f",container],
            output / "cleanup-out.txt",
            output / "cleanup-err.txt",
            timeout=30,
        )

        inspection = run_bounded(
            [
                *DOCKER_PREFIX,"ps","-a",
                "--format","{{.Names}}",
            ],
            output / "inspection-out.txt",
            output / "inspection-err.txt",
            timeout=15,
        )

        if (
            inspection.exit_code != 0
            or inspection.timed_out
            or inspection.output_limit_exceeded
            or container in (
                output / "inspection-out.txt"
            ).read_text().splitlines()
        ):
            raise RuntimeError(
                "Container cleanup not verified"
            )

    for path,data in snapshots.items():

        if path.read_bytes()!=data:
            raise RuntimeError(
                "Source integrity failure"
            )

    diagnostic = (
        output / "stderr.txt"
    ).read_text(errors="replace")

    if (
        result.exit_code != 0
        or result.timed_out
        or result.output_limit_exceeded
        or diagnostic.splitlines().count(
            "SHREC_COMPILE_SUCCEEDED"
        ) != 1
        or "SHREC_COMPILE_FAILED" in diagnostic
    ):
        raise RuntimeError(
            "Execution failed:\n"+diagnostic
        )

    payload = (
        output / "stdout.bin"
    ).read_bytes()

    report = {
        "status":"completed",
        "measurement_origin":
            "actual-docker-execution",
        "docker_environment":environment,
        "container_removed":True,
        "source_integrity_verified":True,
        "source_hashes":{
            str(path.relative_to(output)):
                digest(data)
            for path,data in snapshots.items()
        },
        "response_sha256":digest(payload),
        "wall_seconds":
            time.monotonic()-started,
    }

    (output / "execution-report.json").write_text(
        json.dumps(report,indent=2)
    )

    return payload


def evaluate_correctness(
    workload,strategy,output,
    *, candidate_path=None,
    approved_sha256=None,
):

    candidate = resolve_candidate(
        workload, strategy,
        candidate_path=candidate_path,
        approved_sha256=approved_sha256,
    )

    cases = default_cases(workload)

    files = {
        "candidate.cpp":rename_kernel(
            candidate,workload,"kernel"
        ),
        "runner.cpp":runner_source(workload),
    }

    inputs = []
    total_output = 0

    for index,case in enumerate(cases):

        values = be.generate_input(case)
        inputs.append(values)

        files[f"requests/{index:04d}.bin"] = (
            encode_request(
                workload,values,case.size
            )
        )

        total_output += response_size(
            workload,case.size
        )

    if (
        total_output>MAX_BYTES
        or sum(map(len,files.values()))>MAX_BYTES
    ):
        raise ValueError("Batch too large")

    # The shared command builder permits at most
    # 280 cases. Split the 320-case suite into
    # two bounded batches.
    output = Path(output)
    output.mkdir(parents=True,exist_ok=False)

    records = []

    for batch_index,start in enumerate(
        range(0,len(cases),160)
    ):

        subset = cases[start:start+160]

        batch_files = {
            "candidate.cpp":files["candidate.cpp"],
            "runner.cpp":files["runner.cpp"],
        }

        for local_index in range(len(subset)):

            batch_files[
                f"requests/{local_index:04d}.bin"
            ] = files[
                f"requests/{start+local_index:04d}.bin"
            ]

        expected_bytes = sum(
            response_size(workload,c.size)
            for c in subset
        )

        payload = execute(
            output / f"batch-{batch_index}",
            batch_files,
            lambda source,container:
                build_batch_command(
                    source,container,len(subset)
                ),
            expected_bytes,
        )

        if len(payload)!=expected_bytes:
            raise ValueError(
                "Incorrect batch response length"
            )

        offset = 0

        for local_index,case in enumerate(subset):

            length = response_size(
                workload,case.size
            )

            verdict = verify_response(
                workload,
                inputs[start+local_index],
                case.size,
                payload[offset:offset+length],
            )

            offset += length

            records.append({
                "size":case.size,
                "seed":case.seed,
                "pattern":case.pattern,
                "verdict":verdict,
                "passed":verdict["passed"],
            })

    report = {
        "workload":workload,
        "strategy":strategy,
        "candidate_sha256":digest(candidate),
        "expected_cases":len(cases),
        "executed_cases":len(records),
        "passed":(
            len(records)==len(cases)
            and all(r["passed"] for r in records)
        ),
        "elements_checked":sum(
            r["verdict"]["elements_checked"]
            for r in records
        ),
        "records":records,
    }

    (output / "correctness-report.json").write_text(
        json.dumps(report,indent=2)
    )

    return report


def evaluate_performance(
    workload,strategy,output,correctness,
    seed=42,reference_strategy="baseline",
    *, candidate_path=None,
    approved_sha256=None,
):

    candidate = resolve_candidate(
        workload, strategy,
        candidate_path=candidate_path,
        approved_sha256=approved_sha256,
    )

    expected_cases = [
        (c.size,c.seed,c.pattern)
        for c in default_cases(workload)
    ]

    records = correctness.get("records",[])

    if (
        correctness.get("passed") is not True
        or correctness.get("candidate_sha256")
            != digest(candidate)
        or correctness.get("workload")!=workload
        or correctness.get("strategy")!=strategy
        or [
            (r["size"],r["seed"],r["pattern"])
            for r in records
        ]!=expected_cases
        or not all(
            r["passed"] is True
            and r["verdict"]["output_correct"] is True
            and r["verdict"]["input_unchanged"] is True
            for r in records
        )
    ):
        raise PermissionError(
            "Complete correctness evidence required"
        )

    n = BENCHMARK_SIZES[workload]

    values = be.generate_input(
        be.KernelCase(workload,n,seed,"random")
    )

    reference = trusted_source(
        workload,reference_strategy
    )

    files = {
        "candidate.cpp":rename_kernel(
            candidate,workload,"kernel"
        ),
        "reference.cpp":rename_kernel(
            reference,workload,"baseline_kernel"
        ),
        "runner.cpp":runner_source(
            workload,benchmark=True
        ),
    }

    payload = execute(
        output,
        files,
        build_separate_command,
        16384,
        encode_request(workload,values,n),
    )

    rows = payload.decode().splitlines()

    if len(rows)!=10:
        raise ValueError("Invalid benchmark output")

    baseline_samples = []
    candidate_samples = []

    for index,row in enumerate(rows):

        fields = row.split(",")

        if len(fields)!=3 or int(fields[0])!=index:
            raise ValueError("Invalid trial record")

        baseline_samples.append(float(fields[1]))
        candidate_samples.append(float(fields[2]))

    report = summarize_pairs(
        baseline_samples,candidate_samples
    )

    report.update({
        "workload":workload,
        "strategy":strategy,
        "reference_strategy":reference_strategy,
        "candidate_sha256":digest(candidate),
        "reference_sha256":digest(reference),
        "size":n,
        "seed":seed,
        "reference_samples_s":baseline_samples,
        "candidate_samples_s":candidate_samples,
        "correctness_checks":24,
        "separate_compilation":True,
    })

    (
        Path(output)/"benchmark-report.json"
    ).write_text(json.dumps(report,indent=2))

    return report


def resolve_candidate(
    workload,
    strategy,
    *,
    candidate_path=None,
    approved_sha256=None,
):

    if strategy == "llm-reviewed":

        if candidate_path is None or approved_sha256 is None:
            raise PermissionError(
                "Reviewed path and hash required"
            )

        from agent.reviewed_kernel_source import (
            authorize_reviewed_source,
        )

        return authorize_reviewed_source(
            workload,
            candidate_path,
            approved_sha256,
        )

    if candidate_path is not None or approved_sha256 is not None:
        raise ValueError(
            "Review arguments supplied for deterministic source"
        )

    return trusted_source(workload, strategy)
