# CPU Performance Agent

The goal is to add a performance optimization step after
LASSI has established that a program is correct.

The agent explores alternative implementations, checks their
outputs, measures execution time, and keeps the original
implementation when an improvement is not convincing.

## How it works

1. Start from a verified implementation.
2. Generate alternative implementations.
3. Reject invalid or incorrect candidates.
4. Compare execution times using paired measurements.
5. Require a measurable improvement before confirmation.

## Run the tests

From the LASSI repository root, using its Python environment:

```bash
PYTHONPATH="$PWD/performance_agent:$PWD" \
    .venv/bin/python -m pytest performance_agent/tests -q
```

## Reproduce the CPU experiments

The replay uses Docker, Python and GCC 12.3.0.
The gcc:12.3.0 Docker image must be available locally.

```bash
.venv/bin/python performance_agent/experiments/lassi_cpu/replay.py \
    --output "../lassi-cpu-replay-$(date +%Y%m%d-%H%M%S)"
```

The replay verifies source and input hashes before execution.
Only previously reviewed deterministic candidates are executed.
Results are written separately from the historical measurements.

## CPU replay results

| Optimization | 256 cubed | 640 cubed |
| --- | ---: | ---: |
| Loop interchange | 2.328x | 4.189x |
| Column blocking | 2.415x | 4.274x |
| Cache tiling | 2.439x | 5.107x |

Prefix sum did not produce a sufficiently consistent
improvement to justify replacing the baseline.

These measurements include program startup and binary I/O.
They are not isolated kernel execution times.

## LASSI integration

The integration modules are in lassi/core:

- performance_bridge.py: extracts the verified implementation.
- performance_adapter.py: connects the performance engine.
- performance_evaluation.py: checks correctness and timing.
- performance_execution.py: uses LASSI execution interfaces
  for candidate evaluation.

The standalone replay has been tested on Linux ARM64 through
Docker on an Apple Silicon Mac.

Native LASSI stage execution and accelerator evaluation are
still pending. The CPU replay does not regenerate LLM
candidates or repeat the independent numerical oracle tests.

The reported matrix multiplication improvements come from
deterministic transformations, not LLM-discovered candidates.

## Results

Historical measurements and replay results are under results/.
The benchmark source, fixtures and replay script are under
experiments/lassi_cpu/.

See REFERENCES.md for implementation provenance and related work.
