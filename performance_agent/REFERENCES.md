# Implementation Sources and References

## Code provenance

The performance agent is a custom research implementation
developed for this project with AI-assisted coding and
iterative testing.

No external research implementation is known to have been
copied into the agent. This statement is based on the
development history available for this repository, not a
formal third-party code similarity audit.

The original LASSI source, benchmark programs and binary I/O
harness come from the team's LASSI-DF repository.

Base revision: 465c8f8

The deterministic optimization candidates were developed for
these experiments using standard compiler optimization
techniques. The archived LLM candidates were generated using
the configured language model.

## Implementation mapping

| Component | Origin |
| --- | --- |
| Agent controller and candidate generation | Custom implementation |
| Compiler feedback and recovery | Custom implementation |
| Candidate ranking and acceptance | Custom implementation |
| Correctness evaluation | Custom checks and existing LASSI oracle interfaces |
| Loop unrolling | Standard compiler optimization |
| Loop interchange | Standard loop transformation |
| Column blocking and cache tiling | Standard locality optimizations |
| CPU reference workloads | Existing LASSI benchmark suite |
| Binary I/O harness | Existing LASSI implementation |
| Sandbox integration | Existing LASSI execution interfaces |
| CPU replay and experiment scripts | Custom implementation |
| LLM-generated candidates | Qwen2.5-Coder 7B |

## Research references

1. Massinissa Merouani, Islem Kara Bernou, and Riyadh Baghdadi.
   Agentic Auto-Scheduling: An Experimental Study of LLM-Guided
   Loop Optimization. PACT, 2025.
   https://arxiv.org/abs/2511.00592

   ComPilot provides a research reference for iterative
   optimization guided by compiler and performance feedback.

2. Alexander Shypula et al.
   Learning Performance-Improving Code Edits.
   https://arxiv.org/abs/2302.07867

   Related work on LLM-based program optimization and
   reliable performance evaluation.

3. Kazushige Goto and Robert A. van de Geijn.
   Anatomy of High-Performance Matrix Multiplication.
   ACM Transactions on Mathematical Software, 2008.
   https://doi.org/10.1145/1356052.1356053

   Background on cache locality and blocked matrix multiplication.

4. Binyuan Hui et al.
   Qwen2.5-Coder Technical Report, 2024.
   https://arxiv.org/abs/2409.12186

   Reference for the model used in the local LLM experiments.

These papers describe relevant methods and research directions.
They are not claims that their source implementations were
incorporated into this project.
