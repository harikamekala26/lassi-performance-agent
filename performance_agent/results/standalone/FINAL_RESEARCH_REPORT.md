# Hybrid Deterministic and LLM-Guided Performance Optimization Agent

**Author:** Harika Mekala

**Research group:** NSF SHREC, University of Florida

**Status:** Validated local research prototype

## 1. Research objective

Investigate whether combining deterministic optimization strategies with LLM-generated candidates and execution feedback can produce correct, measurable performance improvements without accepting weaker implementations.

## 2. Research hypothesis

A correctness-gated hybrid search can discover useful optimizations beyond designated deterministic references while retaining the reference when generated candidates are incorrect or insufficiently fast.

The current experiments provide evidence for this mechanism on selected workloads, but do not establish universal superiority over deterministic-only or LLM-only search.

## 3. Architecture

```text
Baseline workload
       |
Deterministic reference selection
       |
LLM candidate generation
       |
Lexical duplicate screening
       |
Exact-source review and approval
       |
Sandboxed compilation
       |
Independent correctness verification
       |
Direct paired performance comparison
       |
Three-round confirmation
       |
Select confirmed candidate or retain reference

Failure evidence -> bounded candidate recovery
Approval checkpoint -> isolated candidate resume
```

## 4. Experimental methodology

- Workloads: transpose, matrix multiplication, five-point stencil and reduction.
- Local CPU sandbox execution.
- Independent correctness oracles.
- Exact candidate source hashes.
- Paired timing comparisons.
- Minimum improvement and paired-win gates.
- Confirmation seeds: 7, 21 and 99.
- Reference fallback when acceptance fails.
- Persistent candidate approval and isolated execution directories.

## 5. Final integrated results

| Workload | Reference | Candidate speedup | Selected implementation | Correctness | Paired wins |
|---|---|---:|---|---:|---:|
| transpose | tile8-ji | 0.4058x | tile8-ji | 253/253 | 0/10 |
| matmul | loop_interchange | 1.5491x | llm-reviewed | 1120/1120 | 40/40 |
| stencil | baseline | 1.3096x | llm-reviewed | 1280/1280 | 40/40 |
| reduction | combined | 0.9982x | combined | 320/320 | 4/10 |

Confirmed candidates use median confirmation speedup. Rejected candidates use initial direct comparison speedup.

- Workloads validated: 4/4
- Confirmed LLM candidates: 2
- Correctness: 2973/2973
- Direct paired benchmark wins: 84/100
- Checkpoint reuse: 4/4
- Execution errors: 0
- Integrated run time: 51.70 seconds

## 6. Workload-level findings

### Transpose

The generated tiled implementation was correct but slower than the deterministic tile8-ji reference. The acceptance gate prevented a performance regression.

Measured direct speedup: 0.4058x.

Final selection: tile8-ji.

### Matmul

The LLM-generated implementation uses loop interchange and eight-way inner-loop unrolling with scalar remainder handling. It improved upon the designated deterministic loop-interchange reference.

Measured direct speedup: 1.5491x.

Final selection: llm-reviewed.

Confirmed latency reduction: 35.45%.

### Stencil

The reviewed implementation copies boundary cells instead of copying the entire matrix before recomputing interior cells. It reduced redundant memory operations and passed repeated performance confirmation.

Measured direct speedup: 1.3096x.

Final selection: llm-reviewed.

Confirmed latency reduction: 23.64%.

### Reduction

The reviewed multi-accumulator implementation did not materially improve upon the combined deterministic reference. The reference was retained.

Measured direct speedup: 0.9982x.

Final selection: combined.

## 7. Historical generation and recovery evidence

These experiments are reported separately from the integrated validation. Their counts must not be added together as independent samples without checking overlapping candidate identities.

### Four-workload generation

```json
{
  "attempts_started": 24,
  "completed_model_responses": 24,
  "distinct_candidates": 8,
  "duplicates": 16,
  "format_rejections": 0,
  "total_inference_seconds": 244.74574170700726
}
```

### Compiler validation

```json
{
  "candidates_processed": 8,
  "compiled": 6,
  "compilation_failures": 2,
  "infrastructure_errors": 0
}
```

### Compiler-feedback recovery

```json
{
  "model_calls_completed": 2,
  "distinct_recovery_candidates": 2,
  "duplicates": 0,
  "format_rejections": 0,
  "total_inference_seconds": 32.39921437599696
}
```

### Candidate evaluation

```json
{
  "candidates_processed": 6,
  "correctness_cases": 1880,
  "passed_correctness_cases": 1688,
  "elements_checked": 1300980,
  "paired_trials": 50,
  "paired_wins": 11,
  "confirmed_candidates": 0
}
```

## 8. Engineering contributions

- Deterministic and LLM-guided candidate search.
- Local model provider with identity verification.
- Lexical duplicate screening.
- Compiler diagnostic feedback.
- Correctness and performance feedback.
- Independent oracle execution.
- Direct deterministic-reference comparison.
- Multi-round winner confirmation.
- Unified four-workload evaluation dispatch.
- Exact-source authorization.
- Persistent candidate-level checkpoints.
- Deterministic fallback selection.
- Reproducible evidence manifests.

## 9. Implementation inventory

| Module | Lines |
|---|---:|
| `local_optimization_feedback.py` | 267 |
| `local_recovery_controller.py` | 313 |
| `local_ollama_provider.py` | 302 |
| `local_execution_adapter.py` | 211 |
| `local_workload_controller.py` | 530 |
| `local_matmul_adapter.py` | 241 |
| `local_transpose_adapter.py` | 144 |
| `local_transpose_comparison.py` | 274 |
| `local_unified_recovery.py` | 367 |
| `local_persistent_recovery.py` | 249 |
| `reviewed_kernel_source.py` | 56 |
| `cpp_fingerprint.py` | 65 |
| `matmul_evaluator.py` | 672 |
| `matmul_controller.py` | 513 |
| `shared_kernel_evaluator.py` | 734 |
| `stencil_reduction_backend.py` | 415 |

## 10. Research limitations

- All measured kernel performance is CPU-based, not Furiosa NPU performance.
- The integrated validation reuses previously generated and reviewed candidates.
- Historical generation, compiler recovery and integrated evaluation are separate experiments.
- The final integrated experiment is not a fresh randomized deterministic-only versus LLM-only versus hybrid comparison.
- Reference implementations were previously selected rather than freshly reranked.
- Some historical LLM candidates received human optimization guidance or targeted repair.
- Lexical duplicate detection does not establish semantic equivalence.
- Persistent recovery supports candidate-level resume, not full multi-attempt generation resume.
- Concurrent resume is not supported.
- Transpose LLM-only dispatch and general case-level correctness feedback remain unfinished.
- New stencil and reduction candidates remain subject to the existing reviewed-source restrictions.
- Approval records provide local integrity checks, not cryptographically authenticated credentials.
- Finite correctness testing is not a formal proof of semantic equivalence.
- Production integration into the shared LASSI repository has not been performed.

## 11. Conclusion

The integrated local prototype successfully evaluated all four workloads and confirmed LLM-generated improvements for matrix multiplication and stencil. It retained the deterministic implementations for transpose and reduction when the generated candidates did not meet the performance acceptance gates.

The results support the usefulness of combining LLM candidate generation with independent verification, direct performance measurements and deterministic fallback. A fresh controlled three-mode experiment is still needed to quantify the comparative benefit of hybrid search itself.

## 12. Future research

- Fresh matched-budget three-mode comparisons.
- Full multi-attempt recovery continuation.
- General scoped authorization across workloads.
- Richer transpose correctness feedback.
- Additional workload families and input sizes.
- Evaluation on target accelerator backends.
- Reviewed integration with the LASSI workflow.

## 13. Evidence provenance

Verified source reports: 16.

Protected existing files: 149.

No new model calls, kernel executions, Git operations or remote operations were performed during report generation.

### integrated_validation

- Source: `runs/final-integrated-validation-72a8a6f6102b/integration-report.json`
- SHA256: `966326d9ed890923c0e3f5a96c8d87021908182457fa1c231027656cecabf9e1`

### transpose_direct

- Source: `runs/live-transpose-isolated-comparison-d0c5b40e0469/validation-report.json`
- SHA256: `987e3b90acd3d6714f75c6cf9b81a048aa420784cc1bdf21a653b229cfc254f8`

### transpose_adapter

- Source: `runs/live-transpose-adapter-386af05dd1cc/validation-report.json`
- SHA256: `44db8274f02a9576f9fdde2a376871875137a83970cd25323351cd57c77a1467`

### matmul_adapter

- Source: `runs/live-matmul-adapter-corrected-1bd351805b32/validation-report.json`
- SHA256: `19ce7da940fd3c42595c735a1fb894736fce4aec29ead6ca59681aece1491801`

### four_workload_generation

- Source: `runs/unattended-four-workload-generation-ad9376e49db6/generation-summary.json`
- SHA256: `9d0db3c427efda46d89102ad569e4455f76caa769f7719151d9f75716c432e05`

### compiler_validation

- Source: `runs/four-workload-compiler-validation-1aaa83833690/compiler-report.json`
- SHA256: `bc139f3c5fcfca730a073d5bc72326776143558eb1653875b0f953deb8b402bb`

### compiler_recovery

- Source: `runs/four-workload-compiler-recovery-cde435866c88/recovery-report.json`
- SHA256: `f7e96facc25a79d40ee032a030c496544398b53c7bb8aa2a08619b500dedfdaa`

### candidate_evaluation

- Source: `runs/four-workload-candidate-evaluation-578da6215007/evaluation-report.json`
- SHA256: `ed994e6cae6939c604fb6dfa93a2d435e9d3142df002c100ef4cf36452b63dcb`

### live_recovery

- Source: `runs/live-recovery-controller-1a60acf29321/controller/recovery-controller-report.json`
- SHA256: `55b10bc9eb0f4306b4c0c574bd757a714c73c75d34c40f4b108f6f3a38c3a2a2`

### resumed_recovery

- Source: `runs/resumed-live-recovery-fc67cc2fceae/resume-report.json`
- SHA256: `c292f9a50e9eb076a0bbe6597aafdb529ec15082c96878e8450fc56f5f5befa6`

### controlled_research

- Source: `runs/consolidated-research-2d2912d3e2a5/research-summary.json`
- SHA256: `a08e81fc1c2c1b64b38b762284fcc566e896d5d0a946e9a5c3cbf8d5c9a9509d`

### matmul_hybrid

- Source: `runs/matmul-optimized-hybrid-29ec1e66d6bf/research-report.json`
- SHA256: `8f3835185f8a4ce9725297388574bbc15d513e9bdc910c62ca29b7dd85f6475f`

### matmul_direct

- Source: `runs/matmul-llm-evaluation-8e7b24df6f6f/research-report.json`
- SHA256: `1f334b019f805972dc354d772d1870050c9dab1f89fe8e0614fa93f187b0f6b3`

### stencil_reduction

- Source: `runs/stencil-reduction-llm-evaluation-8afadfd0ed9b/research-report.json`
- SHA256: `dd78bcbf64cfd4be7e9fde27084d6ca7df2f75e63f1177f292ca75de75ce417b`

### shared_controller

- Source: `runs/unified-controller-live-8d9d24384766/controller-validation.json`
- SHA256: `0c4ace157d7e9f9eb0922d795d8af70bf00459d675b33b7a7d2ec74002cb7431`

### deterministic_shared

- Source: `runs/stencil-reduction-experiments-07ab47a8c060/research-report.json`
- SHA256: `87dd5273a3f6d3cf5dec3e6b1af566d772bf59b8919810bb6ee465496833867f`

