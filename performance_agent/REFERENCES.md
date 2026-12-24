# References and Code Provenance

## Research references

1. Merouani, M., Kara Bernou, I., and Baghdadi, R.
   Agentic Auto-Scheduling: An Experimental Study of
   LLM-Guided Loop Optimization. PACT, 2025.
   https://arxiv.org/abs/2511.00592

   Reference for compiler-guided iterative optimization.

2. Shypula, A., et al.
   Learning Performance-Improving Code Edits.
   ICLR, 2024.
   https://arxiv.org/abs/2302.07867

   Related work on LLM-based program optimization.

3. Wolf, M. E., and Lam, M. S.
   A Data Locality Optimizing Algorithm.
   PLDI, 1991.
   https://doi.org/10.1145/113445.113449

   Background for loop interchange and tiling.

4. Goto, K., and van de Geijn, R. A.
   Anatomy of High-Performance Matrix Multiplication.
   ACM Transactions on Mathematical Software, 2008.
   https://doi.org/10.1145/1356052.1356053

   Background for cache blocking and matrix multiplication.

5. Kalibera, T., and Jones, R. E.
   Rigorous Benchmarking in Reasonable Time.
   ISMM, 2013.
   https://doi.org/10.1145/2464157.2464160

   Related work on repeatable performance measurements.

## Models

- Qwen2.5-Coder 7B
  Hui, B., et al. Qwen2.5-Coder Technical Report, 2024.
  https://arxiv.org/abs/2409.12186

  Used for local candidate-generation experiments.

- EXAONE 4.5
  https://arxiv.org/abs/2604.08644

  Reference for the earlier standalone model experiments;
  individual run identities should be checked against
  the archived experiment records.

## Code Provenance

The performance agent and its evaluation pipeline were
developed for this project with AI assistance.

The LASSI framework, reference workloads, execution
interfaces and numerical oracle are inherited from
the existing LASSI-DF repository.

https://github.com/JoeMad21/LASSI-DF

Base revision: 465c8f8

The cited papers provide the research background for
compiler-guided optimization, loop transformations
and performance evaluation.
