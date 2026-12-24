"""Sandboxed execution adapter for CPU performance optimization."""

from lassi.core.adversary_stage import (
    AdversaryStage,
    taken_attempt,
)
from lassi.core.performance_evaluation import (
    evaluate_run,
    evaluate_pairs,
)
from lassi.core.performance_bridge import extract_subject
from lassi.core.stages import PURPOSE
from lassi.core.capabilities import SIMULATOR, declares


class PerformanceExecution:

    def __init__(self, context, trial):
        self.context = context
        self.trial = trial

        if context.direction.target != "cpp":
            raise ValueError("Only C++ CPU targets supported")

        standing = taken_attempt(trial)

        if standing is None:
            raise ValueError("No verified standing attempt")

        reference = trial.reference_run

        if (
            reference.exit_code != 0
            or reference.hang is not False
            or reference.workdir_incomplete is not False
            or reference.sim_ub is True
            or not reference.outputs
        ):
            raise ValueError("Reference execution not verified")

        self.subject = extract_subject(trial)
        self.infrastructure = AdversaryStage(context=context)

        # Reuse LASSI's existing sandbox capability checks.
        self.executor = self.infrastructure._executor(trial)

        if declares(context.executor, SIMULATOR):
            raise ValueError("Simulator timing cannot be used for performance evaluation")

        self.item = context.suite.item(
            context.item, purpose=PURPOSE
        )

    def compare(self, reference, candidate, oracle):
        return evaluate_run(reference, candidate, oracle)

    def accept(self, engine, baseline, candidate):
        return evaluate_pairs(engine, baseline, candidate)

    def benchmark(
        self,
        engine,
        candidate_files,
        proposal,
        root,
        *,
        approved_sha256,
        repetitions=10,
        warmups=2,
    ):
        """Evaluate an explicitly approved candidate on a contract-valid input."""

        import hashlib
        import json
        import shutil

        from pathlib import Path

        from lassi.core.adversary_stage import (
            staged_inputs,
            check_inputs,
            write_inputs,
            INPUTS_DIR,
            program_args,
            unload_before_run,
            attempt_limits,
        )

        if type(repetitions) is not int or repetitions < 10:
            raise ValueError("At least ten paired trials required")

        if type(warmups) is not int or warmups < 2:
            raise ValueError("At least two warmups required")

        candidate_files = dict(candidate_files)
        baseline_files = dict(self.subject.files)

        if set(candidate_files) != set(baseline_files):
            raise ValueError("Candidate changed the source file set")

        def digest(files):
            payload = json.dumps(
                files, sort_keys=True, ensure_ascii=False
            ).encode("utf-8")
            return hashlib.sha256(payload).hexdigest()

        candidate_digest = digest(candidate_files)
        baseline_digest = digest(baseline_files)

        if candidate_digest != approved_sha256:
            raise ValueError("Candidate source not approved")

        if candidate_digest == baseline_digest:
            raise ValueError("Candidate is identical to baseline")

        if self.item.contract is None:
            raise ValueError("Input contract missing")

        context = self.context
        root = Path(root).resolve()

        if not root.is_relative_to(
            Path(context.build_root).resolve()
        ):
            raise ValueError("Evaluation root outside LASSI run")

        root.mkdir(parents=True, exist_ok=False)

        staged = staged_inputs(
            proposal.arrays, root / "contract-inputs"
        )

        check_inputs(self.item.contract, staged)

        support = context.suite.support_files(
            context.item,
            context.sources_root,
            purpose=PURPOSE,
            language=context.direction.target,
        )

        if set(support) & set(candidate_files):
            raise ValueError("Candidate overlaps protected support")

        support_digest = digest(dict(support))

        oracle = self.infrastructure._oracle(self.item)
        limits = attempt_limits(context, self.trial)

        reference = self.infrastructure._reference(
            root, support
        )

        baseline = self.infrastructure._built(
            "baseline",
            baseline_files,
            support,
            root / "baseline-build",
        )

        candidate = self.infrastructure._built(
            "optimized",
            candidate_files,
            support,
            root / "optimized-build",
        )

        def execute(program, folder):
            artifact = program.copied(folder)
            inputs = artifact.parent / INPUTS_DIR

            if inputs.is_dir():
                shutil.rmtree(inputs)
            elif inputs.exists():
                inputs.unlink()

            inputs.mkdir()
            write_inputs(proposal.arrays, inputs)

            unload_before_run(context.backend)

            return self.executor.run(
                artifact,
                program_args(self.item),
                limits,
            )

        baseline_results = []
        candidate_results = []

        for index in range(warmups + repetitions):
            folder = root / f"pair-{index:03d}"
            folder.mkdir()

            reference_run = execute(
                reference, folder / "reference"
            )

            order = (
                (baseline, candidate)
                if index % 2 == 0
                else (candidate, baseline)
            )

            results = {}

            for program in order:
                result = execute(
                    program, folder / program.role
                )

                evaluation = evaluate_run(
                    reference_run, result, oracle
                )

                if not evaluation.passed:
                    return {
                        "accepted": False,
                        "reason": evaluation.reason,
                        "failed_pair": index,
                        "failed_role": program.role,
                        "candidate_sha256": candidate_digest,
                    }

                results[program.role] = evaluation

            if index >= warmups:
                baseline_results.append(
                    results["baseline"]
                )
                candidate_results.append(
                    results["optimized"]
                )

        if digest(candidate_files) != candidate_digest:
            raise RuntimeError("Candidate source changed")

        if digest(dict(self.subject.files)) != baseline_digest:
            raise RuntimeError("Baseline source changed")

        if digest(dict(support)) != support_digest:
            raise RuntimeError("Support source changed")

        decision = evaluate_pairs(
            engine,
            baseline_results,
            candidate_results,
        )

        return {
            "decision": decision,
            "candidate_sha256": candidate_digest,
            "baseline_sha256": baseline_digest,
            "baseline_times": [
                r.wall_s for r in baseline_results
            ],
            "candidate_times": [
                r.wall_s for r in candidate_results
            ],
            "warmups": warmups,
            "repetitions": repetitions,
            "confirmation_required": bool(decision["accepted"]),
            "confirmed": False,
            "selected": "baseline",
        }
