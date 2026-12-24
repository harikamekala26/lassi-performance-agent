"""Read-only bridge from verified LASSI attempts to performance optimization."""

from dataclasses import dataclass
from hashlib import sha256
from types import MappingProxyType
from typing import Mapping

from lassi.core.record import Trial, standing_attempt


@dataclass(frozen=True)
class PerformanceSubject:
    trial_id: str
    attempt_index: int
    files: Mapping[str, str]
    source_sha256: Mapping[str, str]


def extract_subject(trial: Trial) -> PerformanceSubject:
    """Extract a successful, fully aligned standing attempt."""

    attempt = standing_attempt(trial)

    if attempt is None:
        raise ValueError("No standing attempt")

    if attempt.run.exit_code != 0:
        raise ValueError("Candidate execution failed")

    if attempt.run.hang is not False:
        raise ValueError("Candidate termination not verified")

    if attempt.run.sim_ub is True:
        raise ValueError("Candidate reported undefined behavior")

    for flag in ("workdir_incomplete", "stdout_truncated", "stderr_truncated"):
        if getattr(attempt.run, flag) is not False:
            raise ValueError(f"Candidate {flag} not cleared")

    if any(d.severity == "error" for d in attempt.diagnostics):
        raise ValueError("Candidate has unresolved errors")

    if attempt.alignment.mean != 1.0:
        raise ValueError("Candidate alignment is not complete")

    if not attempt.files:
        raise ValueError("Candidate source files missing")

    files = dict(attempt.files)

    hashes = {
        name: sha256(value.encode("utf-8")).hexdigest()
        for name, value in files.items()
    }

    return PerformanceSubject(
        trial_id=trial.trial_id,
        attempt_index=attempt.index,
        files=MappingProxyType(files),
        source_sha256=MappingProxyType(hashes),
    )
