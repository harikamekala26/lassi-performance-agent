"""Adapter for the existing CPU performance optimization engine."""

import hashlib
import importlib
from pathlib import Path
import sys


class PerformanceEngine:

    def __init__(self, engine_root=None):
        if engine_root is None:
            engine_root = Path(__file__).resolve().parents[2] / "performance_agent"

        self.root = Path(engine_root).resolve(strict=True)

        required = (
            "agent/acceptance.py",
            "agent/local_ollama_provider.py",
        )

        for name in required:
            if not (self.root / name).is_file():
                raise FileNotFoundError(name)

        if str(self.root) not in sys.path:
            sys.path.insert(0, str(self.root))

        self.acceptance = importlib.import_module(
            "agent.acceptance"
        )

        self.provider = importlib.import_module(
            "agent.local_ollama_provider"
        )

        for module in (self.acceptance, self.provider):
            origin = Path(module.__file__).resolve()

            if not origin.is_relative_to(self.root):
                raise ImportError("Unexpected engine module origin")

    def verify_model(self):
        return self.provider.verify_model()

    def extract_candidate(self, response):
        return self.provider.extract_candidate(response)

    def evaluate(self, correctness_passed,
                 baseline_times, candidate_times):

        if type(correctness_passed) is not bool:
            raise TypeError("Correctness must be explicitly verified")

        return self.acceptance.evaluate_candidate(
            correctness_passed=correctness_passed,
            baseline_times=baseline_times,
            candidate_times=candidate_times,
            min_improvement=0.05,
            min_win_rate=0.80,
        )

    @staticmethod
    def source_digest(source):
        return hashlib.sha256(
            source.encode("utf-8")
        ).hexdigest()
