
import hashlib

import pytest

from agent import shared_kernel_evaluator as ev
from agent import reviewed_kernel_source as auth


def test_unknown_workload(tmp_path):

    with pytest.raises(PermissionError):
        auth.authorize_reviewed_source(
            "unknown", tmp_path / "x.cpp", "0" * 64
        )


@pytest.mark.parametrize(
    "workload", ["stencil", "reduction"]
)
def test_unknown_hash(workload, tmp_path):

    path = tmp_path / "candidate.cpp"
    path.write_text("invalid")

    with pytest.raises(PermissionError):
        auth.authorize_reviewed_source(
            workload, path, "0" * 64
        )


def test_cross_workload_hash(tmp_path):

    sha = next(iter(auth.REVIEWED_HASHES["stencil"]))

    with pytest.raises(PermissionError):
        auth.authorize_reviewed_source(
            "reduction", tmp_path / "x.cpp", sha
        )


@pytest.mark.parametrize(
    "workload", ["stencil", "reduction"]
)
def test_modified_source(workload, tmp_path):

    path = tmp_path / "candidate.cpp"
    path.write_text("modified")

    sha = next(iter(auth.REVIEWED_HASHES[workload]))

    with pytest.raises(PermissionError):
        auth.authorize_reviewed_source(
            workload, path, sha
        )


def test_symlink(tmp_path):

    target = tmp_path / "target.cpp"
    target.write_text("invalid")

    link = tmp_path / "candidate.cpp"
    link.symlink_to(target)

    sha = next(iter(auth.REVIEWED_HASHES["stencil"]))

    with pytest.raises(PermissionError):
        auth.authorize_reviewed_source(
            "stencil", link, sha
        )


@pytest.mark.parametrize(
    "workload", ["stencil", "reduction"]
)
def test_deterministic_source_unchanged(workload):

    assert ev.resolve_candidate(
        workload, "baseline"
    ) == ev.trusted_source(workload, "baseline")


def test_review_requires_path():

    with pytest.raises(PermissionError):
        ev.resolve_candidate(
            "stencil", "llm-reviewed"
        )


def test_review_requires_hash(tmp_path):

    with pytest.raises(PermissionError):
        ev.resolve_candidate(
            "stencil",
            "llm-reviewed",
            candidate_path=tmp_path / "x.cpp",
        )


def test_deterministic_rejects_review_arguments():

    with pytest.raises(ValueError):
        ev.resolve_candidate(
            "stencil",
            "baseline",
            approved_sha256="0" * 64,
        )


def test_reviewed_hashes_immutable():

    with pytest.raises(TypeError):
        auth.REVIEWED_HASHES["stencil"] = frozenset()


def test_reviewed_source_resolution(
    tmp_path, monkeypatch
):

    source = (
        b'extern "C" void stencil('
        b'const int64_t* A,int64_t* B,int n) {}'
    )

    path = tmp_path / "candidate.cpp"
    path.write_bytes(source)

    sha = hashlib.sha256(source).hexdigest()

    # Synthetic unit-test fixture only.
    # No compiler or kernel execution.

    monkeypatch.setattr(
        auth,
        "REVIEWED_HASHES",
        {"stencil": frozenset({sha})},
    )

    assert ev.resolve_candidate(
        "stencil",
        "llm-reviewed",
        candidate_path=path,
        approved_sha256=sha,
    ) == source


def test_missing_candidate_file(tmp_path):

    sha = next(iter(auth.REVIEWED_HASHES["stencil"]))

    with pytest.raises(PermissionError):
        auth.authorize_reviewed_source(
            "stencil", tmp_path / "missing.cpp", sha
        )
