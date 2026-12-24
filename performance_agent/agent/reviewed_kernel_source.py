
"""Hash-bound authorization for reviewed local kernels."""

import hashlib

from pathlib import Path
from types import MappingProxyType

REVIEWED_HASHES = MappingProxyType({
    "stencil": frozenset({
        "808868f7670a5e92dcbc0eecd85570516"
        "e0a23b19b7db567a28601f894f348e7",
    }),
    "reduction": frozenset({
        "af6e5353f8966cc6d1269866cd78e49dd"
        "29b475492768eb3f57db06d2040faaa",
    }),
})

MAX_SOURCE_BYTES = 256 * 1024


def authorize_reviewed_source(
    workload,
    candidate_path,
    approved_sha256,
):

    if workload not in REVIEWED_HASHES:
        raise PermissionError("Unsupported workload")

    if approved_sha256 not in REVIEWED_HASHES[workload]:
        raise PermissionError("Unreviewed candidate hash")

    path = Path(candidate_path)

    if path.is_symlink() or not path.is_file():
        raise PermissionError("Invalid candidate path")

    with path.open("rb") as stream:
        data = stream.read(MAX_SOURCE_BYTES + 1)

    if not 0 < len(data) <= MAX_SOURCE_BYTES:
        raise PermissionError("Invalid candidate size")

    actual = hashlib.sha256(data).hexdigest()

    if actual != approved_sha256:
        raise PermissionError("Candidate hash mismatch")

    signature = f"void {workload}(".encode()

    if data.count(signature) != 1:
        raise PermissionError("Invalid kernel signature")

    return data
