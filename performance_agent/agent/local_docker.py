import json
import os
import platform
import subprocess

from pathlib import Path


DOCKER_CONTEXT = "desktop-linux"

DOCKER_PREFIX = [
    "docker",
    "--context",
    DOCKER_CONTEXT,
]


def verify_local_docker():

    if platform.system() != "Darwin":
        raise RuntimeError("Expected local macOS host")

    if platform.machine() != "arm64":
        raise RuntimeError("Expected ARM64 host")

    if os.environ.get("DOCKER_HOST"):
        raise RuntimeError(
            "Unexpected DOCKER_HOST override"
        )

    result = subprocess.run(
        [
            "docker",
            "context",
            "inspect",
            DOCKER_CONTEXT,
        ],
        capture_output=True,
        text=True,
        check=True,
        timeout=10,
    )

    contexts = json.loads(result.stdout)

    if len(contexts) != 1:
        raise RuntimeError("Unexpected Docker context")

    context = contexts[0]

    if context["Name"] != DOCKER_CONTEXT:
        raise RuntimeError("Docker context mismatch")

    endpoint = context["Endpoints"]["docker"]["Host"]

    expected = (
        "unix://"
        + str(
            Path.home()
            / ".docker"
            / "run"
            / "docker.sock"
        )
    )

    if endpoint != expected:
        raise RuntimeError(
            "Unexpected Docker endpoint"
        )

    return {
        "context": DOCKER_CONTEXT,
        "endpoint": endpoint,
        "host_os": platform.system(),
        "host_architecture": platform.machine(),
        "local_endpoint_verified": True,
    }
