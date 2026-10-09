"""Shared Redis Docker helpers for opt-in backend integration tests."""

from __future__ import annotations

import os
import subprocess
import time
import warnings
from collections.abc import Generator
from contextlib import contextmanager
from uuid import uuid4

import pytest

RUN_REDIS_INTEGRATION = os.environ.get("RUN_REDIS_BROKER_INTEGRATION") == "1"
REDIS_IMAGE = "redis:7-alpine"
DOCKER_TIMEOUT_SECONDS = 10


@contextmanager
def redis_container(*, name_prefix: str = "voice-agent-v5-redis") -> Generator[str, None, None]:
    """Run one isolated Redis container using only the cached local image."""
    if not RUN_REDIS_INTEGRATION:
        pytest.skip("set RUN_REDIS_BROKER_INTEGRATION=1 to run Redis integration tests")
    name = f"{name_prefix}-{os.getpid()}-{uuid4().hex[:8]}"
    cleanup_needed = False
    failed = False
    try:
        subprocess.run(
            [
                "docker",
                "run",
                "-d",
                "--pull",
                "never",
                "--name",
                name,
                "-p",
                "127.0.0.1::6379",
                REDIS_IMAGE,
            ],
            check=True,
            text=True,
            capture_output=True,
            timeout=DOCKER_TIMEOUT_SECONDS,
        )
        cleanup_needed = True
        for _ in range(100):
            probe = subprocess.run(
                ["docker", "exec", name, "redis-cli", "ping"],
                check=False,
                text=True,
                capture_output=True,
                timeout=DOCKER_TIMEOUT_SECONDS,
            )
            if probe.stdout.strip() == "PONG":
                break
            time.sleep(0.2)
        else:
            raise RuntimeError("Redis test container did not become ready")
        port = subprocess.run(
            ["docker", "port", name, "6379/tcp"],
            check=True,
            text=True,
            capture_output=True,
            timeout=DOCKER_TIMEOUT_SECONDS,
        ).stdout.strip()
        yield f"redis://{port}/0"
    except BaseException:
        failed = True
        raise
    finally:
        cleanup_error = _cleanup_container(name, cleanup_needed=cleanup_needed)
        if cleanup_error is not None:
            message = f"failed to clean up Redis test container {name}: {cleanup_error}"
            if failed:
                warnings.warn(message, RuntimeWarning, stacklevel=2)
            else:
                raise RuntimeError(message) from cleanup_error


def _container_exists(name: str) -> bool:
    result = subprocess.run(
        ["docker", "container", "inspect", name],
        check=False,
        text=True,
        capture_output=True,
        timeout=DOCKER_TIMEOUT_SECONDS,
    )
    return result.returncode == 0


def _remove_container(name: str) -> None:
    result = subprocess.run(
        ["docker", "rm", "-f", name],
        check=False,
        text=True,
        capture_output=True,
        timeout=DOCKER_TIMEOUT_SECONDS,
    )
    if result.returncode != 0:
        raise RuntimeError(result.stderr.strip() or f"docker rm failed for {name}")


def _cleanup_container(name: str, *, cleanup_needed: bool) -> BaseException | None:
    try:
        if not cleanup_needed:
            cleanup_needed = _container_exists(name)
        if cleanup_needed:
            _remove_container(name)
    except BaseException as exc:
        return exc
    return None
