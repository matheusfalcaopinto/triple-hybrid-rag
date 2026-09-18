"""Docker-backed worker runtime management.

Features:
- Dependency-light Docker CLI adapter with graceful unavailable handling.
- Injectable adapter seam for deterministic tests and alternate runtimes.
- Worker lifecycle controls for OCR, embedding, and web fetch workers.
- Local health metadata suitable for admin APIs without exposing Docker internals.
"""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import Enum
from typing import Any, Protocol

logger = logging.getLogger(__name__)


class WorkerRole(str, Enum):
    """Supported worker roles managed by the Docker runtime."""

    OCR = "ocr"
    EMBEDDING = "embedding"
    WEB_FETCH = "web_fetch"


class WorkerHealth(str, Enum):
    """Safe health states reported for worker containers."""

    HEALTHY = "healthy"
    DEGRADED = "degraded"
    UNAVAILABLE = "unavailable"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class WorkerSpec:
    """Configuration for one managed worker container.

    Args:
        role: Stable worker role identifier.
        name: Human-readable worker name.
        container_name: Docker container name used by the default CLI adapter.
        expected_image: Optional image hint for metadata display.
        labels: Safe matching labels used by alternate adapters.
    """

    role: WorkerRole
    name: str
    container_name: str
    expected_image: str | None = None
    labels: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ContainerSnapshot:
    """Sanitized container state returned by a runtime adapter."""

    container_name: str
    exists: bool
    running: bool
    state: str
    health: str | None = None
    image: str | None = None
    labels: Mapping[str, str] = field(default_factory=dict)
    message: str | None = None


@dataclass(frozen=True)
class WorkerStatus:
    """Current status for one managed worker."""

    role: WorkerRole
    name: str
    container_name: str
    configured: bool
    docker_available: bool
    container_state: str
    health: WorkerHealth
    accepting_new_work: bool
    desired_accepting_new_work: bool
    last_checked_at: datetime
    metrics: Mapping[str, int | str | bool]
    message: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible status payload."""

        return {
            "role": self.role.value,
            "name": self.name,
            "container_name": self.container_name,
            "configured": self.configured,
            "docker_available": self.docker_available,
            "container_state": self.container_state,
            "health": self.health.value,
            "accepting_new_work": self.accepting_new_work,
            "desired_accepting_new_work": self.desired_accepting_new_work,
            "last_checked_at": self.last_checked_at.isoformat(),
            "metrics": dict(self.metrics),
            "message": self.message,
        }


@dataclass(frozen=True)
class RuntimeStatus:
    """Aggregate Docker worker runtime status."""

    workers: tuple[WorkerStatus, ...]
    docker_available: bool
    accepting_new_work: bool
    checked_at: datetime
    metadata: Mapping[str, int | str | bool]

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible runtime status payload."""

        return {
            "docker_available": self.docker_available,
            "accepting_new_work": self.accepting_new_work,
            "checked_at": self.checked_at.isoformat(),
            "metadata": dict(self.metadata),
            "workers": [worker.to_dict() for worker in self.workers],
        }


class DockerRuntimeAdapter(Protocol):
    """Adapter seam for Docker or fake worker runtimes."""

    def inspect_workers(
        self, specs: Sequence[WorkerSpec]
    ) -> Mapping[WorkerRole, ContainerSnapshot]:
        """Return sanitized snapshots for the requested worker specs."""

        ...

    def drain_worker(self, spec: WorkerSpec) -> None:
        """Stop accepting new work for a worker without requiring container deletion."""

        ...

    def resume_worker(self, spec: WorkerSpec) -> None:
        """Resume or start a worker so it can accept new work again."""

        ...


class DockerUnavailableError(RuntimeError):
    """Raised by adapters when Docker cannot be reached safely."""


class DockerRuntimeOperationError(RuntimeError):
    """Raised when a Docker control operation cannot be proven successful."""

    def __init__(self, *, operation: str, role: WorkerRole, retryable: bool = False) -> None:
        self.operation = operation
        self.role = role
        self.retryable = retryable
        super().__init__(f"Docker runtime {operation} failed for {role.value}")


class DockerCLIAdapter:
    """Small Docker CLI adapter that avoids SDK dependencies."""

    def __init__(self, *, docker_binary: str = "docker", timeout_seconds: float = 2.0) -> None:
        self.docker_binary = docker_binary
        self.timeout_seconds = timeout_seconds

    def inspect_workers(
        self, specs: Sequence[WorkerSpec]
    ) -> Mapping[WorkerRole, ContainerSnapshot]:
        """Inspect configured containers through the Docker CLI."""

        if shutil.which(self.docker_binary) is None:
            raise DockerUnavailableError("docker binary is not available")

        snapshots: dict[WorkerRole, ContainerSnapshot] = {}
        for spec in specs:
            snapshots[spec.role] = self._inspect_worker(spec)
        return snapshots

    def drain_worker(self, spec: WorkerSpec) -> None:
        """Pause a running container as the safest generic drain action."""

        self._run(["pause", spec.container_name], allow_not_found=True)

    def resume_worker(self, spec: WorkerSpec) -> None:
        """Unpause or start a container as the safest generic resume action."""

        try:
            self._run(["unpause", spec.container_name], allow_not_found=True)
        except DockerUnavailableError:
            raise
        except RuntimeError:
            self._run(["start", spec.container_name], allow_not_found=True)

    def _inspect_worker(self, spec: WorkerSpec) -> ContainerSnapshot:
        try:
            output = self._run(["inspect", spec.container_name], allow_not_found=True)
        except RuntimeError as exc:
            return ContainerSnapshot(
                container_name=spec.container_name,
                exists=False,
                running=False,
                state="missing",
                message=str(exc),
            )

        try:
            decoded = json.loads(output)
            container = decoded[0] if isinstance(decoded, list) and decoded else {}
        except (TypeError, ValueError, IndexError) as exc:
            logger.warning("docker_worker_inspect_parse_failed", extra={"worker": spec.role.value})
            return ContainerSnapshot(
                container_name=spec.container_name,
                exists=False,
                running=False,
                state="unknown",
                message=f"Docker inspect output could not be parsed: {type(exc).__name__}",
            )

        state_payload = container.get("State") if isinstance(container, dict) else {}
        config_payload = container.get("Config") if isinstance(container, dict) else {}
        state = (
            str(state_payload.get("Status") or "unknown")
            if isinstance(state_payload, dict)
            else "unknown"
        )
        running = bool(state_payload.get("Running")) if isinstance(state_payload, dict) else False
        health_payload = state_payload.get("Health") if isinstance(state_payload, dict) else None
        health = None
        if isinstance(health_payload, dict):
            health = str(health_payload.get("Status") or "unknown")
        labels = config_payload.get("Labels") if isinstance(config_payload, dict) else {}
        image = str(config_payload.get("Image")) if isinstance(config_payload, dict) else None
        return ContainerSnapshot(
            container_name=spec.container_name,
            exists=True,
            running=running,
            state=state,
            health=health,
            image=image,
            labels=labels if isinstance(labels, Mapping) else {},
        )

    def _run(self, args: Sequence[str], *, allow_not_found: bool = False) -> str:
        command = [self.docker_binary, *args]
        try:
            result = subprocess.run(
                command,
                check=False,
                capture_output=True,
                text=True,
                timeout=self.timeout_seconds,
            )
        except FileNotFoundError as exc:
            raise DockerUnavailableError("docker binary is not available") from exc
        except subprocess.TimeoutExpired as exc:
            raise DockerUnavailableError("docker command timed out") from exc

        if result.returncode == 0:
            return result.stdout
        stderr = result.stderr.strip() or result.stdout.strip() or "docker command failed"
        if allow_not_found and "No such" in stderr:
            raise RuntimeError(stderr)
        raise RuntimeError(stderr)


def default_worker_specs() -> tuple[WorkerSpec, ...]:
    """Return the built-in worker roles managed by this runtime."""

    return (
        WorkerSpec(
            role=WorkerRole.OCR,
            name="OCR worker",
            container_name="thr-ocr-worker",
            expected_image="triple-hybrid-rag/ocr-worker",
            labels={"thr.worker.role": WorkerRole.OCR.value},
        ),
        WorkerSpec(
            role=WorkerRole.EMBEDDING,
            name="Embedding worker",
            container_name="thr-embedding-worker",
            expected_image="triple-hybrid-rag/embedding-worker",
            labels={"thr.worker.role": WorkerRole.EMBEDDING.value},
        ),
        WorkerSpec(
            role=WorkerRole.WEB_FETCH,
            name="Web fetch worker",
            container_name="thr-web-fetch-worker",
            expected_image="triple-hybrid-rag/web-fetch-worker",
            labels={"thr.worker.role": WorkerRole.WEB_FETCH.value},
        ),
    )


class DockerRuntimeManager:
    """Manage Docker worker status, drain, resume, and health metadata."""

    def __init__(
        self,
        *,
        adapter: DockerRuntimeAdapter | None = None,
        worker_specs: Sequence[WorkerSpec] | None = None,
    ) -> None:
        self.adapter = adapter or DockerCLIAdapter()
        self.worker_specs = tuple(worker_specs or default_worker_specs())
        self._accepting_by_role: dict[WorkerRole, bool] = {}
        self._last_status: RuntimeStatus | None = None

    def status(self) -> RuntimeStatus:
        """Return current worker runtime status without raising for Docker outages."""

        checked_at = datetime.now(UTC)
        docker_available = True
        try:
            snapshots = self.adapter.inspect_workers(self.worker_specs)
        except DockerUnavailableError as exc:
            logger.warning(
                "docker_runtime_unavailable",
                extra={"error_type": type(exc).__name__},
            )
            docker_available = False
            snapshots = {
                spec.role: ContainerSnapshot(
                    container_name=spec.container_name,
                    exists=False,
                    running=False,
                    state="unavailable",
                    message=str(exc),
                )
                for spec in self.worker_specs
            }
        except Exception as exc:  # noqa: BLE001
            logger.warning("docker_runtime_status_failed", extra={"error": str(exc)})
            docker_available = False
            snapshots = {
                spec.role: ContainerSnapshot(
                    container_name=spec.container_name,
                    exists=False,
                    running=False,
                    state="unavailable",
                    message=f"Docker runtime status failed: {type(exc).__name__}",
                )
                for spec in self.worker_specs
            }

        workers = tuple(
            self._build_worker_status(spec, snapshots.get(spec.role), docker_available, checked_at)
            for spec in self.worker_specs
        )
        runtime = RuntimeStatus(
            workers=workers,
            docker_available=docker_available,
            accepting_new_work=all(worker.accepting_new_work for worker in workers),
            checked_at=checked_at,
            metadata=self._build_runtime_metadata(workers, docker_available),
        )
        self._last_status = runtime
        return runtime

    def drain(self, role: WorkerRole | str | None = None) -> RuntimeStatus:
        """Drain one role or all workers so new work is not accepted."""

        specs = self._selected_specs(role)
        for spec in specs:
            try:
                self.adapter.drain_worker(spec)
            except DockerUnavailableError as exc:
                logger.warning(
                    "docker_worker_drain_unavailable",
                    extra={"worker": spec.role.value, "error_type": type(exc).__name__},
                )
                raise DockerRuntimeOperationError(
                    operation="drain", role=spec.role, retryable=True
                ) from exc
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "docker_worker_drain_failed",
                    extra={"worker": spec.role.value, "error_type": type(exc).__name__},
                )
                raise DockerRuntimeOperationError(operation="drain", role=spec.role) from exc
            self._accepting_by_role[spec.role] = False
        return self.status()

    def resume(self, role: WorkerRole | str | None = None) -> RuntimeStatus:
        """Resume one role or all workers so new work may be accepted."""

        specs = self._selected_specs(role)
        for spec in specs:
            try:
                self.adapter.resume_worker(spec)
            except DockerUnavailableError as exc:
                logger.warning(
                    "docker_worker_resume_unavailable",
                    extra={"worker": spec.role.value, "error_type": type(exc).__name__},
                )
                raise DockerRuntimeOperationError(
                    operation="resume", role=spec.role, retryable=True
                ) from exc
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "docker_worker_resume_failed",
                    extra={"worker": spec.role.value, "error_type": type(exc).__name__},
                )
                raise DockerRuntimeOperationError(operation="resume", role=spec.role) from exc
            self._accepting_by_role[spec.role] = True
        return self.status()

    def health_metadata(self) -> dict[str, int | str | bool]:
        """Return local health-loop metadata from the most recent status check."""

        runtime = self._last_status or self.status()
        return dict(runtime.metadata)

    def _selected_specs(self, role: WorkerRole | str | None) -> tuple[WorkerSpec, ...]:
        if role is None:
            return self.worker_specs
        try:
            selected_role = role if isinstance(role, WorkerRole) else WorkerRole(str(role))
        except ValueError as exc:
            allowed = ", ".join(worker_role.value for worker_role in WorkerRole)
            raise ValueError(f"Unknown worker role '{role}'. Expected one of: {allowed}") from exc
        specs = tuple(spec for spec in self.worker_specs if spec.role == selected_role)
        if not specs:
            raise ValueError(f"Worker role is not configured: {selected_role.value}")
        return specs

    def _build_worker_status(
        self,
        spec: WorkerSpec,
        snapshot: ContainerSnapshot | None,
        docker_available: bool,
        checked_at: datetime,
    ) -> WorkerStatus:
        if snapshot is None:
            snapshot = ContainerSnapshot(
                container_name=spec.container_name,
                exists=False,
                running=False,
                state="missing",
                message="No Docker snapshot returned for worker",
            )
        health = _classify_health(snapshot, docker_available)
        desired_accepting = self._accepting_by_role.get(spec.role, snapshot.state != "paused")
        accepting = bool(desired_accepting and snapshot.running and health == WorkerHealth.HEALTHY)
        metrics: dict[str, int | str | bool] = {
            "running": snapshot.running,
            "configured": snapshot.exists,
            "accepting_new_work": accepting,
            "desired_accepting_new_work": desired_accepting,
            "container_state": snapshot.state,
            "health": health.value,
        }
        if snapshot.image:
            metrics["image"] = snapshot.image
        return WorkerStatus(
            role=spec.role,
            name=spec.name,
            container_name=spec.container_name,
            configured=snapshot.exists,
            docker_available=docker_available,
            container_state=snapshot.state,
            health=health,
            accepting_new_work=accepting,
            desired_accepting_new_work=desired_accepting,
            last_checked_at=checked_at,
            metrics=metrics,
            message=snapshot.message,
        )

    def _build_runtime_metadata(
        self,
        workers: Sequence[WorkerStatus],
        docker_available: bool,
    ) -> dict[str, int | str | bool]:
        running_count = sum(1 for worker in workers if worker.container_state == "running")
        healthy_count = sum(1 for worker in workers if worker.health == WorkerHealth.HEALTHY)
        accepting_count = sum(1 for worker in workers if worker.accepting_new_work)
        return {
            "runtime": "docker",
            "docker_available": docker_available,
            "worker_count": len(workers),
            "running_count": running_count,
            "healthy_count": healthy_count,
            "accepting_count": accepting_count,
            "drained_count": len(workers) - accepting_count,
            "last_checked_at": (
                self._last_status.checked_at.isoformat() if self._last_status else "never"
            ),
        }


class WorkerHealthLoop:
    """Periodic worker health poller with safe local metrics metadata."""

    def __init__(self, manager: DockerRuntimeManager, *, interval_seconds: float = 30.0) -> None:
        self.manager = manager
        self.interval_seconds = interval_seconds
        self._task: asyncio.Task[None] | None = None
        self._running = False

    async def run_once(self) -> RuntimeStatus:
        """Poll worker health once."""

        return await asyncio.to_thread(self.manager.status)

    async def start(self) -> None:
        """Start the background health loop if it is not already running."""

        if self._task is not None and not self._task.done():
            return
        self._running = True
        self._task = asyncio.create_task(self._run(), name="thr-worker-health-loop")

    async def stop(self) -> None:
        """Stop the background health loop."""

        self._running = False
        if self._task is not None:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._task = None

    def metrics(self) -> dict[str, int | str | bool]:
        """Return latest health metadata without sensitive values."""

        metadata = self.manager.health_metadata()
        metadata["health_loop_running"] = self._running
        metadata["health_loop_interval_seconds"] = str(self.interval_seconds)
        return metadata

    async def _run(self) -> None:
        while self._running:
            await self.run_once()
            await asyncio.sleep(self.interval_seconds)


_default_runtime_manager: DockerRuntimeManager | None = None


def get_docker_runtime_manager() -> DockerRuntimeManager:
    """Return the process-local Docker runtime manager singleton."""

    global _default_runtime_manager  # noqa: PLW0603
    if _default_runtime_manager is None:
        _default_runtime_manager = DockerRuntimeManager()
    return _default_runtime_manager


def reset_docker_runtime_manager(manager: DockerRuntimeManager | None = None) -> None:
    """Replace the process-local manager, primarily for tests."""

    global _default_runtime_manager  # noqa: PLW0603
    _default_runtime_manager = manager


def _classify_health(snapshot: ContainerSnapshot, docker_available: bool) -> WorkerHealth:
    if not docker_available:
        return WorkerHealth.UNAVAILABLE
    if not snapshot.exists:
        return WorkerHealth.UNAVAILABLE
    if snapshot.running and snapshot.health in {None, "", "healthy", "none"}:
        return WorkerHealth.HEALTHY
    if snapshot.running:
        return WorkerHealth.DEGRADED
    if snapshot.state in {"paused", "exited", "created", "restarting"}:
        return WorkerHealth.DEGRADED
    return WorkerHealth.UNKNOWN
