"""Deterministic parallel execution across agent platforms and channels.

The executor runs independent platform callables concurrently, preserves each
platform's logs and memory records, and returns merged results in caller input
order rather than completion order. It is dependency-light and provider-free by
default so tests can inject local platform handlers.
"""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Protocol, cast


@dataclass(frozen=True)
class PlatformTask:
    """One tenant-scoped unit of work for a platform or channel."""

    task_id: str
    platform: str
    objective: str
    tenant_id: str = "default"
    payload: Mapping[str, Any] = field(default_factory=dict)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_required_text(self.task_id, "task_id")
        _validate_required_text(self.platform, "platform")
        _validate_required_text(self.objective, "objective")
        _validate_required_text(self.tenant_id, "tenant_id")
        object.__setattr__(self, "task_id", self.task_id.strip())
        object.__setattr__(self, "platform", self.platform.strip())
        object.__setattr__(self, "objective", self.objective.strip())
        object.__setattr__(self, "tenant_id", self.tenant_id.strip())
        object.__setattr__(self, "payload", MappingProxyType(dict(self.payload)))
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    def to_dict(self) -> dict[str, Any]:
        """Return a deterministic JSON-compatible representation."""

        return {
            "task_id": self.task_id,
            "platform": self.platform,
            "objective": self.objective,
            "tenant_id": self.tenant_id,
            "payload": dict(self.payload),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class PlatformLogEntry:
    """Structured log captured during one platform execution."""

    task_id: str
    platform: str
    tenant_id: str
    message: str
    level: str = "info"
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_required_text(self.task_id, "task_id")
        _validate_required_text(self.platform, "platform")
        _validate_required_text(self.tenant_id, "tenant_id")
        _validate_required_text(self.message, "message")
        _validate_required_text(self.level, "level")
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    def to_dict(self) -> dict[str, Any]:
        """Return a deterministic JSON-compatible representation."""

        return {
            "task_id": self.task_id,
            "platform": self.platform,
            "tenant_id": self.tenant_id,
            "level": self.level,
            "message": self.message,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class PlatformMemoryRecord:
    """Memory record buffered during one platform execution."""

    task_id: str
    platform: str
    tenant_id: str
    key: str
    value: Any
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_required_text(self.task_id, "task_id")
        _validate_required_text(self.platform, "platform")
        _validate_required_text(self.tenant_id, "tenant_id")
        _validate_required_text(self.key, "key")
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    def to_dict(self) -> dict[str, Any]:
        """Return a deterministic JSON-compatible representation."""

        return {
            "task_id": self.task_id,
            "platform": self.platform,
            "tenant_id": self.tenant_id,
            "key": self.key,
            "value": _json_safe(self.value),
            "metadata": dict(self.metadata),
        }


@dataclass
class PlatformMemoryBuffer:
    """Append-only in-memory buffer scoped to one platform task."""

    task: PlatformTask
    entries: list[PlatformMemoryRecord] = field(default_factory=list)

    def append(
        self,
        key: str,
        value: Any,
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> PlatformMemoryRecord:
        """Append and return a platform-scoped memory record."""

        record = PlatformMemoryRecord(
            task_id=self.task.task_id,
            platform=self.task.platform,
            tenant_id=self.task.tenant_id,
            key=key,
            value=value,
            metadata=dict(metadata or {}),
        )
        self.entries.append(record)
        return record

    def snapshot(self) -> tuple[PlatformMemoryRecord, ...]:
        """Return buffered memory records without mutating the buffer."""

        return tuple(self.entries)


@dataclass(frozen=True)
class PlatformExecutionContext:
    """Context object passed to platform handlers for logs and memory."""

    task: PlatformTask
    memory: PlatformMemoryBuffer
    logs: list[PlatformLogEntry]

    def log(
        self,
        message: str,
        *,
        level: str = "info",
        metadata: Mapping[str, Any] | None = None,
    ) -> PlatformLogEntry:
        """Capture a platform-scoped log entry."""

        entry = PlatformLogEntry(
            task_id=self.task.task_id,
            platform=self.task.platform,
            tenant_id=self.task.tenant_id,
            level=level,
            message=message,
            metadata=dict(metadata or {}),
        )
        self.logs.append(entry)
        return entry

    def remember(
        self,
        key: str,
        value: Any,
        *,
        metadata: Mapping[str, Any] | None = None,
    ) -> PlatformMemoryRecord:
        """Append a platform-scoped memory record."""

        return self.memory.append(key, value, metadata=metadata)


@dataclass(frozen=True)
class PlatformResult:
    """Stable result for one platform execution."""

    task_id: str
    platform: str
    tenant_id: str
    output: Any = None
    success: bool = True
    error: str | None = None
    memory_entries: tuple[PlatformMemoryRecord, ...] = ()
    log_entries: tuple[PlatformLogEntry, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_required_text(self.task_id, "task_id")
        _validate_required_text(self.platform, "platform")
        _validate_required_text(self.tenant_id, "tenant_id")
        object.__setattr__(self, "memory_entries", tuple(self.memory_entries))
        object.__setattr__(self, "log_entries", tuple(self.log_entries))
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    def to_dict(self) -> dict[str, Any]:
        """Return a deterministic JSON-compatible representation."""

        return {
            "task_id": self.task_id,
            "platform": self.platform,
            "tenant_id": self.tenant_id,
            "output": _json_safe(self.output),
            "success": self.success,
            "error": self.error,
            "memory_entries": [entry.to_dict() for entry in self.memory_entries],
            "log_entries": [entry.to_dict() for entry in self.log_entries],
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class DualPlatformRunResult:
    """Aggregated platform results in stable input order."""

    results: tuple[PlatformResult, ...]
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "results", tuple(self.results))
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    @property
    def success(self) -> bool:
        """Return whether every platform execution succeeded."""

        return all(result.success for result in self.results)

    @property
    def memory_entries(self) -> tuple[PlatformMemoryRecord, ...]:
        """Return all memory records in merged platform result order."""

        return tuple(entry for result in self.results for entry in result.memory_entries)

    @property
    def log_entries(self) -> tuple[PlatformLogEntry, ...]:
        """Return all log entries in merged platform result order."""

        return tuple(entry for result in self.results for entry in result.log_entries)

    def to_dict(self) -> dict[str, Any]:
        """Return a deterministic JSON-compatible representation."""

        return {
            "success": self.success,
            "results": [result.to_dict() for result in self.results],
            "memory_entries": [entry.to_dict() for entry in self.memory_entries],
            "log_entries": [entry.to_dict() for entry in self.log_entries],
            "metadata": dict(self.metadata),
        }


type PlatformHandler = Callable[
    [PlatformTask, PlatformExecutionContext],
    Any | PlatformResult | Mapping[str, Any] | Awaitable[Any],
]


class PlatformHandlerProtocol(Protocol):
    """Structural protocol for injectable platform handlers."""

    async def __call__(
        self,
        task: PlatformTask,
        context: PlatformExecutionContext,
    ) -> Any | PlatformResult | Mapping[str, Any]:
        """Execute one platform task."""
        ...


class DualPlatformExecutor:
    """Run platform tasks concurrently and merge results deterministically."""

    def __init__(self, handlers: Mapping[str, PlatformHandler] | None = None) -> None:
        self._handlers: dict[str, PlatformHandler] = {}
        for platform, handler in (handlers or {}).items():
            self.register(platform, handler)

    def register(self, platform: str, handler: PlatformHandler) -> None:
        """Register or replace a handler for one platform name."""

        normalized_platform = _normalize_platform(platform)
        if not callable(handler):
            raise ValueError("Platform handler is required")
        self._handlers[normalized_platform] = handler

    def platforms(self) -> tuple[str, ...]:
        """Return registered platform names in deterministic order."""

        return tuple(sorted(self._handlers))

    async def run(self, tasks: Sequence[PlatformTask]) -> DualPlatformRunResult:
        """Run platform tasks concurrently and return input-ordered results."""

        indexed_tasks = tuple(enumerate(tasks))
        gathered = await asyncio.gather(
            *(self._execute(index, task) for index, task in indexed_tasks),
        )
        ordered = tuple(result for _, result in sorted(gathered, key=lambda item: item[0]))
        return DualPlatformRunResult(
            results=ordered,
            metadata={
                "task_count": len(ordered),
                "success_count": sum(1 for result in ordered if result.success),
                "platforms": [result.platform for result in ordered],
                "tenant_ids": sorted({result.tenant_id for result in ordered}),
            },
        )

    async def run_for_platforms(
        self,
        *,
        task_id: str,
        objective: str,
        platforms: Sequence[str],
        tenant_id: str = "default",
        payload: Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> DualPlatformRunResult:
        """Create one task per platform and run them concurrently."""

        tasks = tuple(
            PlatformTask(
                task_id=task_id,
                platform=platform,
                objective=objective,
                tenant_id=tenant_id,
                payload=dict(payload or {}),
                metadata=dict(metadata or {}),
            )
            for platform in platforms
        )
        return await self.run(tasks)

    async def _execute(self, index: int, task: PlatformTask) -> tuple[int, PlatformResult]:
        memory = PlatformMemoryBuffer(task)
        logs: list[PlatformLogEntry] = []
        context = PlatformExecutionContext(task=task, memory=memory, logs=logs)
        handler = self._handlers.get(task.platform)
        if handler is None:
            context.log("No platform handler registered", level="error")
            return index, _failure_result(
                task,
                memory,
                logs,
                error=f"No platform handler registered for: {task.platform}",
                source="missing_handler",
            )

        try:
            raw_output = handler(task, context)
            if inspect.isawaitable(raw_output):
                raw_output = await raw_output
        except Exception as exc:  # noqa: BLE001
            context.log(str(exc), level="error", metadata={"error_type": type(exc).__name__})
            return index, _failure_result(
                task,
                memory,
                logs,
                error=f"{type(exc).__name__}: {exc}"[:500],
                source="handler_error",
            )

        try:
            return index, _coerce_platform_result(raw_output, task, memory, logs)
        except _PlatformResultIdentityError as exc:
            context.log(str(exc), level="error", metadata={"error_type": "ValueError"})
            return index, _failure_result(
                task,
                memory,
                logs,
                error=str(exc),
                source="handler_contract",
            )


def _coerce_platform_result(
    raw_output: Any,
    task: PlatformTask,
    memory: PlatformMemoryBuffer,
    logs: Sequence[PlatformLogEntry],
) -> PlatformResult:
    if isinstance(raw_output, PlatformResult):
        _validate_platform_result_identity(raw_output, task)
        return PlatformResult(
            task_id=task.task_id,
            platform=task.platform,
            tenant_id=task.tenant_id,
            output=raw_output.output,
            success=raw_output.success,
            error=raw_output.error,
            memory_entries=tuple(raw_output.memory_entries) + memory.snapshot(),
            log_entries=tuple(raw_output.log_entries) + tuple(logs),
            metadata=dict(raw_output.metadata),
        )
    if isinstance(raw_output, Mapping):
        metadata = raw_output.get("metadata", {})
        return PlatformResult(
            task_id=task.task_id,
            platform=task.platform,
            tenant_id=task.tenant_id,
            output=raw_output.get("output", raw_output.get("content", raw_output.get("text"))),
            success=bool(raw_output.get("success", True)),
            error=cast(str | None, raw_output.get("error")),
            memory_entries=memory.snapshot(),
            log_entries=tuple(logs),
            metadata={
                **(
                    dict(cast(Mapping[str, Any], metadata)) if isinstance(metadata, Mapping) else {}
                ),
                "source": "handler_mapping",
            },
        )
    return PlatformResult(
        task_id=task.task_id,
        platform=task.platform,
        tenant_id=task.tenant_id,
        output=raw_output,
        memory_entries=memory.snapshot(),
        log_entries=tuple(logs),
        metadata={"source": "handler_value"},
    )


class _PlatformResultIdentityError(ValueError):
    """Raised when a structured handler result does not match its trusted task."""


def _validate_platform_result_identity(result: PlatformResult, task: PlatformTask) -> None:
    if result.task_id != task.task_id:
        raise _PlatformResultIdentityError(
            "Platform handler returned a result for a different task"
        )
    if result.platform != task.platform:
        raise _PlatformResultIdentityError(
            "Platform handler returned a result for a different platform"
        )
    if result.tenant_id != task.tenant_id:
        raise _PlatformResultIdentityError(
            "Platform handler returned a result for a different tenant"
        )
    for memory_entry in result.memory_entries:
        if (
            memory_entry.task_id != task.task_id
            or memory_entry.platform != task.platform
            or memory_entry.tenant_id != task.tenant_id
        ):
            raise _PlatformResultIdentityError(
                "Platform handler returned memory for a different task context"
            )
    for log_entry in result.log_entries:
        if (
            log_entry.task_id != task.task_id
            or log_entry.platform != task.platform
            or log_entry.tenant_id != task.tenant_id
        ):
            raise _PlatformResultIdentityError(
                "Platform handler returned logs for a different task context"
            )


def _failure_result(
    task: PlatformTask,
    memory: PlatformMemoryBuffer,
    logs: Sequence[PlatformLogEntry],
    *,
    error: str,
    source: str,
) -> PlatformResult:
    return PlatformResult(
        task_id=task.task_id,
        platform=task.platform,
        tenant_id=task.tenant_id,
        output=None,
        success=False,
        error=error,
        memory_entries=memory.snapshot(),
        log_entries=tuple(logs),
        metadata={"source": source},
    )


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, tuple | list):
        return [_json_safe(item) for item in value]
    if isinstance(value, set):
        return sorted(_json_safe(item) for item in value)
    if hasattr(value, "to_dict") and callable(value.to_dict):
        return value.to_dict()
    return value


def _normalize_platform(platform: str) -> str:
    normalized = platform.strip()
    if not normalized:
        raise ValueError("platform is required")
    return normalized


def _validate_required_text(value: str, field_name: str) -> None:
    if not value.strip():
        raise ValueError(f"{field_name} is required")


__all__ = [
    "DualPlatformExecutor",
    "DualPlatformRunResult",
    "PlatformExecutionContext",
    "PlatformHandler",
    "PlatformHandlerProtocol",
    "PlatformLogEntry",
    "PlatformMemoryBuffer",
    "PlatformMemoryRecord",
    "PlatformResult",
    "PlatformTask",
]


def _sync_parent_package_exports() -> None:
    import sys

    parent = sys.modules.get("triple_hybrid_rag.agents")
    if parent is None:
        return
    for name in __all__:
        setattr(parent, name, globals()[name])


_sync_parent_package_exports()
