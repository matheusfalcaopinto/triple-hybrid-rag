"""Dependency-light autonomous orchestration loop.

The loop consumes local work items, runs injectable planning/fetch/extract/write
stages, records structured results, queues follow-up gaps, and exposes stable
lifecycle status suitable for tests and safe CLI invocations.
"""

from __future__ import annotations

import asyncio
import inspect
from collections import deque
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from types import MappingProxyType
from typing import Any, Protocol, cast
from uuid import NAMESPACE_URL, uuid5


class LoopLifecycleState(str, Enum):
    """Runtime lifecycle states for the autonomous loop."""

    STOPPED = "stopped"
    RUNNING = "running"


@dataclass(frozen=True)
class OrchestrationWorkItem:
    """One tenant-scoped unit of autonomous investigation or work."""

    item_id: str
    objective: str
    tenant_id: str = "default"
    source: str = "local"
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_required_text(self.item_id, "item_id")
        _validate_required_text(self.objective, "objective")
        _validate_required_text(self.tenant_id, "tenant_id")
        _validate_required_text(self.source, "source")
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    def to_dict(self) -> dict[str, Any]:
        """Return a deterministic JSON-compatible representation."""

        return {
            "item_id": self.item_id,
            "objective": self.objective,
            "tenant_id": self.tenant_id,
            "source": self.source,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class OrchestrationPlan:
    """Planning output consumed by the fetch stage."""

    objective: str
    steps: tuple[str, ...]
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_required_text(self.objective, "objective")
        if not self.steps:
            raise ValueError("steps are required")
        object.__setattr__(
            self, "steps", tuple(step.strip() for step in self.steps if step.strip())
        )
        if not self.steps:
            raise ValueError("steps are required")
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    def to_dict(self) -> dict[str, Any]:
        """Return a deterministic JSON-compatible representation."""

        return {
            "objective": self.objective,
            "steps": list(self.steps),
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class OrchestrationGap:
    """Follow-up gap detected after writing extracted evidence."""

    objective: str
    tenant_id: str = "default"
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_required_text(self.objective, "objective")
        _validate_required_text(self.tenant_id, "tenant_id")
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    def to_work_item(self, parent: OrchestrationWorkItem, index: int) -> OrchestrationWorkItem:
        """Convert the gap into a deterministic follow-up work item."""

        if self.tenant_id != parent.tenant_id:
            raise ValueError("gap tenant_id must match parent work item tenant_id")
        item_id = stable_work_item_id(parent.tenant_id, self.objective, parent.item_id, index)
        return OrchestrationWorkItem(
            item_id=item_id,
            objective=self.objective,
            tenant_id=parent.tenant_id,
            source="gap_detector",
            metadata={"parent_item_id": parent.item_id, **dict(self.metadata)},
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a deterministic JSON-compatible representation."""

        return {
            "objective": self.objective,
            "tenant_id": self.tenant_id,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class OrchestrationWriteResult:
    """Structured writer output for one work item."""

    success: bool = True
    record_id: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    def to_dict(self) -> dict[str, Any]:
        """Return a deterministic JSON-compatible representation."""

        return {
            "success": self.success,
            "record_id": self.record_id,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class OrchestrationIterationResult:
    """Stable result for one processed loop work item."""

    item: OrchestrationWorkItem
    plan: OrchestrationPlan | None
    fetched: Mapping[str, Any] | Sequence[Any] | str | None
    extracted: Mapping[str, Any] | Sequence[Any] | str | None
    write_result: OrchestrationWriteResult | None
    follow_up_items: tuple[OrchestrationWorkItem, ...] = ()
    success: bool = True
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a deterministic JSON-compatible representation."""

        return {
            "item": self.item.to_dict(),
            "plan": self.plan.to_dict() if self.plan is not None else None,
            "fetched": _json_safe(self.fetched),
            "extracted": _json_safe(self.extracted),
            "write_result": self.write_result.to_dict() if self.write_result is not None else None,
            "follow_up_items": [item.to_dict() for item in self.follow_up_items],
            "success": self.success,
            "error": self.error,
        }


@dataclass(frozen=True)
class OrchestrationLoopStatus:
    """Explicit lifecycle and progress status for the loop."""

    state: LoopLifecycleState = LoopLifecycleState.STOPPED
    iteration_count: int = 0
    processed_count: int = 0
    queued_followups: int = 0
    queue_depth: int = 0
    stop_requested: bool = False
    last_error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a deterministic JSON-compatible representation."""

        return {
            "state": self.state.value,
            "iteration_count": self.iteration_count,
            "processed_count": self.processed_count,
            "queued_followups": self.queued_followups,
            "queue_depth": self.queue_depth,
            "stop_requested": self.stop_requested,
            "last_error": self.last_error,
        }


@dataclass(frozen=True)
class OrchestrationLoopRunResult:
    """Aggregated result for a bounded loop run."""

    status: OrchestrationLoopStatus
    results: tuple[OrchestrationIterationResult, ...]
    reason: str

    @property
    def success(self) -> bool:
        """Return whether every processed item succeeded."""

        return all(result.success for result in self.results)

    def to_dict(self) -> dict[str, Any]:
        """Return a deterministic JSON-compatible representation."""

        return {
            "success": self.success,
            "reason": self.reason,
            "status": self.status.to_dict(),
            "results": [result.to_dict() for result in self.results],
        }


class OrchestrationQueueProtocol(Protocol):
    """Minimal queue seam consumed by the autonomous loop."""

    def pop_next(self) -> OrchestrationWorkItem | None:
        """Return the next work item or ``None`` when idle."""
        ...

    def enqueue(self, item: OrchestrationWorkItem) -> None:
        """Append a follow-up work item."""
        ...

    def depth(self) -> int:
        """Return the current queue depth."""
        ...


class InvestigationQueueProtocol(Protocol):
    """Structural subset of Task 8.7 investigation queues consumed by the loop."""

    def pop_next(self, **kwargs: Any) -> Any:
        """Return an investigation pop result with item/dispatch metadata."""
        ...

    def state(self) -> Any:
        """Return a deterministic queue state snapshot when available."""
        ...


type PlannerCallable = Callable[
    [OrchestrationWorkItem], OrchestrationPlan | Mapping[str, Any] | Awaitable[Any]
]
type FetcherCallable = Callable[[OrchestrationWorkItem, OrchestrationPlan], Any | Awaitable[Any]]
type ExtractorCallable = Callable[
    [OrchestrationWorkItem, OrchestrationPlan, Any], Any | Awaitable[Any]
]
type WriterCallable = Callable[
    [OrchestrationWorkItem, OrchestrationPlan, Any],
    OrchestrationWriteResult | Mapping[str, Any] | bool | Awaitable[Any],
]
type GapDetectorCallable = Callable[
    [OrchestrationWorkItem, OrchestrationPlan, Any, OrchestrationWriteResult],
    Sequence[OrchestrationGap | OrchestrationWorkItem | Mapping[str, Any] | str] | Awaitable[Any],
]
type SleeperCallable = Callable[[float], None | Awaitable[None]]
type IterationCallback = Callable[
    [OrchestrationIterationResult, Sequence[OrchestrationWorkItem], OrchestrationLoopStatus],
    None | Awaitable[None],
]


class InMemoryOrchestrationQueue:
    """Deterministic FIFO queue for local loop tests and CLI safety."""

    def __init__(self, items: Iterable[OrchestrationWorkItem] | None = None) -> None:
        self._items: deque[OrchestrationWorkItem] = deque(items or ())

    def pop_next(self) -> OrchestrationWorkItem | None:
        """Return the next work item or ``None`` when empty."""

        if not self._items:
            return None
        return self._items.popleft()

    def enqueue(self, item: OrchestrationWorkItem) -> None:
        """Append a work item to the queue."""

        self._items.append(item)

    def depth(self) -> int:
        """Return the current queue depth."""

        return len(self._items)

    def snapshot(self) -> tuple[OrchestrationWorkItem, ...]:
        """Return queued items without mutating the queue."""

        return tuple(self._items)


class InvestigationQueueAdapter:
    """Adapt Task 8.7 investigation queue pop results into loop work items."""

    def __init__(
        self,
        investigation_queue: InvestigationQueueProtocol,
        *,
        tenant_id: str | None = None,
        now: Any = None,
        lease_owner: str = "autonomous-orchestration-loop",
    ) -> None:
        self._investigation_queue = investigation_queue
        self._tenant_id = tenant_id
        self._now = now
        self._lease_owner = lease_owner
        self._follow_ups: deque[OrchestrationWorkItem] = deque()

    def pop_next(self) -> OrchestrationWorkItem | None:
        """Lease the next investigation item and adapt it for loop processing."""

        if self._follow_ups:
            return self._follow_ups.popleft()
        kwargs: dict[str, Any] = {"lease_owner": self._lease_owner}
        if self._tenant_id is not None:
            kwargs["tenant_id"] = self._tenant_id
        if self._now is not None:
            kwargs["now"] = self._now
        return work_item_from_investigation_pop(self._investigation_queue.pop_next(**kwargs))

    def enqueue(self, item: OrchestrationWorkItem) -> None:
        """Queue loop-generated follow-ups locally without mutating graph storage."""

        self._follow_ups.append(item)

    def depth(self) -> int:
        """Return local follow-ups plus pending investigation queue depth."""

        return len(self._follow_ups) + _investigation_pending_depth(self._investigation_queue)

    def snapshot(self) -> tuple[OrchestrationWorkItem, ...]:
        """Return locally queued follow-ups without mutating the adapter."""

        return tuple(self._follow_ups)


class AutonomousOrchestrationLoop:
    """Bounded autonomous loop with deterministic lifecycle controls."""

    def __init__(
        self,
        *,
        queue: OrchestrationQueueProtocol | None = None,
        planner: PlannerCallable | None = None,
        fetcher: FetcherCallable | None = None,
        extractor: ExtractorCallable | None = None,
        writer: WriterCallable | None = None,
        gap_detector: GapDetectorCallable | None = None,
        on_iteration_result: IterationCallback | None = None,
        sleeper: SleeperCallable | None = None,
        sleep_seconds: float = 0.0,
    ) -> None:
        if sleep_seconds < 0:
            raise ValueError("sleep_seconds must be greater than or equal to 0")
        self._queue = queue or InMemoryOrchestrationQueue()
        self._planner = planner or _default_planner
        self._fetcher = fetcher or _default_fetcher
        self._extractor = extractor or _default_extractor
        self._writer = writer or _default_writer
        self._gap_detector = gap_detector or _default_gap_detector
        self._on_iteration_result = on_iteration_result
        self._sleeper = sleeper or asyncio.sleep
        self._sleep_seconds = sleep_seconds
        self._status = OrchestrationLoopStatus(queue_depth=self._queue.depth())

    def status(self) -> OrchestrationLoopStatus:
        """Return the latest lifecycle status."""

        self._status = replace(self._status, queue_depth=self._queue.depth())
        return self._status

    def stop(self) -> OrchestrationLoopStatus:
        """Request loop stop and return stopped status immediately."""

        self._status = replace(
            self._status,
            state=LoopLifecycleState.STOPPED,
            stop_requested=True,
            queue_depth=self._queue.depth(),
        )
        return self._status

    async def start(
        self,
        *,
        max_iterations: int | None = 1,
        stop_when_idle: bool = True,
    ) -> OrchestrationLoopRunResult:
        """Start a bounded loop run."""

        return await self.run(max_iterations=max_iterations, stop_when_idle=stop_when_idle)

    async def run(
        self,
        *,
        max_iterations: int | None = 1,
        stop_when_idle: bool = True,
    ) -> OrchestrationLoopRunResult:
        """Run the autonomous loop with optional iteration bounds.

        Args:
            max_iterations: Maximum poll/process iterations. ``None`` allows an
                unbounded loop until ``stop()`` is requested.
            stop_when_idle: Stop as soon as the queue is empty.

        Returns:
            Aggregated result with final status and per-item outputs.
        """

        if max_iterations is not None and max_iterations < 0:
            raise ValueError("max_iterations must be greater than or equal to 0")

        self._status = replace(
            self._status,
            state=LoopLifecycleState.RUNNING,
            stop_requested=False,
            queue_depth=self._queue.depth(),
        )
        results: list[OrchestrationIterationResult] = []
        reason = "max_iterations_reached"

        while not self._status.stop_requested:
            if max_iterations is not None and self._status.iteration_count >= max_iterations:
                reason = "max_iterations_reached"
                break

            self._status = replace(
                self._status,
                iteration_count=self._status.iteration_count + 1,
                queue_depth=self._queue.depth(),
            )
            item = self._queue.pop_next()
            if item is None:
                reason = "idle"
                if stop_when_idle:
                    break
                await self._sleep()
                continue

            result = await self._process_item(item)
            results.append(result)
            last_error = result.error if not result.success else self._status.last_error
            self._status = replace(
                self._status,
                processed_count=self._status.processed_count + 1,
                queued_followups=self._status.queued_followups + len(result.follow_up_items),
                last_error=last_error,
                queue_depth=self._queue.depth(),
            )
            await self._notify_iteration(result)
            await self._sleep()

        if self._status.stop_requested:
            reason = "stopped"
        self._status = replace(
            self._status,
            state=LoopLifecycleState.STOPPED,
            queue_depth=self._queue.depth(),
        )
        return OrchestrationLoopRunResult(
            status=self._status, results=tuple(results), reason=reason
        )

    async def _process_item(self, item: OrchestrationWorkItem) -> OrchestrationIterationResult:
        plan: OrchestrationPlan | None = None
        fetched: Any = None
        extracted: Any = None
        write_result: OrchestrationWriteResult | None = None
        try:
            plan = _coerce_plan(await _call_maybe_async(self._planner, item), item)
            fetched = await _call_maybe_async(self._fetcher, item, plan)
            extracted = await _call_maybe_async(self._extractor, item, plan, fetched)
            write_result = _coerce_write_result(
                await _call_maybe_async(self._writer, item, plan, extracted), item
            )
            raw_gaps = await _call_maybe_async(
                self._gap_detector, item, plan, extracted, write_result
            )
            follow_ups = _coerce_follow_ups(raw_gaps, item)
            for follow_up in follow_ups:
                self._queue.enqueue(follow_up)
            return OrchestrationIterationResult(
                item=item,
                plan=plan,
                fetched=cast(Mapping[str, Any] | Sequence[Any] | str | None, fetched),
                extracted=cast(Mapping[str, Any] | Sequence[Any] | str | None, extracted),
                write_result=write_result,
                follow_up_items=follow_ups,
            )
        except Exception as exc:  # noqa: BLE001
            return OrchestrationIterationResult(
                item=item,
                plan=plan,
                fetched=cast(Mapping[str, Any] | Sequence[Any] | str | None, fetched),
                extracted=cast(Mapping[str, Any] | Sequence[Any] | str | None, extracted),
                write_result=write_result,
                success=False,
                error=f"{type(exc).__name__}: {exc}"[:500],
            )

    async def _notify_iteration(self, result: OrchestrationIterationResult) -> None:
        if self._on_iteration_result is None:
            return
        snapshot = self._queue_snapshot()
        callback_result = self._on_iteration_result(result, snapshot, self._status)
        if inspect.isawaitable(callback_result):
            await callback_result

    def _queue_snapshot(self) -> tuple[OrchestrationWorkItem, ...]:
        snapshot = getattr(self._queue, "snapshot", None)
        if callable(snapshot):
            value = snapshot()
            if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
                return tuple(item for item in value if isinstance(item, OrchestrationWorkItem))
        return ()

    async def _sleep(self) -> None:
        if self._sleep_seconds <= 0:
            return
        result = self._sleeper(self._sleep_seconds)
        if inspect.isawaitable(result):
            await result


def stable_work_item_id(
    tenant_id: str, objective: str, parent_item_id: str = "", index: int = 0
) -> str:
    """Return a stable UUIDv5 work-item id."""

    return str(uuid5(NAMESPACE_URL, ":".join((tenant_id, objective, parent_item_id, str(index)))))


def work_item_from_investigation_pop(pop_result: Any) -> OrchestrationWorkItem | None:
    """Adapt an ``InvestigationPopResult`` into an orchestration work item.

    The adapter is structural to avoid importing graph modules from the agent
    package. Empty or disabled queue pop results return ``None`` deterministically.
    """

    item = getattr(pop_result, "item", None)
    if item is None:
        return None
    dispatch = getattr(pop_result, "dispatch", None)
    item_record = _record_dict(item)
    dispatch_record = _record_dict(dispatch) if dispatch is not None else {}
    queue_item_id = str(item_record.get("item_id", getattr(item, "item_id", "")))
    tenant_id = str(item_record.get("tenant_id", getattr(item, "tenant_id", "default")))
    objective = str(item_record.get("topic", getattr(item, "topic", "investigation")))
    dispatch_id = dispatch_record.get("dispatch_id")
    work_item_id = (
        str(dispatch_id) if isinstance(dispatch_id, str) and dispatch_id else queue_item_id
    )
    metadata: dict[str, Any] = {
        "queue_item_id": queue_item_id,
        "dispatch_id": dispatch_id,
        "pop_reason": str(getattr(pop_result, "reason", "leased")),
        "investigation_item": item_record,
        "investigation_dispatch": dispatch_record or None,
    }
    for key in (
        "topic_key",
        "priority_score",
        "contradiction_count",
        "source_credibility_gap",
    ):
        if key in item_record:
            metadata[key] = item_record[key]
    if "agent_kind" in dispatch_record:
        metadata["agent_kind"] = dispatch_record["agent_kind"]
    return OrchestrationWorkItem(
        item_id=work_item_id,
        objective=objective,
        tenant_id=tenant_id,
        source="investigation_queue",
        metadata=metadata,
    )


def default_loop_status() -> OrchestrationLoopStatus:
    """Return a safe stopped status for CLI-only status checks."""

    return AutonomousOrchestrationLoop().status()


def _investigation_pending_depth(investigation_queue: InvestigationQueueProtocol) -> int:
    state = investigation_queue.state()
    pending_count = getattr(state, "pending_count", 0)
    return int(pending_count) if isinstance(pending_count, int) else 0


def _record_dict(value: Any) -> dict[str, Any]:
    if value is None:
        return {}
    to_record = getattr(value, "to_record", None)
    if callable(to_record):
        record = to_record()
        if isinstance(record, Mapping):
            return cast(dict[str, Any], _json_safe(dict(cast(Mapping[str, Any], record))))
        return {}
    if isinstance(value, Mapping):
        return cast(dict[str, Any], _json_safe(dict(value)))
    return {}


async def _call_maybe_async(function: Callable[..., Any], *args: Any) -> Any:
    result = function(*args)
    if inspect.isawaitable(result):
        return await result
    return result


def _default_planner(item: OrchestrationWorkItem) -> OrchestrationPlan:
    return OrchestrationPlan(
        objective=item.objective,
        steps=(f"Investigate {item.objective}",),
        metadata={"source": "deterministic_default"},
    )


def _default_fetcher(item: OrchestrationWorkItem, plan: OrchestrationPlan) -> Mapping[str, Any]:
    del item, plan
    raise RuntimeError("dependency_unavailable: orchestration fetcher is not configured")


def _default_extractor(
    item: OrchestrationWorkItem,
    plan: OrchestrationPlan,
    fetched: Any,
) -> Mapping[str, Any]:
    del item, plan, fetched
    raise RuntimeError("dependency_unavailable: orchestration extractor is not configured")


def _default_writer(
    item: OrchestrationWorkItem,
    plan: OrchestrationPlan,
    extracted: Any,
) -> OrchestrationWriteResult:
    del item, plan, extracted
    raise RuntimeError("dependency_unavailable: orchestration writer is not configured")


def _default_gap_detector(
    item: OrchestrationWorkItem,
    plan: OrchestrationPlan,
    extracted: Any,
    write_result: OrchestrationWriteResult,
) -> tuple[OrchestrationGap, ...]:
    del item, plan, extracted, write_result
    return ()


def _coerce_plan(raw_plan: Any, item: OrchestrationWorkItem) -> OrchestrationPlan:
    if isinstance(raw_plan, OrchestrationPlan):
        return raw_plan
    if isinstance(raw_plan, Mapping):
        objective = raw_plan.get("objective", item.objective)
        steps = raw_plan.get("steps", (item.objective,))
        metadata = raw_plan.get("metadata", {})
        step_values: tuple[str, ...]
        if isinstance(steps, str):
            step_values = (steps,)
        elif isinstance(steps, Sequence):
            step_values = tuple(str(step) for step in steps)
        else:
            step_values = (item.objective,)
        return OrchestrationPlan(
            objective=str(objective),
            steps=step_values,
            metadata=dict(cast(Mapping[str, Any], metadata))
            if isinstance(metadata, Mapping)
            else {},
        )
    if isinstance(raw_plan, str) and raw_plan.strip():
        return OrchestrationPlan(objective=item.objective, steps=(raw_plan.strip(),))
    raise ValueError("planner returned an invalid plan")


def _coerce_write_result(raw_result: Any, item: OrchestrationWorkItem) -> OrchestrationWriteResult:
    if isinstance(raw_result, OrchestrationWriteResult):
        return raw_result
    if isinstance(raw_result, bool):
        return OrchestrationWriteResult(success=raw_result)
    if isinstance(raw_result, Mapping):
        metadata = raw_result.get("metadata", {})
        return OrchestrationWriteResult(
            success=bool(raw_result.get("success", True)),
            record_id=cast(str | None, raw_result.get("record_id")),
            metadata=dict(cast(Mapping[str, Any], metadata))
            if isinstance(metadata, Mapping)
            else {},
        )
    return OrchestrationWriteResult(
        success=True,
        record_id=stable_work_item_id(item.tenant_id, item.objective, item.item_id, 0),
        metadata={"source": "coerced_writer_output"},
    )


def _coerce_follow_ups(
    raw_gaps: Any, parent: OrchestrationWorkItem
) -> tuple[OrchestrationWorkItem, ...]:
    if raw_gaps is None:
        return ()
    if isinstance(raw_gaps, str):
        gap_values: Sequence[Any] = (raw_gaps,)
    elif isinstance(raw_gaps, Sequence):
        gap_values = raw_gaps
    else:
        raise ValueError("gap detector returned invalid follow-ups")

    follow_ups: list[OrchestrationWorkItem] = []
    for index, gap in enumerate(gap_values, start=1):
        if isinstance(gap, OrchestrationWorkItem):
            if gap.tenant_id != parent.tenant_id:
                raise ValueError("follow-up work item tenant_id must match parent tenant_id")
            follow_ups.append(gap)
        elif isinstance(gap, OrchestrationGap):
            follow_ups.append(gap.to_work_item(parent, index))
        elif isinstance(gap, str) and gap.strip():
            follow_ups.append(
                OrchestrationGap(gap.strip(), parent.tenant_id).to_work_item(parent, index)
            )
        elif isinstance(gap, Mapping):
            objective = str(gap.get("objective", "")).strip()
            if not objective:
                raise ValueError("gap objective is required")
            tenant_id = str(gap.get("tenant_id", parent.tenant_id)).strip() or parent.tenant_id
            metadata = gap.get("metadata", {})
            follow_ups.append(
                OrchestrationGap(
                    objective=objective,
                    tenant_id=tenant_id,
                    metadata=dict(cast(Mapping[str, Any], metadata))
                    if isinstance(metadata, Mapping)
                    else {},
                ).to_work_item(parent, index)
            )
    return tuple(follow_ups)


def _json_safe(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_json_safe(item) for item in value]
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, Enum):
        return value.value
    return value


def _validate_required_text(value: str, field_name: str) -> None:
    if not value or not value.strip():
        raise ValueError(f"{field_name} is required")


__all__ = [
    "AutonomousOrchestrationLoop",
    "InMemoryOrchestrationQueue",
    "InvestigationQueueAdapter",
    "InvestigationQueueProtocol",
    "LoopLifecycleState",
    "OrchestrationGap",
    "OrchestrationIterationResult",
    "OrchestrationLoopRunResult",
    "OrchestrationLoopStatus",
    "IterationCallback",
    "OrchestrationPlan",
    "OrchestrationQueueProtocol",
    "OrchestrationWorkItem",
    "OrchestrationWriteResult",
    "default_loop_status",
    "stable_work_item_id",
    "work_item_from_investigation_pop",
]
