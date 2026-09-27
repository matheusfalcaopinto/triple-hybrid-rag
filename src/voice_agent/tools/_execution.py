"""Owned in-process tool execution sessions.

This module is the root runtime's bounded R05A repair. It is intentionally
in-memory: it prevents unsafe redispatch inside one owned live session, but it
does not claim process-crash or destination-level idempotency.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
import hashlib
import inspect
import json
import logging
import math
import threading
import time
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, cast

from voice_agent.tools._crm_scope import CrmScopeError, require_crm_scope

logger = logging.getLogger("voice_agent.tools._execution")


class ToolEffectClass(str, Enum):
    READ = "read"
    LOCAL_CONTROL = "local_control"
    MUTATION_OR_UNKNOWN = "mutation_or_unknown"


class AttemptState(str, Enum):
    PENDING = "pending"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    UNCERTAIN = "uncertain"


class EffectStatus(str, Enum):
    NOT_STARTED = "not_started"
    UNKNOWN = "unknown"
    REPORTED_COMPLETE = "reported_complete"


@dataclass(frozen=True, slots=True)
class ToolExecutionAuthority:
    tenant_id: str | None = None
    agent_id: str | None = None
    crm_org_id: str | None = None
    crm_scope_source: str | None = None
    call_test_run_id: str | None = None
    call_test_binding_id: str | None = None


@dataclass(frozen=True, slots=True)
class ToolAttemptSnapshot:
    attempt_id: str
    operation_status: str
    effect_status: str
    retryable: bool
    uncertain: bool
    error: str | None = None


@dataclass(frozen=True, slots=True)
class ToolExecutionSnapshot:
    session_id: str
    closed: bool
    mutation_fenced: bool
    cached_mutations: int
    pending_mutations: int
    coordinator: dict[str, int]


@dataclass(slots=True)
class _AttemptRecord:
    source_module: str
    tool_name: str
    invocation_id: str
    digest: str
    attempt_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    state: AttemptState = AttemptState.PENDING
    effect_status: EffectStatus = EffectStatus.NOT_STARTED
    result: dict[str, Any] | None = None
    started: bool = False
    underlying_done: bool = False
    completion_time: float | None = None
    future: concurrent.futures.Future[Any] | None = None
    task: asyncio.Task[Any] | None = None
    cancel_requested: bool = False

    def snapshot(self) -> ToolAttemptSnapshot:
        uncertain = self.state == AttemptState.UNCERTAIN
        return ToolAttemptSnapshot(
            attempt_id=self.attempt_id,
            operation_status=self.state.value,
            effect_status=self.effect_status.value,
            retryable=False,
            uncertain=uncertain,
            error=self.result.get("error") if self.result else None,
        )


@dataclass(slots=True)
class _Admission:
    kind: ToolEffectClass
    future: concurrent.futures.Future[Any] | None = None
    released: bool = False


class ToolWorkCoordinator:
    """Bounded process-local work coordinator for root tool execution."""

    _ROOTED_WORK: dict[int, tuple[Any, tuple[Any, ...]]] = {}
    _ROOTED_WORK_LOCK = threading.Lock()

    def __init__(
        self,
        *,
        ordinary_admission_limit: int = 32,
        ordinary_max_workers: int = 8,
        local_control_admission_limit: int = 1,
    ) -> None:
        self._ordinary_limit = max(1, ordinary_admission_limit)
        self._control_limit = max(1, local_control_admission_limit)
        self._ordinary = concurrent.futures.ThreadPoolExecutor(
            max_workers=max(1, ordinary_max_workers),
            thread_name_prefix="voice-tool",
        )
        self._control = concurrent.futures.ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="voice-tool-control",
        )
        self._lock = threading.Lock()
        self._ordinary_admitted = 0
        self._control_admitted = 0

    def try_admit(self, effect: ToolEffectClass) -> _Admission | None:
        with self._lock:
            if effect == ToolEffectClass.LOCAL_CONTROL:
                if self._control_admitted >= self._control_limit:
                    return None
                self._control_admitted += 1
            else:
                if self._ordinary_admitted >= self._ordinary_limit:
                    return None
                self._ordinary_admitted += 1
        return _Admission(kind=effect)

    def submit(
        self,
        admission: _Admission,
        func: Callable[..., Any],
        kwargs: Mapping[str, Any],
        *,
        release_on_done: bool = True,
    ) -> concurrent.futures.Future[Any]:
        ctx = contextvars.copy_context()

        def run_in_context() -> Any:
            return ctx.run(func, **dict(kwargs))

        future = self._executor_for(admission.kind).submit(run_in_context)
        admission.future = future
        if release_on_done:
            future.add_done_callback(lambda _future: self.release(admission))
        return future

    def release(self, admission: _Admission) -> None:
        with self._lock:
            if admission.released:
                return
            admission.released = True
            if admission.kind == ToolEffectClass.LOCAL_CONTROL:
                self._control_admitted = max(0, self._control_admitted - 1)
            else:
                self._ordinary_admitted = max(0, self._ordinary_admitted - 1)

    def retain_until_done(self, work: Any, *owners: Any) -> None:
        """Root unfinished work and its owners until completion callback runs."""
        if work.done():
            self._consume_terminal_work(work)
            return
        key = id(work)
        owner_refs = tuple(owner for owner in owners if owner is not None)
        with self._ROOTED_WORK_LOCK:
            self._ROOTED_WORK[key] = (work, owner_refs)

        def discard(done_work: Any) -> None:
            with self._ROOTED_WORK_LOCK:
                self._ROOTED_WORK.pop(key, None)
            self._consume_terminal_work(done_work)

        try:
            work.add_done_callback(discard)
        except RuntimeError:
            if work.done():
                with self._ROOTED_WORK_LOCK:
                    self._ROOTED_WORK.pop(key, None)
                self._consume_terminal_work(work)
            return

        if work.done():
            discard(work)

    def release_retained_work(self, work: Any) -> None:
        with self._ROOTED_WORK_LOCK:
            self._ROOTED_WORK.pop(id(work), None)

    def _consume_terminal_work(self, work: Any) -> None:
        if isinstance(work, (asyncio.Future, concurrent.futures.Future)):
            try:
                work.result()
            except (asyncio.CancelledError, concurrent.futures.CancelledError, Exception):
                pass

    def snapshot(self) -> dict[str, int]:
        with self._lock:
            return {
                "ordinary_admitted": self._ordinary_admitted,
                "ordinary_limit": self._ordinary_limit,
                "control_admitted": self._control_admitted,
                "control_limit": self._control_limit,
            }

    def shutdown(self) -> None:
        self._ordinary.shutdown(wait=False, cancel_futures=True)
        self._control.shutdown(wait=False, cancel_futures=True)

    def _executor_for(self, effect: ToolEffectClass) -> concurrent.futures.Executor:
        if effect == ToolEffectClass.LOCAL_CONTROL:
            return self._control
        return self._ordinary


_DEFAULT_COORDINATOR = ToolWorkCoordinator()


READ_EFFECTS = frozenset(
    {
        ("voice_agent.tools.server", "get_current_time"),
        ("voice_agent.tools.server", "calculate"),
        ("voice_agent.tools.server", "format_date"),
        ("voice_agent.tools.weather", "get_weather"),
        ("voice_agent.tools.crm_customer", "get_customer_by_phone"),
        ("voice_agent.tools.crm_customer", "get_customer_by_id"),
        ("voice_agent.tools.crm_customer", "search_customers"),
        ("voice_agent.tools.crm_facts", "get_customer_facts"),
        ("voice_agent.tools.crm_facts", "get_facts_by_type"),
        ("voice_agent.tools.crm_facts", "search_customers_by_fact"),
        ("voice_agent.tools.crm_calls", "get_call_history"),
        ("voice_agent.tools.crm_calls", "get_last_call"),
        ("voice_agent.tools.crm_calls", "get_calls_by_outcome"),
        ("voice_agent.tools.crm_calls", "get_transcript"),
        ("voice_agent.tools.crm_tasks", "get_pending_tasks"),
        ("voice_agent.tools.crm_tasks", "get_all_pending_tasks"),
        ("voice_agent.tools.crm_tasks", "get_overdue_tasks"),
        ("voice_agent.tools.crm_knowledge", "search_knowledge_base"),
        ("voice_agent.tools.crm_knowledge", "get_knowledge_by_category"),
        ("voice_agent.tools.crm_knowledge", "get_knowledge_by_id"),
        ("voice_agent.tools.crm_knowledge", "list_categories"),
        ("voice_agent.tools.crm_scripts", "get_call_script"),
        ("voice_agent.tools.crm_scripts", "get_all_call_scripts"),
        ("voice_agent.tools.crm_scripts", "get_objection_handler"),
        ("voice_agent.tools.crm_scripts", "list_objections"),
    }
)

LOCAL_CONTROL_EFFECTS = frozenset(
    {
        ("voice_agent.tools.crm_call_management", "end_call"),
        ("voice_agent.tools.call_controls", "wait_for_user"),
    }
)


def classify_effect(metadata: Any) -> ToolEffectClass:
    key = (metadata.source_module, metadata.name)
    if key in LOCAL_CONTROL_EFFECTS:
        return ToolEffectClass.LOCAL_CONTROL
    if key in READ_EFFECTS:
        return ToolEffectClass.READ
    return ToolEffectClass.MUTATION_OR_UNKNOWN


def default_coordinator() -> ToolWorkCoordinator:
    return _DEFAULT_COORDINATOR


def normalize_timeout_seconds(value: Any, *, tool_name: str) -> float:
    try:
        timeout = float(value)
    except (TypeError, ValueError):
        timeout = 12.0
    if not math.isfinite(timeout) or timeout <= 0:
        timeout = 12.0
    if tool_name in {"end_call", "get_current_time", "calculate", "format_date"}:
        timeout = min(timeout, 2.0)
    return timeout


def canonical_argument_digest(arguments: Mapping[str, Any]) -> str | None:
    try:
        encoded = json.dumps(
            dict(arguments),
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    except (TypeError, ValueError):
        return None
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _json_copy(value: Any) -> Any:
    """Return an isolated JSON-compatible copy for sticky cached envelopes."""
    return json.loads(json.dumps(value, allow_nan=False, sort_keys=True, separators=(",", ":")))


def _json_dict_copy(value: Mapping[str, Any]) -> dict[str, Any]:
    return cast(dict[str, Any], _json_copy(value))


def response(
    error: str,
    *,
    attempt_id: str | None = None,
    operation_status: str = "failed",
    effect_status: str = EffectStatus.NOT_STARTED.value,
    uncertain: bool = False,
    retryable: bool = False,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "success": False,
        "error": error,
        "operation_status": operation_status,
        "effect_status": effect_status,
        "uncertain": uncertain,
        "retryable": retryable,
    }
    if attempt_id is not None:
        payload["attempt_id"] = attempt_id
    return payload


def uncertain_response(attempt_id: str) -> dict[str, Any]:
    return response(
        "tool_execution_uncertain",
        attempt_id=attempt_id,
        operation_status=AttemptState.UNCERTAIN.value,
        effect_status=EffectStatus.UNKNOWN.value,
        uncertain=True,
        retryable=False,
    )


def pending_response(attempt_id: str) -> dict[str, Any]:
    return response(
        "tool_execution_pending",
        attempt_id=attempt_id,
        operation_status=AttemptState.PENDING.value,
        effect_status=EffectStatus.UNKNOWN.value,
        uncertain=True,
        retryable=False,
    )


class ToolExecutionSession:
    """Trusted live-session capability for one root runtime call."""

    def __init__(
        self,
        *,
        authority: ToolExecutionAuthority,
        call_sid: str = "",
        coordinator: ToolWorkCoordinator | None = None,
        mutation_cache_limit: int = 256,
    ) -> None:
        self.session_id = str(uuid.uuid4())
        self.authority = authority
        self.call_sid = call_sid
        self.coordinator = coordinator or default_coordinator()
        self._mutation_cache_limit = max(1, mutation_cache_limit)
        self._lock = threading.RLock()
        self._closed = False
        self._mutation_fenced = False
        self._attempts: dict[tuple[str, str, str], _AttemptRecord] = {}

    @classmethod
    def from_runtime_context(
        cls,
        context: Any,
        *,
        call_sid: str = "",
        coordinator: ToolWorkCoordinator | None = None,
        mutation_cache_limit: int = 256,
    ) -> ToolExecutionSession:
        authority = _authority_from_context(context)
        return cls(
            authority=authority,
            call_sid=call_sid,
            coordinator=coordinator,
            mutation_cache_limit=mutation_cache_limit,
        )

    @property
    def is_closed(self) -> bool:
        with self._lock:
            return self._closed

    def validate_context(self, context: Any) -> bool:
        try:
            candidate = _authority_from_context(context)
        except CrmScopeError:
            return False
        return candidate == self.authority

    def reserve_mutation(
        self,
        *,
        metadata: Any,
        invocation_id: str,
        arguments: Mapping[str, Any],
    ) -> tuple[str, _AttemptRecord | None, dict[str, Any] | None]:
        digest = canonical_argument_digest(arguments)
        if digest is None:
            return "deny", None, response("tool_arguments_not_json", effect_status="not_started")

        key = (metadata.source_module, metadata.name, invocation_id)
        with self._lock:
            existing = self._attempts.get(key)
            if existing is not None:
                if existing.digest != digest:
                    return "deny", None, response(
                        "tool_invocation_conflict",
                        effect_status=EffectStatus.NOT_STARTED.value,
                    )
                if existing.state == AttemptState.UNCERTAIN:
                    cached = (
                        _json_dict_copy(existing.result)
                        if existing.result is not None
                        else None
                    )
                    return "replay", existing, cached
                if not existing.underlying_done and existing.state == AttemptState.PENDING:
                    return "replay", existing, pending_response(existing.attempt_id)
                cached = (
                    _json_dict_copy(existing.result) if existing.result is not None else None
                )
                return "replay", existing, cached

            if self._closed:
                return "deny", None, response("tool_execution_session_closed")
            if self._mutation_fenced:
                return "deny", None, response("tool_execution_reconciliation_required")
            if any(
                not attempt.underlying_done
                and attempt.state in {AttemptState.PENDING, AttemptState.UNCERTAIN}
                for attempt in self._attempts.values()
            ):
                return "deny", None, response("tool_execution_busy")
            if len(self._attempts) >= self._mutation_cache_limit:
                return "deny", None, response("tool_execution_cache_full")

            record = _AttemptRecord(
                source_module=metadata.source_module,
                tool_name=metadata.name,
                invocation_id=invocation_id,
                digest=digest,
            )
            self._attempts[key] = record
            return "reserved", record, None

    def mark_started(self, record: _AttemptRecord) -> None:
        with self._lock:
            record.started = True
            record.effect_status = EffectStatus.UNKNOWN

    def mark_uncertain(self, record: _AttemptRecord) -> dict[str, Any]:
        with self._lock:
            record.state = AttemptState.UNCERTAIN
            record.effect_status = EffectStatus.UNKNOWN
            record.result = uncertain_response(record.attempt_id)
            self._mutation_fenced = True
            return _json_dict_copy(record.result)

    def mark_completed(
        self,
        record: _AttemptRecord,
        result: dict[str, Any],
        *,
        completed_at: float | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            record.underlying_done = True
            record.completion_time = completed_at or time.monotonic()
            record.future = None
            record.task = None
            if record.state == AttemptState.UNCERTAIN:
                return _json_dict_copy(record.result or uncertain_response(record.attempt_id))
            if result.get("success") is False:
                record.state = AttemptState.UNCERTAIN
                record.effect_status = EffectStatus.UNKNOWN
                record.result = uncertain_response(record.attempt_id)
                self._mutation_fenced = True
            else:
                record.state = AttemptState.SUCCEEDED
                record.effect_status = EffectStatus.REPORTED_COMPLETE
                stored = _json_dict_copy(result)
                stored["attempt_id"] = record.attempt_id
                stored["operation_status"] = record.state.value
                stored["effect_status"] = record.effect_status.value
                record.result = stored
            return _json_dict_copy(record.result)

    def mark_failed_after_entry(self, record: _AttemptRecord) -> dict[str, Any]:
        with self._lock:
            record.underlying_done = True
            record.completion_time = time.monotonic()
            record.future = None
            record.task = None
            record.state = AttemptState.UNCERTAIN
            record.effect_status = EffectStatus.UNKNOWN
            record.result = uncertain_response(record.attempt_id)
            self._mutation_fenced = True
            return _json_dict_copy(record.result)

    def abandon_not_started(self, record: _AttemptRecord) -> None:
        key = (record.source_module, record.tool_name, record.invocation_id)
        with self._lock:
            if not record.started:
                self._attempts.pop(key, None)

    def mark_cancel_requested(self, record: _AttemptRecord) -> bool:
        with self._lock:
            if record.cancel_requested:
                return False
            record.cancel_requested = True
            return True

    def attach_future(self, record: _AttemptRecord, future: concurrent.futures.Future[Any]) -> None:
        with self._lock:
            record.future = future

    def attach_task(self, record: _AttemptRecord, task: asyncio.Task[Any]) -> None:
        with self._lock:
            record.task = task

    def get_attempt(
        self,
        invocation_id: str,
        source_module: str,
        tool_name: str,
    ) -> ToolAttemptSnapshot | None:
        with self._lock:
            record = self._attempts.get((source_module, tool_name, invocation_id))
            return record.snapshot() if record is not None else None

    def get_result(
        self,
        invocation_id: str,
        source_module: str,
        tool_name: str,
    ) -> dict[str, Any] | None:
        with self._lock:
            record = self._attempts.get((source_module, tool_name, invocation_id))
            if record is None or record.result is None:
                return None
            return _json_dict_copy(record.result)

    def snapshot(self) -> ToolExecutionSnapshot:
        with self._lock:
            pending = sum(1 for attempt in self._attempts.values() if not attempt.underlying_done)
            return ToolExecutionSnapshot(
                session_id=self.session_id,
                closed=self._closed,
                mutation_fenced=self._mutation_fenced,
                cached_mutations=len(self._attempts),
                pending_mutations=pending,
                coordinator=self.coordinator.snapshot(),
            )

    def close(self) -> None:
        with self._lock:
            self._closed = True
            attempts = list(self._attempts.values())
        for attempt in attempts:
            if (
                attempt.future is not None
                and not attempt.future.running()
                and not attempt.future.done()
                and self.mark_cancel_requested(attempt)
            ):
                attempt.future.cancel()
            if (
                attempt.task is not None
                and not attempt.task.done()
                and self.mark_cancel_requested(attempt)
            ):
                attempt.task.cancel()


def bind_handler_provenance(
    handler: Callable[..., Any],
    session: ToolExecutionSession,
) -> Callable[..., Any]:
    mutable_handler = cast(Any, handler)
    mutable_handler._voice_agent_execution_session_id = session.session_id
    mutable_handler._voice_agent_execution_session = session
    return handler


def validate_handler_provenance(
    handler: Callable[..., Any],
    session: ToolExecutionSession,
) -> bool:
    return (
        getattr(handler, "_voice_agent_execution_session", None) is session
        and getattr(handler, "_voice_agent_execution_session_id", None) == session.session_id
    )


def _authority_from_context(context: Any) -> ToolExecutionAuthority:
    crm_scope = getattr(context, "crm_scope", None)
    call_test_scope = getattr(context, "call_test_scope", None)
    if crm_scope is not None and call_test_scope is not None:
        raise CrmScopeError("tool_execution_scope_conflict")
    if crm_scope is not None:
        validated_scope = require_crm_scope(crm_scope)
        crm_org_id = str(validated_scope.org_id)
        crm_scope_source = validated_scope.source
    else:
        crm_org_id = None
        crm_scope_source = None
    if call_test_scope is not None:
        call_test_run_id = str(getattr(call_test_scope, "run_id", "") or "")
        call_test_binding_id = str(getattr(call_test_scope, "binding_id", "") or "")
    else:
        call_test_run_id = None
        call_test_binding_id = None
    return ToolExecutionAuthority(
        tenant_id=getattr(context, "tenant_id", None),
        agent_id=getattr(context, "agent_id", None),
        crm_org_id=crm_org_id,
        crm_scope_source=crm_scope_source,
        call_test_run_id=call_test_run_id,
        call_test_binding_id=call_test_binding_id,
    )


def audit_execution_event(
    action: str,
    metadata: Any,
    *,
    effect: ToolEffectClass,
    session: ToolExecutionSession | None = None,
    attempt_id: str | None = None,
    operation_status: str | None = None,
    effect_status: str | None = None,
    duration_ms: float | None = None,
) -> None:
    payload = {
        "action": action,
        "tool": metadata.name,
        "source_module": metadata.source_module,
        "effect": effect.value,
        "session_id": session.session_id if session is not None else None,
        "call_sid": _bounded_call_sid(session.call_sid) if session is not None else None,
        "attempt_id": attempt_id,
        "operation_status": operation_status,
        "effect_status": effect_status,
        "duration_ms": round(duration_ms, 2) if duration_ms is not None else None,
    }
    logger.info("tool_execution_audit %s", payload)


def close_if_coroutine(value: Any) -> bool:
    if inspect.iscoroutine(value):
        value.close()
        return True
    return False


def _bounded_call_sid(call_sid: str) -> str:
    return call_sid[:64]
