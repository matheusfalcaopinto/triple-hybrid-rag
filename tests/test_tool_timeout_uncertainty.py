from __future__ import annotations

import asyncio
import importlib
import logging
import threading
import time
from collections.abc import Awaitable
from dataclasses import replace
from typing import Any
from uuid import UUID

import pytest

from voice_agent.tools._crm_scope import CrmScopeError, ResolvedCrmScope
from voice_agent.tools.policy import ToolMetadata, ToolRuntimeContext, ToolTier

_OWNED_COORDINATORS: list[Any] = []


@pytest.fixture(autouse=True)
def _shutdown_owned_coordinators():
    _OWNED_COORDINATORS.clear()
    yield
    leaked: list[dict[str, int]] = []
    for coordinator in _OWNED_COORDINATORS:
        deadline = time.monotonic() + 2.0
        snapshot = coordinator.snapshot()
        while (
            snapshot["ordinary_admitted"] or snapshot["control_admitted"]
        ) and time.monotonic() < deadline:
            time.sleep(0.01)
            snapshot = coordinator.snapshot()
        if snapshot["ordinary_admitted"] or snapshot["control_admitted"]:
            leaked.append(snapshot)
        coordinator.shutdown()
    assert leaked == []


def _execution_module():
    return importlib.import_module("voice_agent.tools._execution")


def _isolated_server(
    monkeypatch: pytest.MonkeyPatch,
    *,
    allowlist: list[str],
    timeout: str = "0.03",
    mutation_cache_limit: int = 256,
    crm_scope: ResolvedCrmScope | None = None,
):
    monkeypatch.setenv("VOICE_AGENT_TOOL_TIMEOUT_SECONDS", timeout)
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", ",".join(allowlist))
    monkeypatch.setattr(
        "voice_agent.tools.server.MCPToolsServer._load_custom_tools",
        lambda self: None,
    )
    execution = _execution_module()
    coordinator = execution.ToolWorkCoordinator(
        ordinary_admission_limit=32,
        ordinary_max_workers=8,
        local_control_admission_limit=1,
    )
    _OWNED_COORDINATORS.append(coordinator)
    base_context = ToolRuntimeContext(allowlist=frozenset(allowlist), crm_scope=crm_scope)
    session = execution.ToolExecutionSession.from_runtime_context(
        base_context,
        call_sid="CA-R05A",
        coordinator=coordinator,
        mutation_cache_limit=mutation_cache_limit,
    )
    context = replace(base_context, execution_session=session)
    server_module = importlib.import_module("voice_agent.tools.server")
    return server_module.MCPToolsServer(context=context), context, session, coordinator


def _assert_subset(actual: dict[str, Any], expected: dict[str, Any]) -> None:
    for key, value in expected.items():
        assert actual.get(key) == value


def _assert_attempt_id(result: dict[str, Any]) -> str:
    attempt_id = result.get("attempt_id")
    assert isinstance(attempt_id, str)
    assert attempt_id
    return attempt_id


async def _wait_for_async(predicate, *, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.01)
    raise AssertionError("condition was not reached before watchdog expired")


async def _wait_for_thread_event(event: threading.Event, *, timeout: float = 1.0) -> None:
    if not await asyncio.wait_for(asyncio.to_thread(event.wait, timeout), timeout=timeout + 0.1):
        raise AssertionError("thread event was not set before watchdog expired")


def _wait_for_thread(predicate, *, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.01)
    raise AssertionError("condition was not reached before watchdog expired")


def _register_held_sync_tool(
    server: Any,
    *,
    name: str,
    entered: threading.Event,
    release: threading.Event,
    effects: list[str],
    source_module: str = "tests.r05a_timeout_contract",
) -> None:
    def handler(label: str) -> dict[str, Any]:
        entered.set()
        if not release.wait(timeout=2.0):
            raise AssertionError("test watchdog expired before held tool was released")
        effects.append(label)
        return {"success": True, "label": label}

    server.register_tool(
        name=name,
        description="Synthetic held tool",
        parameters={"label": {"type": "string"}},
        required=["label"],
        handler=handler,
        source_module=source_module,
    )


def test_sync_mutation_timeout_reports_uncertainty_before_late_effect(
    monkeypatch: pytest.MonkeyPatch,
):
    server, context, session, _ = _isolated_server(monkeypatch, allowlist=["held_mutation_sync"])
    entered = threading.Event()
    release = threading.Event()
    effects: list[str] = []
    _register_held_sync_tool(
        server,
        name="held_mutation_sync",
        entered=entered,
        release=release,
        effects=effects,
    )

    try:
        result = server.call_tool(
            "held_mutation_sync",
            {"label": "first"},
            context,
            invocation_id="call-1",
        )

        assert entered.is_set()
        _assert_subset(
            result,
            {
                "success": False,
                "error": "tool_execution_uncertain",
                "uncertain": True,
                "retryable": False,
                "operation_status": "uncertain",
                "effect_status": "unknown",
            },
        )
        _assert_attempt_id(result)
        assert effects == []
    finally:
        release.set()
        _wait_for_thread(lambda: effects == ["first"])
        session.close()


@pytest.mark.asyncio
async def test_async_mutation_timeout_reports_uncertainty_before_late_effect(
    monkeypatch: pytest.MonkeyPatch,
):
    server, context, session, _ = _isolated_server(monkeypatch, allowlist=["held_mutation_async"])
    entered = threading.Event()
    release = threading.Event()
    effects: list[str] = []
    _register_held_sync_tool(
        server,
        name="held_mutation_async",
        entered=entered,
        release=release,
        effects=effects,
    )

    try:
        result = await server.call_tool_async(
            "held_mutation_async",
            {"label": "first"},
            context,
            invocation_id="call-1",
        )

        assert entered.is_set()
        _assert_subset(
            result,
            {
                "success": False,
                "error": "tool_execution_uncertain",
                "uncertain": True,
                "operation_status": "uncertain",
                "effect_status": "unknown",
            },
        )
        assert effects == []
    finally:
        release.set()
        await _wait_for_async(lambda: effects == ["first"])
        session.close()


@pytest.mark.asyncio
async def test_same_invocation_replays_original_uncertain_attempt_after_timeout(
    monkeypatch: pytest.MonkeyPatch,
):
    server, context, session, _ = _isolated_server(
        monkeypatch,
        allowlist=["held_replay_after_timeout"],
    )
    entered = threading.Event()
    release = threading.Event()
    effects: list[str] = []
    _register_held_sync_tool(
        server,
        name="held_replay_after_timeout",
        entered=entered,
        release=release,
        effects=effects,
    )

    try:
        first = await server.call_tool_async(
            "held_replay_after_timeout",
            {"label": "same"},
            context,
            invocation_id="call-1",
        )
        replay = await server.call_tool_async(
            "held_replay_after_timeout",
            {"label": "same"},
            context,
            invocation_id="call-1",
        )

        assert replay["operation_status"] == "uncertain"
        assert replay["attempt_id"] == first["attempt_id"]
        assert effects == []
    finally:
        release.set()
        await _wait_for_async(lambda: effects == ["same"])
        session.close()


@pytest.mark.asyncio
async def test_same_invocation_reports_pending_before_deadline(
    monkeypatch: pytest.MonkeyPatch,
):
    server, context, session, _ = _isolated_server(
        monkeypatch,
        allowlist=["held_pending"],
        timeout="1.0",
    )
    entered = threading.Event()
    release = threading.Event()
    effects: list[str] = []
    _register_held_sync_tool(
        server,
        name="held_pending",
        entered=entered,
        release=release,
        effects=effects,
    )

    first = asyncio.create_task(
        server.call_tool_async(
            "held_pending",
            {"label": "same"},
            context,
            invocation_id="call-1",
        )
    )
    try:
        await _wait_for_thread_event(entered)
        pending = await server.call_tool_async(
            "held_pending",
            {"label": "same"},
            context,
            invocation_id="call-1",
        )

        assert pending["operation_status"] == "pending"
        _assert_attempt_id(pending)
        assert effects == []
    finally:
        release.set()
        result = await asyncio.wait_for(first, timeout=2.0)
        assert result["success"] is True
        assert effects == ["same"]
        session.close()


@pytest.mark.asyncio
async def test_changed_arguments_for_same_invocation_conflict_without_payload_leak(
    monkeypatch: pytest.MonkeyPatch,
):
    server, context, session, _ = _isolated_server(
        monkeypatch,
        allowlist=["held_conflict"],
        timeout="1.0",
    )
    entered = threading.Event()
    release = threading.Event()
    effects: list[str] = []
    _register_held_sync_tool(
        server,
        name="held_conflict",
        entered=entered,
        release=release,
        effects=effects,
    )

    first = asyncio.create_task(
        server.call_tool_async(
            "held_conflict",
            {"label": "original-secret"},
            context,
            invocation_id="call-1",
        )
    )
    try:
        await _wait_for_thread_event(entered)
        conflict = await server.call_tool_async(
            "held_conflict",
            {"label": "changed-secret"},
            context,
            invocation_id="call-1",
        )

        _assert_subset(
            conflict,
            {
                "success": False,
                "error": "tool_invocation_conflict",
                "operation_status": "failed",
                "effect_status": "not_started",
            },
        )
        assert "original-secret" not in str(conflict)
        assert "changed-secret" not in str(conflict)
        assert effects == []
    finally:
        release.set()
        await asyncio.wait_for(first, timeout=2.0)
        session.close()


@pytest.mark.asyncio
async def test_different_invocation_is_busy_while_mutation_is_pending(
    monkeypatch: pytest.MonkeyPatch,
):
    server, context, session, _ = _isolated_server(
        monkeypatch,
        allowlist=["held_busy"],
        timeout="1.0",
    )
    entered = threading.Event()
    release = threading.Event()
    effects: list[str] = []
    _register_held_sync_tool(
        server,
        name="held_busy",
        entered=entered,
        release=release,
        effects=effects,
    )

    first = asyncio.create_task(
        server.call_tool_async("held_busy", {"label": "first"}, context, invocation_id="call-1")
    )
    try:
        await _wait_for_thread_event(entered)
        busy = await server.call_tool_async(
            "held_busy",
            {"label": "second"},
            context,
            invocation_id="call-2",
        )

        _assert_subset(
            busy,
            {
                "success": False,
                "error": "tool_execution_busy",
                "effect_status": "not_started",
                "retryable": False,
            },
        )
        assert effects == []
    finally:
        release.set()
        await asyncio.wait_for(first, timeout=2.0)
        session.close()


@pytest.mark.asyncio
async def test_new_invocation_after_unknown_hits_session_wide_fence(
    monkeypatch: pytest.MonkeyPatch,
):
    server, context, session, _ = _isolated_server(monkeypatch, allowlist=["held_fence"])
    entered = threading.Event()
    release = threading.Event()
    effects: list[str] = []
    _register_held_sync_tool(
        server,
        name="held_fence",
        entered=entered,
        release=release,
        effects=effects,
    )

    try:
        await server.call_tool_async("held_fence", {"label": "first"}, context, invocation_id="one")
        fenced = await server.call_tool_async(
            "held_fence",
            {"label": "second"},
            context,
            invocation_id="two",
        )

        _assert_subset(
            fenced,
            {
                "success": False,
                "error": "tool_execution_reconciliation_required",
                "operation_status": "failed",
                "effect_status": "not_started",
            },
        )
        assert effects == []
    finally:
        release.set()
        await _wait_for_async(lambda: effects == ["first"])
        session.close()


@pytest.mark.asyncio
async def test_successful_distinct_invocations_both_execute_before_uncertainty(
    monkeypatch: pytest.MonkeyPatch,
):
    server, context, session, _ = _isolated_server(monkeypatch, allowlist=["successful_mutation"])
    effects: list[str] = []

    def handler(label: str) -> dict[str, Any]:
        effects.append(label)
        return {"success": True, "label": label}

    server.register_tool(
        name="successful_mutation",
        description="Synthetic successful mutation",
        parameters={"label": {"type": "string"}},
        required=["label"],
        handler=handler,
        source_module="tests.r05a_timeout_contract",
    )

    try:
        first = await server.call_tool_async(
            "successful_mutation",
            {"label": "first"},
            context,
            invocation_id="one",
        )
        second = await server.call_tool_async(
            "successful_mutation",
            {"label": "first"},
            context,
            invocation_id="two",
        )

        assert first["success"] is True
        assert first["result"] == {"success": True, "label": "first"}
        assert second["success"] is True
        assert second["result"] == {"success": True, "label": "first"}
        first_attempt = session.get_attempt(
            "one",
            "tests.r05a_timeout_contract",
            "successful_mutation",
        )
        second_attempt = session.get_attempt(
            "two",
            "tests.r05a_timeout_contract",
            "successful_mutation",
        )
        assert first_attempt is not None
        assert second_attempt is not None
        assert first_attempt.attempt_id != second_attempt.attempt_id
        assert effects == ["first", "first"]
    finally:
        session.close()


@pytest.mark.asyncio
async def test_mutation_without_execution_session_denies_before_handler_entry(
    monkeypatch: pytest.MonkeyPatch,
):
    server, _, session, _ = _isolated_server(monkeypatch, allowlist=["needs_session"])
    entered = False

    def handler() -> dict[str, Any]:
        nonlocal entered
        entered = True
        return {"success": True}

    server.register_tool(
        name="needs_session",
        description="Synthetic mutation",
        parameters={},
        handler=handler,
        source_module="tests.r05a_timeout_contract",
    )

    try:
        result = await server.call_tool_async(
            "needs_session",
            {},
            ToolRuntimeContext(allowlist=frozenset({"needs_session"})),
            invocation_id="call-1",
        )

        _assert_subset(
            result,
            {
                "success": False,
                "error": "tool_execution_context_required",
                "effect_status": "not_started",
            },
        )
        assert entered is False
    finally:
        session.close()


@pytest.mark.asyncio
async def test_read_timeout_is_retryable_and_does_not_fence_mutations(
    monkeypatch: pytest.MonkeyPatch,
):
    server, context, session, _ = _isolated_server(
        monkeypatch,
        allowlist=["calculate", "after_read_timeout"],
    )
    entered = threading.Event()
    release = threading.Event()

    def held_calculate(operation: str, a: float, b: float) -> dict[str, Any]:
        entered.set()
        if not release.wait(timeout=2.0):
            raise AssertionError("test watchdog expired before read release")
        return {"success": True, "value": a + b, "operation": operation}

    server.tools["calculate"]["handler"] = held_calculate
    server.register_tool(
        name="after_read_timeout",
        description="Mutation after read timeout",
        parameters={},
        handler=lambda: {"success": True, "effect": "ok"},
        source_module="tests.r05a_timeout_contract",
    )

    try:
        read_result = await server.call_tool_async(
            "calculate",
            {"operation": "add", "a": 1, "b": 2},
            context,
            invocation_id="read-1",
        )
        write_result = await server.call_tool_async(
            "after_read_timeout",
            {},
            context,
            invocation_id="write-1",
        )

        _assert_subset(
            read_result,
            {
                "success": False,
                "uncertain": False,
                "retryable": True,
                "effect_status": "not_started",
            },
        )
        assert "timed out" in read_result["error"]
        assert write_result["success"] is True
    finally:
        release.set()
        await _wait_for_thread_event(entered)
        session.close()


@pytest.mark.asyncio
async def test_async_suppressed_cancellation_returns_uncertainty_at_deadline(
    monkeypatch: pytest.MonkeyPatch,
):
    server, context, session, _ = _isolated_server(
        monkeypatch,
        allowlist=["cancel_suppressing_mutation"],
    )
    entered = asyncio.Event()
    cancellation_seen = asyncio.Event()
    release = asyncio.Event()
    effects: list[str] = []

    async def handler(label: str) -> dict[str, Any]:
        entered.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            cancellation_seen.set()
            await release.wait()
        effects.append(label)
        return {"success": True, "label": label}

    server.register_tool(
        name="cancel_suppressing_mutation",
        description="Synthetic cancellation-suppressing mutation",
        parameters={"label": {"type": "string"}},
        required=["label"],
        handler=handler,
        source_module="tests.r05a_timeout_contract",
    )

    try:
        result = await server.call_tool_async(
            "cancel_suppressing_mutation",
            {"label": "late"},
            context,
            invocation_id="call-1",
        )

        assert entered.is_set()
        await asyncio.wait_for(cancellation_seen.wait(), timeout=1.0)
        assert cancellation_seen.is_set()
        _assert_subset(
            result,
            {
                "success": False,
                "error": "tool_execution_uncertain",
                "uncertain": True,
                "effect_status": "unknown",
            },
        )
        assert effects == []
    finally:
        release.set()
        await _wait_for_async(lambda: effects == ["late"])
        session.close()


@pytest.mark.asyncio
async def test_caller_cancellation_propagates_and_retains_uncertain_fence(
    monkeypatch: pytest.MonkeyPatch,
):
    server, context, session, _ = _isolated_server(
        monkeypatch,
        allowlist=["caller_cancelled"],
        timeout="1.0",
    )
    entered = threading.Event()
    release = threading.Event()
    effects: list[str] = []
    _register_held_sync_tool(
        server,
        name="caller_cancelled",
        entered=entered,
        release=release,
        effects=effects,
    )

    task = asyncio.create_task(
        server.call_tool_async(
            "caller_cancelled",
            {"label": "first"},
            context,
            invocation_id="call-1",
        )
    )
    try:
        await _wait_for_thread_event(entered)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        fenced = await server.call_tool_async(
            "caller_cancelled",
            {"label": "second"},
            context,
            invocation_id="call-2",
        )
        assert fenced["error"] == "tool_execution_reconciliation_required"
        assert effects == []
    finally:
        release.set()
        await _wait_for_async(lambda: effects == ["first"])
        session.close()


def test_sync_api_rejects_async_handler_before_construction_or_entry(
    monkeypatch: pytest.MonkeyPatch,
):
    server, context, session, _ = _isolated_server(monkeypatch, allowlist=["async_only"])
    entered = False

    async def handler() -> dict[str, Any]:
        nonlocal entered
        entered = True
        return {"success": True}

    server.register_tool(
        name="async_only",
        description="Async-only mutation",
        parameters={},
        handler=handler,
        source_module="tests.r05a_timeout_contract",
    )

    try:
        result = server.call_tool("async_only", {}, context, invocation_id="call-1")

        _assert_subset(
            result,
            {
                "success": False,
                "error": "tool_requires_async_dispatch",
                "effect_status": "not_started",
            },
        )
        assert entered is False
    finally:
        session.close()


@pytest.mark.asyncio
async def test_sync_handler_returned_awaitable_uses_original_deadline(
    monkeypatch: pytest.MonkeyPatch,
):
    server, context, session, _ = _isolated_server(monkeypatch, allowlist=["returns_awaitable"])
    entered = asyncio.Event()
    release = asyncio.Event()
    effects: list[str] = []

    async def deferred(label: str) -> dict[str, Any]:
        entered.set()
        await release.wait()
        effects.append(label)
        return {"success": True, "label": label}

    def handler(label: str) -> Awaitable[dict[str, Any]]:
        return deferred(label)

    server.register_tool(
        name="returns_awaitable",
        description="Sync handler returning awaitable",
        parameters={"label": {"type": "string"}},
        required=["label"],
        handler=handler,
        source_module="tests.r05a_timeout_contract",
    )

    try:
        result = await server.call_tool_async(
            "returns_awaitable",
            {"label": "late"},
            context,
            invocation_id="call-1",
        )

        assert entered.is_set()
        assert result["error"] == "tool_execution_uncertain"
        assert result["effect_status"] == "unknown"
    finally:
        release.set()
        assert effects == []
        session.close()


@pytest.mark.asyncio
async def test_failure_after_handler_entry_is_conservatively_uncertain(
    monkeypatch: pytest.MonkeyPatch,
):
    server, context, session, _ = _isolated_server(monkeypatch, allowlist=["failing_mutation"])
    entered = False

    def handler() -> dict[str, Any]:
        nonlocal entered
        entered = True
        raise RuntimeError("provider may have written")

    server.register_tool(
        name="failing_mutation",
        description="Synthetic failing mutation",
        parameters={},
        handler=handler,
        source_module="tests.r05a_timeout_contract",
    )

    try:
        result = await server.call_tool_async(
            "failing_mutation",
            {},
            context,
            invocation_id="call-1",
        )

        assert entered is True
        _assert_subset(
            result,
            {
                "success": False,
                "uncertain": True,
                "operation_status": "uncertain",
                "effect_status": "unknown",
                "retryable": False,
            },
        )
    finally:
        session.close()


@pytest.mark.asyncio
async def test_cache_full_denies_entry_without_evicting_uncertain_attempt(
    monkeypatch: pytest.MonkeyPatch,
):
    server, context, session, _ = _isolated_server(
        monkeypatch,
        allowlist=["cache_limit_mutation"],
        mutation_cache_limit=1,
    )
    entered = threading.Event()
    release = threading.Event()
    effects: list[str] = []
    _register_held_sync_tool(
        server,
        name="cache_limit_mutation",
        entered=entered,
        release=release,
        effects=effects,
    )

    try:
        uncertain = await server.call_tool_async(
            "cache_limit_mutation",
            {"label": "first"},
            context,
            invocation_id="one",
        )
        denied = await server.call_tool_async(
            "cache_limit_mutation",
            {"label": "second"},
            context,
            invocation_id="two",
        )
        replay = await server.call_tool_async(
            "cache_limit_mutation",
            {"label": "first"},
            context,
            invocation_id="one",
        )

        assert denied["error"] in {
            "tool_execution_reconciliation_required",
            "tool_execution_cache_full",
        }
        assert denied["effect_status"] == "not_started"
        assert replay["attempt_id"] == uncertain["attempt_id"]
    finally:
        release.set()
        await _wait_for_async(lambda: effects == ["first"])
        session.close()


@pytest.mark.asyncio
async def test_closed_session_rejects_mutation_before_handler_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server, context, session, _ = _isolated_server(monkeypatch, allowlist=["closed_mutation"])
    entered = False

    def handler(label: str) -> dict[str, Any]:
        nonlocal entered
        entered = True
        return {"success": True, "label": label}

    server.register_tool(
        name="closed_mutation",
        description="Synthetic mutation",
        parameters={"label": {"type": "string"}},
        required=["label"],
        handler=handler,
        source_module="tests.r05a_timeout_contract",
    )

    session.close()
    result = await server.call_tool_async(
        "closed_mutation",
        {"label": "after-close"},
        context,
        invocation_id="closed",
    )

    assert result["error"] == "tool_execution_session_closed"
    assert result["effect_status"] == "not_started"
    assert entered is False


@pytest.mark.parametrize("dispatch", ["sync", "async_thread", "async_native"])
@pytest.mark.parametrize(
    ("name", "source_module", "arguments", "effect"),
    [
        (
            "get_pending_tasks", "voice_agent.tools.crm_tasks",
            {"customer_id": "fixture-customer"}, "read",
        ),
        (
            "end_call", "voice_agent.tools.crm_call_management",
            {"reason": "fixture-only"}, "local_control",
        ),
        (
            "closed_any_mutation", "tests.r05a_timeout_contract",
            {"label": "fixture-only"}, "mutation_or_unknown",
        ),
    ],
)
@pytest.mark.asyncio
async def test_closed_session_rejects_all_effects_before_admission(
    monkeypatch: pytest.MonkeyPatch,
    dispatch: str,
    name: str,
    source_module: str,
    arguments: dict[str, str],
    effect: str,
) -> None:
    server, context, session, coordinator = _isolated_server(
        monkeypatch,
        allowlist=[name],
        crm_scope=ResolvedCrmScope(org_id=UUID("11111111-1111-4111-8111-111111111111")),
    )
    entered: list[dict[str, Any]] = []
    admissions: list[Any] = []

    def handler(**kwargs: Any) -> dict[str, Any]:
        entered.append(kwargs)
        return {"success": True}

    async def async_handler(**kwargs: Any) -> dict[str, Any]:
        return handler(**kwargs)

    server.register_tool(
        name=name,
        description="Synthetic closed-session handler; no external effects",
        parameters={key: {"type": "string"} for key in arguments},
        required=list(arguments),
        handler=async_handler if dispatch == "async_native" else handler,
        source_module=source_module,
    )
    assert _execution_module().classify_effect(server.tools[name]["metadata"]).value == effect

    async def invoke(invocation_id: str) -> dict[str, Any]:
        if dispatch == "sync":
            return server.call_tool(name, arguments, context, invocation_id=invocation_id)
        return await server.call_tool_async(name, arguments, context, invocation_id=invocation_id)

    assert (await invoke("before-close"))["success"] is True
    assert len(entered) == 1
    entered.clear()
    original_admit = coordinator.try_admit

    def track_admission(kind: Any) -> Any:
        admissions.append(kind)
        return original_admit(kind)

    monkeypatch.setattr(coordinator, "try_admit", track_admission)
    session.close()
    result = await invoke("after-close")

    _assert_subset(result, {
        "success": False,
        "error": "tool_execution_session_closed",
        "effect_status": "not_started",
        "uncertain": False,
        "retryable": False,
    })
    assert entered == []
    assert admissions == []
    assert coordinator.snapshot()["ordinary_admitted"] == 0
    assert coordinator.snapshot()["control_admitted"] == 0


@pytest.mark.parametrize("dispatch", ["sync", "async"])
@pytest.mark.asyncio
async def test_closed_default_session_denies_builtin_read(
    monkeypatch: pytest.MonkeyPatch, dispatch: str,
) -> None:
    server, _, session, _ = _isolated_server(monkeypatch, allowlist=["get_current_time"])
    session.close()

    result = (
        server.call_tool("get_current_time", {})
        if dispatch == "sync"
        else await server.call_tool_async("get_current_time", {})
    )

    assert result["error"] == "tool_execution_session_closed"
    assert result["effect_status"] == "not_started"


@pytest.mark.parametrize("dispatch", ["sync", "async"])
@pytest.mark.asyncio
async def test_closed_session_does_not_replay_cached_mutation(
    monkeypatch: pytest.MonkeyPatch, dispatch: str,
) -> None:
    server, context, session, _ = _isolated_server(monkeypatch, allowlist=["closed_replay"])
    effects: list[str] = []

    def handler() -> dict[str, Any]:
        effects.append("once")
        return {"success": True}

    server.register_tool(
        name="closed_replay", description="Synthetic cached mutation", parameters={},
        handler=handler, source_module="tests.r05a_timeout_contract",
    )

    async def invoke() -> dict[str, Any]:
        if dispatch == "sync":
            return server.call_tool("closed_replay", {}, context, invocation_id="same")
        return await server.call_tool_async("closed_replay", {}, context, invocation_id="same")

    original = await invoke()
    assert original["success"] is True
    session.close()
    result = await invoke()

    assert result["error"] == "tool_execution_session_closed"
    assert result["effect_status"] == "not_started"
    assert effects == ["once"]
    assert session.get_result("same", "tests.r05a_timeout_contract", "closed_replay") == original


@pytest.mark.parametrize("dispatch", ["sync", "async"])
@pytest.mark.asyncio
async def test_open_uncertain_session_keeps_reconciliation_reads_available(
    monkeypatch: pytest.MonkeyPatch, dispatch: str,
) -> None:
    server, context, session, _ = _isolated_server(
        monkeypatch,
        allowlist=["held_for_reconciliation", "get_pending_tasks"],
        crm_scope=ResolvedCrmScope(org_id=UUID("11111111-1111-4111-8111-111111111111")),
    )
    entered = threading.Event()
    release = threading.Event()
    effects: list[str] = []
    reads: list[ResolvedCrmScope] = []
    _register_held_sync_tool(
        server, name="held_for_reconciliation", entered=entered, release=release, effects=effects,
    )

    def read_handler(*, _crm_scope: ResolvedCrmScope) -> dict[str, Any]:
        reads.append(_crm_scope)
        return {"success": True, "tasks": []}

    server.register_tool(
        name="get_pending_tasks", description="Synthetic reconciliation read", parameters={},
        handler=read_handler, source_module="voice_agent.tools.crm_tasks",
    )

    async def invoke(name: str, args: dict[str, Any], invocation_id: str) -> dict[str, Any]:
        if dispatch == "sync":
            return server.call_tool(name, args, context, invocation_id=invocation_id)
        return await server.call_tool_async(name, args, context, invocation_id=invocation_id)

    try:
        uncertain = await invoke("held_for_reconciliation", {"label": "once"}, "first")
        assert uncertain["uncertain"] is True
        assert session.is_closed is False
        assert session.snapshot().mutation_fenced is True
        result = await invoke("get_pending_tasks", {}, "read")
        fenced = await invoke("held_for_reconciliation", {"label": "again"}, "second")

        assert result["success"] is True
        assert reads == [context.crm_scope]
        assert fenced["error"] == "tool_execution_reconciliation_required"
        assert effects == []
    finally:
        release.set()
        await _wait_for_async(lambda: effects == ["once"])
        session.close()


@pytest.mark.asyncio
async def test_closed_session_retains_running_read_until_synchronous_work_finishes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server, context, session, coordinator = _isolated_server(
        monkeypatch,
        allowlist=["get_pending_tasks"],
        timeout="1",
        crm_scope=ResolvedCrmScope(org_id=UUID("11111111-1111-4111-8111-111111111111")),
    )
    entered = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    reads: list[str] = []

    def handler(*, _crm_scope: ResolvedCrmScope) -> dict[str, Any]:
        reads.append(str(_crm_scope.org_id))
        entered.set()
        assert release.wait(2), "held read watchdog expired"
        finished.set()
        return {"success": True, "tasks": []}

    server.register_tool(
        name="get_pending_tasks", description="Synthetic held read", parameters={},
        handler=handler, source_module="voice_agent.tools.crm_tasks",
    )
    owner = asyncio.create_task(server.call_tool_async("get_pending_tasks", {}, context))
    try:
        await _wait_for_thread_event(entered)
        owner.cancel()
        with pytest.raises(asyncio.CancelledError):
            await owner
        session.close()
        assert coordinator.snapshot()["ordinary_admitted"] == 1
        assert finished.is_set() is False

        result = await server.call_tool_async("get_pending_tasks", {}, context)
        assert result["error"] == "tool_execution_session_closed"
        assert len(reads) == 1
        assert coordinator.snapshot()["ordinary_admitted"] == 1
    finally:
        release.set()
        await _wait_for_thread_event(finished)
        await _wait_for_async(lambda: coordinator.snapshot()["ordinary_admitted"] == 0)
        session.close()


@pytest.mark.asyncio
async def test_fresh_session_does_not_deduplicate_prior_mutation_success(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server, context, session, _ = _isolated_server(monkeypatch, allowlist=["fresh_mutation"])
    effects: list[str] = []

    def handler(label: str) -> dict[str, Any]:
        effects.append(label)
        return {"success": True, "label": label}

    server.register_tool(
        name="fresh_mutation",
        description="Synthetic mutation",
        parameters={"label": {"type": "string"}},
        required=["label"],
        handler=handler,
        source_module="tests.r05a_timeout_contract",
    )

    first = await server.call_tool_async(
        "fresh_mutation",
        {"label": "same"},
        context,
        invocation_id="same-invocation",
    )

    execution = _execution_module()
    fresh_coordinator = execution.ToolWorkCoordinator(
        ordinary_admission_limit=32,
        ordinary_max_workers=8,
        local_control_admission_limit=1,
    )
    _OWNED_COORDINATORS.append(fresh_coordinator)
    fresh_session = execution.ToolExecutionSession.from_runtime_context(
        ToolRuntimeContext(allowlist=frozenset({"fresh_mutation"})),
        call_sid="CA-R05A-fresh",
        coordinator=fresh_coordinator,
    )
    fresh_context = replace(context, execution_session=fresh_session)
    try:
        second = await server.call_tool_async(
            "fresh_mutation",
            {"label": "same"},
            fresh_context,
            invocation_id="same-invocation",
        )
    finally:
        session.close()
        fresh_session.close()

    assert first["success"] is True
    assert second["success"] is True
    assert effects == ["same", "same"]


@pytest.mark.asyncio
async def test_cached_success_revalidates_authority_before_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server, context, session, _ = _isolated_server(monkeypatch, allowlist=["authority_mutation"])

    def handler(label: str) -> dict[str, Any]:
        return {"success": True, "label": label, "sensitive": "tenant-a-result"}

    server.register_tool(
        name="authority_mutation",
        description="Synthetic mutation",
        parameters={"label": {"type": "string"}},
        required=["label"],
        handler=handler,
        source_module="tests.r05a_timeout_contract",
    )

    try:
        first = await server.call_tool_async(
            "authority_mutation",
            {"label": "same"},
            context,
            invocation_id="cached",
        )
        mismatched_context = replace(context, tenant_id="tenant-b")
        second = await server.call_tool_async(
            "authority_mutation",
            {"label": "same"},
            mismatched_context,
            invocation_id="cached",
        )
    finally:
        session.close()

    assert first["success"] is True
    assert second["error"] == "tool_execution_authority_mismatch"
    assert "tenant-a-result" not in str(second)


class _MalformedScopeCarrier:
    def __init__(self, org_id: object, source: object = "standalone_setting") -> None:
        self.org_id = org_id
        self.source = source


def _resolved_scope_with_invalid_field(field: str, value: object) -> ResolvedCrmScope:
    scope = ResolvedCrmScope(
        org_id=UUID("11111111-1111-4111-8111-111111111111"),
    )
    object.__setattr__(scope, field, value)
    return scope


@pytest.mark.parametrize(
    "crm_scope",
    [
        _MalformedScopeCarrier("11111111-1111-4111-8111-111111111111"),
        {"org_id": "11111111-1111-4111-8111-111111111111", "source": "standalone_setting"},
        _resolved_scope_with_invalid_field("org_id", "11111111-1111-4111-8111-111111111111"),
        _resolved_scope_with_invalid_field("source", "forged"),
    ],
)
def test_session_creation_rejects_invalid_crm_scope_authority(crm_scope: object) -> None:
    execution = _execution_module()
    context = ToolRuntimeContext(
        crm_scope=crm_scope,  # type: ignore[arg-type]
        allowlist=frozenset({"authority_mutation"}),
    )

    with pytest.raises(CrmScopeError):
        execution.ToolExecutionSession.from_runtime_context(context, call_sid="CA-invalid")


@pytest.mark.parametrize(
    "crm_scope",
    [
        _MalformedScopeCarrier("11111111-1111-4111-8111-111111111111"),
        {"org_id": "11111111-1111-4111-8111-111111111111", "source": "standalone_setting"},
        _resolved_scope_with_invalid_field("org_id", "11111111-1111-4111-8111-111111111111"),
        _resolved_scope_with_invalid_field("source", "forged"),
    ],
)
def test_valid_session_rejects_invalid_candidate_context(crm_scope: object) -> None:
    execution = _execution_module()
    valid_context = ToolRuntimeContext(
        crm_scope=ResolvedCrmScope(
            org_id=UUID("11111111-1111-4111-8111-111111111111")
        ),
        allowlist=frozenset({"authority_mutation"}),
    )
    session = execution.ToolExecutionSession.from_runtime_context(
        valid_context,
        call_sid="CA-valid",
    )
    try:
        invalid_candidate = replace(valid_context, crm_scope=crm_scope)  # type: ignore[arg-type]

        assert session.validate_context(invalid_candidate) is False
    finally:
        session.close()


def test_session_creation_rejects_crm_scope_under_managed_establishment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = importlib.import_module("voice_agent.config")
    execution = _execution_module()
    monkeypatch.setattr(config.SETTINGS, "establishment_id", "est-managed")
    context = ToolRuntimeContext(
        crm_scope=ResolvedCrmScope(org_id=UUID("11111111-1111-4111-8111-111111111111")),
        allowlist=frozenset({"authority_mutation"}),
    )

    with pytest.raises(CrmScopeError):
        execution.ToolExecutionSession.from_runtime_context(context, call_sid="CA-managed")


@pytest.mark.asyncio
async def test_blank_invocation_id_rejects_mutation_before_handler_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server, context, session, _ = _isolated_server(monkeypatch, allowlist=["blank_id_mutation"])
    entered = False

    def handler() -> dict[str, Any]:
        nonlocal entered
        entered = True
        return {"success": True}

    server.register_tool(
        name="blank_id_mutation",
        description="Synthetic mutation",
        parameters={},
        handler=handler,
        source_module="tests.r05a_timeout_contract",
    )

    try:
        result = await server.call_tool_async(
            "blank_id_mutation",
            {},
            context,
            invocation_id="   ",
        )

        assert result["error"] == "tool_invocation_id_required"
        assert result["effect_status"] == "not_started"
        assert entered is False
    finally:
        session.close()


@pytest.mark.parametrize(
    "arguments",
    [
        {"label": float("nan")},
        {"label": object()},
    ],
)
@pytest.mark.asyncio
async def test_non_json_mutation_arguments_reject_before_handler_entry(
    monkeypatch: pytest.MonkeyPatch,
    arguments: dict[str, Any],
) -> None:
    server, context, session, _ = _isolated_server(monkeypatch, allowlist=["json_mutation"])
    entered = False

    def handler(label: Any) -> dict[str, Any]:
        nonlocal entered
        entered = True
        return {"success": True, "label": label}

    server.register_tool(
        name="json_mutation",
        description="Synthetic mutation",
        parameters={"label": {}},
        required=["label"],
        handler=handler,
        source_module="tests.r05a_timeout_contract",
    )

    try:
        result = await server.call_tool_async(
            "json_mutation",
            arguments,
            context,
            invocation_id="json",
        )

        assert result["error"] == "tool_arguments_not_json"
        assert result["effect_status"] == "not_started"
        assert entered is False
    finally:
        session.close()


@pytest.mark.asyncio
async def test_execution_audit_logs_controlled_state_without_payloads(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="voice_agent.tools._execution")
    server, context, session, _ = _isolated_server(monkeypatch, allowlist=["audit_mutation"])
    entered = threading.Event()
    release = threading.Event()
    effects: list[str] = []
    _register_held_sync_tool(
        server,
        name="audit_mutation",
        entered=entered,
        release=release,
        effects=effects,
    )

    try:
        timed_out = await server.call_tool_async(
            "audit_mutation",
            {"label": "prompt transcript summary secret"},
            context,
            invocation_id="audit-one",
        )
        replay = await server.call_tool_async(
            "audit_mutation",
            {"label": "prompt transcript summary secret"},
            context,
            invocation_id="audit-one",
        )
        conflict = await server.call_tool_async(
            "audit_mutation",
            {"label": "changed rawargs secret"},
            context,
            invocation_id="audit-one",
        )
        fenced = await server.call_tool_async(
            "audit_mutation",
            {"label": "new secret"},
            context,
            invocation_id="audit-two",
        )
    finally:
        release.set()
        await _wait_for_async(lambda: effects == ["prompt transcript summary secret"])
        session.close()

    await _wait_for_async(lambda: "late_completion" in caplog.text)
    attempt_id = timed_out["attempt_id"]
    audit_text = "\n".join(record.getMessage() for record in caplog.records)

    assert replay["attempt_id"] == attempt_id
    assert conflict["error"] == "tool_invocation_conflict"
    assert fenced["error"] == "tool_execution_reconciliation_required"
    assert "'action': 'reserved'" in audit_text
    assert "'action': 'replay'" in audit_text
    assert "'action': 'deny'" in audit_text
    assert "'action': 'late_completion'" in audit_text
    assert attempt_id in audit_text
    assert "operation_status" in audit_text
    assert "effect_status" in audit_text
    assert "prompt transcript summary secret" not in audit_text
    assert "changed rawargs secret" not in audit_text
    assert "new secret" not in audit_text


@pytest.mark.asyncio
async def test_timeout_audit_logs_uncertain_state_without_payloads(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="voice_agent.tools._execution")
    server, context, session, _ = _isolated_server(monkeypatch, allowlist=["audit_timeout"])
    entered = threading.Event()
    release = threading.Event()
    effects: list[str] = []
    _register_held_sync_tool(
        server,
        name="audit_timeout",
        entered=entered,
        release=release,
        effects=effects,
    )

    try:
        result = await server.call_tool_async(
            "audit_timeout",
            {"label": "timeout prompt transcript secret"},
            context,
            invocation_id="timeout-one",
        )
    finally:
        release.set()
        await _wait_for_async(lambda: effects == ["timeout prompt transcript secret"])
        session.close()

    attempt_id = result["attempt_id"]
    audit_text = "\n".join(record.getMessage() for record in caplog.records)
    assert result["error"] == "tool_execution_uncertain"
    assert "'action': 'timeout'" in audit_text
    assert attempt_id in audit_text
    assert "'operation_status': 'uncertain'" in audit_text
    assert "'effect_status': 'unknown'" in audit_text
    assert "timeout prompt transcript secret" not in audit_text


@pytest.mark.asyncio
async def test_caller_cancellation_emits_controlled_execution_audit(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="voice_agent.tools._execution")
    server, context, session, _ = _isolated_server(
        monkeypatch,
        allowlist=["audit_cancel_mutation"],
        timeout="1.0",
    )
    entered = threading.Event()
    release = threading.Event()
    effects: list[str] = []
    _register_held_sync_tool(
        server,
        name="audit_cancel_mutation",
        entered=entered,
        release=release,
        effects=effects,
    )

    task = asyncio.create_task(
        server.call_tool_async(
            "audit_cancel_mutation",
            {"label": "cancel prompt transcript secret"},
            context,
            invocation_id="cancel-one",
        )
    )
    try:
        await _wait_for_thread_event(entered)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        release.set()
        await _wait_for_async(lambda: effects == ["cancel prompt transcript secret"])
        session.close()

    audit_text = "\n".join(record.getMessage() for record in caplog.records)
    assert "cancel" in audit_text
    assert "cancel prompt transcript secret" not in audit_text


@pytest.mark.asyncio
async def test_authorization_denial_audit_redacts_sensitive_arguments(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="voice_agent.tools.policy")
    pii = "+15559990000"
    secret = "sk-live-sensitive"
    server, context, session, _ = _isolated_server(monkeypatch, allowlist=[])

    def handler(phone: str, api_key: str) -> dict[str, Any]:
        return {"success": True, "phone": phone, "api_key": api_key}

    server.register_tool(
        name="auth_audit_mutation",
        description="Synthetic unauthorized mutation",
        parameters={"phone": {"type": "string"}, "api_key": {"type": "string"}},
        required=["phone", "api_key"],
        handler=handler,
        source_module="tests.r05a_timeout_contract",
    )

    try:
        result = await server.call_tool_async(
            "auth_audit_mutation",
            {"phone": pii, "api_key": secret},
            context,
            invocation_id="auth-denied",
        )
    finally:
        session.close()

    audit_text = "\n".join(record.getMessage() for record in caplog.records)
    assert result["error"] == "Tool is not authorized: auth_audit_mutation"
    assert "'action': 'execution_denied'" in audit_text
    assert "'arguments': {}" in audit_text
    assert pii not in audit_text
    assert secret not in audit_text


@pytest.mark.asyncio
async def test_rate_limit_audit_redacts_sensitive_arguments(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="voice_agent.tools.policy")
    monkeypatch.setenv("VOICE_AGENT_TOOL_RATE_LIMIT_PER_MINUTE", "1")
    pii = "+15558887777"
    secret = "rate-limit-secret"
    server, context, session, _ = _isolated_server(monkeypatch, allowlist=["get_current_time"])

    try:
        first = await server.call_tool_async(
            "get_current_time",
            {},
            context,
            invocation_id="read-one",
        )
        second = await server.call_tool_async(
            "get_current_time",
            {"phone": pii, "api_key": secret},
            context,
            invocation_id="read-two",
        )
    finally:
        session.close()

    audit_text = "\n".join(record.getMessage() for record in caplog.records)
    assert first["success"] is True
    assert second["error"] == "Tool rate limit exceeded: get_current_time"
    assert "'action': 'rate_limited'" in audit_text
    assert "'arguments': {}" in audit_text
    assert pii not in audit_text
    assert secret not in audit_text


@pytest.mark.parametrize(
    ("value", "tool_name", "expected"),
    [
        ("nan", "custom_mutation", 12.0),
        ("inf", "custom_mutation", 12.0),
        ("-0.01", "custom_mutation", 12.0),
        (None, "custom_mutation", 12.0),
        ("9.5", "custom_mutation", 9.5),
        ("9.5", "calculate", 2.0),
        ("9.5", "get_current_time", 2.0),
        ("9.5", "format_date", 2.0),
        ("9.5", "end_call", 2.0),
    ],
)
def test_timeout_normalization_rejects_invalid_values_and_caps_short_tools(
    value: object,
    tool_name: str,
    expected: float,
) -> None:
    execution = _execution_module()

    assert execution.normalize_timeout_seconds(value, tool_name=tool_name) == expected


@pytest.mark.parametrize(
    ("name", "source_module"),
    [
        ("get_current_time", "voice_agent.tools.server"),
        ("calculate", "voice_agent.tools.server"),
        ("format_date", "voice_agent.tools.server"),
        ("get_weather", "voice_agent.tools.weather"),
        ("get_customer_by_phone", "voice_agent.tools.crm_customer"),
        ("get_customer_by_id", "voice_agent.tools.crm_customer"),
        ("search_customers", "voice_agent.tools.crm_customer"),
        ("get_customer_facts", "voice_agent.tools.crm_facts"),
        ("get_facts_by_type", "voice_agent.tools.crm_facts"),
        ("search_customers_by_fact", "voice_agent.tools.crm_facts"),
        ("get_call_history", "voice_agent.tools.crm_calls"),
        ("get_last_call", "voice_agent.tools.crm_calls"),
        ("get_calls_by_outcome", "voice_agent.tools.crm_calls"),
        ("get_transcript", "voice_agent.tools.crm_calls"),
        ("get_pending_tasks", "voice_agent.tools.crm_tasks"),
        ("get_all_pending_tasks", "voice_agent.tools.crm_tasks"),
        ("get_overdue_tasks", "voice_agent.tools.crm_tasks"),
        ("search_knowledge_base", "voice_agent.tools.crm_knowledge"),
        ("get_knowledge_by_category", "voice_agent.tools.crm_knowledge"),
        ("get_knowledge_by_id", "voice_agent.tools.crm_knowledge"),
        ("list_categories", "voice_agent.tools.crm_knowledge"),
        ("get_call_script", "voice_agent.tools.crm_scripts"),
        ("get_all_call_scripts", "voice_agent.tools.crm_scripts"),
        ("get_objection_handler", "voice_agent.tools.crm_scripts"),
        ("list_objections", "voice_agent.tools.crm_scripts"),
    ],
)
def test_trusted_read_effect_class_table_is_explicit(name: str, source_module: str) -> None:
    execution = _execution_module()
    metadata = ToolMetadata(name=name, tier=ToolTier.PRODUCTION, source_module=source_module)

    assert execution.classify_effect(metadata) == execution.ToolEffectClass.READ


@pytest.mark.parametrize(
    ("name", "source_module", "expected"),
    [
        ("end_call", "voice_agent.tools.crm_call_management", "local_control"),
        ("save_call_summary", "voice_agent.tools.crm_calls", "mutation_or_unknown"),
        ("update_call_transcript", "voice_agent.tools.crm_calls", "mutation_or_unknown"),
        ("search_customers", "tests.untrusted_alias", "mutation_or_unknown"),
        ("unknown_new_tool", "voice_agent.tools.crm_customer", "mutation_or_unknown"),
    ],
)
def test_non_read_or_mismatched_effects_are_conservative(
    name: str,
    source_module: str,
    expected: str,
) -> None:
    execution = _execution_module()
    metadata = ToolMetadata(name=name, tier=ToolTier.CANDIDATE, source_module=source_module)

    assert execution.classify_effect(metadata).value == expected
