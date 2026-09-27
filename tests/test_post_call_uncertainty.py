from __future__ import annotations

import asyncio
import importlib
import threading
import time
from dataclasses import replace
from typing import Any
from uuid import UUID

import pytest

from voice_agent.tools._crm_scope import ResolvedCrmScope
from voice_agent.tools.policy import ToolRuntimeContext

ORG_A = "11111111-1111-4111-8111-111111111111"
ORG_B = "22222222-2222-4222-8222-222222222222"
_OWNED_COORDINATORS: list[Any] = []
OPEN_FIXTURE_PARAMETERS = {
    "type": "object",
    "properties": {},
    "additionalProperties": True,
}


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


def _scope(org_id: str = ORG_A) -> ResolvedCrmScope:
    return ResolvedCrmScope(org_id=UUID(org_id), source="standalone_setting")


class _MalformedScopeCarrier:
    def __init__(self, org_id: object, source: object = "standalone_setting") -> None:
        self.org_id = org_id
        self.source = source


def _resolved_scope_with_invalid_field(field: str, value: object) -> ResolvedCrmScope:
    scope = ResolvedCrmScope(org_id=UUID(ORG_A))
    object.__setattr__(scope, field, value)
    return scope


def _session_context(
    allowlist: list[str],
    *,
    org_id: str = ORG_A,
    tenant_id: str | None = None,
    agent_id: str | None = None,
):
    execution = importlib.import_module("voice_agent.tools._execution")
    coordinator = execution.ToolWorkCoordinator(
        ordinary_admission_limit=2,
        ordinary_max_workers=2,
        local_control_admission_limit=1,
    )
    _OWNED_COORDINATORS.append(coordinator)
    base_context = ToolRuntimeContext(
        crm_scope=_scope(org_id),
        allowlist=frozenset(allowlist),
        tenant_id=tenant_id,
        agent_id=agent_id,
    )
    session = execution.ToolExecutionSession.from_runtime_context(
        base_context,
        call_sid="CA-POST",
        coordinator=coordinator,
    )
    return replace(base_context, execution_session=session), session


def _messages() -> list[dict[str, str]]:
    return [
        {"role": "user", "content": "Preciso de ajuda com minha conta."},
        {"role": "assistant", "content": "Vou registrar o atendimento."},
    ]


class ScriptedPostCallServer:
    def __init__(self, script: dict[str, dict[str, Any]]) -> None:
        self.script = script
        self.calls: list[tuple[str, dict[str, Any], Any, str | None]] = []

    async def call_tool_async(
        self,
        name: str,
        arguments: dict[str, Any],
        context: Any = None,
        *,
        invocation_id: str | None = None,
    ) -> dict[str, Any]:
        self.calls.append((name, arguments, context, invocation_id))
        if name == "get_customer_by_phone":
            return {"success": True, "result": {"customer_id": "customer-1"}}
        return self.script[name]


async def _short_summary(transcript: str) -> str:
    return "Scoped summary"


async def _wait_for_session_idle(session: Any, *, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        coordinator = session.snapshot().coordinator
        if not coordinator["ordinary_admitted"] and not coordinator["control_admitted"]:
            return
        await asyncio.sleep(0.01)
    raise AssertionError("execution session coordinator did not drain before watchdog expired")


async def _process(monkeypatch: pytest.MonkeyPatch, server: ScriptedPostCallServer):
    post_call = importlib.import_module("voice_agent.services.post_call")
    tools = importlib.import_module("voice_agent.tools")
    _, session = _session_context(
        ["get_customer_by_phone", "save_call_summary", "update_call_transcript"]
    )

    monkeypatch.setattr(tools, "get_mcp_server", lambda: server)
    monkeypatch.setattr(post_call.SETTINGS, "auto_save_call_summary", True)
    monkeypatch.setattr(post_call.SETTINGS, "min_call_duration_to_save", 0.0)
    monkeypatch.setattr(post_call.SETTINGS, "use_ai_summary_generation", False)
    monkeypatch.setattr(post_call, "generate_ai_summary", _short_summary)
    try:
        outcome = await post_call.process_post_call(
            call_sid="CA123",
            caller_phone="+15550001001",
            duration=30.0,
            messages=_messages(),
            crm_scope=_scope(),
            execution_session=session,
        )
        return outcome, session
    except Exception:
        session.close()
        raise


@pytest.mark.asyncio
async def test_missing_session_skips_persistence_before_write(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    post_call = importlib.import_module("voice_agent.services.post_call")
    tools = importlib.import_module("voice_agent.tools")
    server = ScriptedPostCallServer(
        {"save_call_summary": {"success": True, "result": {"call_id": "call-1"}}}
    )
    monkeypatch.setattr(tools, "get_mcp_server", lambda: server)
    monkeypatch.setattr(post_call.SETTINGS, "auto_save_call_summary", True)
    monkeypatch.setattr(post_call.SETTINGS, "min_call_duration_to_save", 0.0)

    outcome = await post_call.process_post_call(
        call_sid="CA123",
        caller_phone="+15550001001",
        duration=30.0,
        messages=_messages(),
        crm_scope=_scope(),
        execution_session=None,
    )

    assert outcome.status == "failed"
    assert outcome.reason == "tool_execution_context_required"
    assert server.calls == []


@pytest.mark.asyncio
async def test_summary_uncertain_returns_uncertain_without_transcript_or_resave(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = ScriptedPostCallServer(
        {
            "save_call_summary": {
                "success": False,
                "error": "tool_execution_uncertain",
                "uncertain": True,
                "operation_status": "uncertain",
                "effect_status": "unknown",
                "attempt_id": "summary-attempt",
            }
        }
    )

    outcome, session = await _process(monkeypatch, server)
    try:
        assert outcome.status == "uncertain"
        assert outcome.call_id is None
        assert outcome.summary.attempt_id == "summary-attempt"
        assert outcome.summary.effect_status == "unknown"
        assert outcome.transcript is None
        assert [call[0] for call in server.calls] == [
            "get_customer_by_phone",
            "save_call_summary",
        ]
    finally:
        session.close()


@pytest.mark.asyncio
async def test_transcript_uncertain_preserves_confirmed_call_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = ScriptedPostCallServer(
        {
            "save_call_summary": {
                "success": True,
                "result": {"call_id": "call-1"},
                "attempt_id": "summary-attempt",
                "operation_status": "succeeded",
                "effect_status": "reported_complete",
            },
            "update_call_transcript": {
                "success": False,
                "error": "tool_execution_uncertain",
                "uncertain": True,
                "attempt_id": "transcript-attempt",
                "operation_status": "uncertain",
                "effect_status": "unknown",
            },
        }
    )

    outcome, session = await _process(monkeypatch, server)
    try:
        assert outcome.status == "uncertain"
        assert outcome.call_id == "call-1"
        assert outcome.summary.status == "succeeded"
        assert outcome.transcript.status == "uncertain"
        assert outcome.transcript.attempt_id == "transcript-attempt"
    finally:
        session.close()


@pytest.mark.asyncio
async def test_transcript_not_started_failure_returns_partial_outcome(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = ScriptedPostCallServer(
        {
            "save_call_summary": {
                "success": True,
                "result": {"call_id": "call-1"},
                "attempt_id": "summary-attempt",
                "operation_status": "succeeded",
                "effect_status": "reported_complete",
            },
            "update_call_transcript": {
                "success": False,
                "error": "tool_execution_context_required",
                "attempt_id": "transcript-attempt",
                "operation_status": "failed",
                "effect_status": "not_started",
            },
        }
    )

    outcome, session = await _process(monkeypatch, server)
    try:
        assert outcome.status == "partial"
        assert outcome.call_id == "call-1"
        assert outcome.transcript.status == "failed"
        assert outcome.transcript.effect_status == "not_started"
    finally:
        session.close()


@pytest.mark.asyncio
async def test_successful_two_phase_path_returns_succeeded_outcome(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server = ScriptedPostCallServer(
        {
            "save_call_summary": {
                "success": True,
                "result": {"call_id": "call-1"},
                "attempt_id": "summary-attempt",
                "operation_status": "succeeded",
                "effect_status": "reported_complete",
            },
            "update_call_transcript": {
                "success": True,
                "result": {"success": True},
                "attempt_id": "transcript-attempt",
                "operation_status": "succeeded",
                "effect_status": "reported_complete",
            },
        }
    )

    outcome, session = await _process(monkeypatch, server)
    try:
        assert outcome.status == "succeeded"
        assert outcome.call_id == "call-1"
        assert outcome.summary.status == "succeeded"
        assert outcome.transcript.status == "succeeded"
    finally:
        session.close()


@pytest.mark.asyncio
async def test_summary_success_without_call_id_returns_partial_without_transcript_or_resave(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    post_call = importlib.import_module("voice_agent.services.post_call")
    tools = importlib.import_module("voice_agent.tools")
    monkeypatch.setenv(
        "VOICE_AGENT_TOOL_ALLOWLIST",
        "get_customer_by_phone,save_call_summary,update_call_transcript",
    )
    monkeypatch.setattr(
        "voice_agent.tools.server.MCPToolsServer._load_custom_tools",
        lambda self: None,
    )
    server_module = importlib.import_module("voice_agent.tools.server")
    context, session = _session_context(
        ["get_customer_by_phone", "save_call_summary", "update_call_transcript"]
    )
    server = server_module.MCPToolsServer(context=context)
    summary_calls: list[dict[str, Any]] = []
    transcript_calls: list[dict[str, Any]] = []

    server.register_tool(
        name="get_customer_by_phone",
        description="Synthetic customer lookup",
        parameters={"phone": {"type": "string"}},
        required=["phone"],
        handler=lambda phone, **_: {"success": True, "customer_id": "customer-1"},
        source_module="voice_agent.tools.crm_customer",
    )
    server.register_tool(
        name="save_call_summary",
        description="Synthetic malformed summary persistence",
        parameters=OPEN_FIXTURE_PARAMETERS,
        handler=lambda **kwargs: summary_calls.append(kwargs) or {"success": True},
        source_module="voice_agent.tools.crm_calls",
    )
    server.register_tool(
        name="update_call_transcript",
        description="Synthetic transcript persistence",
        parameters=OPEN_FIXTURE_PARAMETERS,
        handler=lambda **kwargs: transcript_calls.append(kwargs) or {"success": True},
        source_module="voice_agent.tools.crm_calls",
    )

    monkeypatch.setattr(tools, "get_mcp_server", lambda: server)
    monkeypatch.setattr(post_call.SETTINGS, "auto_save_call_summary", True)
    monkeypatch.setattr(post_call.SETTINGS, "min_call_duration_to_save", 0.0)
    monkeypatch.setattr(post_call, "generate_ai_summary", _short_summary)
    try:
        first = await post_call.process_post_call(
            call_sid="CA123",
            caller_phone="+15550001001",
            duration=30.0,
            messages=_messages(),
            crm_scope=_scope(),
            execution_session=session,
        )
        second = await post_call.process_post_call(
            call_sid="CA123",
            caller_phone="+15550001001",
            duration=30.0,
            messages=_messages(),
            crm_scope=_scope(),
            execution_session=session,
        )

        assert first.status == "partial"
        assert first.call_id is None
        assert first.summary.status == "succeeded"
        assert first.transcript.status == "failed"
        assert first.transcript.effect_status == "not_started"
        assert first.reason == "missing_call_id"
        assert second.status == "partial"
        assert len(summary_calls) == 1
        assert transcript_calls == []
    finally:
        session.close()


@pytest.mark.asyncio
async def test_transcript_authorization_denial_after_summary_success_returns_partial(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    post_call = importlib.import_module("voice_agent.services.post_call")
    tools = importlib.import_module("voice_agent.tools")
    monkeypatch.setenv(
        "VOICE_AGENT_TOOL_ALLOWLIST",
        "get_customer_by_phone,save_call_summary,update_call_transcript",
    )
    monkeypatch.setenv("VOICE_AGENT_TOOL_DENYLIST", "update_call_transcript")
    monkeypatch.setattr(
        "voice_agent.tools.server.MCPToolsServer._load_custom_tools",
        lambda self: None,
    )
    server_module = importlib.import_module("voice_agent.tools.server")
    context, session = _session_context(
        ["get_customer_by_phone", "save_call_summary", "update_call_transcript"]
    )
    server = server_module.MCPToolsServer(context=context)
    transcript_entered = False

    server.register_tool(
        name="save_call_summary",
        description="Synthetic summary persistence",
        parameters=OPEN_FIXTURE_PARAMETERS,
        handler=lambda **_: {"success": True, "call_id": "call-1"},
        source_module="voice_agent.tools.crm_calls",
    )

    def update_call_transcript(**_: Any) -> dict[str, Any]:
        nonlocal transcript_entered
        transcript_entered = True
        return {"success": True}

    server.register_tool(
        name="update_call_transcript",
        description="Denied transcript persistence",
        parameters=OPEN_FIXTURE_PARAMETERS,
        handler=update_call_transcript,
        source_module="voice_agent.tools.crm_calls",
    )
    monkeypatch.setattr(tools, "get_mcp_server", lambda: server)
    monkeypatch.setattr(post_call.SETTINGS, "auto_save_call_summary", True)
    monkeypatch.setattr(post_call.SETTINGS, "min_call_duration_to_save", 0.0)
    monkeypatch.setattr(post_call, "generate_ai_summary", _short_summary)
    try:
        outcome = await post_call.process_post_call(
            call_sid="CA123",
            caller_phone="+15550001001",
            duration=30.0,
            messages=_messages(),
            customer_id="customer-1",
            crm_scope=_scope(),
            execution_session=session,
        )

        assert outcome.status == "partial"
        assert outcome.call_id == "call-1"
        assert outcome.summary.status == "succeeded"
        assert outcome.transcript.status == "failed"
        assert outcome.transcript.effect_status == "not_started"
        assert outcome.transcript.error == "Tool is not authorized: update_call_transcript"
        assert transcript_entered is False
    finally:
        session.close()


@pytest.mark.asyncio
async def test_transcript_schema_denial_after_summary_success_returns_partial(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    post_call = importlib.import_module("voice_agent.services.post_call")
    tools = importlib.import_module("voice_agent.tools")
    monkeypatch.setenv(
        "VOICE_AGENT_TOOL_ALLOWLIST",
        "save_call_summary,update_call_transcript",
    )
    monkeypatch.setattr(
        "voice_agent.tools.server.MCPToolsServer._load_custom_tools",
        lambda self: None,
    )
    server_module = importlib.import_module("voice_agent.tools.server")
    context, session = _session_context(["save_call_summary", "update_call_transcript"])
    server = server_module.MCPToolsServer(context=context)
    transcript_entered = False

    server.register_tool(
        name="save_call_summary",
        description="Synthetic summary persistence",
        parameters=OPEN_FIXTURE_PARAMETERS,
        handler=lambda **_: {"success": True, "call_id": "call-1"},
        source_module="voice_agent.tools.crm_calls",
    )

    def update_call_transcript(**_: Any) -> dict[str, Any]:
        nonlocal transcript_entered
        transcript_entered = True
        return {"success": True}

    server.register_tool(
        name="update_call_transcript",
        description="Schema-denied transcript persistence",
        parameters={"call_id": {}, "transcript": {}, "extra": {}},
        required=["call_id", "transcript", "extra"],
        handler=update_call_transcript,
        source_module="voice_agent.tools.crm_calls",
    )
    monkeypatch.setattr(tools, "get_mcp_server", lambda: server)
    monkeypatch.setattr(post_call.SETTINGS, "auto_save_call_summary", True)
    monkeypatch.setattr(post_call.SETTINGS, "min_call_duration_to_save", 0.0)
    monkeypatch.setattr(post_call, "generate_ai_summary", _short_summary)
    try:
        outcome = await post_call.process_post_call(
            call_sid="CA123",
            caller_phone="+15550001001",
            duration=30.0,
            messages=_messages(),
            customer_id="customer-1",
            crm_scope=_scope(),
            execution_session=session,
        )

        assert outcome.status == "partial"
        assert outcome.call_id == "call-1"
        assert outcome.transcript.status == "failed"
        assert outcome.transcript.effect_status == "not_started"
        assert outcome.transcript.error == "Missing required parameter: extra"
        assert transcript_entered is False
    finally:
        session.close()


@pytest.mark.asyncio
async def test_transcript_rate_limit_denial_after_summary_success_returns_partial(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    post_call = importlib.import_module("voice_agent.services.post_call")
    tools = importlib.import_module("voice_agent.tools")
    monkeypatch.setenv(
        "VOICE_AGENT_TOOL_ALLOWLIST",
        "save_call_summary,update_call_transcript",
    )
    monkeypatch.setenv("VOICE_AGENT_TOOL_RATE_LIMIT_PER_MINUTE", "1")
    monkeypatch.setattr(
        "voice_agent.tools.server.MCPToolsServer._load_custom_tools",
        lambda self: None,
    )
    server_module = importlib.import_module("voice_agent.tools.server")
    context, session = _session_context(["save_call_summary", "update_call_transcript"])
    server = server_module.MCPToolsServer(context=context)
    transcript_calls: list[str] = []

    server.register_tool(
        name="save_call_summary",
        description="Synthetic summary persistence",
        parameters=OPEN_FIXTURE_PARAMETERS,
        handler=lambda **_: {"success": True, "call_id": "call-1"},
        source_module="voice_agent.tools.crm_calls",
    )
    server.register_tool(
        name="update_call_transcript",
        description="Rate-limited transcript persistence",
        parameters={"call_id": {}, "transcript": {}},
        required=["call_id", "transcript"],
        handler=lambda **_: transcript_calls.append("entered") or {"success": True},
        source_module="voice_agent.tools.crm_calls",
    )
    monkeypatch.setattr(tools, "get_mcp_server", lambda: server)
    monkeypatch.setattr(post_call.SETTINGS, "auto_save_call_summary", True)
    monkeypatch.setattr(post_call.SETTINGS, "min_call_duration_to_save", 0.0)
    monkeypatch.setattr(post_call, "generate_ai_summary", _short_summary)
    try:
        preflight = await server.call_tool_async(
            "update_call_transcript",
            {"call_id": "preflight", "transcript": "preflight"},
            context,
            invocation_id="preflight-transcript",
        )
        outcome = await post_call.process_post_call(
            call_sid="CA123",
            caller_phone="+15550001001",
            duration=30.0,
            messages=_messages(),
            customer_id="customer-1",
            crm_scope=_scope(),
            execution_session=session,
        )

        assert preflight["success"] is True
        assert outcome.status == "partial"
        assert outcome.call_id == "call-1"
        assert outcome.transcript.status == "failed"
        assert outcome.transcript.effect_status == "not_started"
        assert outcome.transcript.error == "Tool rate limit exceeded: update_call_transcript"
        assert transcript_calls == ["entered"]
    finally:
        session.close()


@pytest.mark.asyncio
async def test_repeated_post_call_during_pending_summary_does_not_regenerate_summary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    post_call = importlib.import_module("voice_agent.services.post_call")
    tools = importlib.import_module("voice_agent.tools")
    monkeypatch.setenv(
        "VOICE_AGENT_TOOL_ALLOWLIST",
        "save_call_summary,update_call_transcript",
    )
    monkeypatch.setenv("VOICE_AGENT_TOOL_TIMEOUT_SECONDS", "1.0")
    monkeypatch.setattr(
        "voice_agent.tools.server.MCPToolsServer._load_custom_tools",
        lambda self: None,
    )
    server_module = importlib.import_module("voice_agent.tools.server")
    context, session = _session_context(["save_call_summary", "update_call_transcript"])
    server = server_module.MCPToolsServer(context=context)
    entered_summary = threading.Event()
    release_summary = threading.Event()
    summary_generations = 0

    def save_call_summary(**_: Any) -> dict[str, Any]:
        entered_summary.set()
        if not release_summary.wait(timeout=2.0):
            raise AssertionError("test watchdog expired before summary release")
        return {"success": True, "call_id": "call-1"}

    server.register_tool(
        name="save_call_summary",
        description="Held summary persistence",
        parameters=OPEN_FIXTURE_PARAMETERS,
        handler=save_call_summary,
        source_module="voice_agent.tools.crm_calls",
    )
    server.register_tool(
        name="update_call_transcript",
        description="Synthetic transcript persistence",
        parameters=OPEN_FIXTURE_PARAMETERS,
        handler=lambda **_: {"success": True},
        source_module="voice_agent.tools.crm_calls",
    )

    async def generate_ai_summary(transcript: str) -> str:
        nonlocal summary_generations
        summary_generations += 1
        return f"Summary {summary_generations}"

    monkeypatch.setattr(tools, "get_mcp_server", lambda: server)
    monkeypatch.setattr(post_call.SETTINGS, "auto_save_call_summary", True)
    monkeypatch.setattr(post_call.SETTINGS, "min_call_duration_to_save", 0.0)
    monkeypatch.setattr(post_call, "generate_ai_summary", generate_ai_summary)
    first = asyncio.create_task(
        post_call.process_post_call(
            call_sid="CA123",
            caller_phone="+15550001001",
            duration=30.0,
            messages=_messages(),
            customer_id="customer-1",
            crm_scope=_scope(),
            execution_session=session,
        )
    )
    try:
        await asyncio.wait_for(asyncio.to_thread(entered_summary.wait, 1.0), timeout=1.2)
        second = await post_call.process_post_call(
            call_sid="CA123",
            caller_phone="+15550001001",
            duration=30.0,
            messages=_messages(),
            customer_id="customer-1",
            crm_scope=_scope(),
            execution_session=session,
        )

        assert second.status == "uncertain"
        assert second.summary.status == "uncertain"
        assert second.summary.operation_status == "pending"
        assert summary_generations == 1
    finally:
        release_summary.set()
        first_outcome = await asyncio.wait_for(first, timeout=2.0)
        assert first_outcome.status == "succeeded"
        session.close()


def _real_post_call_server(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(
        "VOICE_AGENT_TOOL_ALLOWLIST",
        "get_customer_by_phone,save_call_summary,update_call_transcript",
    )
    monkeypatch.setattr(
        "voice_agent.tools.server.MCPToolsServer._load_custom_tools",
        lambda self: None,
    )
    server_module = importlib.import_module("voice_agent.tools.server")
    context, session = _session_context(
        ["get_customer_by_phone", "save_call_summary", "update_call_transcript"]
    )
    server = server_module.MCPToolsServer(context=context)
    summary_calls: list[dict[str, Any]] = []
    transcript_calls: list[dict[str, Any]] = []

    server.register_tool(
        name="get_customer_by_phone",
        description="Synthetic customer lookup",
        parameters={"phone": {"type": "string"}},
        required=["phone"],
        handler=lambda phone, **_: {"success": True, "customer_id": "customer-1"},
        source_module="voice_agent.tools.crm_customer",
    )
    server.register_tool(
        name="save_call_summary",
        description="Synthetic summary persistence",
        parameters=OPEN_FIXTURE_PARAMETERS,
        handler=lambda **kwargs: summary_calls.append(kwargs)
        or {"success": True, "call_id": "call-1"},
        source_module="voice_agent.tools.crm_calls",
    )
    server.register_tool(
        name="update_call_transcript",
        description="Synthetic transcript persistence",
        parameters=OPEN_FIXTURE_PARAMETERS,
        handler=lambda **kwargs: transcript_calls.append(kwargs) or {"success": True},
        source_module="voice_agent.tools.crm_calls",
    )
    return server, session, summary_calls, transcript_calls


def _tenant_bound_post_call_server(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(
        "VOICE_AGENT_TOOL_ALLOWLIST",
        "get_customer_by_phone,save_call_summary,update_call_transcript",
    )
    monkeypatch.setattr(
        "voice_agent.tools.server.MCPToolsServer._load_custom_tools",
        lambda self: None,
    )
    server_module = importlib.import_module("voice_agent.tools.server")
    context, session = _session_context(
        ["get_customer_by_phone", "save_call_summary", "update_call_transcript"],
        tenant_id="tenant-post-call",
        agent_id="agent-post-call",
    )
    server = server_module.MCPToolsServer(context=context)
    observed_contexts: list[ToolRuntimeContext] = []
    original_call_tool_async = server.call_tool_async
    summary_calls: list[dict[str, Any]] = []
    transcript_calls: list[dict[str, Any]] = []

    async def call_tool_async_spy(
        name: str,
        arguments: dict[str, Any],
        context: ToolRuntimeContext | None = None,
        *,
        invocation_id: str | None = None,
    ) -> dict[str, Any]:
        assert context is not None
        observed_contexts.append(context)
        return await original_call_tool_async(
            name,
            arguments,
            context,
            invocation_id=invocation_id,
        )

    server.call_tool_async = call_tool_async_spy  # type: ignore[method-assign]
    server.register_tool(
        name="get_customer_by_phone",
        description="Synthetic customer lookup",
        parameters={"phone": {"type": "string"}},
        required=["phone"],
        handler=lambda phone, **_: {"success": True, "customer_id": "customer-1"},
        source_module="voice_agent.tools.crm_customer",
    )
    server.register_tool(
        name="save_call_summary",
        description="Synthetic summary persistence",
        parameters=OPEN_FIXTURE_PARAMETERS,
        handler=lambda **kwargs: summary_calls.append(kwargs)
        or {"success": True, "call_id": "call-1"},
        source_module="voice_agent.tools.crm_calls",
    )
    server.register_tool(
        name="update_call_transcript",
        description="Synthetic transcript persistence",
        parameters=OPEN_FIXTURE_PARAMETERS,
        handler=lambda **kwargs: transcript_calls.append(kwargs) or {"success": True},
        source_module="voice_agent.tools.crm_calls",
    )
    return server, session, observed_contexts, summary_calls, transcript_calls


@pytest.mark.asyncio
async def test_tenant_bound_post_call_context_preserves_authority_and_replays_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    post_call = importlib.import_module("voice_agent.services.post_call")
    tools = importlib.import_module("voice_agent.tools")
    server, session, observed_contexts, summary_calls, transcript_calls = (
        _tenant_bound_post_call_server(monkeypatch)
    )
    summary_generations = 0

    async def generate_ai_summary(transcript: str) -> str:
        nonlocal summary_generations
        summary_generations += 1
        return f"Summary {summary_generations}"

    monkeypatch.setattr(tools, "get_mcp_server", lambda: server)
    monkeypatch.setattr(post_call.SETTINGS, "auto_save_call_summary", True)
    monkeypatch.setattr(post_call.SETTINGS, "min_call_duration_to_save", 0.0)
    monkeypatch.setattr(post_call.SETTINGS, "crm_default_org_id", ORG_A)
    monkeypatch.setattr(post_call.SETTINGS, "establishment_id", None)
    monkeypatch.setattr(post_call, "generate_ai_summary", generate_ai_summary)
    try:
        first = await post_call.process_post_call(
            call_sid="CA123",
            caller_phone="+15550001001",
            duration=30.0,
            messages=_messages(),
            crm_scope=_scope(),
            execution_session=session,
        )
        second = await post_call.process_post_call(
            call_sid="CA123",
            caller_phone="+15550001001",
            duration=30.0,
            messages=_messages(),
            crm_scope=_scope(),
            execution_session=session,
        )

        assert first.status == "succeeded"
        assert second.status == "succeeded"
        assert first.call_id == "call-1"
        assert second.call_id == "call-1"
        assert summary_generations == 1
        assert len(summary_calls) == 1
        assert len(transcript_calls) == 1
        assert observed_contexts
        assert {context.tenant_id for context in observed_contexts} == {"tenant-post-call"}
        assert {context.agent_id for context in observed_contexts} == {"agent-post-call"}
        assert all(
            context.allowlist == post_call.INTERNAL_POST_CALL_TOOL_ALLOWLIST
            for context in observed_contexts
        )
    finally:
        session.close()


@pytest.mark.asyncio
async def test_tenant_bound_post_call_rejects_wrong_crm_scope_before_ai_or_handlers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    post_call = importlib.import_module("voice_agent.services.post_call")
    tools = importlib.import_module("voice_agent.tools")
    server, session, observed_contexts, summary_calls, transcript_calls = (
        _tenant_bound_post_call_server(monkeypatch)
    )
    summary_generations = 0

    async def generate_ai_summary(transcript: str) -> str:
        nonlocal summary_generations
        summary_generations += 1
        return "Summary"

    monkeypatch.setattr(tools, "get_mcp_server", lambda: server)
    monkeypatch.setattr(post_call.SETTINGS, "auto_save_call_summary", True)
    monkeypatch.setattr(post_call.SETTINGS, "min_call_duration_to_save", 0.0)
    monkeypatch.setattr(post_call.SETTINGS, "crm_default_org_id", ORG_A)
    monkeypatch.setattr(post_call.SETTINGS, "establishment_id", None)
    monkeypatch.setattr(post_call, "generate_ai_summary", generate_ai_summary)
    try:
        outcome = await post_call.process_post_call(
            call_sid="CA123",
            caller_phone="+15550001001",
            duration=30.0,
            messages=_messages(),
            customer_id="customer-1",
            crm_scope=_scope(ORG_B),
            execution_session=session,
        )

        assert outcome.status == "failed"
        assert outcome.call_id is None
        assert outcome.reason == "tool_execution_authority_mismatch"
        assert summary_generations == 0
        assert observed_contexts == []
        assert summary_calls == []
        assert transcript_calls == []
    finally:
        session.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("denylist_env", "allowlist_env"),
    [
        (
            "VOICE_AGENT_TOOL_DENYLIST_TENANT_TENANT_POST_CALL",
            "VOICE_AGENT_TOOL_ALLOWLIST_TENANT_TENANT_POST_CALL",
        ),
        (
            "VOICE_AGENT_TOOL_DENYLIST_AGENT_AGENT_POST_CALL",
            "VOICE_AGENT_TOOL_ALLOWLIST_AGENT_AGENT_POST_CALL",
        ),
    ],
)
async def test_scoped_summary_denylist_blocks_initial_post_call_write(
    monkeypatch: pytest.MonkeyPatch,
    denylist_env: str,
    allowlist_env: str,
) -> None:
    post_call = importlib.import_module("voice_agent.services.post_call")
    tools = importlib.import_module("voice_agent.tools")
    server, session, observed_contexts, summary_calls, transcript_calls = (
        _tenant_bound_post_call_server(monkeypatch)
    )

    monkeypatch.setenv(denylist_env, "save_call_summary")
    monkeypatch.setenv(allowlist_env, "delete_task")
    monkeypatch.setattr(tools, "get_mcp_server", lambda: server)
    monkeypatch.setattr(post_call.SETTINGS, "auto_save_call_summary", True)
    monkeypatch.setattr(post_call.SETTINGS, "min_call_duration_to_save", 0.0)
    monkeypatch.setattr(post_call.SETTINGS, "crm_default_org_id", ORG_A)
    monkeypatch.setattr(post_call.SETTINGS, "establishment_id", None)
    monkeypatch.setattr(post_call, "generate_ai_summary", _short_summary)
    try:
        outcome = await post_call.process_post_call(
            call_sid="CA123",
            caller_phone="+15550001001",
            duration=30.0,
            messages=_messages(),
            customer_id="customer-1",
            crm_scope=_scope(),
            execution_session=session,
        )

        assert outcome.status == "failed"
        assert outcome.call_id is None
        assert outcome.reason == "Tool is not authorized: save_call_summary"
        assert summary_calls == []
        assert transcript_calls == []
        assert observed_contexts
        assert all("delete_task" not in context.allowlist for context in observed_contexts)
        assert all("save_call_summary" in context.denylist for context in observed_contexts)
    finally:
        session.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("denylist_env", "allowlist_env"),
    [
        (
            "VOICE_AGENT_TOOL_DENYLIST_TENANT_TENANT_POST_CALL",
            "VOICE_AGENT_TOOL_ALLOWLIST_TENANT_TENANT_POST_CALL",
        ),
        (
            "VOICE_AGENT_TOOL_DENYLIST_AGENT_AGENT_POST_CALL",
            "VOICE_AGENT_TOOL_ALLOWLIST_AGENT_AGENT_POST_CALL",
        ),
    ],
)
async def test_scoped_summary_denylist_blocks_cached_post_call_id_replay(
    monkeypatch: pytest.MonkeyPatch,
    denylist_env: str,
    allowlist_env: str,
) -> None:
    post_call = importlib.import_module("voice_agent.services.post_call")
    tools = importlib.import_module("voice_agent.tools")
    server, session, observed_contexts, summary_calls, transcript_calls = (
        _tenant_bound_post_call_server(monkeypatch)
    )

    monkeypatch.setattr(tools, "get_mcp_server", lambda: server)
    monkeypatch.setattr(post_call.SETTINGS, "auto_save_call_summary", True)
    monkeypatch.setattr(post_call.SETTINGS, "min_call_duration_to_save", 0.0)
    monkeypatch.setattr(post_call.SETTINGS, "crm_default_org_id", ORG_A)
    monkeypatch.setattr(post_call.SETTINGS, "establishment_id", None)
    monkeypatch.setattr(post_call, "generate_ai_summary", _short_summary)
    try:
        first = await post_call.process_post_call(
            call_sid="CA123",
            caller_phone="+15550001001",
            duration=30.0,
            messages=_messages(),
            customer_id="customer-1",
            crm_scope=_scope(),
            execution_session=session,
        )

        monkeypatch.setenv(denylist_env, "save_call_summary")
        monkeypatch.setenv(allowlist_env, "delete_task")
        second = await post_call.process_post_call(
            call_sid="CA123",
            caller_phone="+15550001001",
            duration=30.0,
            messages=_messages(),
            customer_id="customer-1",
            crm_scope=_scope(),
            execution_session=session,
        )

        assert first.status == "succeeded"
        assert first.call_id == "call-1"
        assert second.status != "succeeded"
        assert second.call_id is None
        assert second.reason == "Tool is not authorized: save_call_summary"
        assert len(summary_calls) == 1
        assert len(transcript_calls) == 1
        assert observed_contexts
        assert all("delete_task" not in context.allowlist for context in observed_contexts)
        assert "save_call_summary" in observed_contexts[-1].denylist
    finally:
        session.close()


@pytest.mark.asyncio
async def test_same_session_repeat_replays_summary_without_regenerating(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    post_call = importlib.import_module("voice_agent.services.post_call")
    tools = importlib.import_module("voice_agent.tools")
    server, session, summary_calls, _ = _real_post_call_server(monkeypatch)
    summary_generations = 0

    async def generate_ai_summary(transcript: str) -> str:
        nonlocal summary_generations
        summary_generations += 1
        return f"Summary {summary_generations}"

    monkeypatch.setattr(tools, "get_mcp_server", lambda: server)
    monkeypatch.setattr(post_call.SETTINGS, "auto_save_call_summary", True)
    monkeypatch.setattr(post_call.SETTINGS, "min_call_duration_to_save", 0.0)
    monkeypatch.setattr(post_call, "generate_ai_summary", generate_ai_summary)
    try:
        first = await post_call.process_post_call(
            call_sid="CA123",
            caller_phone="+15550001001",
            duration=30.0,
            messages=_messages(),
            crm_scope=_scope(),
            execution_session=session,
        )
        second = await post_call.process_post_call(
            call_sid="CA123",
            caller_phone="+15550001001",
            duration=30.0,
            messages=_messages(),
            crm_scope=_scope(),
            execution_session=session,
        )

        assert first.status == "succeeded"
        assert second.status == "succeeded"
        assert summary_generations == 1
        assert len(summary_calls) == 1
    finally:
        session.close()


@pytest.mark.asyncio
async def test_cached_summary_revalidates_authority_before_revealing_call_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    post_call = importlib.import_module("voice_agent.services.post_call")
    tools = importlib.import_module("voice_agent.tools")
    server, session, _, _ = _real_post_call_server(monkeypatch)
    monkeypatch.setattr(tools, "get_mcp_server", lambda: server)
    monkeypatch.setattr(post_call.SETTINGS, "auto_save_call_summary", True)
    monkeypatch.setattr(post_call.SETTINGS, "min_call_duration_to_save", 0.0)
    monkeypatch.setattr(post_call, "generate_ai_summary", _short_summary)
    try:
        first = await post_call.process_post_call(
            call_sid="CA123",
            caller_phone="+15550001001",
            duration=30.0,
            messages=_messages(),
            customer_id="customer-1",
            crm_scope=_scope(ORG_A),
            execution_session=session,
        )
        second = await post_call.process_post_call(
            call_sid="CA123",
            caller_phone="+15550001001",
            duration=30.0,
            messages=_messages(),
            customer_id="customer-1",
            crm_scope=_scope(ORG_B),
            execution_session=session,
        )

        assert first.call_id == "call-1"
        assert second.status != "succeeded"
        assert second.call_id is None
        assert second.reason == "tool_execution_authority_mismatch"
    finally:
        session.close()


@pytest.mark.asyncio
async def test_cached_summary_revalidates_invalid_candidate_before_ai_or_call_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    post_call = importlib.import_module("voice_agent.services.post_call")
    tools = importlib.import_module("voice_agent.tools")
    server, session, summary_calls, _ = _real_post_call_server(monkeypatch)
    summary_generations = 0

    async def generate_ai_summary(transcript: str) -> str:
        nonlocal summary_generations
        summary_generations += 1
        return f"Summary {summary_generations}"

    monkeypatch.setattr(tools, "get_mcp_server", lambda: server)
    monkeypatch.setattr(post_call.SETTINGS, "auto_save_call_summary", True)
    monkeypatch.setattr(post_call.SETTINGS, "min_call_duration_to_save", 0.0)
    monkeypatch.setattr(post_call, "generate_ai_summary", generate_ai_summary)
    try:
        first = await post_call.process_post_call(
            call_sid="CA123",
            caller_phone="+15550001001",
            duration=30.0,
            messages=_messages(),
            customer_id="customer-1",
            crm_scope=_scope(),
            execution_session=session,
        )
        second = await post_call.process_post_call(
            call_sid="CA123",
            caller_phone="+15550001001",
            duration=30.0,
            messages=_messages(),
            customer_id="customer-1",
            crm_scope=_resolved_scope_with_invalid_field("source", "forged"),
            execution_session=session,
        )

        assert first.call_id == "call-1"
        assert second.status == "failed"
        assert second.call_id is None
        assert second.reason in {"tool_execution_authority_mismatch", "crm_scope_invalid"}
        assert summary_generations == 1
        assert len(summary_calls) == 1
    finally:
        session.close()


@pytest.mark.asyncio
async def test_cached_summary_revalidates_current_denylist_before_revealing_call_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    post_call = importlib.import_module("voice_agent.services.post_call")
    tools = importlib.import_module("voice_agent.tools")
    server, session, _, _ = _real_post_call_server(monkeypatch)
    monkeypatch.setattr(tools, "get_mcp_server", lambda: server)
    monkeypatch.setattr(post_call.SETTINGS, "auto_save_call_summary", True)
    monkeypatch.setattr(post_call.SETTINGS, "min_call_duration_to_save", 0.0)
    monkeypatch.setattr(post_call, "generate_ai_summary", _short_summary)
    try:
        first = await post_call.process_post_call(
            call_sid="CA123",
            caller_phone="+15550001001",
            duration=30.0,
            messages=_messages(),
            customer_id="customer-1",
            crm_scope=_scope(),
            execution_session=session,
        )
        monkeypatch.setenv("VOICE_AGENT_TOOL_DENYLIST", "save_call_summary")
        second = await post_call.process_post_call(
            call_sid="CA123",
            caller_phone="+15550001001",
            duration=30.0,
            messages=_messages(),
            customer_id="customer-1",
            crm_scope=_scope(),
            execution_session=session,
        )

        assert first.call_id == "call-1"
        assert second.status != "succeeded"
        assert second.call_id is None
        assert second.reason == "Tool is not authorized: save_call_summary"
    finally:
        session.close()


def _dispatcher_post_call_lookup_server(monkeypatch: pytest.MonkeyPatch, lookup_handler: Any):
    monkeypatch.setenv(
        "VOICE_AGENT_TOOL_ALLOWLIST",
        "get_customer_by_phone,save_call_summary,update_call_transcript",
    )
    monkeypatch.setattr(
        "voice_agent.tools.server.MCPToolsServer._load_custom_tools",
        lambda self: None,
    )
    server_module = importlib.import_module("voice_agent.tools.server")
    context, session = _session_context(
        ["get_customer_by_phone", "save_call_summary", "update_call_transcript"]
    )
    server = server_module.MCPToolsServer(context=context)
    summary_calls: list[dict[str, Any]] = []
    transcript_calls: list[dict[str, Any]] = []

    server.register_tool(
        name="get_customer_by_phone",
        description="Synthetic customer lookup",
        parameters={"phone": {"type": "string"}},
        required=["phone"],
        handler=lookup_handler,
        source_module="voice_agent.tools.crm_customer",
    )
    server.register_tool(
        name="save_call_summary",
        description="Synthetic summary persistence",
        parameters=OPEN_FIXTURE_PARAMETERS,
        handler=lambda **kwargs: summary_calls.append(kwargs)
        or {"success": True, "call_id": "call-1"},
        source_module="voice_agent.tools.crm_calls",
    )
    server.register_tool(
        name="update_call_transcript",
        description="Synthetic transcript persistence",
        parameters=OPEN_FIXTURE_PARAMETERS,
        handler=lambda **kwargs: transcript_calls.append(kwargs) or {"success": True},
        source_module="voice_agent.tools.crm_calls",
    )
    return server, session, summary_calls, transcript_calls


@pytest.mark.asyncio
async def test_lookup_transient_failure_is_not_flattened_to_customer_not_found(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    post_call = importlib.import_module("voice_agent.services.post_call")
    tools = importlib.import_module("voice_agent.tools")
    pii_phone = "+15550001001"

    def lookup_handler(phone: str, **_: Any) -> dict[str, Any]:
        return {
            "success": False,
            "error": "Database error: transient outage",
            "phone": phone,
        }

    server, session, summary_calls, transcript_calls = _dispatcher_post_call_lookup_server(
        monkeypatch,
        lookup_handler,
    )
    summary_generations = 0

    async def generate_ai_summary(transcript: str) -> str:
        nonlocal summary_generations
        summary_generations += 1
        return "Summary"

    monkeypatch.setattr(tools, "get_mcp_server", lambda: server)
    monkeypatch.setattr(post_call.SETTINGS, "auto_save_call_summary", True)
    monkeypatch.setattr(post_call.SETTINGS, "min_call_duration_to_save", 0.0)
    monkeypatch.setattr(post_call, "generate_ai_summary", generate_ai_summary)
    try:
        outcome = await post_call.process_post_call(
            call_sid="CA123",
            caller_phone=pii_phone,
            duration=30.0,
            messages=_messages(),
            crm_scope=_scope(),
            execution_session=session,
        )

        assert outcome.status == "failed"
        assert outcome.reason == "customer_lookup_failed"
        assert pii_phone not in str(outcome)
        assert summary_generations == 0
        assert summary_calls == []
        assert transcript_calls == []
    finally:
        session.close()


@pytest.mark.asyncio
async def test_lookup_genuine_miss_returns_customer_not_found_without_summary(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    post_call = importlib.import_module("voice_agent.services.post_call")
    tools = importlib.import_module("voice_agent.tools")
    pii_phone = "+15550001001"

    def lookup_handler(phone: str, **_: Any) -> dict[str, Any]:
        return {
            "success": True,
            "found": False,
            "message": "No customer found",
            "phone": phone,
        }

    server, session, summary_calls, transcript_calls = _dispatcher_post_call_lookup_server(
        monkeypatch,
        lookup_handler,
    )
    summary_generations = 0

    async def generate_ai_summary(transcript: str) -> str:
        nonlocal summary_generations
        summary_generations += 1
        return "Summary"

    monkeypatch.setattr(tools, "get_mcp_server", lambda: server)
    monkeypatch.setattr(post_call.SETTINGS, "auto_save_call_summary", True)
    monkeypatch.setattr(post_call.SETTINGS, "min_call_duration_to_save", 0.0)
    monkeypatch.setattr(post_call, "generate_ai_summary", generate_ai_summary)
    try:
        outcome = await post_call.process_post_call(
            call_sid="CA123",
            caller_phone=pii_phone,
            duration=30.0,
            messages=_messages(),
            crm_scope=_scope(),
            execution_session=session,
        )

        assert outcome.status == "skipped"
        assert outcome.reason == "customer_not_found"
        assert summary_generations == 0
        assert summary_calls == []
        assert transcript_calls == []
    finally:
        session.close()


@pytest.mark.asyncio
async def test_lookup_retry_can_recover_without_duplicate_summary_write(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    post_call = importlib.import_module("voice_agent.services.post_call")
    tools = importlib.import_module("voice_agent.tools")
    lookup_results = [
        {
            "success": False,
            "error": "Database error: transient outage",
            "phone": "+15550001001",
        },
        {"success": True, "found": True, "customer_id": "customer-1"},
        {"success": True, "found": True, "customer_id": "customer-1"},
    ]

    def lookup_handler(phone: str, **_: Any) -> dict[str, Any]:
        assert phone == "+15550001001"
        return lookup_results.pop(0)

    server, session, summary_calls, _ = _dispatcher_post_call_lookup_server(
        monkeypatch,
        lookup_handler,
    )
    summary_generations = 0

    async def generate_ai_summary(transcript: str) -> str:
        nonlocal summary_generations
        summary_generations += 1
        return f"Summary {summary_generations}"

    monkeypatch.setattr(tools, "get_mcp_server", lambda: server)
    monkeypatch.setattr(post_call.SETTINGS, "auto_save_call_summary", True)
    monkeypatch.setattr(post_call.SETTINGS, "min_call_duration_to_save", 0.0)
    monkeypatch.setattr(post_call, "generate_ai_summary", generate_ai_summary)
    try:
        first = await post_call.process_post_call(
            call_sid="CA123",
            caller_phone="+15550001001",
            duration=30.0,
            messages=_messages(),
            crm_scope=_scope(),
            execution_session=session,
        )
        second = await post_call.process_post_call(
            call_sid="CA123",
            caller_phone="+15550001001",
            duration=30.0,
            messages=_messages(),
            crm_scope=_scope(),
            execution_session=session,
        )
        third = await post_call.process_post_call(
            call_sid="CA123",
            caller_phone="+15550001001",
            duration=30.0,
            messages=_messages(),
            crm_scope=_scope(),
            execution_session=session,
        )

        assert first.status == "failed"
        assert first.reason == "customer_lookup_failed"
        assert second.status == "succeeded"
        assert third.status == "succeeded"
        assert summary_generations == 1
        assert len(summary_calls) == 1
    finally:
        session.close()


@pytest.mark.asyncio
async def test_outer_post_call_cancellation_propagates_with_phase_attempt_retained(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    post_call = importlib.import_module("voice_agent.services.post_call")
    tools = importlib.import_module("voice_agent.tools")
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", "get_customer_by_phone,save_call_summary")
    monkeypatch.setenv("VOICE_AGENT_TOOL_TIMEOUT_SECONDS", "1.0")
    monkeypatch.setattr(
        "voice_agent.tools.server.MCPToolsServer._load_custom_tools",
        lambda self: None,
    )
    server_module = importlib.import_module("voice_agent.tools.server")
    context, session = _session_context(["get_customer_by_phone", "save_call_summary"])
    server = server_module.MCPToolsServer(context=context)
    entered = asyncio.Event()
    release = asyncio.Event()

    async def save_call_summary(**_: Any) -> dict[str, Any]:
        entered.set()
        await release.wait()
        return {"success": True, "call_id": "call-1"}

    server.register_tool(
        name="get_customer_by_phone",
        description="Synthetic customer lookup",
        parameters={"phone": {"type": "string"}},
        required=["phone"],
        handler=lambda phone, **_: {"success": True, "customer_id": "customer-1"},
        source_module="voice_agent.tools.crm_customer",
    )
    server.register_tool(
        name="save_call_summary",
        description="Synthetic held summary persistence",
        parameters=OPEN_FIXTURE_PARAMETERS,
        handler=save_call_summary,
        source_module="voice_agent.tools.crm_calls",
    )
    monkeypatch.setattr(tools, "get_mcp_server", lambda: server)
    monkeypatch.setattr(post_call.SETTINGS, "auto_save_call_summary", True)
    monkeypatch.setattr(post_call.SETTINGS, "min_call_duration_to_save", 0.0)
    monkeypatch.setattr(post_call, "generate_ai_summary", _short_summary)
    try:
        task = asyncio.create_task(
            post_call.process_post_call(
                call_sid="CA123",
                caller_phone="+15550001001",
                duration=30.0,
                messages=_messages(),
                crm_scope=_scope(),
                execution_session=session,
            )
        )
        await asyncio.wait_for(entered.wait(), timeout=1.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert session.get_attempt(
            "post_call:summary",
            "voice_agent.tools.crm_calls",
            "save_call_summary",
        )
    finally:
        release.set()
        await _wait_for_session_idle(session)
        session.close()


@pytest.mark.asyncio
async def test_skipped_short_call_returns_typed_skipped_outcome(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    post_call = importlib.import_module("voice_agent.services.post_call")
    _, session = _session_context(["save_call_summary"])
    monkeypatch.setattr(post_call.SETTINGS, "auto_save_call_summary", True)
    monkeypatch.setattr(post_call.SETTINGS, "min_call_duration_to_save", 60.0)
    try:
        outcome = await post_call.process_post_call(
            call_sid="CA123",
            caller_phone="+15550001001",
            duration=30.0,
            messages=_messages(),
            crm_scope=_scope(),
            execution_session=session,
        )

        assert outcome.status == "skipped"
        assert outcome.reason == "call_too_short"
    finally:
        session.close()
