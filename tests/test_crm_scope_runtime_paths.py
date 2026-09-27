from __future__ import annotations

import asyncio
import importlib
import threading
from typing import Any
from uuid import UUID

import pytest

from voice_agent.config import Settings
from voice_agent.tools._crm_scope import (
    CrmScopeError,
    ResolvedCrmScope,
    resolve_standalone_crm_scope,
)
from voice_agent.tools.policy import ToolRuntimeContext

ORG_A = "11111111-1111-4111-8111-111111111111"
ORG_B = "22222222-2222-4222-8222-222222222222"
PHONE = "+5511999990001"


def _scope(org_id: str = ORG_A) -> ResolvedCrmScope:
    return ResolvedCrmScope(org_id=UUID(org_id), source="standalone_setting")


class ParamsStub:
    def __init__(self, arguments: dict[str, Any], tool_call_id: str = "tool-call-1") -> None:
        self.arguments = arguments
        self.tool_call_id = tool_call_id
        self.results: list[dict[str, Any]] = []

    async def result_callback(self, result: dict[str, Any]) -> None:
        self.results.append(result)


def _context_with_session(
    *,
    allowlist: frozenset[str],
    crm_scope: ResolvedCrmScope | None = None,
) -> ToolRuntimeContext:
    execution = importlib.import_module("voice_agent.tools._execution")
    base_context = ToolRuntimeContext(allowlist=allowlist, crm_scope=crm_scope)
    session = execution.ToolExecutionSession.from_runtime_context(base_context, call_sid="CA123")
    return ToolRuntimeContext(
        allowlist=allowlist,
        crm_scope=crm_scope,
        execution_session=session,
    )


class ContextRecordingServer:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any], Any]] = []

    def list_tools(self, context: Any = None) -> list[dict[str, Any]]:
        return [
            {
                "name": "get_customer_by_phone",
                "description": "lookup",
                "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
            },
            {
                "name": "get_customer_facts",
                "description": "facts",
                "parameters": {"type": "object", "properties": {}, "additionalProperties": False},
            },
        ]

    async def call_tool_async(
        self,
        name: str,
        arguments: dict[str, Any],
        context: Any = None,
        *,
        invocation_id: str | None = None,
    ):
        self.calls.append((name, arguments, context))
        if name == "get_customer_by_phone":
            return {
                "success": True,
                "result": {"id": "customer-a", "name": "Alice", "status": "active"},
            }
        if name == "get_customer_facts":
            return {
                "success": True,
                "result": {"facts": [{"fact_type": "preference", "content": "morning"}]},
            }
        if name == "get_last_call":
            return {"success": True, "result": {"summary": "Asked about pricing"}}
        if name == "get_pending_tasks":
            return {"success": True, "result": {"tasks": [{"description": "Send proposal"}]}}
        if name == "save_call_summary":
            return {"success": True, "result": {"call_id": "call-a"}}
        if name == "update_call_transcript":
            return {"success": True, "result": {"success": True}}
        return {"success": False, "error": f"unexpected {name}"}


@pytest.mark.asyncio
async def test_generated_tool_handler_passes_exact_crm_scope(monkeypatch: pytest.MonkeyPatch):
    """Generated Pipecat callbacks carry the exact trusted CRM scope."""
    tools = importlib.import_module("voice_agent.tools")
    server = ContextRecordingServer()
    crm_scope = _scope()
    monkeypatch.setattr(tools, "get_mcp_server", lambda: server)

    handlers = tools.get_tool_handlers(crm_scope=crm_scope, allowlist=["get_customer_by_phone"])
    params = ParamsStub({"phone": PHONE})

    await handlers["get_customer_by_phone"](params)

    assert params.results == [{"id": "customer-a", "name": "Alice", "status": "active"}]
    assert server.calls[0][2].crm_scope is crm_scope


@pytest.mark.asyncio
async def test_essential_handlers_pass_exact_crm_scope(monkeypatch: pytest.MonkeyPatch):
    """Essential handler fallback carries the exact trusted CRM scope."""
    tools = importlib.import_module("voice_agent.tools")
    server = ContextRecordingServer()
    crm_scope = _scope()
    monkeypatch.setattr(tools, "get_mcp_server", lambda: server)

    handlers = tools.get_essential_handlers(crm_scope=crm_scope)
    params = ParamsStub({"phone": PHONE})

    await handlers["get_customer_by_phone"](params)

    assert server.calls[0][2].crm_scope is crm_scope


@pytest.mark.asyncio
async def test_prefetch_passes_scope_to_every_crm_lookup(monkeypatch: pytest.MonkeyPatch):
    """Prefetch uses one captured CRM scope for customer, facts, calls and tasks."""
    context_module = importlib.import_module("voice_agent.context")
    tools = importlib.import_module("voice_agent.tools")
    server = ContextRecordingServer()
    crm_scope = _scope()
    monkeypatch.setattr(tools, "get_mcp_server", lambda: server)

    customer_context = await context_module.prefetch_customer_context(PHONE, crm_scope=crm_scope)

    assert customer_context.customer_id == "customer-a"
    assert [name for name, _, _ in server.calls] == [
        "get_customer_by_phone",
        "get_customer_facts",
        "get_last_call",
        "get_pending_tasks",
    ]
    assert all(call_context.crm_scope is crm_scope for _, _, call_context in server.calls)


@pytest.mark.asyncio
async def test_prefetch_without_scope_returns_empty_context_without_crm_calls(
    monkeypatch: pytest.MonkeyPatch,
):
    """Prefetch without CRM scope does not attempt customer enrichment."""
    context_module = importlib.import_module("voice_agent.context")
    tools = importlib.import_module("voice_agent.tools")
    server = ContextRecordingServer()
    monkeypatch.setattr(tools, "get_mcp_server", lambda: server)

    customer_context = await context_module.prefetch_customer_context(PHONE, crm_scope=None)

    assert customer_context.customer_id is None
    assert server.calls == []


@pytest.mark.asyncio
async def test_post_call_passes_scope_to_lookup_summary_and_transcript(
    monkeypatch: pytest.MonkeyPatch,
):
    """Post-call persistence uses one captured CRM scope for lookup and writes."""
    post_call = importlib.import_module("voice_agent.services.post_call")
    tools = importlib.import_module("voice_agent.tools")
    server = ContextRecordingServer()
    crm_scope = _scope()
    monkeypatch.setattr(tools, "get_mcp_server", lambda: server)
    monkeypatch.setattr(post_call.SETTINGS, "auto_save_call_summary", True)
    monkeypatch.setattr(post_call.SETTINGS, "min_call_duration_to_save", 0.0)

    async def generate_summary(transcript: str) -> str:
        return "Scoped summary"

    monkeypatch.setattr(post_call, "generate_ai_summary", generate_summary)

    result = await post_call.process_post_call(
        call_sid="CA123",
        caller_phone=PHONE,
        duration=12.0,
        messages=[
            {"role": "user", "content": "Tenho interesse no produto."},
            {"role": "assistant", "content": "Posso ajudar com a proposta."},
        ],
        crm_scope=crm_scope,
        execution_session=_context_with_session(
            allowlist=post_call.INTERNAL_POST_CALL_TOOL_ALLOWLIST,
            crm_scope=crm_scope,
        ).execution_session,
    )

    assert result.status == "succeeded"
    assert result.call_id == "call-a"
    assert [name for name, _, _ in server.calls] == [
        "get_customer_by_phone",
        "save_call_summary",
        "update_call_transcript",
    ]
    assert all(call_context.crm_scope is crm_scope for _, _, call_context in server.calls)


def test_non_crm_tool_execution_still_works_without_crm_scope(monkeypatch: pytest.MonkeyPatch):
    """Non-CRM tools remain usable when no CRM scope is configured."""
    monkeypatch.delenv("CRM_DEFAULT_ORG_ID", raising=False)
    monkeypatch.delenv("ESTABLISHMENT_ID", raising=False)
    server = importlib.import_module("voice_agent.tools.server").MCPToolsServer()

    result = server.call_tool("calculate", {"operation": "add", "a": 2, "b": 3})

    assert result["success"] is True
    assert result["result"]["result"] == 5


@pytest.mark.asyncio
async def test_generated_knowledge_handler_without_scope_returns_unconfigured_result(
    monkeypatch: pytest.MonkeyPatch,
):
    """Pipecat knowledge callback without CRM scope returns the normalized no-provider shape."""
    tools = importlib.import_module("voice_agent.tools")
    server_module = importlib.import_module("voice_agent.tools.server")
    crm_knowledge = importlib.import_module("voice_agent.tools.crm_knowledge")
    monkeypatch.delenv("CRM_DEFAULT_ORG_ID", raising=False)
    monkeypatch.delenv("ESTABLISHMENT_ID", raising=False)
    monkeypatch.setattr(
        crm_knowledge,
        "get_supabase_client",
        lambda: (_ for _ in ()).throw(
            AssertionError("missing callback scope must fail before CRM provider lookup")
        ),
    )
    server_module._mcp_server = None
    server_module._mcp_server_initialized = False

    handlers = tools.get_tool_handlers(crm_scope=None, allowlist=["search_knowledge_base"])
    params = ParamsStub({"query": "pricing"})

    await handlers["search_knowledge_base"](params)

    assert params.results == [
        {
            "success": True,
            "query": "pricing",
            "category": None,
            "result_count": 0,
            "search_type": "direct_lookup",
            "provider_available": False,
            "message": "Knowledge search is not configured yet.",
            "error": "crm_scope_unconfigured",
            "results": [],
        }
    ]


@pytest.mark.asyncio
async def test_concurrent_generated_crm_callbacks_keep_independent_a_b_scopes(
    monkeypatch: pytest.MonkeyPatch,
):
    """Concurrent generated callbacks keep their captured CRM scope in worker threads."""
    tools = importlib.import_module("voice_agent.tools")
    server_module = importlib.import_module("voice_agent.tools.server")
    barrier = threading.Barrier(2)
    observed_scopes: list[str] = []
    server = server_module.MCPToolsServer(
        context=ToolRuntimeContext(allowlist=frozenset({"custom_crm_barrier"}))
    )

    def handler(label: str, *, _crm_scope: ResolvedCrmScope):
        barrier.wait(timeout=1.0)
        org_id = str(_crm_scope.org_id)
        observed_scopes.append(org_id)
        return {"success": True, "label": label, "org_id": org_id}

    server.register_tool(
        name="custom_crm_barrier",
        description="CRM callback barrier",
        parameters={"required": ["label"], "properties": {"label": {"type": "string"}}},
        handler=handler,
        source_module="voice_agent.tools.crm_customer",
    )
    monkeypatch.setattr(tools, "get_mcp_server", lambda: server)

    handler_a = tools.get_tool_handlers(
        crm_scope=_scope(ORG_A),
        execution_session=_context_with_session(
            allowlist=frozenset({"custom_crm_barrier"}),
            crm_scope=_scope(ORG_A),
        ).execution_session,
        allowlist=["custom_crm_barrier"],
    )["custom_crm_barrier"]
    handler_b = tools.get_tool_handlers(
        crm_scope=_scope(ORG_B),
        execution_session=_context_with_session(
            allowlist=frozenset({"custom_crm_barrier"}),
            crm_scope=_scope(ORG_B),
        ).execution_session,
        allowlist=["custom_crm_barrier"],
    )["custom_crm_barrier"]
    params_a = ParamsStub({"label": "a"})
    params_b = ParamsStub({"label": "b"})

    await asyncio.wait_for(
        asyncio.gather(handler_a(params_a), handler_b(params_b)),
        timeout=2.0,
    )
    missing_result = await server.call_tool_async(
        "custom_crm_barrier",
        {"label": "missing"},
        invocation_id="missing",
    )

    assert params_a.results == [{"success": True, "label": "a", "org_id": ORG_A}]
    assert params_b.results == [{"success": True, "label": "b", "org_id": ORG_B}]
    assert sorted(observed_scopes) == sorted([ORG_A, ORG_B])
    assert missing_result["error"] == "crm_scope_unconfigured"


def test_concurrent_sync_call_tool_keeps_independent_a_b_scopes():
    """Concurrent sync call_tool executions keep separate CRM scopes in executor threads."""
    server_module = importlib.import_module("voice_agent.tools.server")
    barrier = threading.Barrier(2)
    observed_scopes: list[str] = []
    server = server_module.MCPToolsServer(
        context=ToolRuntimeContext(allowlist=frozenset({"custom_crm_sync_barrier"}))
    )

    def handler(label: str, *, _crm_scope: ResolvedCrmScope):
        barrier.wait(timeout=1.0)
        org_id = str(_crm_scope.org_id)
        observed_scopes.append(org_id)
        return {"success": True, "label": label, "org_id": org_id}

    server.register_tool(
        name="custom_crm_sync_barrier",
        description="CRM sync barrier",
        parameters={"required": ["label"], "properties": {"label": {"type": "string"}}},
        handler=handler,
        source_module="voice_agent.tools.crm_customer",
    )
    results: dict[str, dict[str, Any]] = {}
    errors: list[BaseException] = []

    def call_scoped(label: str, org_id: str) -> None:
        try:
            context = _context_with_session(
                allowlist=frozenset({"custom_crm_sync_barrier"}),
                crm_scope=_scope(org_id),
            )
            results[label] = server.call_tool(
                "custom_crm_sync_barrier",
                {"label": label},
                context,
                invocation_id=f"call-{label}",
            )
        except BaseException as exc:  # pragma: no cover - failure surfaced below
            errors.append(exc)

    thread_a = threading.Thread(target=call_scoped, args=("a", ORG_A))
    thread_b = threading.Thread(target=call_scoped, args=("b", ORG_B))

    thread_a.start()
    thread_b.start()
    thread_a.join(timeout=2.0)
    thread_b.join(timeout=2.0)

    assert not thread_a.is_alive()
    assert not thread_b.is_alive()
    assert errors == []
    assert results["a"]["success"] is True
    assert results["a"]["result"] == {"success": True, "label": "a", "org_id": ORG_A}
    assert results["b"]["success"] is True
    assert results["b"]["result"] == {"success": True, "label": "b", "org_id": ORG_B}
    assert sorted(observed_scopes) == sorted([ORG_A, ORG_B])


class OverlapRecordingServer(ContextRecordingServer):
    def __init__(self) -> None:
        super().__init__()
        self._condition = asyncio.Condition()
        self._customer_lookup_arrivals = 0

    async def call_tool_async(
        self,
        name: str,
        arguments: dict[str, Any],
        context: Any = None,
        *,
        invocation_id: str | None = None,
    ):
        if name == "get_customer_by_phone":
            async with self._condition:
                self._customer_lookup_arrivals += 1
                if self._customer_lookup_arrivals >= 2:
                    self._condition.notify_all()
                else:
                    await self._condition.wait_for(lambda: self._customer_lookup_arrivals >= 2)

        self.calls.append((name, arguments, context))
        org_id = str(context.crm_scope.org_id)
        if name == "get_customer_by_phone":
            return {
                "success": True,
                "result": {"id": f"customer-{org_id[-1]}", "name": org_id},
            }
        if name == "get_customer_facts":
            return {"success": True, "result": {"facts": []}}
        if name == "get_last_call":
            return {"success": True, "result": {"summary": org_id}}
        if name == "get_pending_tasks":
            return {"success": True, "result": {"tasks": []}}
        if name == "save_call_summary":
            return {"success": True, "result": {"call_id": f"call-{org_id[-1]}"}}
        if name == "update_call_transcript":
            return {"success": True, "result": {"success": True}}
        return {"success": False, "error": f"unexpected {name}"}


@pytest.mark.asyncio
async def test_concurrent_prefetch_and_post_call_keep_foreground_background_scopes(
    monkeypatch: pytest.MonkeyPatch,
):
    """Foreground prefetch and background post-call work keep separate captured CRM scopes."""
    context_module = importlib.import_module("voice_agent.context")
    post_call = importlib.import_module("voice_agent.services.post_call")
    tools = importlib.import_module("voice_agent.tools")
    server = OverlapRecordingServer()
    monkeypatch.setattr(tools, "get_mcp_server", lambda: server)
    monkeypatch.setattr(post_call.SETTINGS, "auto_save_call_summary", True)
    monkeypatch.setattr(post_call.SETTINGS, "min_call_duration_to_save", 0.0)

    async def generate_summary(transcript: str) -> str:
        return "Scoped summary"

    monkeypatch.setattr(post_call, "generate_ai_summary", generate_summary)

    prefetch_task = context_module.prefetch_customer_context(
        "+5511999990001",
        crm_scope=_scope(ORG_A),
    )
    post_call_task = post_call.process_post_call(
        call_sid="CA456",
        caller_phone="+5511999990002",
        duration=12.0,
        messages=[
            {"role": "user", "content": "Preciso de ajuda."},
            {"role": "assistant", "content": "Vou registrar."},
        ],
        crm_scope=_scope(ORG_B),
        execution_session=_context_with_session(
            allowlist=post_call.INTERNAL_POST_CALL_TOOL_ALLOWLIST,
            crm_scope=_scope(ORG_B),
        ).execution_session,
    )

    customer_context, outcome = await asyncio.wait_for(
        asyncio.gather(prefetch_task, post_call_task),
        timeout=2.0,
    )

    assert customer_context.customer_id == f"customer-{ORG_A[-1]}"
    assert outcome.call_id == f"call-{ORG_B[-1]}"
    prefetch_calls = [call for call in server.calls if call[1].get("phone") == "+5511999990001"]
    post_call_calls = [call for call in server.calls if call[1].get("phone") == "+5511999990002"]
    assert prefetch_calls[0][2].crm_scope.org_id == UUID(ORG_A)
    assert post_call_calls[0][2].crm_scope.org_id == UUID(ORG_B)
    prefetch_customer_calls = [
        call for call in server.calls if call[1].get("customer_id") == f"customer-{ORG_A[-1]}"
    ]
    post_call_customer_calls = [
        call for call in server.calls if call[1].get("customer_id") == f"customer-{ORG_B[-1]}"
    ]
    assert all(call[2].crm_scope.org_id == UUID(ORG_A) for call in prefetch_customer_calls)
    assert all(call[2].crm_scope.org_id == UUID(ORG_B) for call in post_call_customer_calls)
    assert all(call[2].crm_scope.org_id in {UUID(ORG_A), UUID(ORG_B)} for call in server.calls)


@pytest.mark.asyncio
async def test_managed_scope_resolution_keeps_prefetch_and_post_call_from_crm_queries(
    monkeypatch: pytest.MonkeyPatch,
):
    """Managed environments resolve no standalone scope and therefore make no CRM calls."""
    context_module = importlib.import_module("voice_agent.context")
    post_call = importlib.import_module("voice_agent.services.post_call")
    tools = importlib.import_module("voice_agent.tools")
    server = ContextRecordingServer()
    monkeypatch.setattr(tools, "get_mcp_server", lambda: server)
    monkeypatch.setenv("CRM_DEFAULT_ORG_ID", ORG_A)
    monkeypatch.setenv("ESTABLISHMENT_ID", "managed-establishment")
    monkeypatch.setattr(post_call.SETTINGS, "auto_save_call_summary", True)
    monkeypatch.setattr(post_call.SETTINGS, "min_call_duration_to_save", 0.0)

    with pytest.raises(CrmScopeError):
        resolve_standalone_crm_scope(Settings(_env_file=None))

    customer_context = await context_module.prefetch_customer_context(PHONE, crm_scope=None)
    post_call_id = await post_call.process_post_call(
        call_sid="CA789",
        caller_phone=PHONE,
        duration=12.0,
        messages=[{"role": "user", "content": "Olá"}],
        crm_scope=None,
    )

    assert customer_context.customer_id is None
    assert post_call_id.status == "skipped"
    assert post_call_id.reason == "crm_scope_unavailable"
    assert server.calls == []
