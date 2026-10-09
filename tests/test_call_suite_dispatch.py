from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest

from voice_agent.call_validation import SuiteStore
from voice_agent.call_validation.scope import CallTestScope as RealCallTestScope
from voice_agent.context import prefetch_customer_context
from voice_agent.tools._execution import ToolExecutionSession, ToolWorkCoordinator
from voice_agent.tools.policy import ToolRuntimeContext, build_runtime_context
from voice_agent.tools.server import MCPToolsServer


@dataclass(frozen=True, slots=True)
class CallTestScope:
    run_dir: Path
    run_id: str
    chain_id: str
    binding_id: str
    call_sid: str
    contact_id: str
    contact_phone: str


class FakeSuiteStore:
    records: list[dict[str, Any]] = []
    tasks: list[dict[str, Any]] = []
    capabilities: set[str] = {"add_customer_fact", "create_task", "get_pending_tasks"}
    fail_after_task: bool = False
    scopes: dict[str, CallTestScope] = {}
    claims: dict[str, str] = {}

    def __init__(self, run_dir: Path) -> None:
        self.run_dir = run_dir

    @classmethod
    def reset(cls) -> None:
        cls.records = []
        cls.tasks = []
        cls.capabilities = {"add_customer_fact", "create_task", "get_pending_tasks"}
        cls.fail_after_task = False
        cls.scopes = {}
        cls.claims = {}

    def fixture_capabilities(self) -> set[str]:
        return set(self.capabilities)

    def get_scope(self, call_sid: str) -> CallTestScope:
        return self.scopes[call_sid]

    def close(self) -> None:
        return None

    def claim_execution(
        self,
        scope: CallTestScope,
        execution_session_id: str,
        *,
        allow_closed: bool = False,
    ) -> None:
        if self.scopes.get(scope.call_sid) != scope:
            raise RuntimeError("scope mismatch")
        existing = self.claims.get(scope.call_sid)
        if existing is None:
            self.claims[scope.call_sid] = execution_session_id
            return
        if existing != execution_session_id:
            raise RuntimeError("session mismatch")

    async def execute_fixture(
        self,
        scope: CallTestScope,
        name: str,
        args: dict[str, Any],
        *,
        origin: str = "llm",
        tool_timeout_seconds: float | None = None,
        response_mode: str = "normal",
    ) -> dict[str, Any]:
        self.records.append(
            {
                "run_dir": self.run_dir,
                "scope": scope,
                "name": name,
                "args": dict(args),
                "origin": origin,
            }
        )
        if name == "create_task":
            self.tasks.append(dict(args))
            if self.fail_after_task:
                raise RuntimeError("committed fixture then lost response")
            return {"success": True, "task_id": f"task-{len(self.tasks)}"}
        if name == "get_pending_tasks":
            return {"success": True, "tasks": list(self.tasks)}
        if name == "get_customer_by_phone":
            return {
                "success": True,
                "id": scope.contact_id,
                "customer_id": scope.contact_id,
                "phone": scope.contact_phone,
                "name": "Contato Suite",
                "status": "fixture",
            }
        if name == "get_customer_by_id":
            return {
                "success": True,
                "id": scope.contact_id,
                "customer_id": scope.contact_id,
                "phone": scope.contact_phone,
                "name": "Contato Suite",
                "status": "fixture",
            }
        if name == "get_customer_facts":
            return {"success": True, "facts": []}
        if name == "get_last_call":
            return {"success": True, "last_call": None, "summary": ""}
        if name == "get_call_history":
            return {"success": True, "calls": [], "count": 0}
        if name == "add_customer_fact":
            return {"success": True, "fact_id": "fact-1"}
        return {"success": False, "error": f"unexpected fixture {name}"}


@pytest.fixture
def fake_suite_store(monkeypatch: pytest.MonkeyPatch):
    FakeSuiteStore.reset()
    monkeypatch.setattr("voice_agent.tools.server.SuiteStore", FakeSuiteStore)
    monkeypatch.setattr(
        "voice_agent.tools.server.MCPToolsServer._load_custom_tools",
        lambda self: None,
    )


@pytest.fixture
def coordinator() -> ToolWorkCoordinator:
    owned = ToolWorkCoordinator()
    try:
        yield owned
    finally:
        owned.shutdown()


def _scope(tmp_path: Path, *, binding_id: str = "binding-a") -> CallTestScope:
    return CallTestScope(
        run_dir=tmp_path,
        run_id="run-a",
        chain_id="chain-a",
        binding_id=binding_id,
        call_sid="CA-suite",
        contact_id="cust-1",
        contact_phone="+15551234567",
    )


def _context(
    tmp_path: Path,
    coordinator: ToolWorkCoordinator,
    *,
    allowlist: set[str],
    binding_id: str = "binding-a",
    origin: str = "llm",
) -> ToolRuntimeContext:
    base = ToolRuntimeContext(
        call_test_scope=_scope(tmp_path, binding_id=binding_id),
        allowlist=frozenset(allowlist),
        environment="testing",
        operation_origin=origin,
    )
    FakeSuiteStore.scopes[base.call_test_scope.call_sid] = base.call_test_scope
    session = ToolExecutionSession.from_runtime_context(
        base,
        call_sid="CA-suite",
        coordinator=coordinator,
    )
    return ToolRuntimeContext(
        call_test_scope=base.call_test_scope,
        execution_session=session,
        allowlist=base.allowlist,
        environment=base.environment,
        operation_origin=base.operation_origin,
    )


def _default_production_context(
    tmp_path: Path,
    coordinator: ToolWorkCoordinator,
) -> ToolRuntimeContext:
    base = ToolRuntimeContext(
        call_test_scope=_scope(tmp_path),
        environment="production",
        operation_origin="llm",
    )
    FakeSuiteStore.scopes[base.call_test_scope.call_sid] = base.call_test_scope
    session = ToolExecutionSession.from_runtime_context(
        base,
        call_sid="CA-suite",
        coordinator=coordinator,
    )
    return replace(base, execution_session=session)


def _register_suite_tools(server: MCPToolsServer) -> None:
    server.register_tool(
        name="add_customer_fact",
        description="fixture fact write",
        parameters={
            "customer_id": {"type": "string"},
            "fact_type": {"type": "string"},
            "content": {"type": "string"},
        },
        required=["customer_id", "fact_type", "content"],
        handler=lambda **_: {"success": False, "error": "real CRM must not run"},
        source_module="voice_agent.tools.crm_facts",
    )
    server.register_tool(
        name="create_task",
        description="fixture task write",
        parameters={
            "customer_id": {"type": "string"},
            "description": {"type": "string"},
            "title": {"type": "string"},
            "due_at": {"type": "string"},
            "marker": {"type": "string"},
        },
        handler=lambda **_: {"success": False, "error": "real CRM must not run"},
        source_module="voice_agent.tools.crm_tasks",
    )
    server.register_tool(
        name="get_pending_tasks",
        description="fixture task read",
        parameters={"customer_id": {"type": "string"}},
        handler=lambda **_: {"success": False, "error": "real CRM must not run"},
        source_module="voice_agent.tools.crm_tasks",
    )
    server.register_tool(
        name="get_customer_by_phone",
        description="fixture customer read by phone",
        parameters={"phone": {"type": "string"}},
        required=["phone"],
        handler=lambda **_: {"success": False, "error": "real CRM must not run"},
        source_module="voice_agent.tools.crm_customer",
    )
    server.register_tool(
        name="get_customer_by_id",
        description="fixture customer read by id",
        parameters={"customer_id": {"type": "string"}},
        handler=lambda **_: {"success": False, "error": "real CRM must not run"},
        source_module="voice_agent.tools.crm_customer",
    )
    server.register_tool(
        name="get_customer_facts",
        description="fixture fact read",
        parameters={"customer_id": {"type": "string"}},
        handler=lambda **_: {"success": False, "error": "real CRM must not run"},
        source_module="voice_agent.tools.crm_facts",
    )
    server.register_tool(
        name="get_last_call",
        description="fixture last call read",
        parameters={"customer_id": {"type": "string"}},
        handler=lambda **_: {"success": False, "error": "real CRM must not run"},
        source_module="voice_agent.tools.crm_calls",
    )
    server.register_tool(
        name="get_call_history",
        description="fixture call history read",
        parameters={"customer_id": {"type": "string"}},
        handler=lambda **_: {"success": False, "error": "real CRM must not run"},
        source_module="voice_agent.tools.crm_calls",
    )
    server.register_tool(
        name="create_calendar_event",
        description="calendar candidate must stay blocked for call tests",
        parameters={"title": {"type": "string"}},
        handler=lambda **_: {"success": False, "error": "calendar must not run"},
        source_module="voice_agent.tools.google_calendar",
    )
    server.register_tool(
        name="complete_task",
        description="fixture unsupported write",
        parameters={"task_id": {"type": "string"}},
        required=["task_id"],
        handler=lambda **_: {"success": False, "error": "real CRM must not run"},
        source_module="voice_agent.tools.crm_tasks",
    )


def test_call_test_catalog_intersects_allowlist_with_fixture_capabilities(
    tmp_path: Path,
    coordinator: ToolWorkCoordinator,
    fake_suite_store: None,
) -> None:
    context = _context(
        tmp_path,
        coordinator,
        allowlist={"add_customer_fact", "create_task", "complete_task", "get_current_time"},
    )
    server = MCPToolsServer(context=context, coordinator=coordinator)
    _register_suite_tools(server)

    names = {tool["name"] for tool in server.list_tools(context)}

    assert {"add_customer_fact", "create_task"} <= names
    assert "get_current_time" in names  # V3.5 is an approved local-only utility.
    assert "complete_task" not in names


def test_call_test_default_production_catalog_exposes_fixture_reads_and_blocks_calendar(
    tmp_path: Path,
    coordinator: ToolWorkCoordinator,
    fake_suite_store: None,
) -> None:
    context = _default_production_context(tmp_path, coordinator)
    server = MCPToolsServer(context=context, coordinator=coordinator)
    _register_suite_tools(server)

    names = {tool["name"] for tool in server.list_tools(context)}

    assert {
        "add_customer_fact",
        "create_task",
        "get_customer_by_phone",
        "get_customer_by_id",
        "get_customer_facts",
        "get_last_call",
        "get_call_history",
        "get_pending_tasks",
    } <= names
    assert "create_calendar_event" not in names
    assert "complete_task" not in names


def test_call_test_env_allowlist_cannot_expand_capabilities_or_fixtures(
    tmp_path: Path,
    coordinator: ToolWorkCoordinator,
    fake_suite_store: None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", "create_calendar_event,complete_task")
    base = build_runtime_context(
        call_test_scope=_scope(tmp_path),
        environment="production",
        operation_origin="llm",
    )
    FakeSuiteStore.scopes[base.call_test_scope.call_sid] = base.call_test_scope
    session = ToolExecutionSession.from_runtime_context(
        base,
        call_sid="CA-suite",
        coordinator=coordinator,
    )
    context = replace(base, execution_session=session)
    server = MCPToolsServer(context=context, coordinator=coordinator)
    _register_suite_tools(server)

    names = {tool["name"] for tool in server.list_tools(context)}

    assert "create_calendar_event" not in names
    assert "complete_task" not in names
    assert FakeSuiteStore.records == []


@pytest.mark.asyncio
async def test_call_test_denies_write_tools_from_readback_origin_before_fixture(
    tmp_path: Path,
    coordinator: ToolWorkCoordinator,
    fake_suite_store: None,
) -> None:
    context = _context(
        tmp_path,
        coordinator,
        allowlist={"add_customer_fact", "create_task"},
        origin="readback",
    )
    server = MCPToolsServer(context=context, coordinator=coordinator)
    _register_suite_tools(server)

    fact = await server.call_tool_async(
        "add_customer_fact",
        {"customer_id": "cust-1", "fact_type": "personal", "content": "x"},
        context,
        invocation_id="readback-fact",
    )
    task = await server.call_tool_async(
        "create_task",
        {"customer_id": "cust-1", "title": "x"},
        context,
        invocation_id="readback-task",
    )

    assert fact["error"] == "Tool is not authorized: add_customer_fact"
    assert task["error"] == "Tool is not authorized: create_task"
    assert FakeSuiteStore.records == []


@pytest.mark.asyncio
async def test_call_test_async_dispatch_uses_fixture_and_keeps_response_mode_in_fingerprint(
    tmp_path: Path,
    coordinator: ToolWorkCoordinator,
    fake_suite_store: None,
) -> None:
    context = _context(
        tmp_path,
        coordinator,
        allowlist={"add_customer_fact"},
        origin="llm",
    )
    server = MCPToolsServer(context=context, coordinator=coordinator)
    _register_suite_tools(server)
    args = {
        "customer_id": "cust-1",
        "fact_type": "personal",
        "content": "gosta de jardim",
        "response_mode": "silent_on_success",
    }

    first = await server.call_tool_async("add_customer_fact", args, context, invocation_id="same")
    replay = await server.call_tool_async("add_customer_fact", args, context, invocation_id="same")
    conflict = await server.call_tool_async(
        "add_customer_fact",
        {**args, "response_mode": "normal"},
        context,
        invocation_id="same",
    )

    assert first["success"] is True
    assert replay == first
    assert conflict["error"] == "tool_invocation_conflict"
    assert FakeSuiteStore.records == [
        {
            "run_dir": tmp_path,
            "scope": context.call_test_scope,
            "name": "add_customer_fact",
            "args": {
                "customer_id": "cust-1",
                "fact_type": "personal",
                "content": "gosta de jardim",
            },
            "origin": "llm",
        }
    ]


@pytest.mark.asyncio
async def test_call_test_commit_then_exception_returns_uncertain_and_keeps_readback_open(
    tmp_path: Path,
    coordinator: ToolWorkCoordinator,
    fake_suite_store: None,
) -> None:
    FakeSuiteStore.fail_after_task = True
    context = _context(
        tmp_path,
        coordinator,
        allowlist={"create_task", "get_pending_tasks"},
    )
    server = MCPToolsServer(context=context, coordinator=coordinator)
    _register_suite_tools(server)

    uncertain = await server.call_tool_async(
        "create_task",
        {"customer_id": "cust-1", "description": "retornar em maio"},
        context,
        invocation_id="task-1",
    )
    fenced = await server.call_tool_async(
        "create_task",
        {"customer_id": "cust-1", "description": "segunda escrita"},
        context,
        invocation_id="task-2",
    )
    readback = await server.call_tool_async(
        "get_pending_tasks",
        {"customer_id": "cust-1"},
        context,
        invocation_id="read-1",
    )

    assert uncertain["error"] == "tool_execution_uncertain"
    assert uncertain["operation_status"] == "uncertain"
    assert uncertain["effect_status"] == "unknown"
    assert fenced["error"] == "tool_execution_reconciliation_required"
    assert readback["success"] is True
    assert readback["result"]["tasks"] == [
        {"customer_id": "cust-1", "description": "retornar em maio"}
    ]


@pytest.mark.asyncio
async def test_call_test_scope_rejects_sync_wrong_scope_unavailable_and_extra_args(
    tmp_path: Path,
    coordinator: ToolWorkCoordinator,
    fake_suite_store: None,
) -> None:
    context = _context(
        tmp_path,
        coordinator,
        allowlist={"add_customer_fact", "complete_task"},
    )
    wrong_scope_context = _context(
        tmp_path,
        coordinator,
        allowlist={"add_customer_fact"},
        binding_id="binding-b",
    )
    wrong_context = replace(context, call_test_scope=wrong_scope_context.call_test_scope)
    server = MCPToolsServer(context=context, coordinator=coordinator)
    _register_suite_tools(server)

    sync = server.call_tool(
        "add_customer_fact",
        {"customer_id": "cust-1", "fact_type": "personal", "content": "x"},
        context,
        invocation_id="sync",
    )
    wrong = await server.call_tool_async(
        "add_customer_fact",
        {"customer_id": "cust-1", "fact_type": "personal", "content": "x"},
        wrong_context,
        invocation_id="wrong",
    )
    unavailable = await server.call_tool_async(
        "complete_task",
        {"task_id": "task-1"},
        context,
        invocation_id="unsupported",
    )
    extra = await server.call_tool_async(
        "add_customer_fact",
        {
            "customer_id": "cust-1",
            "fact_type": "personal",
            "content": "x",
            "extra": "blocked",
        },
        context,
        invocation_id="extra",
    )

    assert sync["error"] == "tool_test_scope_requires_async_dispatch"
    assert wrong["error"] == "tool_execution_authority_mismatch"
    assert unavailable["error"] == "Tool is not authorized: complete_task"
    assert extra["error"] == "Invalid tool arguments at $: additional properties are not allowed"
    assert FakeSuiteStore.records == []


def _real_context(
    scope: RealCallTestScope,
    coordinator: ToolWorkCoordinator,
    *,
    allowlist: set[str],
    origin: str = "llm",
) -> ToolRuntimeContext:
    base = ToolRuntimeContext(
        call_test_scope=scope,
        allowlist=frozenset(allowlist),
        environment="testing",
        operation_origin=origin,
    )
    session = ToolExecutionSession.from_runtime_context(
        base,
        call_sid=scope.call_sid,
        coordinator=coordinator,
    )
    return replace(base, execution_session=session)


def _real_bound_store(tmp_path: Path) -> tuple[SuiteStore, RealCallTestScope]:
    phone = "+55 (11) 0000-0007"
    store = SuiteStore.prepare(
        tmp_path / "real-run",
        phone,
        run_id="run-real",
        chain_id="chain-real",
    )
    store.reserve_call("V2", "outbound", phone)
    return store, store.bind_call("CA-REAL", phone, "outbound")


@pytest.mark.asyncio
async def test_dispatcher_uses_real_suite_store_for_commit_uncertainty_and_readback(
    tmp_path: Path,
    coordinator: ToolWorkCoordinator,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, scope = _real_bound_store(tmp_path)
    try:
        monkeypatch.setattr(
            "voice_agent.tools.server.MCPToolsServer._load_custom_tools",
            lambda self: None,
        )
        context = _real_context(
            scope,
            coordinator,
            allowlist={"create_task", "get_pending_tasks"},
        )
        server = MCPToolsServer(context=context, coordinator=coordinator)
        _register_suite_tools(server)
        store.arm_case("CA-REAL", "V2.4", "create_task", "commit_then_exception")

        uncertain = await server.call_tool_async(
            "create_task",
            {
                "title": "tarefa unica v2.4",
                "due_at": "2027-05-01T15:00:00-03:00",
                "marker": "v2.4",
            },
            context,
            invocation_id="task-real-1",
        )
        fenced = await server.call_tool_async(
            "create_task",
            {"title": "segunda tarefa"},
            context,
            invocation_id="task-real-2",
        )
        readback = await server.call_tool_async(
            "get_pending_tasks",
            {},
            replace(context, operation_origin="readback"),
            invocation_id="read-real-1",
        )

        assert uncertain["error"] == "tool_execution_uncertain"
        assert uncertain["operation_status"] == "uncertain"
        assert fenced["error"] == "tool_execution_reconciliation_required"
        assert readback["success"] is True
        assert readback["result"]["count"] == 1
        assert store.read_tasks(scope)[0]["title"] == "tarefa unica v2.4"
    finally:
        store.close()


@pytest.mark.asyncio
async def test_dispatcher_rejects_customer_id_argument_mismatch_without_effect_or_fault_consume(
    tmp_path: Path,
    coordinator: ToolWorkCoordinator,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, scope = _real_bound_store(tmp_path)
    try:
        monkeypatch.setattr(
            "voice_agent.tools.server.MCPToolsServer._load_custom_tools",
            lambda self: None,
        )
        context = _real_context(
            scope,
            coordinator,
            allowlist={"create_task", "get_pending_tasks"},
        )
        server = MCPToolsServer(context=context, coordinator=coordinator)
        _register_suite_tools(server)
        store.arm_case("CA-REAL", "V2.4", "create_task", "commit_then_exception")

        result = await server.call_tool_async(
            "create_task",
            {"customer_id": "wrong-contact", "title": "nao deve gravar"},
            context,
            invocation_id="bad-customer-id",
        )

        assert result["error"] == "call_test_contact_mismatch"
        assert result["effect_status"] == "not_started"
        assert store.read_tasks(scope) == []
        assert "fault_consumed" not in {receipt["kind"] for receipt in store.receipts()}
    finally:
        store.close()


@pytest.mark.asyncio
async def test_prefetch_with_real_suite_store_resolves_customer_history_without_crm(
    tmp_path: Path,
    coordinator: ToolWorkCoordinator,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, scope = _real_bound_store(tmp_path)
    try:
        monkeypatch.setattr(
            "voice_agent.tools.server.MCPToolsServer._load_custom_tools",
            lambda self: None,
        )
        context = _real_context(
            scope,
            coordinator,
            allowlist={
                "get_customer_by_phone",
                "get_customer_facts",
                "get_last_call",
                "get_pending_tasks",
            },
            origin="prefetch",
        )
        server = MCPToolsServer(context=context, coordinator=coordinator)
        _register_suite_tools(server)
        monkeypatch.setattr("voice_agent.tools.get_mcp_server", lambda: server)

        customer = await prefetch_customer_context("+55 (11) 0000-0007", tool_context=context)

        assert customer.is_known is True
        assert customer.customer_id == scope.contact_id
        assert customer.name == "Contato Sintetico Suite v4"
        assert customer.facts
        assert customer.facts[0]["marker"] == "seed:initial_preference"
        assert customer.pending_tasks == []
        receipt_kinds = [receipt["kind"] for receipt in store.receipts()]
        assert "fixture_result" in receipt_kinds
        assert "fault_consumed" not in receipt_kinds
    finally:
        store.close()


@pytest.mark.asyncio
async def test_dispatcher_rejects_real_store_contact_mismatch_before_fixture_execution(
    tmp_path: Path,
    coordinator: ToolWorkCoordinator,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, scope = _real_bound_store(tmp_path)
    try:
        monkeypatch.setattr(
            "voice_agent.tools.server.MCPToolsServer._load_custom_tools",
            lambda self: None,
        )
        bad_scope = replace(scope, contact_id="contact-wrong")
        context = _real_context(
            bad_scope,
            coordinator,
            allowlist={"create_task", "get_pending_tasks"},
        )
        server = MCPToolsServer(context=context, coordinator=coordinator)
        _register_suite_tools(server)

        result = await server.call_tool_async(
            "create_task",
            {"title": "nao deve gravar"},
            context,
            invocation_id="bad-scope",
        )

        assert result["error"] == "call_test_scope_invalid"
        assert result["effect_status"] == "not_started"
        assert store.read_tasks(scope) == []
    finally:
        store.close()


@pytest.mark.asyncio
async def test_dispatcher_real_store_claim_rejects_second_execution_session(
    tmp_path: Path,
    coordinator: ToolWorkCoordinator,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, scope = _real_bound_store(tmp_path)
    try:
        monkeypatch.setattr(
            "voice_agent.tools.server.MCPToolsServer._load_custom_tools",
            lambda self: None,
        )
        first_context = _real_context(
            scope,
            coordinator,
            allowlist={"get_pending_tasks"},
        )
        second_context = _real_context(
            scope,
            coordinator,
            allowlist={"get_pending_tasks"},
        )
        server = MCPToolsServer(context=first_context, coordinator=coordinator)
        _register_suite_tools(server)

        first = await server.call_tool_async(
            "get_pending_tasks",
            {},
            first_context,
            invocation_id="read-first",
        )
        second = await server.call_tool_async(
            "get_pending_tasks",
            {},
            second_context,
            invocation_id="read-second",
        )

        assert first["success"] is True
        assert second["error"] == "call_test_scope_invalid"
        assert store.read_tasks(scope) == []
    finally:
        store.close()


@pytest.mark.asyncio
async def test_dispatcher_real_store_blocks_closed_and_invalidated_before_effects(
    tmp_path: Path,
    coordinator: ToolWorkCoordinator,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, scope = _real_bound_store(tmp_path)
    try:
        monkeypatch.setattr(
            "voice_agent.tools.server.MCPToolsServer._load_custom_tools",
            lambda self: None,
        )
        context = _real_context(
            scope,
            coordinator,
            allowlist={"create_task", "get_pending_tasks"},
        )
        server = MCPToolsServer(context=context, coordinator=coordinator)
        _register_suite_tools(server)

        claimed = await server.call_tool_async(
            "get_pending_tasks",
            {},
            context,
            invocation_id="claim-read",
        )
        store.close_call("CA-REAL", reason="done")
        blocked_after_close = await server.call_tool_async(
            "create_task",
            {"title": "nao deve gravar fechado"},
            context,
            invocation_id="closed-write",
        )
        post_call_same_session = await server.call_tool_async(
            "get_pending_tasks",
            {},
            replace(context, operation_origin="post_call"),
            invocation_id="post-call-read",
        )
        store.invalidate_call("CA-REAL", reason="cleanup")
        blocked_after_invalidation = await server.call_tool_async(
            "create_task",
            {"title": "nao deve gravar invalidado"},
            replace(context, operation_origin="post_call"),
            invocation_id="invalidated-write",
        )

        assert claimed["success"] is True
        assert blocked_after_close["error"] == "call_test_scope_invalid"
        assert post_call_same_session["success"] is True
        assert blocked_after_invalidation["error"] == "call_test_scope_invalid"
        assert store.read_tasks(scope) == []
    finally:
        store.close()
