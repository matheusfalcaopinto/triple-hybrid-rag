from __future__ import annotations

from dataclasses import replace

import pytest

from voice_agent.call_validation import SuiteStore
from voice_agent.services import post_call
from voice_agent.tools._execution import ToolExecutionSession, ToolWorkCoordinator
from voice_agent.tools.policy import ToolRuntimeContext, build_runtime_context
from voice_agent.tools.server import MCPToolsServer

PHONE = "+55 (11) 0000-0007"


@pytest.fixture
def coordinator() -> ToolWorkCoordinator:
    owned = ToolWorkCoordinator()
    try:
        yield owned
    finally:
        owned.shutdown()


def _register_suite_tools(server: MCPToolsServer) -> None:
    server.register_tool(
        name="create_task",
        description="fixture task",
        parameters={"title": {"type": "string"}, "due_at": {"type": "string"}},
        required=["title"],
        handler=lambda **_kwargs: {"success": False, "error": "must be intercepted"},
        source_module="voice_agent.tools.crm_tasks",
    )
    server.register_tool(
        name="get_pending_tasks",
        description="fixture task read",
        parameters={},
        handler=lambda **_kwargs: {"success": False, "error": "must be intercepted"},
        source_module="voice_agent.tools.crm_tasks",
    )
    server.register_tool(
        name="save_call_summary",
        description="fixture summary",
        parameters={
            "customer_id": {"type": "string"},
            "summary": {"type": "string"},
            "outcome": {"type": "string"},
            "call_type": {"type": "string"},
            "duration_seconds": {"type": "integer"},
            "sentiment": {"type": "string"},
        },
        required=["customer_id", "summary"],
        handler=lambda **_kwargs: {"success": False, "error": "must be intercepted"},
        source_module="voice_agent.tools.crm_calls",
    )
    server.register_tool(
        name="update_call_transcript",
        description="fixture transcript",
        parameters={"call_id": {"type": "string"}, "transcript": {"type": "string"}},
        required=["call_id", "transcript"],
        handler=lambda **_kwargs: {"success": False, "error": "must be intercepted"},
        source_module="voice_agent.tools.crm_calls",
    )


def _store_scope_session(
    tmp_path,
    coordinator: ToolWorkCoordinator,
    monkeypatch: pytest.MonkeyPatch,
):
    store = SuiteStore.prepare(
        tmp_path / "suite-run",
        PHONE,
        run_id="run-post-call",
        chain_id="chain-post-call",
    )
    store.reserve_call("V2", "outbound", PHONE)
    scope = store.bind_call("CA-POST", PHONE, "outbound")
    context = build_runtime_context(
        call_test_scope=scope,
        allowlist={"create_task", "save_call_summary", "update_call_transcript"},
    )
    session = ToolExecutionSession.from_runtime_context(
        context,
        call_sid=scope.call_sid,
        coordinator=coordinator,
    )
    context = replace(context, execution_session=session)
    monkeypatch.setattr(
        "voice_agent.tools.server.MCPToolsServer._load_custom_tools",
        lambda self: None,
    )
    server = MCPToolsServer(context=context, coordinator=coordinator)
    _register_suite_tools(server)
    return store, scope, session, server


@pytest.mark.asyncio
async def test_prefetch_origin_does_not_consume_armed_fault(
    tmp_path,
    coordinator: ToolWorkCoordinator,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, scope, session, server = _store_scope_session(tmp_path, coordinator, monkeypatch)
    try:
        store.arm_case("CA-POST", "V2.3", "get_pending_tasks", "fail_before_effect")
        prefetch_context = ToolRuntimeContext(
            call_test_scope=scope,
            execution_session=session,
            allowlist=frozenset({"get_pending_tasks"}),
            operation_origin="prefetch",
        )
        prefetch = await server.call_tool_async(
            "get_pending_tasks",
            {},
            prefetch_context,
        )
        llm = await server.call_tool_async(
            "get_pending_tasks",
            {},
            replace(prefetch_context, operation_origin="llm"),
        )

        assert prefetch["success"] is True
        assert llm["success"] is False
        assert llm["result"]["error"] == "controlled_fixture_failure"
    finally:
        session.close()
        store.close()


@pytest.mark.asyncio
async def test_fenced_post_call_blocks_without_generating_or_writing(
    tmp_path,
    coordinator: ToolWorkCoordinator,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, scope, session, server = _store_scope_session(tmp_path, coordinator, monkeypatch)
    generated: list[str] = []
    try:
        store.arm_case("CA-POST", "V2.4", "create_task", "commit_then_exception")
        uncertain = await server.call_tool_async(
            "create_task",
            {"title": "tarefa incerta", "due_at": "2027-05-01T15:00:00-03:00"},
            replace(server.context, operation_origin="llm"),
            invocation_id="uncertain-task",
        )
        assert uncertain["error"] == "tool_execution_uncertain"

        async def fail_summary(_transcript: str) -> str:
            generated.append(_transcript)
            raise AssertionError("summary generation must be blocked by mutation fence")

        monkeypatch.setattr(post_call, "generate_ai_summary", fail_summary)
        monkeypatch.setattr("voice_agent.tools.get_mcp_server", lambda: server)

        outcome = await post_call.process_post_call(
            call_sid="CA-POST",
            caller_phone=PHONE,
            duration=60,
            messages=[
                {"role": "user", "content": "oi"},
                {"role": "assistant", "content": "ola"},
            ],
            customer_id=scope.contact_id,
            execution_session=session,
            call_test_scope=scope,
        )

        assert outcome.status == post_call.PostCallStatus.UNCERTAIN
        assert outcome.reason == "tool_execution_reconciliation_required"
        assert generated == []
        assert store.read_call_history(scope) == []
    finally:
        session.close()
        store.close()


@pytest.mark.asyncio
async def test_post_call_can_write_after_disconnect_until_invalidation(
    tmp_path,
    coordinator: ToolWorkCoordinator,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store, scope, session, server = _store_scope_session(tmp_path, coordinator, monkeypatch)
    try:
        store.close_call("CA-POST", reason="media_disconnected")
        generated: list[str] = []

        async def generate_summary(transcript: str) -> str:
            generated.append(transcript)
            return "resumo"

        monkeypatch.setattr(post_call, "generate_ai_summary", generate_summary)
        monkeypatch.setattr("voice_agent.tools.get_mcp_server", lambda: server)

        outcome = await post_call.process_post_call(
            call_sid="CA-POST",
            caller_phone=PHONE,
            duration=60,
            messages=[
                {"role": "user", "content": "preciso de ajuda"},
                {"role": "assistant", "content": "ajudei"},
            ],
            customer_id=scope.contact_id,
            execution_session=session,
            call_test_scope=scope,
        )

        assert outcome.status == post_call.PostCallStatus.SUCCEEDED
        history = store.read_call_history(scope)
        assert [item["kind"] for item in history] == ["summary", "transcript"]
        assert len(generated) == 1

        store.invalidate_call("CA-POST")
        blocked = await post_call.process_post_call(
            call_sid="CA-POST",
            caller_phone=PHONE,
            duration=60,
            messages=[
                {"role": "user", "content": "tardio"},
                {"role": "assistant", "content": "tardio"},
            ],
            customer_id=scope.contact_id,
            execution_session=session,
            call_test_scope=scope,
        )

        assert blocked.status != post_call.PostCallStatus.SUCCEEDED
        assert len(store.read_call_history(scope)) == 2
        assert len(generated) == 1
    finally:
        session.close()
        store.close()
