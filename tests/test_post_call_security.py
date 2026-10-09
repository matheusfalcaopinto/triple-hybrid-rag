from __future__ import annotations

import asyncio
from typing import Any
from uuid import UUID

import pytest

from voice_agent.tools._crm_scope import ResolvedCrmScope
from voice_agent.tools.policy import ToolRuntimeContext

ORG_A = "11111111-1111-4111-8111-111111111111"


def _scope() -> ResolvedCrmScope:
    return ResolvedCrmScope(org_id=UUID(ORG_A), source="standalone_setting")


def _execution_session(
    crm_scope: ResolvedCrmScope,
    *,
    tenant_id: str | None = None,
    agent_id: str | None = None,
):
    import voice_agent.tools._execution as execution_module

    context = ToolRuntimeContext(crm_scope=crm_scope, tenant_id=tenant_id, agent_id=agent_id)
    return execution_module.ToolExecutionSession.from_runtime_context(context, call_sid="CA123")


@pytest.mark.asyncio
async def test_post_call_uses_narrow_internal_tool_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import voice_agent.services.post_call as post_call_module
    import voice_agent.tools as tools_module

    calls: list[tuple[str, dict[str, Any], Any]] = []

    class FakeServer:
        async def call_tool_async(
            self,
            name: str,
            arguments: dict[str, Any],
            context: Any = None,
            *,
            invocation_id: str | None = None,
        ) -> dict[str, Any]:
            calls.append((name, arguments, context))
            if name == "get_customer_by_phone":
                return {"success": True, "result": {"customer_id": "customer-1"}}
            if name == "save_call_summary":
                return {"success": True, "result": {"call_id": "call-1"}}
            if name == "update_call_transcript":
                return {"success": True, "result": {}}
            raise AssertionError(f"unexpected tool call: {name}")

    monkeypatch.setattr(post_call_module.SETTINGS, "auto_save_call_summary", True)
    monkeypatch.setattr(post_call_module.SETTINGS, "min_call_duration_to_save", 0.0)
    monkeypatch.setattr(post_call_module.SETTINGS, "use_ai_summary_generation", False)
    monkeypatch.setattr(tools_module, "get_mcp_server", lambda: FakeServer())

    crm_scope = _scope()
    execution_session = _execution_session(crm_scope)
    outcome = await post_call_module.process_post_call(
        call_sid="CA123",
        caller_phone="+15550001001",
        duration=30.0,
        messages=[
            {"role": "user", "content": "Preciso de ajuda com minha conta."},
            {"role": "assistant", "content": "Claro, vou registrar o atendimento."},
        ],
        crm_scope=crm_scope,
        execution_session=execution_session,
    )

    assert outcome.status == "succeeded"
    assert outcome.call_id == "call-1"
    assert [name for name, _, _ in calls] == [
        "get_customer_by_phone",
        "save_call_summary",
        "update_call_transcript",
    ]
    assert all(
        context.allowlist == post_call_module.INTERNAL_POST_CALL_TOOL_ALLOWLIST
        for _, _, context in calls
    )
    assert all(context.environment == "production" for _, _, context in calls)
    save_call_args = next(args for name, args, _ in calls if name == "save_call_summary")
    assert save_call_args["call_type"] == "inbound_support"


def test_post_call_internal_context_keeps_env_denylist_without_env_allowlist(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import voice_agent.services.post_call as post_call_module

    monkeypatch.setenv("VOICE_AGENT_TOOL_DENYLIST", "save_call_summary")
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", "delete_task")

    context = post_call_module.build_internal_post_call_tool_context(crm_scope=_scope())

    assert context.allowlist == post_call_module.INTERNAL_POST_CALL_TOOL_ALLOWLIST
    assert context.denylist == frozenset({"save_call_summary"})
    assert "delete_task" not in context.allowlist


def test_post_call_internal_context_applies_scoped_denylists_without_env_allowlists(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import voice_agent.services.post_call as post_call_module

    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", "delete_task")
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST_TENANT_TENANT_POST_CALL", "send_email")
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST_AGENT_AGENT_POST_CALL", "create_task")
    monkeypatch.setenv("VOICE_AGENT_TOOL_DENYLIST", "get_customer_by_phone")
    monkeypatch.setenv("VOICE_AGENT_TOOL_DENYLIST_TENANT_TENANT_POST_CALL", "save_call_summary")
    monkeypatch.setenv(
        "VOICE_AGENT_TOOL_DENYLIST_AGENT_AGENT_POST_CALL",
        "update_call_transcript",
    )

    crm_scope = _scope()
    execution_session = _execution_session(
        crm_scope,
        tenant_id="tenant-post-call",
        agent_id="agent-post-call",
    )

    try:
        context = post_call_module.build_internal_post_call_tool_context(
            crm_scope=crm_scope,
            execution_session=execution_session,
        )

        assert context.tenant_id == "tenant-post-call"
        assert context.agent_id == "agent-post-call"
        assert context.allowlist == post_call_module.INTERNAL_POST_CALL_TOOL_ALLOWLIST
        assert context.denylist == frozenset(
            {"get_customer_by_phone", "save_call_summary", "update_call_transcript"}
        )
        assert "send_email" not in context.allowlist
        assert "create_task" not in context.allowlist
    finally:
        execution_session.close()


@pytest.mark.asyncio
async def test_run_bot_awaits_bounded_post_call_processing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import voice_agent.bot as bot_module

    post_call_completed = False
    captured_post_call_kwargs: dict[str, Any] = {}

    class FakeTask:
        async def queue_frames(self, frames: list[Any]) -> None:
            return None

        async def cancel(self) -> None:
            return None

    class FakeContext:
        messages = [
            {"role": "user", "content": "Olá, preciso de suporte."},
            {"role": "assistant", "content": "Vou ajudar."},
        ]

    class FakeRunner:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            return None

        async def run(self, task: FakeTask) -> None:
            return None

    class FakeTransport:
        def event_handler(self, name: str):
            def decorate(handler):
                return handler

            return decorate

    async def fake_create_bot_pipeline(*args: Any, **kwargs: Any):
        return FakeTask(), None, FakeContext()

    async def fake_process_post_call(*args: Any, **kwargs: Any) -> str:
        nonlocal post_call_completed
        await asyncio.sleep(0.01)
        post_call_completed = True
        captured_post_call_kwargs.update(kwargs)
        return "call-1"

    monkeypatch.setattr(bot_module, "create_bot_pipeline", fake_create_bot_pipeline)
    monkeypatch.setattr(bot_module, "PipelineRunner", FakeRunner)
    monkeypatch.setattr(bot_module, "process_post_call", fake_process_post_call)
    monkeypatch.setattr(bot_module.SETTINGS, "auto_save_call_summary", True)
    monkeypatch.setattr(bot_module.SETTINGS, "recording_enabled", False)
    monkeypatch.setattr(bot_module.SETTINGS, "greeting_audio_enabled", False)

    await bot_module.run_bot(
        FakeTransport(),
        caller_phone="+15550001001",
        call_sid="CA123",
        tools=[],
        tool_handlers={},
        skip_greeting=True,
        call_type="outbound_followup",
    )

    assert post_call_completed is True
    assert captured_post_call_kwargs["call_type"] == "outbound_followup"


@pytest.mark.asyncio
async def test_process_post_call_persists_trusted_call_type(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import voice_agent.services.post_call as post_call_module
    import voice_agent.tools as tools_module

    captured_save_args: dict[str, Any] = {}

    class FakeServer:
        async def call_tool_async(
            self,
            name: str,
            arguments: dict[str, Any],
            context: Any = None,
            *,
            invocation_id: str | None = None,
        ) -> dict[str, Any]:
            if name == "get_customer_by_phone":
                return {"success": True, "result": {"customer_id": "customer-1"}}
            if name == "save_call_summary":
                captured_save_args.update(arguments)
                return {"success": True, "result": {"call_id": "call-1"}}
            if name == "update_call_transcript":
                return {"success": True, "result": {}}
            raise AssertionError(f"unexpected tool call: {name}")

    monkeypatch.setattr(post_call_module.SETTINGS, "auto_save_call_summary", True)
    monkeypatch.setattr(post_call_module.SETTINGS, "min_call_duration_to_save", 0.0)
    monkeypatch.setattr(post_call_module.SETTINGS, "use_ai_summary_generation", False)
    monkeypatch.setattr(tools_module, "get_mcp_server", lambda: FakeServer())

    crm_scope = _scope()
    execution_session = _execution_session(crm_scope)
    outcome = await post_call_module.process_post_call(
        call_sid="CA123",
        caller_phone="+15550001001",
        duration=30.0,
        messages=[
            {"role": "user", "content": "Pode retornar amanhã para confirmar."},
            {"role": "assistant", "content": "Sim, retorno amanhã."},
        ],
        call_type="outbound_followup",
        crm_scope=crm_scope,
        execution_session=execution_session,
    )

    assert outcome.status == "succeeded"
    assert outcome.call_id == "call-1"
    assert captured_save_args["call_type"] == "outbound_followup"
