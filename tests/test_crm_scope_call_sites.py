from __future__ import annotations

import importlib
import sys
import types
from typing import Any
from uuid import UUID

import pytest

from voice_agent.config import Settings
from voice_agent.tools._crm_scope import ResolvedCrmScope

ORG_A = "11111111-1111-4111-8111-111111111111"


def _isolated_settings(monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.setenv("CRM_DEFAULT_ORG_ID", ORG_A)
    monkeypatch.delenv("ESTABLISHMENT_ID", raising=False)
    return Settings(_env_file=None)


def _install_settings(monkeypatch: pytest.MonkeyPatch) -> Settings:
    settings = _isolated_settings(monkeypatch)
    config_module = importlib.import_module("voice_agent.config")
    monkeypatch.setattr(config_module, "SETTINGS", settings)
    return settings


def _assert_org_a_scope(scope: Any) -> None:
    assert isinstance(scope, ResolvedCrmScope)
    assert scope.org_id == UUID(ORG_A)


def test_pipecat_tool_tester_initialize_passes_standalone_crm_scope_to_tool_adapters(
    monkeypatch: pytest.MonkeyPatch,
):
    _install_settings(monkeypatch)
    tools_module = importlib.import_module("voice_agent.tools")
    script = importlib.import_module("scripts.test_tools")
    captured_scopes: list[Any] = []
    captured_sessions: list[Any] = []

    def get_all_tools(
        *,
        crm_scope: object | None = None,
        execution_session: object | None = None,
    ):
        captured_scopes.append(crm_scope)
        captured_sessions.append(execution_session)
        return [{"type": "function", "function": {"name": "calculate"}}]

    def get_tool_handlers(
        *,
        crm_scope: object | None = None,
        execution_session: object | None = None,
    ):
        captured_scopes.append(crm_scope)
        captured_sessions.append(execution_session)
        assert execution_session is not None
        execution = importlib.import_module("voice_agent.tools._execution")

        async def handler(params: Any) -> None:
            await params.result_callback({"success": True})

        execution.bind_handler_provenance(handler, execution_session)
        return {"calculate": handler}

    monkeypatch.setattr(tools_module, "get_all_tools", get_all_tools)
    monkeypatch.setattr(tools_module, "get_tool_handlers", get_tool_handlers)

    tester = script.PipecatToolTester()
    tester.initialize()
    session = tester.execution_session
    tester.initialize()

    assert len(captured_scopes) == 2
    for scope in captured_scopes:
        _assert_org_a_scope(scope)
    assert len(captured_sessions) == 2
    assert captured_sessions[0] is captured_sessions[1]
    assert captured_sessions[0] is not None
    assert session is captured_sessions[0]
    tester.close()
    assert session.is_closed is True
    with pytest.raises(RuntimeError, match="closed"):
        tester.initialize()


@pytest.mark.asyncio
async def test_tool_harness_start_passes_standalone_crm_scope_to_tool_handlers(
    monkeypatch: pytest.MonkeyPatch,
):
    _install_settings(monkeypatch)
    tools_module = importlib.import_module("voice_agent.tools")
    harness_module = importlib.import_module("tool_tests.harness.executor")
    captured_scopes: list[Any] = []

    def get_tool_handlers(
        *,
        crm_scope: object | None = None,
        execution_session: object | None = None,
        continuation_coordinator: object | None = None,
        **_: object,
    ):
        del execution_session, continuation_coordinator
        captured_scopes.append(crm_scope)
        return {"calculate": lambda **_: {"success": True}}

    monkeypatch.setattr(tools_module, "get_tool_handlers", get_tool_handlers)

    harness = harness_module.PipecatToolTestHarness()
    await harness.start()
    try:
        assert len(captured_scopes) == 1
        _assert_org_a_scope(captured_scopes[0])
    finally:
        await harness.shutdown()


@pytest.mark.asyncio
async def test_pipecat_chat_initialize_passes_standalone_crm_scope_to_tools_and_prefetch(
    monkeypatch: pytest.MonkeyPatch,
):
    settings = _install_settings(monkeypatch)
    settings.openai_api_key = ""
    settings.openai_model = "test-model"
    settings.openai_base_url = ""

    context_module = importlib.import_module("voice_agent.context")
    tools_module = importlib.import_module("voice_agent.tools")
    captured_scopes: list[Any] = []
    captured_sessions: list[Any] = []

    class FakeOpenAILLMContext:
        def __init__(self, messages: list[dict[str, str]], tools: list[dict[str, Any]]) -> None:
            self.messages = messages
            self.tools = tools

    class FakeOpenAILLMService:
        def __init__(self, **_: Any) -> None:
            return None

        def register_function(self, name: str, handler: Any) -> None:
            return None

    class FakeAsyncOpenAI:
        def __init__(self, **_: Any) -> None:
            return None

        async def close(self) -> None:
            return None

    monkeypatch.setitem(
        sys.modules,
        "pipecat.processors.aggregators.openai_llm_context",
        types.SimpleNamespace(OpenAILLMContext=FakeOpenAILLMContext),
    )
    monkeypatch.setitem(
        sys.modules,
        "pipecat.services.openai.llm",
        types.SimpleNamespace(OpenAILLMService=FakeOpenAILLMService),
    )
    openai_module = importlib.import_module("openai")
    monkeypatch.setattr(openai_module, "AsyncOpenAI", FakeAsyncOpenAI)

    def get_all_tools(
        *,
        crm_scope: object | None = None,
        execution_session: object | None = None,
    ):
        captured_scopes.append(crm_scope)
        captured_sessions.append(execution_session)
        return [{"type": "function", "function": {"name": "calculate"}}]

    def get_tool_handlers(
        *,
        crm_scope: object | None = None,
        execution_session: object | None = None,
    ):
        captured_scopes.append(crm_scope)
        captured_sessions.append(execution_session)
        assert execution_session is not None
        execution = importlib.import_module("voice_agent.tools._execution")

        async def handler(params: Any) -> None:
            await params.result_callback({"success": True})

        execution.bind_handler_provenance(handler, execution_session)
        return {"calculate": handler}

    async def prefetch_customer_context(phone: str, *, crm_scope: object | None = None):
        captured_scopes.append(crm_scope)
        return types.SimpleNamespace(is_known=False, name=None)

    monkeypatch.setattr(tools_module, "get_all_tools", get_all_tools)
    monkeypatch.setattr(tools_module, "get_tool_handlers", get_tool_handlers)
    monkeypatch.setattr(context_module, "prefetch_customer_context", prefetch_customer_context)
    monkeypatch.setattr(
        context_module,
        "build_system_prompt_with_context",
        lambda base_prompt, **_: base_prompt,
    )
    monkeypatch.setattr(type(settings), "get_system_prompt", lambda self: "base prompt")

    script = importlib.import_module("scripts.pipecat_chat")
    agent = script.PipecatChatAgent(caller_phone="+5511999990001")

    await agent.initialize()
    session = agent.execution_session
    await agent.initialize()

    assert len(captured_scopes) == 3
    for scope in captured_scopes:
        _assert_org_a_scope(scope)
    assert len(captured_sessions) == 2
    assert captured_sessions[0] is captured_sessions[1]
    assert captured_sessions[0] is not None
    assert session is captured_sessions[0]
    await agent.aclose()
    assert session.is_closed is True
    with pytest.raises(RuntimeError, match="closed"):
        await agent.initialize()


@pytest.mark.asyncio
async def test_run_bot_rebinds_cached_crm_handlers_when_call_has_no_crm_scope(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bot_module = importlib.import_module("voice_agent.bot")
    tools_module = importlib.import_module("voice_agent.tools")
    stale_called = False
    safe_called = False
    captured_handlers: dict[str, Any] = {}

    class FakeTask:
        async def queue_frames(self, frames: list[Any]) -> None:
            return None

        async def cancel(self) -> None:
            return None

    class FakeContext:
        messages: list[dict[str, str]] = []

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

    class ParamsStub:
        arguments: dict[str, Any] = {}

        async def result_callback(self, result: dict[str, Any]) -> None:
            return None

    async def stale_customer_handler(params: ParamsStub) -> None:
        nonlocal stale_called
        stale_called = True

    async def safe_customer_handler(params: ParamsStub) -> None:
        nonlocal safe_called
        safe_called = True

    async def calculate_handler(params: ParamsStub) -> None:
        return None

    async def fake_create_bot_pipeline(*args: Any, **kwargs: Any):
        captured_handlers.update(kwargs["tool_handlers"])
        return FakeTask(), None, FakeContext()

    def get_tool_handlers(
        *,
        crm_scope: object | None = None,
        execution_session: object | None = None,
        continuation_coordinator: object | None = None,
        **_: object,
    ):
        del continuation_coordinator
        assert crm_scope is None
        execution = importlib.import_module("voice_agent.tools._execution")
        assert execution_session is not None
        execution.bind_handler_provenance(safe_customer_handler, execution_session)
        execution.bind_handler_provenance(calculate_handler, execution_session)
        return {
            "get_customer_by_phone": safe_customer_handler,
            "calculate": calculate_handler,
        }

    monkeypatch.setattr(bot_module, "create_bot_pipeline", fake_create_bot_pipeline)
    monkeypatch.setattr(bot_module, "PipelineRunner", FakeRunner)
    monkeypatch.setattr(bot_module.SETTINGS, "auto_save_call_summary", False)
    monkeypatch.setattr(bot_module.SETTINGS, "recording_enabled", False)
    monkeypatch.setattr(bot_module.SETTINGS, "greeting_audio_enabled", False)
    monkeypatch.setattr(tools_module, "get_tool_handlers", get_tool_handlers)

    await bot_module.run_bot(
        FakeTransport(),
        tools=[
            {"type": "function", "function": {"name": "get_customer_by_phone"}},
            {"type": "function", "function": {"name": "calculate"}},
        ],
        tool_handlers={
            "get_customer_by_phone": stale_customer_handler,
            "calculate": calculate_handler,
        },
        skip_greeting=True,
        crm_scope=None,
    )
    await captured_handlers["get_customer_by_phone"](ParamsStub())

    assert safe_called is True
    assert stale_called is False
