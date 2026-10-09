from __future__ import annotations

import asyncio
import importlib
from collections.abc import Generator
from dataclasses import dataclass, field
from typing import Any, cast

import pytest

DEMO_TOOL_NAMES = {"get_current_time", "calculate", "format_date", "end_call"}


@dataclass
class ParamsStub:
    arguments: dict[str, Any]
    tool_call_id: str = "tool-call-1"
    results: list[dict[str, Any]] = field(default_factory=list)

    async def result_callback(self, result: dict[str, Any]) -> None:
        self.results.append(result)


def _context_messages(context: Any) -> list[dict[str, Any]]:
    return [cast(dict[str, Any], message) for message in context.messages]


@pytest.fixture(autouse=True)
def clean_tool_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VOICE_AGENT_TOOL_ENV", "production")
    monkeypatch.delenv("VOICE_AGENT_TOOL_ALLOWLIST", raising=False)
    monkeypatch.delenv("VOICE_AGENT_TOOL_DENYLIST", raising=False)
    monkeypatch.delenv("VOICE_AGENT_TOOL_TIMEOUT_SECONDS", raising=False)


def test_demo_scope_exposes_exact_four_tools_without_crm_scope() -> None:
    from voice_agent.tools import get_all_tools

    tools = get_all_tools(allowlist=sorted(DEMO_TOOL_NAMES), crm_scope=None)

    assert {tool["function"]["name"] for tool in tools} == DEMO_TOOL_NAMES


@pytest.mark.asyncio
async def test_demo_utility_tool_allows_second_invocation_after_result_callback() -> None:
    from pipecat.services.llm_service import FunctionCallParams

    from voice_agent.tools import get_tool_handlers
    from voice_agent.tools._execution import ToolExecutionSession
    from voice_agent.tools.policy import ToolRuntimeContext

    context = ToolRuntimeContext(allowlist=frozenset(DEMO_TOOL_NAMES), crm_scope=None)
    session = ToolExecutionSession.from_runtime_context(context, call_sid="CA-DEMO-UTILITY")

    try:
        handlers = get_tool_handlers(allowlist=sorted(DEMO_TOOL_NAMES), execution_session=session)
        calculate_params = ParamsStub(
            {"operation": "add", "a": 13, "b": 29},
            tool_call_id="calculate-turn-1",
        )
        date_params = ParamsStub(
            {"date_string": "2026-09-12", "format": "brazilian"},
            tool_call_id="format-date-turn-2",
        )

        await handlers["calculate"](cast(FunctionCallParams, calculate_params))
        await handlers["format_date"](cast(FunctionCallParams, date_params))

        assert calculate_params.results == [{"operation": "add", "a": 13, "b": 29, "result": 42}]
        assert date_params.results == [{"value": "12/09/2026"}]
    finally:
        session.close()


def _complete_inert_llm_settings() -> Any:
    from pipecat.services.settings import LLMSettings

    return LLMSettings(
        model="inert-demo-llm",
        system_instruction=None,
        temperature=None,
        max_tokens=None,
        top_p=None,
        top_k=None,
        frequency_penalty=None,
        presence_penalty=None,
        seed=None,
        filter_incomplete_user_turns=None,
        user_turn_completion_config=None,
    )


@pytest.mark.asyncio
async def test_function_result_frame_reaches_next_llm_context_with_tool_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pipecat.frames.frames import (
        FunctionCallInProgressFrame,
        FunctionCallResultFrame,
        LLMContextFrame,
        TranscriptionFrame,
    )
    from pipecat.processors.aggregators.llm_context import LLMContext
    from pipecat.processors.aggregators.llm_response_universal import (
        LLMContextAggregatorPair,
        LLMUserAggregatorParams,
    )
    from pipecat.processors.frame_processor import FrameDirection
    from pipecat.services.llm_service import FunctionCallParams, LLMService
    from pipecat.turns.user_turn_strategies import ExternalUserTurnStrategies

    from voice_agent.tools import get_tool_handlers
    from voice_agent.tools._execution import ToolExecutionSession
    from voice_agent.tools.policy import ToolRuntimeContext

    class InertLLM(LLMService):
        def __init__(self) -> None:
            super().__init__(settings=_complete_inert_llm_settings())
            self.received_contexts: list[list[dict[str, Any]]] = []

        async def receive_context_frame(self, frame: LLMContextFrame) -> None:
            self.received_contexts.append(_context_messages(frame.context))

    runtime_context = ToolRuntimeContext(allowlist=frozenset(DEMO_TOOL_NAMES), crm_scope=None)
    session = ToolExecutionSession.from_runtime_context(
        runtime_context,
        call_sid="CA-DEMO-CONTEXT",
    )
    context = LLMContext(messages=[{"role": "system", "content": "demo"}], tools=[])
    aggregators = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(
            user_turn_strategies=ExternalUserTurnStrategies(),
        ),
        realtime_service_mode=False,
    )
    llm = InertLLM()
    calculate_handler = get_tool_handlers(
        allowlist=["calculate"],
        execution_session=session,
    )["calculate"]
    llm.register_function("calculate", calculate_handler)
    pushed_contexts: list[list[dict[str, Any]]] = []

    async def assistant_push_context_frame(
        direction: FrameDirection = FrameDirection.DOWNSTREAM,
    ) -> None:
        frame = LLMContextFrame(context=context)
        pushed_contexts.append(_context_messages(context))
        if direction == FrameDirection.UPSTREAM:
            await llm.receive_context_frame(frame)

    async def user_push_context_frame(
        direction: FrameDirection = FrameDirection.DOWNSTREAM,
    ) -> None:
        frame = LLMContextFrame(context=context)
        pushed_contexts.append(_context_messages(context))
        if direction == FrameDirection.DOWNSTREAM:
            await llm.receive_context_frame(frame)

    monkeypatch.setattr(aggregators.assistant(), "push_context_frame", assistant_push_context_frame)
    monkeypatch.setattr(aggregators.user(), "push_context_frame", user_push_context_frame)
    tool_call_id = "calculate-context-turn-1"
    arguments = {"operation": "add", "a": 13, "b": 29}
    result_params = ParamsStub(arguments, tool_call_id=tool_call_id)

    try:
        await aggregators.assistant().process_frame(
            FunctionCallInProgressFrame(
                function_name="calculate",
                tool_call_id=tool_call_id,
                arguments=arguments,
                cancel_on_interruption=True,
            ),
            FrameDirection.DOWNSTREAM,
        )
        await calculate_handler(cast(FunctionCallParams, result_params))
        await aggregators.assistant().process_frame(
            FunctionCallResultFrame(
                function_name="calculate",
                tool_call_id=tool_call_id,
                arguments=arguments,
                result=result_params.results[0],
            ),
            FrameDirection.DOWNSTREAM,
        )
        await aggregators.user()._handle_transcription(  # noqa: SLF001
            TranscriptionFrame(
                text="Agora quero testar outra pergunta",
                user_id="caller",
                timestamp="2026-09-12T00:00:00Z",
            )
        )
        await aggregators.user().push_aggregation()

        assert result_params.results == [
            {"operation": "add", "a": 13, "b": 29, "result": 42}
        ]
        assert any(
            message.get("role") == "tool"
            and message.get("tool_call_id") == tool_call_id
            and '"result": 42' in str(message.get("content"))
            for message in _context_messages(context)
        )
        assert llm.received_contexts[-2:] == pushed_contexts[-2:]
        assert any(
            message.get("role") == "user"
            and message.get("content") == "Agora quero testar outra pergunta"
            for message in llm.received_contexts[-1]
        )
    finally:
        session.close()


@pytest.mark.asyncio
async def test_demo_tool_timeout_returns_retryable_recovery_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from pipecat.services.llm_service import FunctionCallParams

    from voice_agent.tools import get_tool_handlers
    from voice_agent.tools._execution import ToolExecutionSession, ToolWorkCoordinator
    from voice_agent.tools.policy import ToolRuntimeContext
    from voice_agent.tools.server import MCPToolsServer

    monkeypatch.setenv("VOICE_AGENT_TOOL_TIMEOUT_SECONDS", "0.01")
    monkeypatch.setattr(MCPToolsServer, "_load_custom_tools", lambda self: None)
    context = ToolRuntimeContext(allowlist=frozenset({"calculate", "format_date"}), crm_scope=None)
    coordinator = ToolWorkCoordinator(ordinary_admission_limit=1, ordinary_max_workers=1)
    session = ToolExecutionSession.from_runtime_context(
        context,
        call_sid="CA-DEMO-TIMEOUT",
        coordinator=coordinator,
    )
    release = asyncio.Event()

    async def slow_lookup(**_: Any) -> dict[str, Any]:
        await release.wait()
        return {"success": True, "value": "late"}

    server = MCPToolsServer(context=context, coordinator=coordinator)
    server.tools["format_date"]["handler"] = slow_lookup
    monkeypatch.setattr("voice_agent.tools.get_mcp_server", lambda: server)

    try:
        params = ParamsStub(
            {"date_string": "2026-09-12", "format": "brazilian"},
            tool_call_id="slow-turn-1",
        )
        handlers = get_tool_handlers(
            allowlist=["calculate", "format_date"],
            execution_session=session,
        )

        await handlers["format_date"](cast(FunctionCallParams, params))
        release.set()
        for _ in range(100):
            if coordinator.snapshot()["ordinary_admitted"] == 0:
                break
            await asyncio.sleep(0)
        success_params = ParamsStub(
            {"operation": "multiply", "a": 6, "b": 7},
            tool_call_id="calculate-after-timeout",
        )
        await handlers["calculate"](cast(FunctionCallParams, success_params))

        assert params.results == [
            {
                "error": "Tool timed out: format_date",
                "operation_status": "failed",
                "effect_status": "not_started",
                "uncertain": False,
                "retryable": True,
            }
        ]
        assert success_params.results == [
            {"operation": "multiply", "a": 6, "b": 7, "result": 42}
        ]
    finally:
        release.set()
        session.close()
        coordinator.shutdown()


class FakeWebSocket:
    def __init__(self, label: str) -> None:
        self.label = label
        self.accepted = False
        self.close_calls: list[dict[str, Any]] = []

    async def accept(self) -> None:
        self.accepted = True

    async def close(self, *, code: int = 1000, reason: str | None = None) -> None:
        self.close_calls.append({"code": code, "reason": reason})


class FakeTransport:
    def __init__(self, websocket: FakeWebSocket, params: Any) -> None:
        self.websocket = websocket
        self.params = params


def _parsed_call_data(
    *,
    call_sid: str,
    stream_sid: str,
    media_token: str,
) -> dict[str, Any]:
    return {
        "stream_id": stream_sid,
        "call_id": call_sid,
        "body": {
            "start": {
                "streamSid": stream_sid,
                "callSid": call_sid,
                "customParameters": {"media_token": media_token},
            }
        },
    }


@pytest.fixture
def app_runtime(monkeypatch: pytest.MonkeyPatch) -> Generator[Any]:
    app_module = importlib.import_module("voice_agent.app")
    app_module.AppState._instance = app_module.AppState()
    app_module._call_mapping.clear()
    monkeypatch.setattr(app_module.SETTINGS, "legacy_twilio_runtime_enabled", True)
    monkeypatch.setattr(app_module.SETTINGS, "twilio_account_sid", "ACdemo")
    monkeypatch.setattr(app_module.SETTINGS, "twilio_auth_token", "auth-demo")
    monkeypatch.setattr(app_module, "_resolve_runtime_crm_scope", lambda: None)
    monkeypatch.setattr(
        "pipecat.transports.websocket.fastapi.FastAPIWebsocketTransport",
        FakeTransport,
    )
    yield app_module
    app_module._call_mapping.clear()
    app_module.AppState._instance = app_module.AppState()


@pytest.mark.asyncio
async def test_media_stream_removes_active_session_after_bot_finishes(
    monkeypatch: pytest.MonkeyPatch,
    app_runtime: Any,
) -> None:
    bot_module = importlib.import_module("voice_agent.bot")
    state = app_runtime.AppState.get()
    media_token = app_runtime._register_call_mapping(
        "CA-DEMO-ONE",
        caller_phone="+15550001001",
        call_type="standalone_demo",
    )
    ws = FakeWebSocket("one")
    observed_active: list[tuple[str, str]] = []

    async def parse_telephony_websocket(websocket: FakeWebSocket) -> tuple[None, dict[str, Any]]:
        assert websocket is ws
        return None, _parsed_call_data(
            call_sid="CA-DEMO-ONE",
            stream_sid="MZ-DEMO-ONE",
            media_token=media_token,
        )

    async def run_bot(**kwargs: Any) -> None:
        session = state.get_session("CA-DEMO-ONE")
        assert session is not None
        observed_active.append((session.call_sid, kwargs["caller_phone"]))
        assert kwargs["crm_scope"] is None

    monkeypatch.setattr(
        "pipecat.runner.utils.parse_telephony_websocket",
        parse_telephony_websocket,
    )
    monkeypatch.setattr(bot_module, "run_bot", run_bot)

    await app_runtime.media_stream(ws)

    assert observed_active == [("CA-DEMO-ONE", "+15550001001")]
    assert state.get_session("CA-DEMO-ONE") is None
    assert state.active_calls == 0
    assert ws.close_calls == []


@pytest.mark.asyncio
async def test_media_stream_keeps_two_demo_sessions_isolated(
    monkeypatch: pytest.MonkeyPatch,
    app_runtime: Any,
) -> None:
    bot_module = importlib.import_module("voice_agent.bot")
    state = app_runtime.AppState.get()
    calls = {
        "a": ("CA-DEMO-A", "MZ-DEMO-A", "+15550001001"),
        "b": ("CA-DEMO-B", "MZ-DEMO-B", "+15550001002"),
    }
    tokens = {
        label: app_runtime._register_call_mapping(
            call_sid,
            caller_phone=caller_phone,
            call_type="standalone_demo",
        )
        for label, (call_sid, _stream_sid, caller_phone) in calls.items()
    }
    entered: dict[str, asyncio.Event] = {
        label: asyncio.Event()
        for label in calls
    }
    release = asyncio.Event()
    observed: list[tuple[str, str, int]] = []

    async def parse_telephony_websocket(websocket: FakeWebSocket) -> tuple[None, dict[str, Any]]:
        call_sid, stream_sid, _caller_phone = calls[websocket.label]
        return None, _parsed_call_data(
            call_sid=call_sid,
            stream_sid=stream_sid,
            media_token=tokens[websocket.label],
        )

    async def run_bot(**kwargs: Any) -> None:
        call_sid = kwargs["call_sid"]
        caller_phone = kwargs["caller_phone"]
        assert state.get_session(call_sid) is not None
        observed.append((call_sid, caller_phone, state.active_calls))
        entered["a" if call_sid.endswith("A") else "b"].set()
        await release.wait()

    monkeypatch.setattr(
        "pipecat.runner.utils.parse_telephony_websocket",
        parse_telephony_websocket,
    )
    monkeypatch.setattr(bot_module, "run_bot", run_bot)

    task_a = asyncio.create_task(app_runtime.media_stream(FakeWebSocket("a")))
    task_b = asyncio.create_task(app_runtime.media_stream(FakeWebSocket("b")))
    await asyncio.wait_for(entered["a"].wait(), timeout=1)
    await asyncio.wait_for(entered["b"].wait(), timeout=1)

    assert state.get_session("CA-DEMO-A").caller_phone == "+15550001001"
    assert state.get_session("CA-DEMO-B").caller_phone == "+15550001002"
    assert state.active_calls == 2

    release.set()
    await asyncio.gather(task_a, task_b)

    assert sorted((call_sid, caller_phone) for call_sid, caller_phone, _ in observed) == [
        ("CA-DEMO-A", "+15550001001"),
        ("CA-DEMO-B", "+15550001002"),
    ]
    assert state.sessions == {}
    assert state.active_calls == 0
