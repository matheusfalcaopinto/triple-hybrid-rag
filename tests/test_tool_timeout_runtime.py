from __future__ import annotations

import asyncio
import gc
import importlib
import sys
import threading
import time
import weakref
from contextlib import suppress
from dataclasses import replace
from typing import Any

import pytest

from voice_agent.tools.policy import ToolRuntimeContext


def _execution_module():
    return importlib.import_module("voice_agent.tools._execution")


def _session_context(
    *,
    allowlist: list[str],
    tenant_id: str | None = "tenant-a",
    agent_id: str | None = "agent-a",
    call_sid: str = "CA-R05A",
):
    execution = _execution_module()
    coordinator = execution.ToolWorkCoordinator(
        ordinary_admission_limit=2,
        ordinary_max_workers=2,
        local_control_admission_limit=1,
    )
    base_context = ToolRuntimeContext(
        tenant_id=tenant_id,
        agent_id=agent_id,
        allowlist=frozenset(allowlist),
    )
    session = execution.ToolExecutionSession.from_runtime_context(
        base_context,
        call_sid=call_sid,
        coordinator=coordinator,
    )
    return replace(base_context, execution_session=session), session, coordinator


def _register_mutation(server: Any, name: str, handler: Any) -> None:
    server.register_tool(
        name=name,
        description=name,
        parameters={"value": {"type": "string"}},
        handler=handler,
        source_module="tests.tool_timeout_runtime",
    )


def _server_without_autoload(monkeypatch: pytest.MonkeyPatch, *, context: Any, coordinator: Any):
    monkeypatch.setattr(
        "voice_agent.tools.server.MCPToolsServer._load_custom_tools",
        lambda self: None,
    )
    server_module = importlib.import_module("voice_agent.tools.server")
    return server_module.MCPToolsServer(context=context, coordinator=coordinator)


def _assert_uncertain_mutation(result: dict[str, Any]) -> str:
    assert result["success"] is False
    assert result["error"] == "tool_execution_uncertain"
    assert result["uncertain"] is True
    assert result["retryable"] is False
    assert result["operation_status"] == "uncertain"
    assert result["effect_status"] == "unknown"
    assert isinstance(result["attempt_id"], str)
    return result["attempt_id"]


def _wait_for_thread_event(event: threading.Event, *, timeout: float = 1.0) -> None:
    assert event.wait(timeout), "timed out waiting for worker event"


async def _force_gc() -> None:
    for _ in range(3):
        await asyncio.sleep(0)
        gc.collect()


class _ForeignLoopWork:
    def __init__(self, *, kind: str, value: str) -> None:
        self.kind = kind
        self.value = value
        self.ready = threading.Event()
        self.entered = threading.Event()
        self.finished = threading.Event()
        self.cancellation_observed = threading.Event()
        self.effects: list[str] = []
        self.cancel_count = 0
        self.loop: asyncio.AbstractEventLoop | None = None
        self.work: asyncio.Future[dict[str, Any]] | None = None
        self._release_event: asyncio.Event | None = None
        self._thread = threading.Thread(target=self._run_loop, name=f"foreign-loop-{kind}")

    def start(self) -> None:
        self._thread.start()
        _wait_for_thread_event(self.ready)

    def _run_loop(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self.loop = loop
        self._release_event = asyncio.Event()

        async def task_phase() -> dict[str, Any]:
            assert self._release_event is not None
            self.entered.set()
            try:
                await self._release_event.wait()
            except asyncio.CancelledError:
                self.cancel_count += 1
                self.cancellation_observed.set()
                await self._release_event.wait()
            self.effects.append(self.value)
            self.finished.set()
            return {"success": True, "value": self.value}

        if self.kind == "task":
            self.work = loop.create_task(task_phase())
        else:
            self.work = loop.create_future()
            self.entered.set()
        self.ready.set()
        loop.run_forever()
        loop.close()

    def release_success(self) -> None:
        assert self.loop is not None
        assert self.work is not None

        def release() -> None:
            assert self.work is not None
            if self.kind == "task":
                assert self._release_event is not None
                self._release_event.set()
            elif not self.work.done():
                self.effects.append(self.value)
                self.work.set_result({"success": True, "value": self.value})
                self.finished.set()

        self.loop.call_soon_threadsafe(release)

    def close(self) -> None:
        if self.loop is not None and not self.loop.is_closed():
            self.loop.call_soon_threadsafe(self.loop.stop)
        self._thread.join(timeout=1.0)
        assert self._thread.is_alive() is False


class ParamsStub:
    def __init__(self, arguments: dict[str, Any], tool_call_id: str = "tool-call-1") -> None:
        self.arguments = arguments
        self.tool_call_id = tool_call_id
        self.results: list[dict[str, Any]] = []

    async def result_callback(self, result: dict[str, Any]) -> None:
        self.results.append(result)


@pytest.mark.asyncio
async def test_generated_handler_passes_tool_call_id_as_invocation_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tools = importlib.import_module("voice_agent.tools")
    _, session, _ = _session_context(allowlist=["custom_callback"])
    captured_invocations: list[str | None] = []

    class FakeServer:
        def list_tools(self, context: Any = None) -> list[dict[str, Any]]:
            return [
                {
                    "name": "custom_callback",
                    "description": "callback",
                    "parameters": {
                        "type": "object",
                        "properties": {},
                        "additionalProperties": False,
                    },
                }
            ]

        async def call_tool_async(
            self,
            name: str,
            arguments: dict[str, Any],
            context: Any = None,
            *,
            invocation_id: str | None = None,
        ) -> dict[str, Any]:
            captured_invocations.append(invocation_id)
            assert context.execution_session is session
            return {"success": True, "result": {"ok": True}}

    monkeypatch.setattr(tools, "get_mcp_server", lambda: FakeServer())

    handlers = tools.get_tool_handlers(
        allowlist=["custom_callback"],
        execution_session=session,
    )
    params = ParamsStub({}, tool_call_id="fc-123")
    await handlers["custom_callback"](params)

    assert captured_invocations == ["fc-123"]
    assert params.results == [{"ok": True}]


@pytest.mark.asyncio
async def test_generated_handler_rejects_blank_tool_call_id_before_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tools = importlib.import_module("voice_agent.tools")
    _, session, _ = _session_context(allowlist=["custom_callback"])
    dispatched = False

    class FakeServer:
        def list_tools(self, context: Any = None) -> list[dict[str, Any]]:
            return [
                {
                    "name": "custom_callback",
                    "description": "callback",
                    "parameters": {
                        "type": "object",
                        "properties": {},
                        "additionalProperties": False,
                    },
                }
            ]

        async def call_tool_async(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            nonlocal dispatched
            dispatched = True
            return {"success": True, "result": {"ok": True}}

    monkeypatch.setattr(tools, "get_mcp_server", lambda: FakeServer())

    handler = tools.get_tool_handlers(
        allowlist=["custom_callback"],
        execution_session=session,
    )["custom_callback"]
    params = ParamsStub({}, tool_call_id="")
    await handler(params)

    assert dispatched is False
    assert params.results == [
        {
            "error": "tool_invocation_id_required",
            "operation_status": "failed",
            "effect_status": "not_started",
            "uncertain": False,
            "retryable": False,
        }
    ]


@pytest.mark.asyncio
async def test_failure_callback_preserves_controlled_uncertainty_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tools = importlib.import_module("voice_agent.tools")
    _, session, _ = _session_context(allowlist=["custom_callback"])

    class FakeServer:
        def list_tools(self, context: Any = None) -> list[dict[str, Any]]:
            return [
                {
                    "name": "custom_callback",
                    "description": "callback",
                    "parameters": {
                        "type": "object",
                        "properties": {},
                        "additionalProperties": False,
                    },
                }
            ]

        async def call_tool_async(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            return {
                "success": False,
                "error": "tool_execution_uncertain",
                "uncertain": True,
                "retryable": False,
                "operation_status": "uncertain",
                "effect_status": "unknown",
                "attempt_id": "attempt-1",
            }

    monkeypatch.setattr(tools, "get_mcp_server", lambda: FakeServer())

    handler = tools.get_tool_handlers(
        allowlist=["custom_callback"],
        execution_session=session,
    )["custom_callback"]
    params = ParamsStub({}, tool_call_id="fc-123")
    await handler(params)

    assert params.results == [
        {
            "error": "tool_execution_uncertain",
            "uncertain": True,
            "retryable": False,
            "operation_status": "uncertain",
            "effect_status": "unknown",
            "attempt_id": "attempt-1",
        }
    ]


@pytest.mark.asyncio
async def test_generated_handler_does_not_callback_after_caller_cancellation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tools = importlib.import_module("voice_agent.tools")
    _, session, _ = _session_context(allowlist=["custom_callback"])
    entered = asyncio.Event()
    release = asyncio.Event()

    class FakeServer:
        def list_tools(self, context: Any = None) -> list[dict[str, Any]]:
            return [
                {
                    "name": "custom_callback",
                    "description": "callback",
                    "parameters": {
                        "type": "object",
                        "properties": {},
                        "additionalProperties": False,
                    },
                }
            ]

        async def call_tool_async(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            entered.set()
            await release.wait()
            return {"success": False, "error": "tool_execution_uncertain", "uncertain": True}

    monkeypatch.setattr(tools, "get_mcp_server", lambda: FakeServer())

    handler = tools.get_tool_handlers(
        allowlist=["custom_callback"],
        execution_session=session,
    )["custom_callback"]
    params = ParamsStub({}, tool_call_id="fc-123")
    task = asyncio.create_task(handler(params))
    await asyncio.wait_for(entered.wait(), timeout=1.0)
    task.cancel()
    try:
        with pytest.raises(asyncio.CancelledError):
            await task
        assert params.results == []
    finally:
        release.set()


@pytest.mark.asyncio
async def test_call_termination_wrapper_preserves_execution_provenance() -> None:
    from voice_agent.bot import _wrap_tool_handlers_for_call_termination
    from voice_agent.call_lifecycle import CallTerminationHandle

    execution = _execution_module()
    _, session, _ = _session_context(allowlist=["end_call"])

    async def handler(params: ParamsStub) -> None:
        await params.result_callback({"success": True, "status": "ending_call"})

    execution.bind_handler_provenance(handler, session)
    wrapped = _wrap_tool_handlers_for_call_termination(
        {"end_call": handler},
        CallTerminationHandle(call_sid="CA123"),
        session,
    )["end_call"]

    assert getattr(wrapped, "_voice_agent_execution_session", None) is session
    assert getattr(wrapped, "_voice_agent_execution_session_id", None) == session.session_id


@pytest.mark.asyncio
async def test_create_bot_pipeline_requires_execution_session_before_provider_setup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bot_module = importlib.import_module("voice_agent.bot")
    provider_touched = False

    class FakeOpenAILLMService:
        def __init__(self, **_: Any) -> None:
            nonlocal provider_touched
            provider_touched = True

    monkeypatch.setitem(
        sys.modules,
        "pipecat.services.openai.llm",
        type("M", (), {"OpenAILLMService": FakeOpenAILLMService}),
    )

    with pytest.raises(RuntimeError, match="tool_execution_context_required"):
        await bot_module.create_bot_pipeline(
            object(),
            caller_phone="+15550001001",
            call_sid="CA123",
            tools=[],
            tool_handlers={},
            crm_scope=None,
            execution_session=None,
        )

    assert provider_touched is False


@pytest.mark.asyncio
async def test_create_bot_pipeline_rejects_raw_callback_before_registration() -> None:
    bot_module = importlib.import_module("voice_agent.bot")
    context, session, _ = _session_context(
        allowlist=["calculate"],
        tenant_id=None,
        agent_id=None,
    )

    async def raw_handler(params: ParamsStub) -> None:
        await params.result_callback({"ok": True})

    with pytest.raises(RuntimeError, match="tool_handler_invalid_execution_provenance"):
        await bot_module.create_bot_pipeline(
            object(),
            caller_phone="+15550001001",
            call_sid="CA123",
            tools=[{"type": "function", "function": {"name": "calculate"}}],
            tool_handlers={"calculate": raw_handler},
            crm_scope=context.crm_scope,
            execution_session=session,
        )


@pytest.mark.asyncio
async def test_run_bot_supplies_execution_session_to_pipeline_and_post_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bot_module = importlib.import_module("voice_agent.bot")
    captured_pipeline_session = None
    captured_post_call_session = None

    class FakeTask:
        async def queue_frames(self, frames: list[Any]) -> None:
            return None

        async def cancel(self) -> None:
            return None

    class FakeContext:
        messages = [{"role": "user", "content": "Oi"}, {"role": "assistant", "content": "Ok"}]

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
        nonlocal captured_pipeline_session
        captured_pipeline_session = kwargs["execution_session"]
        return FakeTask(), None, FakeContext()

    async def fake_process_post_call(*args: Any, **kwargs: Any):
        nonlocal captured_post_call_session
        captured_post_call_session = kwargs["execution_session"]
        return None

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
    )

    assert captured_pipeline_session is not None
    assert captured_post_call_session is captured_pipeline_session


@pytest.mark.parametrize("exception_type", [RuntimeError, asyncio.CancelledError])
@pytest.mark.asyncio
async def test_run_bot_closes_execution_session_when_get_all_tools_fails(
    monkeypatch: pytest.MonkeyPatch,
    exception_type: type[BaseException],
) -> None:
    bot_module = importlib.import_module("voice_agent.bot")
    tools_module = importlib.import_module("voice_agent.tools")
    captured_sessions: list[Any] = []
    pipeline_entered = False
    original_from_context = bot_module.ToolExecutionSession.from_runtime_context

    class FakeTransport:
        def event_handler(self, name: str):
            def decorate(handler):
                return handler

            return decorate

    def capture_session(*args: Any, **kwargs: Any) -> Any:
        session = original_from_context(*args, **kwargs)
        captured_sessions.append(session)
        return session

    def failing_get_all_tools(*args: Any, **kwargs: Any) -> list[dict[str, Any]]:
        raise exception_type("setup failed")

    def unexpected_get_tool_handlers(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise AssertionError("get_tool_handlers should not run after get_all_tools failure")

    async def unexpected_create_bot_pipeline(*args: Any, **kwargs: Any):
        nonlocal pipeline_entered
        pipeline_entered = True
        raise AssertionError("pipeline should not be entered after setup failure")

    monkeypatch.setattr(bot_module.ToolExecutionSession, "from_runtime_context", capture_session)
    monkeypatch.setattr(tools_module, "get_all_tools", failing_get_all_tools)
    monkeypatch.setattr(tools_module, "get_tool_handlers", unexpected_get_tool_handlers)
    monkeypatch.setattr(bot_module, "create_bot_pipeline", unexpected_create_bot_pipeline)
    monkeypatch.setattr(bot_module.SETTINGS, "auto_save_call_summary", False)
    monkeypatch.setattr(bot_module.SETTINGS, "recording_enabled", False)
    monkeypatch.setattr(bot_module.SETTINGS, "greeting_audio_enabled", False)

    with pytest.raises(exception_type):
        await bot_module.run_bot(
            FakeTransport(),
            caller_phone="+15550001001",
            call_sid=f"CA-GET-ALL-{exception_type.__name__}",
            tools=None,
            tool_handlers={},
            skip_greeting=True,
        )

    assert pipeline_entered is False
    assert len(captured_sessions) == 1
    assert captured_sessions[0].is_closed is True


@pytest.mark.parametrize("exception_type", [RuntimeError, asyncio.CancelledError])
@pytest.mark.asyncio
async def test_run_bot_closes_execution_session_when_get_tool_handlers_fails(
    monkeypatch: pytest.MonkeyPatch,
    exception_type: type[BaseException],
) -> None:
    bot_module = importlib.import_module("voice_agent.bot")
    tools_module = importlib.import_module("voice_agent.tools")
    captured_sessions: list[Any] = []
    pipeline_entered = False
    original_from_context = bot_module.ToolExecutionSession.from_runtime_context

    class FakeTransport:
        def event_handler(self, name: str):
            def decorate(handler):
                return handler

            return decorate

    def capture_session(*args: Any, **kwargs: Any) -> Any:
        session = original_from_context(*args, **kwargs)
        captured_sessions.append(session)
        return session

    def failing_get_tool_handlers(*args: Any, execution_session: Any = None, **kwargs: Any):
        assert execution_session is captured_sessions[0]
        raise exception_type("handler setup failed")

    async def unexpected_create_bot_pipeline(*args: Any, **kwargs: Any):
        nonlocal pipeline_entered
        pipeline_entered = True
        raise AssertionError("pipeline should not be entered after handler setup failure")

    monkeypatch.setattr(bot_module.ToolExecutionSession, "from_runtime_context", capture_session)
    monkeypatch.setattr(tools_module, "get_tool_handlers", failing_get_tool_handlers)
    monkeypatch.setattr(bot_module, "create_bot_pipeline", unexpected_create_bot_pipeline)
    monkeypatch.setattr(bot_module.SETTINGS, "auto_save_call_summary", False)
    monkeypatch.setattr(bot_module.SETTINGS, "recording_enabled", False)
    monkeypatch.setattr(bot_module.SETTINGS, "greeting_audio_enabled", False)

    with pytest.raises(exception_type):
        await bot_module.run_bot(
            FakeTransport(),
            caller_phone="+15550001001",
            call_sid=f"CA-HANDLERS-{exception_type.__name__}",
            tools=[{"type": "function", "function": {"name": "calculate"}}],
            tool_handlers={},
            skip_greeting=True,
        )

    assert pipeline_entered is False
    assert len(captured_sessions) == 1
    assert captured_sessions[0].is_closed is True


def test_default_coordinator_limits_match_contract() -> None:
    execution = _execution_module()
    coordinator = execution.default_coordinator()
    snapshot = coordinator.snapshot()

    assert snapshot["ordinary_limit"] == 32
    assert snapshot["control_limit"] == 1
    assert coordinator._ordinary._max_workers == 8


def test_read_and_local_control_do_not_consume_mutation_cache(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", "calculate,end_call")
    monkeypatch.setattr(
        "voice_agent.tools.server.MCPToolsServer._load_custom_tools",
        lambda self: None,
    )
    server_module = importlib.import_module("voice_agent.tools.server")
    context, session, _ = _session_context(allowlist=["calculate", "end_call"])
    server = server_module.MCPToolsServer(context=context)
    server.register_tool(
        name="end_call",
        description="Synthetic local control",
        parameters={"reason": {"type": "string"}},
        handler=lambda reason="done": {"success": True, "status": "ending_call"},
        source_module="voice_agent.tools.crm_call_management",
    )

    try:
        read = server.call_tool(
            "calculate",
            {"operation": "add", "a": 2, "b": 3},
            context,
            invocation_id="read-1",
        )
        control = server.call_tool("end_call", {"reason": "done"}, context, invocation_id="end-1")

        assert read["success"] is True
        assert control["success"] is True
        assert session.snapshot().cached_mutations == 0
    finally:
        session.close()


def test_async_sync_timeout_holds_permit_until_underlying_future_completes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", "held_write")
    monkeypatch.setenv("VOICE_AGENT_TOOL_TIMEOUT_SECONDS", "0.01")
    context, session, coordinator = _session_context(allowlist=["held_write"])
    server = _server_without_autoload(monkeypatch, context=context, coordinator=coordinator)
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()
    effects: list[str] = []

    def held_write(value: str) -> dict[str, Any]:
        started.set()
        release.wait(timeout=1.0)
        effects.append(value)
        finished.set()
        return {"success": True, "value": value}

    _register_mutation(server, "held_write", held_write)

    async def invoke() -> dict[str, Any]:
        return await server.call_tool_async(
            "held_write",
            {"value": "first"},
            context,
            invocation_id="write-1",
        )

    try:
        result = asyncio.run(invoke())

        attempt_id = _assert_uncertain_mutation(result)
        assert session.get_attempt(
            "write-1",
            "tests.tool_timeout_runtime",
            "held_write",
        ).attempt_id == attempt_id
        _wait_for_thread_event(started)
        assert coordinator.snapshot()["ordinary_admitted"] == 1
        assert effects == []

        release.set()
        _wait_for_thread_event(finished)
        deadline = time.monotonic() + 1.0
        while coordinator.snapshot()["ordinary_admitted"] != 0 and time.monotonic() < deadline:
            time.sleep(0.001)

        assert effects == ["first"]
        assert coordinator.snapshot()["ordinary_admitted"] == 0
        assert session.get_result(
            "write-1",
            "tests.tool_timeout_runtime",
            "held_write",
        ) == result
    finally:
        release.set()
        session.close()
        coordinator.shutdown()


@pytest.mark.asyncio
async def test_cancelling_queued_mutation_before_start_is_not_started_and_unfenced(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", "calculate,queued_write")
    execution = _execution_module()
    coordinator = execution.ToolWorkCoordinator(
        ordinary_admission_limit=2,
        ordinary_max_workers=1,
        local_control_admission_limit=1,
    )
    base_context = ToolRuntimeContext(allowlist=frozenset({"calculate", "queued_write"}))
    session = execution.ToolExecutionSession.from_runtime_context(
        base_context,
        coordinator=coordinator,
    )
    context = replace(base_context, execution_session=session)
    server = _server_without_autoload(monkeypatch, context=context, coordinator=coordinator)
    worker_blocking = threading.Event()
    release_worker = threading.Event()
    read_finished = threading.Event()
    write_started = threading.Event()

    def held_read(**_: Any) -> dict[str, Any]:
        worker_blocking.set()
        release_worker.wait(timeout=1.0)
        read_finished.set()
        return {"success": True, "value": "read"}

    def queued_write(value: str) -> dict[str, Any]:
        write_started.set()
        return {"success": True, "value": value}

    server.tools["calculate"]["handler"] = held_read
    _register_mutation(server, "queued_write", queued_write)

    read_task = asyncio.create_task(
        server.call_tool_async(
            "calculate",
            {"operation": "add", "a": 1, "b": 2},
            context,
            invocation_id="read-1",
        )
    )
    try:
        await asyncio.wait_for(asyncio.to_thread(worker_blocking.wait, 1.0), timeout=1.2)
        write_task = asyncio.create_task(
            server.call_tool_async(
                "queued_write",
                {"value": "write"},
                context,
                invocation_id="write-queued",
            )
        )

        deadline = time.monotonic() + 1.0
        while coordinator.snapshot()["ordinary_admitted"] < 2 and time.monotonic() < deadline:
            await asyncio.sleep(0)

        assert coordinator.snapshot()["ordinary_admitted"] == 2
        assert write_started.is_set() is False
        write_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await write_task

        snapshot = session.snapshot()
        assert snapshot.cached_mutations == 0
        assert snapshot.mutation_fenced is False
        assert session.get_attempt(
            "write-queued",
            "tests.tool_timeout_runtime",
            "queued_write",
        ) is None
    finally:
        release_worker.set()
        await asyncio.wait_for(read_task, timeout=1.0)
        await asyncio.wait_for(asyncio.to_thread(read_finished.wait, 1.0), timeout=1.2)
        session.close()
        coordinator.shutdown()


def test_local_control_uses_separate_slot_when_ordinary_work_is_saturated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", "held_write,end_call")
    monkeypatch.setenv("VOICE_AGENT_TOOL_TIMEOUT_SECONDS", "0.01")
    context, session, coordinator = _session_context(allowlist=["held_write", "end_call"])
    server = _server_without_autoload(monkeypatch, context=context, coordinator=coordinator)
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def held_write(value: str) -> dict[str, Any]:
        started.set()
        release.wait(timeout=1.0)
        finished.set()
        return {"success": True, "value": value}

    def end_call(value: str = "done") -> dict[str, Any]:
        return {"success": True, "status": "ending_call", "value": value}

    _register_mutation(server, "held_write", held_write)
    server.register_tool(
        name="end_call",
        description="control",
        parameters={"value": {"type": "string"}},
        handler=end_call,
        source_module="voice_agent.tools.crm_call_management",
    )

    try:
        uncertain = server.call_tool(
            "held_write",
            {"value": "first"},
            context,
            invocation_id="write-1",
        )
        _assert_uncertain_mutation(uncertain)
        _wait_for_thread_event(started)

        fenced = server.call_tool(
            "held_write",
            {"value": "second"},
            context,
            invocation_id="write-2",
        )
        control = server.call_tool("end_call", {"value": "hangup"}, context, invocation_id="end-1")

        assert fenced["success"] is False
        assert fenced["error"] in {
            "tool_execution_busy",
            "tool_execution_reconciliation_required",
        }
        assert fenced["effect_status"] == "not_started"
        assert fenced["uncertain"] is False
        assert fenced["retryable"] is False
        assert control["success"] is True
        assert control["result"]["status"] == "ending_call"
        assert coordinator.snapshot()["ordinary_admitted"] == 1
        assert coordinator.snapshot()["control_admitted"] == 0
    finally:
        release.set()
        _wait_for_thread_event(finished)
        session.close()
        coordinator.shutdown()


def test_uncertain_cached_outcome_is_immutable_after_late_completion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", "held_write")
    monkeypatch.setenv("VOICE_AGENT_TOOL_TIMEOUT_SECONDS", "0.01")
    context, session, coordinator = _session_context(allowlist=["held_write"])
    server = _server_without_autoload(monkeypatch, context=context, coordinator=coordinator)
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def held_write(value: str) -> dict[str, Any]:
        started.set()
        release.wait(timeout=1.0)
        finished.set()
        return {"success": True, "value": value}

    _register_mutation(server, "held_write", held_write)

    try:
        first = server.call_tool("held_write", {"value": "first"}, context, invocation_id="same")
        _assert_uncertain_mutation(first)
        _wait_for_thread_event(started)
        release.set()
        _wait_for_thread_event(finished)

        replay = server.call_tool("held_write", {"value": "first"}, context, invocation_id="same")

        assert replay == first
        assert session.get_result("same", "tests.tool_timeout_runtime", "held_write") == first
    finally:
        release.set()
        session.close()
        coordinator.shutdown()


def test_fresh_server_same_session_replays_and_fences_but_fresh_session_does_not(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", "held_write")
    monkeypatch.setenv("VOICE_AGENT_TOOL_TIMEOUT_SECONDS", "0.01")
    context, session, coordinator = _session_context(allowlist=["held_write"])
    server_one = _server_without_autoload(monkeypatch, context=context, coordinator=coordinator)
    effects: list[str] = []
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def held_write(value: str) -> dict[str, Any]:
        started.set()
        release.wait(timeout=1.0)
        effects.append(value)
        finished.set()
        return {"success": True, "value": value}

    _register_mutation(server_one, "held_write", held_write)

    try:
        first = server_one.call_tool(
            "held_write",
            {"value": "first"},
            context,
            invocation_id="same",
        )
        _assert_uncertain_mutation(first)
        _wait_for_thread_event(started)
        release.set()
        _wait_for_thread_event(finished)

        server_two = _server_without_autoload(monkeypatch, context=context, coordinator=coordinator)
        _register_mutation(server_two, "held_write", held_write)
        replay = server_two.call_tool(
            "held_write",
            {"value": "first"},
            context,
            invocation_id="same",
        )
        fenced = server_two.call_tool(
            "held_write",
            {"value": "second"},
            context,
            invocation_id="new",
        )

        fresh_context, fresh_session, fresh_coordinator = _session_context(
            allowlist=["held_write"],
            call_sid="CA-R05A-FRESH",
        )
        fresh_server = _server_without_autoload(
            monkeypatch,
            context=fresh_context,
            coordinator=fresh_coordinator,
        )
        _register_mutation(
            fresh_server,
            "held_write",
            lambda value: {"success": True, "value": value},
        )
        fresh_result = fresh_server.call_tool(
            "held_write",
            {"value": "first"},
            fresh_context,
            invocation_id="same",
        )

        assert replay == first
        assert fenced["error"] == "tool_execution_reconciliation_required"
        assert fresh_result["success"] is True
        assert effects == ["first"]
    finally:
        release.set()
        session.close()
        coordinator.shutdown()
        if "fresh_session" in locals():
            fresh_session.close()
            fresh_coordinator.shutdown()


def test_close_rejects_new_mutations_and_releases_running_work_after_completion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", "held_write")
    monkeypatch.setenv("VOICE_AGENT_TOOL_TIMEOUT_SECONDS", "0.01")
    context, session, coordinator = _session_context(allowlist=["held_write"])
    server = _server_without_autoload(monkeypatch, context=context, coordinator=coordinator)
    started = threading.Event()
    release = threading.Event()
    finished = threading.Event()

    def held_write(value: str) -> dict[str, Any]:
        started.set()
        release.wait(timeout=1.0)
        finished.set()
        return {"success": True, "value": value}

    _register_mutation(server, "held_write", held_write)

    try:
        result = server.call_tool("held_write", {"value": "first"}, context, invocation_id="first")
        _assert_uncertain_mutation(result)
        _wait_for_thread_event(started)

        close_started = time.monotonic()
        session.close()
        close_elapsed = time.monotonic() - close_started
        rejected = server.call_tool("held_write", {"value": "second"}, context, invocation_id="new")

        assert close_elapsed < 0.05
        assert rejected["error"] == "tool_execution_session_closed"
        assert coordinator.snapshot()["ordinary_admitted"] == 1

        release.set()
        _wait_for_thread_event(finished)
        deadline = time.monotonic() + 1.0
        while coordinator.snapshot()["ordinary_admitted"] != 0 and time.monotonic() < deadline:
            time.sleep(0.001)

        assert coordinator.snapshot()["ordinary_admitted"] == 0
        assert session.snapshot().pending_mutations == 0
    finally:
        release.set()
        session.close()
        coordinator.shutdown()


def test_small_mutation_cache_denies_new_entry_without_evicting_replay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", "cached_write")
    execution = _execution_module()
    coordinator = execution.ToolWorkCoordinator(
        ordinary_admission_limit=2,
        ordinary_max_workers=2,
        local_control_admission_limit=1,
    )
    base_context = ToolRuntimeContext(
        tenant_id="tenant-a",
        agent_id="agent-a",
        allowlist=frozenset({"cached_write"}),
    )
    session = execution.ToolExecutionSession.from_runtime_context(
        base_context,
        coordinator=coordinator,
        mutation_cache_limit=1,
    )
    context = replace(base_context, execution_session=session)
    server = _server_without_autoload(monkeypatch, context=context, coordinator=coordinator)
    calls: list[str] = []
    _register_mutation(
        server,
        "cached_write",
        lambda value: calls.append(value) or {"success": True, "value": value},
    )

    try:
        first = server.call_tool("cached_write", {"value": "one"}, context, invocation_id="one")
        second = server.call_tool("cached_write", {"value": "two"}, context, invocation_id="two")
        replay = server.call_tool("cached_write", {"value": "one"}, context, invocation_id="one")

        assert first["success"] is True
        assert second["error"] == "tool_execution_cache_full"
        assert replay == first
        assert calls == ["one"]
        assert session.snapshot().cached_mutations == 1
        assert execution.ToolExecutionSession.from_runtime_context(
            base_context,
        ).snapshot().cached_mutations == 0
    finally:
        session.close()
        coordinator.shutdown()


def test_invalid_timeout_values_fall_back_and_small_tools_keep_two_second_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server_module = importlib.import_module("voice_agent.tools.server")
    server = server_module.MCPToolsServer()

    for raw in ["nan", "inf", "-1", "0", "not-a-number"]:
        monkeypatch.setenv("VOICE_AGENT_TOOL_TIMEOUT_SECONDS", raw)
        assert server._timeout_seconds("custom_write") == 12.0
        assert server._timeout_seconds("calculate") == 2.0


@pytest.mark.asyncio
async def test_returned_awaitable_uses_remaining_budget_and_becomes_uncertain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", "awaitable_write")
    monkeypatch.setenv("VOICE_AGENT_TOOL_TIMEOUT_SECONDS", "0.01")
    context, session, coordinator = _session_context(allowlist=["awaitable_write"])
    server = _server_without_autoload(monkeypatch, context=context, coordinator=coordinator)
    entered = asyncio.Event()
    release = asyncio.Event()

    async def delayed_result(value: str) -> dict[str, Any]:
        entered.set()
        await release.wait()
        return {"success": True, "value": value}

    def awaitable_write(value: str):
        return delayed_result(value)

    _register_mutation(server, "awaitable_write", awaitable_write)

    try:
        result = await server.call_tool_async(
            "awaitable_write",
            {"value": "slow"},
            context,
            invocation_id="awaitable-1",
        )

        _assert_uncertain_mutation(result)
        assert entered.is_set()
        assert session.get_result(
            "awaitable-1",
            "tests.tool_timeout_runtime",
            "awaitable_write",
        ) == result
    finally:
        release.set()
        session.close()
        coordinator.shutdown()


def test_sync_mutation_timeout_error_after_effect_is_uncertain_not_retryable_read_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", "timeout_error_write")
    context, session, coordinator = _session_context(allowlist=["timeout_error_write"])
    server = _server_without_autoload(monkeypatch, context=context, coordinator=coordinator)
    effects: list[str] = []

    def timeout_error_write(value: str) -> dict[str, Any]:
        effects.append(value)
        raise TimeoutError("provider deadline after write")

    _register_mutation(server, "timeout_error_write", timeout_error_write)

    try:
        result = server.call_tool(
            "timeout_error_write",
            {"value": "mutated"},
            context,
            invocation_id="timeout-error-sync",
        )

        _assert_uncertain_mutation(result)
        assert effects == ["mutated"]
    finally:
        session.close()
        coordinator.shutdown()


@pytest.mark.asyncio
async def test_async_mutation_timeout_error_after_effect_is_uncertain_not_retryable_read_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", "timeout_error_write")
    context, session, coordinator = _session_context(allowlist=["timeout_error_write"])
    server = _server_without_autoload(monkeypatch, context=context, coordinator=coordinator)
    effects: list[str] = []

    def timeout_error_write(value: str) -> dict[str, Any]:
        effects.append(value)
        raise TimeoutError("provider deadline after write")

    _register_mutation(server, "timeout_error_write", timeout_error_write)

    try:
        result = await server.call_tool_async(
            "timeout_error_write",
            {"value": "mutated"},
            context,
            invocation_id="timeout-error-async",
        )

        _assert_uncertain_mutation(result)
        assert effects == ["mutated"]
    finally:
        session.close()
        coordinator.shutdown()


@pytest.mark.asyncio
async def test_async_dispatch_awaits_non_coroutine_future_returned_by_sync_handler(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", "future_write")
    monkeypatch.setenv("VOICE_AGENT_TOOL_TIMEOUT_SECONDS", "0.5")
    context, session, coordinator = _session_context(allowlist=["future_write"])
    server = _server_without_autoload(monkeypatch, context=context, coordinator=coordinator)
    loop = asyncio.get_running_loop()
    returned = asyncio.Event()
    future: asyncio.Future[dict[str, Any]] = asyncio.get_running_loop().create_future()

    def future_write(value: str) -> asyncio.Future[dict[str, Any]]:
        loop.call_soon_threadsafe(returned.set)
        return future

    _register_mutation(server, "future_write", future_write)
    task = asyncio.create_task(
        server.call_tool_async(
            "future_write",
            {"value": "eventual"},
            context,
            invocation_id="future-1",
        )
    )

    try:
        await asyncio.wait_for(returned.wait(), timeout=1.0)
        assert coordinator.snapshot()["ordinary_admitted"] == 1
        assert task.done() is False

        future.set_result({"success": True, "value": "eventual"})
        result = await asyncio.wait_for(task, timeout=1.0)

        assert result["success"] is True
        assert result["result"] == {"success": True, "value": "eventual"}
        assert coordinator.snapshot()["ordinary_admitted"] == 0
    finally:
        if not future.done():
            future.set_result({"success": True, "value": "cleanup"})
        session.close()
        coordinator.shutdown()


def test_completion_timestamp_before_deadline_succeeds_even_if_observed_after_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", "timestamp_write")
    monkeypatch.setenv("VOICE_AGENT_TOOL_TIMEOUT_SECONDS", "0.5")
    context, session, coordinator = _session_context(allowlist=["timestamp_write"])
    server = _server_without_autoload(monkeypatch, context=context, coordinator=coordinator)
    server_module = importlib.import_module("voice_agent.tools.server")

    class DeterministicClock:
        def perf_counter(self) -> float:
            return 100.0 if self._perf_calls == 0 else 101.0

        def monotonic(self) -> float:
            return 100.1

        _perf_calls = 0

    clock = DeterministicClock()

    def perf_counter() -> float:
        value = 100.0 if clock._perf_calls == 0 else 101.0
        clock._perf_calls += 1
        return value

    clock.perf_counter = perf_counter  # type: ignore[method-assign]
    monkeypatch.setattr(server_module, "time", clock)
    _register_mutation(
        server,
        "timestamp_write",
        lambda value: {"success": True, "value": value},
    )

    try:
        result = server.call_tool(
            "timestamp_write",
            {"value": "completed"},
            context,
            invocation_id="timestamp-1",
        )

        assert result["success"] is True
        assert result["result"] == {"success": True, "value": "completed"}
        assert result["operation_status"] == "succeeded"
        assert result["effect_status"] == "reported_complete"
        assert clock._perf_calls >= 2
    finally:
        session.close()
        coordinator.shutdown()


@pytest.mark.asyncio
async def test_cancellation_during_returned_awaitable_cancels_once_and_holds_permit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", "awaitable_write")
    monkeypatch.setenv("VOICE_AGENT_TOOL_TIMEOUT_SECONDS", "1.0")
    context, session, coordinator = _session_context(allowlist=["awaitable_write"])
    server = _server_without_autoload(monkeypatch, context=context, coordinator=coordinator)
    entered = asyncio.Event()
    cancellation_observed = asyncio.Event()
    release = asyncio.Event()
    finished = asyncio.Event()
    cancel_count = 0

    async def returned_phase(value: str) -> dict[str, Any]:
        nonlocal cancel_count
        entered.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            cancel_count += 1
            cancellation_observed.set()
            await release.wait()
            raise
        finally:
            finished.set()
        return {"success": True, "value": value}

    def awaitable_write(value: str):
        return returned_phase(value)

    _register_mutation(server, "awaitable_write", awaitable_write)
    task = asyncio.create_task(
        server.call_tool_async(
            "awaitable_write",
            {"value": "cancelled"},
            context,
            invocation_id="awaitable-cancel",
        )
    )

    try:
        await asyncio.wait_for(entered.wait(), timeout=1.0)
        assert coordinator.snapshot()["ordinary_admitted"] == 1

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        await asyncio.wait_for(cancellation_observed.wait(), timeout=1.0)
        assert cancel_count == 1
        assert coordinator.snapshot()["ordinary_admitted"] == 1
        assert finished.is_set() is False

        release.set()
        await asyncio.wait_for(finished.wait(), timeout=1.0)
        deadline = time.monotonic() + 1.0
        while coordinator.snapshot()["ordinary_admitted"] != 0 and time.monotonic() < deadline:
            await asyncio.sleep(0)
        assert coordinator.snapshot()["ordinary_admitted"] == 0
    finally:
        release.set()
        session.close()
        coordinator.shutdown()


@pytest.mark.asyncio
async def test_async_coroutine_returned_future_keeps_admission_until_future_completes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", "first_write,second_write")
    execution = _execution_module()
    coordinator = execution.ToolWorkCoordinator(
        ordinary_admission_limit=1,
        ordinary_max_workers=1,
        local_control_admission_limit=1,
    )
    base_context = ToolRuntimeContext(allowlist=frozenset({"first_write", "second_write"}))
    first_session = execution.ToolExecutionSession.from_runtime_context(
        base_context,
        coordinator=coordinator,
    )
    second_session = execution.ToolExecutionSession.from_runtime_context(
        base_context,
        coordinator=coordinator,
    )
    first_context = replace(base_context, execution_session=first_session)
    second_context = replace(base_context, execution_session=second_session)
    server = _server_without_autoload(monkeypatch, context=first_context, coordinator=coordinator)
    returned_future = asyncio.get_running_loop().create_future()
    stage_one_returned = asyncio.Event()
    second_entered = asyncio.Event()

    async def first_write(value: str) -> asyncio.Future[dict[str, Any]]:
        stage_one_returned.set()
        return returned_future

    async def second_write(value: str) -> dict[str, Any]:
        second_entered.set()
        return {"success": True, "value": value}

    _register_mutation(server, "first_write", first_write)
    _register_mutation(server, "second_write", second_write)
    first_task = asyncio.create_task(
        server.call_tool_async(
            "first_write",
            {"value": "held"},
            first_context,
            invocation_id="first-stage",
        )
    )

    try:
        await asyncio.wait_for(stage_one_returned.wait(), timeout=1.0)
        await asyncio.sleep(0)

        denied = await server.call_tool_async(
            "second_write",
            {"value": "must-not-start"},
            second_context,
            invocation_id="second-denied",
        )

        assert denied == {
            "success": False,
            "error": "tool_execution_capacity_exceeded",
            "operation_status": "failed",
            "effect_status": "not_started",
            "uncertain": False,
            "retryable": False,
        }
        assert second_entered.is_set() is False
        assert coordinator.snapshot()["ordinary_admitted"] == 1

        returned_future.set_result({"success": True, "value": "held"})
        result = await asyncio.wait_for(first_task, timeout=1.0)

        assert result["success"] is True
        assert result["result"] == {"success": True, "value": "held"}
        assert coordinator.snapshot()["ordinary_admitted"] == 0
    finally:
        if not returned_future.done():
            returned_future.set_result({"success": True, "value": "cleanup"})
        await asyncio.wait_for(first_task, timeout=1.0)
        first_session.close()
        second_session.close()
        coordinator.shutdown()


@pytest.mark.parametrize("foreign_kind", ["task", "future"])
@pytest.mark.asyncio
async def test_async_call_tool_awaits_foreign_loop_returned_work_under_budget(
    monkeypatch: pytest.MonkeyPatch,
    foreign_kind: str,
) -> None:
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", "foreign_loop_write")
    monkeypatch.setenv("VOICE_AGENT_TOOL_TIMEOUT_SECONDS", "0.5")
    context, session, coordinator = _session_context(allowlist=["foreign_loop_write"])
    server = _server_without_autoload(monkeypatch, context=context, coordinator=coordinator)
    foreign_work = _ForeignLoopWork(kind=foreign_kind, value=foreign_kind)
    foreign_work.start()
    handler_returned = threading.Event()

    def foreign_loop_write(value: str) -> asyncio.Future[dict[str, Any]]:
        assert value == foreign_kind
        assert foreign_work.work is not None
        handler_returned.set()
        return foreign_work.work

    _register_mutation(server, "foreign_loop_write", foreign_loop_write)
    call_task = asyncio.create_task(
        server.call_tool_async(
            "foreign_loop_write",
            {"value": foreign_kind},
            context,
            invocation_id=f"foreign-loop-{foreign_kind}",
        )
    )

    try:
        await asyncio.to_thread(_wait_for_thread_event, handler_returned)
        assert foreign_work.effects == []
        assert coordinator.snapshot()["ordinary_admitted"] == 1

        foreign_work.release_success()
        result = await asyncio.wait_for(call_task, timeout=1.0)

        assert result["success"] is True
        assert result["result"] == {"success": True, "value": foreign_kind}
        assert foreign_work.effects == [foreign_kind]
        assert coordinator.snapshot()["ordinary_admitted"] == 0
        assert session.snapshot().pending_mutations == 0
    finally:
        if not foreign_work.finished.is_set():
            foreign_work.release_success()
        with suppress(AssertionError):
            await asyncio.to_thread(_wait_for_thread_event, foreign_work.finished)
        if not call_task.done():
            call_task.cancel()
            with suppress(asyncio.CancelledError, TimeoutError):
                await asyncio.wait_for(call_task, timeout=0.2)
        foreign_work.close()
        session.close()
        coordinator.shutdown()


@pytest.mark.asyncio
async def test_async_call_tool_times_out_foreign_loop_returned_task_as_sticky_unknown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", "foreign_timeout_write")
    monkeypatch.setenv("VOICE_AGENT_TOOL_TIMEOUT_SECONDS", "0.02")
    context, session, coordinator = _session_context(allowlist=["foreign_timeout_write"])
    server = _server_without_autoload(monkeypatch, context=context, coordinator=coordinator)
    foreign_work = _ForeignLoopWork(kind="task", value="timeout")
    foreign_work.start()
    handler_returned = threading.Event()

    def foreign_timeout_write(value: str) -> asyncio.Future[dict[str, Any]]:
        assert value == "timeout"
        assert foreign_work.work is not None
        handler_returned.set()
        return foreign_work.work

    _register_mutation(server, "foreign_timeout_write", foreign_timeout_write)

    try:
        result = await server.call_tool_async(
            "foreign_timeout_write",
            {"value": "timeout"},
            context,
            invocation_id="foreign-timeout",
        )

        await asyncio.to_thread(_wait_for_thread_event, handler_returned)
        await asyncio.to_thread(_wait_for_thread_event, foreign_work.cancellation_observed)
        _assert_uncertain_mutation(result)
        assert foreign_work.cancel_count == 1
        assert foreign_work.effects == []
        assert coordinator.snapshot()["ordinary_admitted"] == 1
        assert session.snapshot().pending_mutations == 1

        replay = await server.call_tool_async(
            "foreign_timeout_write",
            {"value": "timeout"},
            context,
            invocation_id="foreign-timeout",
        )
        assert replay == result
        fenced = await server.call_tool_async(
            "foreign_timeout_write",
            {"value": "second"},
            context,
            invocation_id="foreign-timeout-new",
        )
        assert fenced["error"] == "tool_execution_reconciliation_required"

        foreign_work.release_success()
        await asyncio.to_thread(_wait_for_thread_event, foreign_work.finished)
        deadline = time.monotonic() + 1.0
        while coordinator.snapshot()["ordinary_admitted"] != 0 and time.monotonic() < deadline:
            await asyncio.sleep(0)
        assert coordinator.snapshot()["ordinary_admitted"] == 0
        assert session.snapshot().pending_mutations == 0
        assert foreign_work.effects == ["timeout"]

        replay_after_completion = await server.call_tool_async(
            "foreign_timeout_write",
            {"value": "timeout"},
            context,
            invocation_id="foreign-timeout",
        )
        assert replay_after_completion == result
        fenced_after_completion = await server.call_tool_async(
            "foreign_timeout_write",
            {"value": "late-second"},
            context,
            invocation_id="foreign-timeout-late-new",
        )
        assert fenced_after_completion["error"] == "tool_execution_reconciliation_required"
        assert foreign_work.effects == ["timeout"]
    finally:
        if not foreign_work.finished.is_set():
            foreign_work.release_success()
        with suppress(AssertionError):
            await asyncio.to_thread(_wait_for_thread_event, foreign_work.finished)
        foreign_work.close()
        session.close()
        coordinator.shutdown()


@pytest.mark.asyncio
async def test_async_call_tool_cancels_foreign_loop_returned_task_as_sticky_unknown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", "foreign_cancel_write")
    monkeypatch.setenv("VOICE_AGENT_TOOL_TIMEOUT_SECONDS", "1.0")
    context, session, coordinator = _session_context(allowlist=["foreign_cancel_write"])
    server = _server_without_autoload(monkeypatch, context=context, coordinator=coordinator)
    foreign_work = _ForeignLoopWork(kind="task", value="cancel")
    foreign_work.start()
    handler_returned = threading.Event()

    def foreign_cancel_write(value: str) -> asyncio.Future[dict[str, Any]]:
        assert value == "cancel"
        assert foreign_work.work is not None
        handler_returned.set()
        return foreign_work.work

    _register_mutation(server, "foreign_cancel_write", foreign_cancel_write)
    call_task = asyncio.create_task(
        server.call_tool_async(
            "foreign_cancel_write",
            {"value": "cancel"},
            context,
            invocation_id="foreign-cancel",
        )
    )

    try:
        await asyncio.to_thread(_wait_for_thread_event, handler_returned)
        assert coordinator.snapshot()["ordinary_admitted"] == 1

        call_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(call_task, timeout=1.0)
        await asyncio.to_thread(_wait_for_thread_event, foreign_work.cancellation_observed)

        stored = session.get_result(
            "foreign-cancel",
            "tests.tool_timeout_runtime",
            "foreign_cancel_write",
        )
        assert stored is not None
        _assert_uncertain_mutation(stored)
        assert foreign_work.cancel_count == 1
        assert foreign_work.effects == []
        assert coordinator.snapshot()["ordinary_admitted"] == 1
        assert session.snapshot().pending_mutations == 1

        replay = await server.call_tool_async(
            "foreign_cancel_write",
            {"value": "cancel"},
            context,
            invocation_id="foreign-cancel",
        )
        assert replay == stored
        fenced = await server.call_tool_async(
            "foreign_cancel_write",
            {"value": "second"},
            context,
            invocation_id="foreign-cancel-new",
        )
        assert fenced["error"] == "tool_execution_reconciliation_required"

        foreign_work.release_success()
        await asyncio.to_thread(_wait_for_thread_event, foreign_work.finished)
        deadline = time.monotonic() + 1.0
        while coordinator.snapshot()["ordinary_admitted"] != 0 and time.monotonic() < deadline:
            await asyncio.sleep(0)
        assert coordinator.snapshot()["ordinary_admitted"] == 0
        assert session.snapshot().pending_mutations == 0
        assert foreign_work.effects == ["cancel"]

        replay_after_completion = await server.call_tool_async(
            "foreign_cancel_write",
            {"value": "cancel"},
            context,
            invocation_id="foreign-cancel",
        )
        assert replay_after_completion == stored
        fenced_after_completion = await server.call_tool_async(
            "foreign_cancel_write",
            {"value": "late-second"},
            context,
            invocation_id="foreign-cancel-late-new",
        )
        assert fenced_after_completion["error"] == "tool_execution_reconciliation_required"
        assert foreign_work.effects == ["cancel"]
    finally:
        if not foreign_work.finished.is_set():
            foreign_work.release_success()
        with suppress(AssertionError):
            await asyncio.to_thread(_wait_for_thread_event, foreign_work.finished)
        if not call_task.done():
            call_task.cancel()
            with suppress(asyncio.CancelledError, TimeoutError):
                await asyncio.wait_for(call_task, timeout=0.2)
        foreign_work.close()
        session.close()
        coordinator.shutdown()


@pytest.mark.asyncio
async def test_async_call_tool_times_out_foreign_loop_read_task_without_mutation_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", "calculate")
    monkeypatch.setenv("VOICE_AGENT_TOOL_TIMEOUT_SECONDS", "0.02")
    context, session, coordinator = _session_context(allowlist=["calculate"])
    server = _server_without_autoload(monkeypatch, context=context, coordinator=coordinator)
    foreign_work = _ForeignLoopWork(kind="task", value="read-timeout")
    foreign_work.start()
    handler_returned = threading.Event()

    def calculate(**_: Any) -> asyncio.Future[dict[str, Any]]:
        assert foreign_work.work is not None
        handler_returned.set()
        return foreign_work.work

    server.tools["calculate"]["handler"] = calculate

    try:
        result = await server.call_tool_async(
            "calculate",
            {"operation": "add", "a": 1, "b": 2},
            context,
            invocation_id="foreign-read-timeout",
        )

        await asyncio.to_thread(_wait_for_thread_event, handler_returned)
        await asyncio.to_thread(_wait_for_thread_event, foreign_work.cancellation_observed)
        assert result == {
            "success": False,
            "error": "Tool timed out: calculate",
            "uncertain": False,
            "retryable": True,
            "operation_status": "failed",
            "effect_status": "not_started",
        }
        assert foreign_work.cancel_count == 1
        assert foreign_work.effects == []
        assert coordinator.snapshot()["ordinary_admitted"] == 1
        assert session.snapshot().cached_mutations == 0
        assert session.snapshot().pending_mutations == 0
        assert session.snapshot().mutation_fenced is False

        foreign_work.release_success()
        await asyncio.to_thread(_wait_for_thread_event, foreign_work.finished)
        deadline = time.monotonic() + 1.0
        while coordinator.snapshot()["ordinary_admitted"] != 0 and time.monotonic() < deadline:
            await asyncio.sleep(0)
        assert coordinator.snapshot()["ordinary_admitted"] == 0
        assert foreign_work.effects == ["read-timeout"]
        assert session.snapshot().cached_mutations == 0
        assert session.snapshot().mutation_fenced is False
    finally:
        if not foreign_work.finished.is_set():
            foreign_work.release_success()
        with suppress(AssertionError):
            await asyncio.to_thread(_wait_for_thread_event, foreign_work.finished)
        foreign_work.close()
        session.close()
        coordinator.shutdown()


@pytest.mark.asyncio
async def test_async_call_tool_cancels_foreign_loop_read_task_without_mutation_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", "calculate")
    monkeypatch.setenv("VOICE_AGENT_TOOL_TIMEOUT_SECONDS", "1.0")
    context, session, coordinator = _session_context(allowlist=["calculate"])
    server = _server_without_autoload(monkeypatch, context=context, coordinator=coordinator)
    foreign_work = _ForeignLoopWork(kind="task", value="read-cancel")
    foreign_work.start()
    handler_returned = threading.Event()

    def calculate(**_: Any) -> asyncio.Future[dict[str, Any]]:
        assert foreign_work.work is not None
        handler_returned.set()
        return foreign_work.work

    server.tools["calculate"]["handler"] = calculate
    call_task = asyncio.create_task(
        server.call_tool_async(
            "calculate",
            {"operation": "add", "a": 1, "b": 2},
            context,
            invocation_id="foreign-read-cancel",
        )
    )

    try:
        await asyncio.to_thread(_wait_for_thread_event, handler_returned)
        assert coordinator.snapshot()["ordinary_admitted"] == 1

        call_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(call_task, timeout=1.0)
        await asyncio.to_thread(_wait_for_thread_event, foreign_work.cancellation_observed)

        assert foreign_work.cancel_count == 1
        assert foreign_work.effects == []
        assert coordinator.snapshot()["ordinary_admitted"] == 1
        assert session.snapshot().cached_mutations == 0
        assert session.snapshot().pending_mutations == 0
        assert session.snapshot().mutation_fenced is False

        foreign_work.release_success()
        await asyncio.to_thread(_wait_for_thread_event, foreign_work.finished)
        deadline = time.monotonic() + 1.0
        while coordinator.snapshot()["ordinary_admitted"] != 0 and time.monotonic() < deadline:
            await asyncio.sleep(0)
        assert coordinator.snapshot()["ordinary_admitted"] == 0
        assert foreign_work.effects == ["read-cancel"]
        assert session.snapshot().cached_mutations == 0
        assert session.snapshot().mutation_fenced is False
    finally:
        if not foreign_work.finished.is_set():
            foreign_work.release_success()
        with suppress(AssertionError):
            await asyncio.to_thread(_wait_for_thread_event, foreign_work.finished)
        if not call_task.done():
            call_task.cancel()
            with suppress(asyncio.CancelledError, TimeoutError):
                await asyncio.wait_for(call_task, timeout=0.2)
        foreign_work.close()
        session.close()
        coordinator.shutdown()


@pytest.mark.asyncio
async def test_execution_session_close_retains_foreign_loop_mutation_task_until_completion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", "foreign_close_write")
    monkeypatch.setenv("VOICE_AGENT_TOOL_TIMEOUT_SECONDS", "0.2")
    context, session, coordinator = _session_context(allowlist=["foreign_close_write"])
    server = _server_without_autoload(monkeypatch, context=context, coordinator=coordinator)
    execution = _execution_module()
    original_attach_task = execution.ToolExecutionSession.attach_task
    foreign_work = _ForeignLoopWork(kind="task", value="close")
    foreign_work.start()
    handler_returned = threading.Event()
    returned_phase_attached = threading.Event()
    close_called = threading.Event()

    def close_after_returned_phase_adoption(
        self: Any, record: Any, task: asyncio.Task[Any]
    ) -> None:
        original_attach_task(self, record, task)
        if record.tool_name == "foreign_close_write":
            returned_phase_attached.set()
            session.close()
            close_called.set()

    def foreign_close_write(value: str) -> asyncio.Future[dict[str, Any]]:
        assert value == "close"
        assert foreign_work.work is not None
        handler_returned.set()
        return foreign_work.work

    monkeypatch.setattr(
        execution.ToolExecutionSession,
        "attach_task",
        close_after_returned_phase_adoption,
    )
    _register_mutation(server, "foreign_close_write", foreign_close_write)
    call_task = asyncio.create_task(
        server.call_tool_async(
            "foreign_close_write",
            {"value": "close"},
            context,
            invocation_id="foreign-close",
        )
    )

    try:
        await asyncio.to_thread(_wait_for_thread_event, handler_returned)
        await asyncio.to_thread(_wait_for_thread_event, returned_phase_attached)
        await asyncio.to_thread(_wait_for_thread_event, close_called)
        await asyncio.to_thread(_wait_for_thread_event, foreign_work.cancellation_observed)
        assert foreign_work.cancel_count == 1
        assert foreign_work.effects == []
        assert coordinator.snapshot()["ordinary_admitted"] == 1
        assert session.snapshot().pending_mutations == 1
        assert session.snapshot().closed is True

        if call_task.done() and not call_task.cancelled():
            early_result = call_task.result()
            _assert_uncertain_mutation(early_result)
        assert foreign_work.cancel_count == 1
        assert foreign_work.effects == []
        assert coordinator.snapshot()["ordinary_admitted"] == 1
        assert session.snapshot().pending_mutations == 1

        foreign_work.release_success()
        await asyncio.to_thread(_wait_for_thread_event, foreign_work.finished)
        deadline = time.monotonic() + 1.0
        while coordinator.snapshot()["ordinary_admitted"] != 0 and time.monotonic() < deadline:
            await asyncio.sleep(0)
        assert coordinator.snapshot()["ordinary_admitted"] == 0
        assert session.snapshot().pending_mutations == 0
        assert foreign_work.effects == ["close"]
        if not call_task.done():
            with suppress(asyncio.CancelledError):
                await asyncio.wait_for(call_task, timeout=1.0)
        if call_task.done() and not call_task.cancelled():
            final_result = call_task.result()
            _assert_uncertain_mutation(final_result)
    finally:
        if not foreign_work.finished.is_set():
            foreign_work.release_success()
        with suppress(AssertionError):
            await asyncio.to_thread(_wait_for_thread_event, foreign_work.finished)
        if not call_task.done():
            call_task.cancel()
            with suppress(asyncio.CancelledError, TimeoutError):
                await asyncio.wait_for(call_task, timeout=0.2)
        foreign_work.close()
        session.close()
        coordinator.shutdown()


@pytest.mark.asyncio
async def test_async_returned_task_cancel_between_phase1_return_and_phase2_adoption(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", "transition_write")
    monkeypatch.setenv("VOICE_AGENT_TOOL_TIMEOUT_SECONDS", "1.0")
    context, session, coordinator = _session_context(allowlist=["transition_write"])
    server = _server_without_autoload(monkeypatch, context=context, coordinator=coordinator)
    loop = asyncio.get_running_loop()
    release = asyncio.Event()
    returned_entered = asyncio.Event()
    cancellation_observed = asyncio.Event()
    finished = asyncio.Event()
    caller_task: asyncio.Task[dict[str, Any]] | None = None
    returned_task: asyncio.Task[dict[str, Any]] | None = None

    async def returned_phase(value: str) -> dict[str, Any]:
        returned_entered.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            cancellation_observed.set()
            await release.wait()
            raise
        finally:
            finished.set()
        return {"success": True, "value": value}

    async def transition_write(value: str) -> asyncio.Task[dict[str, Any]]:
        nonlocal returned_task
        returned_task = asyncio.create_task(returned_phase(value))
        assert caller_task is not None
        loop.call_soon(caller_task.cancel)
        return returned_task

    _register_mutation(server, "transition_write", transition_write)
    caller_task = asyncio.create_task(
        server.call_tool_async(
            "transition_write",
            {"value": "transition"},
            context,
            invocation_id="transition-cancel",
        )
    )

    try:
        with pytest.raises(asyncio.CancelledError):
            await caller_task

        await asyncio.wait_for(returned_entered.wait(), timeout=1.0)
        await asyncio.wait_for(cancellation_observed.wait(), timeout=1.0)
        attempt = session.get_attempt(
            "transition-cancel",
            "tests.tool_timeout_runtime",
            "transition_write",
        )
        assert attempt is not None
        assert attempt.operation_status == "uncertain"
        assert attempt.effect_status == "unknown"
        assert attempt.uncertain is True
        assert attempt.retryable is False
        assert coordinator.snapshot()["ordinary_admitted"] == 1
        assert finished.is_set() is False

        release.set()
        await asyncio.wait_for(finished.wait(), timeout=1.0)
        deadline = time.monotonic() + 1.0
        while coordinator.snapshot()["ordinary_admitted"] != 0 and time.monotonic() < deadline:
            await asyncio.sleep(0)
        assert coordinator.snapshot()["ordinary_admitted"] == 0
        assert session.snapshot().pending_mutations == 0
    finally:
        release.set()
        if returned_task is not None and not returned_task.done():
            returned_task.cancel()
        if returned_task is not None:
            await asyncio.gather(returned_task, return_exceptions=True)
        session.close()
        coordinator.shutdown()


@pytest.mark.asyncio
async def test_sync_call_tool_rejects_returned_task_mutation_and_retains_until_done(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", "sync_future_write")
    context, session, coordinator = _session_context(allowlist=["sync_future_write"])
    server = _server_without_autoload(monkeypatch, context=context, coordinator=coordinator)
    release = asyncio.Event()
    entered = asyncio.Event()
    cancellation_observed = asyncio.Event()
    finished = asyncio.Event()
    cancel_count = 0
    dispatch_count = 0
    loop = asyncio.get_running_loop()
    was_debug = loop.get_debug()
    loop.set_debug(True)

    async def returned_phase() -> dict[str, Any]:
        nonlocal cancel_count
        entered.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            cancel_count += 1
            cancellation_observed.set()
            await release.wait()
            raise
        finally:
            finished.set()
        return {"success": True, "value": "late"}

    returned_task = asyncio.create_task(returned_phase())
    await asyncio.wait_for(entered.wait(), timeout=1.0)

    def sync_future_write(value: str) -> asyncio.Task[dict[str, Any]]:
        nonlocal dispatch_count
        assert value == "late"
        dispatch_count += 1
        return returned_task

    _register_mutation(server, "sync_future_write", sync_future_write)
    caller_task: asyncio.Task[dict[str, Any]] | None = None

    try:
        caller_task = asyncio.create_task(
            asyncio.to_thread(
                server.call_tool,
                "sync_future_write",
                {"value": "late"},
                context,
                invocation_id="sync-future",
            )
        )
        result = await asyncio.wait_for(
            asyncio.shield(caller_task),
            timeout=1.0,
        )

        _assert_uncertain_mutation(result)
        await asyncio.wait_for(cancellation_observed.wait(), timeout=1.0)
        assert cancel_count == 1
        assert coordinator.snapshot()["ordinary_admitted"] == 1
        assert finished.is_set() is False
        attempt_before_release = session.get_attempt(
            "sync-future",
            "tests.tool_timeout_runtime",
            "sync_future_write",
        )
        assert attempt_before_release is not None
        assert attempt_before_release.operation_status == "uncertain"
        assert attempt_before_release.effect_status == "unknown"
        assert session.snapshot().pending_mutations == 1

        replay = await asyncio.to_thread(
            server.call_tool,
            "sync_future_write",
            {"value": "late"},
            context,
            invocation_id="sync-future",
        )
        fenced = await asyncio.to_thread(
            server.call_tool,
            "sync_future_write",
            {"value": "late"},
            context,
            invocation_id="sync-future-new",
        )

        assert replay == result
        assert fenced["success"] is False
        assert fenced["error"] == "tool_execution_reconciliation_required"
        assert fenced["effect_status"] == "not_started"
        assert dispatch_count == 1

        session.close()
        assert coordinator.snapshot()["ordinary_admitted"] == 1
        assert session.snapshot().pending_mutations == 1
        assert cancel_count == 1
        closed_attempt = session.get_attempt(
            "sync-future",
            "tests.tool_timeout_runtime",
            "sync_future_write",
        )
        assert closed_attempt is not None
        assert closed_attempt.operation_status == "uncertain"
        assert closed_attempt.effect_status == "unknown"

        release.set()
        await asyncio.wait_for(finished.wait(), timeout=1.0)
        deadline = time.monotonic() + 1.0
        while coordinator.snapshot()["ordinary_admitted"] != 0 and time.monotonic() < deadline:
            await asyncio.sleep(0)
        assert coordinator.snapshot()["ordinary_admitted"] == 0
        assert session.snapshot().pending_mutations == 0
        assert cancel_count == 1
        final_attempt = session.get_attempt(
            "sync-future",
            "tests.tool_timeout_runtime",
            "sync_future_write",
        )
        assert final_attempt is not None
        assert final_attempt.operation_status == "uncertain"
        assert final_attempt.effect_status == "unknown"
    finally:
        loop.set_debug(was_debug)
        release.set()
        if not returned_task.done():
            returned_task.cancel()
        await asyncio.gather(returned_task, return_exceptions=True)
        if caller_task is not None and not caller_task.done():
            with suppress(asyncio.CancelledError, TimeoutError):
                await asyncio.wait_for(asyncio.shield(caller_task), timeout=1.0)
        if caller_task is not None and not caller_task.done():
            caller_task.cancel()
            with suppress(asyncio.CancelledError, TimeoutError):
                await asyncio.wait_for(caller_task, timeout=0.1)
        session.close()
        coordinator.shutdown()


@pytest.mark.asyncio
async def test_sync_call_tool_retains_task_on_open_paused_owner_loop_until_completion(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", "paused_loop_write")
    context, session, coordinator = _session_context(allowlist=["paused_loop_write"])
    server = _server_without_autoload(monkeypatch, context=context, coordinator=coordinator)
    owner_loop = asyncio.new_event_loop()
    loop_ready = threading.Event()
    entered = threading.Event()
    cancellation_observed = threading.Event()
    finished = threading.Event()
    cancel_count = 0
    task_holder: list[asyncio.Task[dict[str, Any]] | None] = [None]
    release_holder: list[asyncio.Future[None] | None] = [None]
    dispatch_count = 0
    loop_thread: threading.Thread | None = None

    def start_owner_loop() -> threading.Thread:
        thread = threading.Thread(target=run_owner_loop, name="paused-owner-loop")
        thread.start()
        _wait_for_thread_event(loop_ready)
        loop_ready.clear()
        return thread

    def run_owner_loop() -> None:
        asyncio.set_event_loop(owner_loop)
        loop_ready.set()
        owner_loop.run_forever()

    async def returned_phase() -> dict[str, Any]:
        nonlocal cancel_count
        release_after_cancel = owner_loop.create_future()
        release_holder[0] = release_after_cancel
        entered.set()
        try:
            await owner_loop.create_future()
        except asyncio.CancelledError:
            cancel_count += 1
            cancellation_observed.set()
            await asyncio.shield(release_after_cancel)
            raise
        finally:
            finished.set()
        return {"success": True, "value": "late"}

    def create_returned_task() -> None:
        task_holder[0] = owner_loop.create_task(returned_phase())

    loop_thread = start_owner_loop()
    owner_loop.call_soon_threadsafe(create_returned_task)
    _wait_for_thread_event(entered)
    owner_loop.call_soon_threadsafe(owner_loop.stop)
    loop_thread.join(timeout=1.0)
    assert loop_thread.is_alive() is False
    returned_task = task_holder[0]
    assert returned_task is not None
    task_ref = weakref.ref(returned_task)
    task_id = id(returned_task)
    assert_collectable = False

    def paused_loop_write(value: str) -> asyncio.Task[dict[str, Any]]:
        nonlocal dispatch_count
        assert value == "late"
        dispatch_count += 1
        assert task_holder[0] is not None
        return task_holder[0]

    _register_mutation(server, "paused_loop_write", paused_loop_write)

    try:
        result = await asyncio.to_thread(
            server.call_tool,
            "paused_loop_write",
            {"value": "late"},
            context,
            invocation_id="paused-loop",
        )

        _assert_uncertain_mutation(result)
        assert dispatch_count == 1
        assert returned_task.done() is False
        assert coordinator.snapshot()["ordinary_admitted"] == 1
        assert session.snapshot().pending_mutations == 1

        loop_thread = start_owner_loop()
        _wait_for_thread_event(cancellation_observed)
        assert cancel_count == 1
        assert coordinator.snapshot()["ordinary_admitted"] == 1

        release_future = release_holder[0]
        assert release_future is not None
        owner_loop.call_soon_threadsafe(release_future.set_result, None)
        _wait_for_thread_event(finished)
        deadline = time.monotonic() + 1.0
        while coordinator.snapshot()["ordinary_admitted"] != 0 and time.monotonic() < deadline:
            await asyncio.sleep(0)
        assert coordinator.snapshot()["ordinary_admitted"] == 0
        assert session.snapshot().pending_mutations == 0
        assert cancel_count == 1
        execution = _execution_module()
        assert task_id not in execution.ToolWorkCoordinator._ROOTED_WORK
        assert_collectable = True
    finally:
        release_future = release_holder[0]
        if release_future is not None and not release_future.done():
            owner_loop.call_soon_threadsafe(release_future.set_result, None)
        task = task_holder[0]
        if task is not None and not task.done():
            owner_loop.call_soon_threadsafe(task.cancel)
        if loop_thread is None or not loop_thread.is_alive():
            loop_thread = start_owner_loop()
        deadline = time.monotonic() + 1.0
        while not finished.is_set() and time.monotonic() < deadline:
            await asyncio.sleep(0)
        owner_loop.call_soon_threadsafe(owner_loop.stop)
        loop_thread.join(timeout=1.0)
        if task_holder[0] is not None and task_holder[0].done():
            with suppress(asyncio.CancelledError, Exception):
                task_holder[0].result()
        task_holder[0] = None
        release_holder[0] = None
        returned_task = None
        task = None
        owner_loop.close()
        await _force_gc()
        if assert_collectable:
            assert task_ref() is None
        session.close()
        coordinator.shutdown()


@pytest.mark.parametrize(
    ("tool_name", "source_module", "expected_permit", "arguments"),
    [
        (
            "calculate",
            "voice_agent.tools.server",
            "ordinary_admitted",
            {"operation": "add", "a": 1, "b": 2},
        ),
        (
            "end_call",
            "voice_agent.tools.crm_call_management",
            "control_admitted",
            {"value": "done"},
        ),
    ],
)
@pytest.mark.asyncio
async def test_sync_call_tool_rejects_returned_task_for_read_and_control_until_done(
    monkeypatch: pytest.MonkeyPatch,
    tool_name: str,
    source_module: str,
    expected_permit: str,
    arguments: dict[str, Any],
) -> None:
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", f"calculate,end_call,{tool_name}")
    context, session, coordinator = _session_context(allowlist=["calculate", "end_call", tool_name])
    server = _server_without_autoload(monkeypatch, context=context, coordinator=coordinator)
    release = asyncio.Event()
    entered = asyncio.Event()
    cancellation_observed = asyncio.Event()
    finished = asyncio.Event()
    cancel_count = 0
    loop = asyncio.get_running_loop()
    was_debug = loop.get_debug()
    loop.set_debug(True)

    async def returned_phase() -> dict[str, Any]:
        nonlocal cancel_count
        entered.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            cancel_count += 1
            cancellation_observed.set()
            await release.wait()
            raise
        finally:
            finished.set()
        return {"success": True, "value": "late"}

    returned_task = asyncio.create_task(returned_phase())
    await asyncio.wait_for(entered.wait(), timeout=1.0)

    def sync_returned_task(**_: Any) -> asyncio.Task[dict[str, Any]]:
        return returned_task

    if tool_name == "calculate":
        server.tools["calculate"]["handler"] = sync_returned_task
    else:
        server.register_tool(
            name=tool_name,
            description=tool_name,
            parameters={"value": {"type": "string"}},
            handler=sync_returned_task,
            source_module=source_module,
        )

    try:
        result = await asyncio.to_thread(
            server.call_tool,
            tool_name,
            arguments,
            context,
            invocation_id=f"sync-task-{tool_name}",
        )

        assert result["success"] is False
        assert result.get("error") == "tool_requires_async_dispatch"
        await asyncio.wait_for(cancellation_observed.wait(), timeout=1.0)
        assert cancel_count == 1
        assert coordinator.snapshot()[expected_permit] == 1
        assert finished.is_set() is False

        release.set()
        await asyncio.wait_for(finished.wait(), timeout=1.0)
        deadline = time.monotonic() + 1.0
        while coordinator.snapshot()[expected_permit] != 0 and time.monotonic() < deadline:
            await asyncio.sleep(0)
        assert coordinator.snapshot()[expected_permit] == 0
    finally:
        loop.set_debug(was_debug)
        release.set()
        if not returned_task.done():
            returned_task.cancel()
        await asyncio.gather(returned_task, return_exceptions=True)
        session.close()
        coordinator.shutdown()


@pytest.mark.parametrize("future_state", ["success", "exception", "cancelled"])
@pytest.mark.asyncio
async def test_sync_call_tool_rejects_completed_future_read_and_releases_admission(
    monkeypatch: pytest.MonkeyPatch,
    future_state: str,
) -> None:
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", "calculate")
    context, session, coordinator = _session_context(allowlist=["calculate"])
    server = _server_without_autoload(monkeypatch, context=context, coordinator=coordinator)

    future_loop = asyncio.new_event_loop()
    returned_future = future_loop.create_future()
    if future_state == "success":
        returned_future.set_result({"success": True, "value": "should-not-succeed"})
    elif future_state == "exception":
        returned_future.set_exception(RuntimeError("future boom"))
    else:
        returned_future.cancel()
    future_loop.close()
    future_ref = weakref.ref(returned_future)
    future_holder: list[asyncio.Future[dict[str, Any]] | None] = [returned_future]

    def sync_returned_completed_future(**_: Any) -> asyncio.Future[dict[str, Any]]:
        assert future_holder[0] is not None
        return future_holder[0]

    server.tools["calculate"]["handler"] = sync_returned_completed_future

    try:
        result = await asyncio.to_thread(
            server.call_tool,
            "calculate",
            {"operation": "add", "a": 1, "b": 2},
            context,
        )

        assert result["success"] is False
        assert result.get("error") == "tool_requires_async_dispatch"
        if future_state == "exception":
            assert getattr(returned_future, "_log_traceback", False) is False
        assert coordinator.snapshot()["ordinary_admitted"] == 0
        execution = _execution_module()
        assert id(returned_future) not in execution.ToolWorkCoordinator._ROOTED_WORK
    finally:
        future_holder[0] = None
        del returned_future
        await _force_gc()
        assert future_ref() is None
        session.close()
        coordinator.shutdown()


@pytest.mark.asyncio
async def test_sync_call_tool_rejects_completed_future_mutation_as_uncertain_without_retention(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", "completed_future_write")
    context, session, coordinator = _session_context(allowlist=["completed_future_write"])
    server = _server_without_autoload(monkeypatch, context=context, coordinator=coordinator)
    future_loop = asyncio.new_event_loop()
    returned_future = future_loop.create_future()
    returned_future.set_result({"success": True, "value": "should-not-succeed"})
    future_loop.close()
    future_ref = weakref.ref(returned_future)
    future_holder: list[asyncio.Future[dict[str, Any]] | None] = [returned_future]
    dispatch_count = 0

    def completed_future_write(value: str) -> asyncio.Future[dict[str, Any]]:
        nonlocal dispatch_count
        assert value == "done"
        dispatch_count += 1
        assert future_holder[0] is not None
        return future_holder[0]

    _register_mutation(server, "completed_future_write", completed_future_write)

    try:
        result = await asyncio.to_thread(
            server.call_tool,
            "completed_future_write",
            {"value": "done"},
            context,
            invocation_id="completed-future",
        )

        _assert_uncertain_mutation(result)
        assert dispatch_count == 1
        assert coordinator.snapshot()["ordinary_admitted"] == 0
        assert session.snapshot().pending_mutations == 0
        execution = _execution_module()
        assert id(returned_future) not in execution.ToolWorkCoordinator._ROOTED_WORK
    finally:
        future_holder[0] = None
        del returned_future
        await _force_gc()
        assert future_ref() is None
        session.close()
        coordinator.shutdown()


@pytest.mark.asyncio
async def test_sync_call_tool_rejects_custom_awaitable_without_starting_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", "calculate")
    context, session, coordinator = _session_context(allowlist=["calculate"])
    server = _server_without_autoload(monkeypatch, context=context, coordinator=coordinator)

    class CustomAwaitable:
        started = False

        def __await__(self):
            type(self).started = True
            if False:
                yield None
            return {"success": True, "value": "should-not-run"}

    def sync_returned_custom_awaitable(**_: Any) -> CustomAwaitable:
        return CustomAwaitable()

    server.tools["calculate"]["handler"] = sync_returned_custom_awaitable

    try:
        result = await asyncio.to_thread(
            server.call_tool,
            "calculate",
            {"operation": "add", "a": 1, "b": 2},
            context,
        )

        assert result["success"] is False
        assert result.get("error") == "tool_requires_async_dispatch"
        assert CustomAwaitable.started is False
        assert coordinator.snapshot()["ordinary_admitted"] == 0
    finally:
        session.close()
        coordinator.shutdown()


@pytest.mark.asyncio
async def test_read_sync_returned_coroutine_cancellation_cancels_actual_phase_and_holds_permit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", "calculate")
    context, session, coordinator = _session_context(allowlist=["calculate"])
    server = _server_without_autoload(monkeypatch, context=context, coordinator=coordinator)
    returned_entered = asyncio.Event()
    cancellation_observed = asyncio.Event()
    release = asyncio.Event()
    finished = asyncio.Event()
    cancel_count = 0

    async def returned_phase() -> dict[str, Any]:
        nonlocal cancel_count
        returned_entered.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            cancel_count += 1
            cancellation_observed.set()
            await release.wait()
            raise
        finally:
            finished.set()
        return {"success": True, "value": "read"}

    def calculate(**_: Any):
        return returned_phase()

    server.tools["calculate"]["handler"] = calculate
    task = asyncio.create_task(
        server.call_tool_async(
            "calculate",
            {"operation": "add", "a": 1, "b": 2},
            context,
            invocation_id="read-returned-cancel",
        )
    )

    try:
        await asyncio.wait_for(returned_entered.wait(), timeout=1.0)
        assert coordinator.snapshot()["ordinary_admitted"] == 1

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        await asyncio.wait_for(cancellation_observed.wait(), timeout=1.0)
        assert cancel_count == 1
        assert coordinator.snapshot()["ordinary_admitted"] == 1
        assert finished.is_set() is False

        release.set()
        await asyncio.wait_for(finished.wait(), timeout=1.0)
        deadline = time.monotonic() + 1.0
        while coordinator.snapshot()["ordinary_admitted"] != 0 and time.monotonic() < deadline:
            await asyncio.sleep(0)
        assert coordinator.snapshot()["ordinary_admitted"] == 0
    finally:
        release.set()
        await asyncio.wait_for(finished.wait(), timeout=1.0)
        session.close()
        coordinator.shutdown()


@pytest.mark.asyncio
async def test_sync_phase_after_deadline_returning_running_future_keeps_permit_until_done(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", "late_future_write")
    monkeypatch.setenv("VOICE_AGENT_TOOL_TIMEOUT_SECONDS", "0.01")
    context, session, coordinator = _session_context(allowlist=["late_future_write"])
    server = _server_without_autoload(monkeypatch, context=context, coordinator=coordinator)
    server_module = importlib.import_module("voice_agent.tools.server")
    loop = asyncio.get_running_loop()
    returned_future = loop.create_task(asyncio.sleep(3600, result={"success": True}))
    cancellation_observed = asyncio.Event()
    release = asyncio.Event()
    finished = asyncio.Event()

    class DeterministicClock:
        _perf_calls = 0

        def perf_counter(self) -> float:
            value = 100.0 if self._perf_calls == 0 else 100.02
            self._perf_calls += 1
            return value

        def monotonic(self) -> float:
            return 100.02

    async def returned_phase() -> dict[str, Any]:
        try:
            await returned_future
        except asyncio.CancelledError:
            cancellation_observed.set()
            await release.wait()
            raise
        finally:
            finished.set()
        return {"success": True, "value": "late"}

    running_future = loop.create_task(returned_phase())

    def late_future_write(value: str) -> asyncio.Task[dict[str, Any]]:
        assert value == "late"
        return running_future

    monkeypatch.setattr(server_module, "time", DeterministicClock())
    _register_mutation(server, "late_future_write", late_future_write)

    try:
        result = await server.call_tool_async(
            "late_future_write",
            {"value": "late"},
            context,
            invocation_id="late-future",
        )

        _assert_uncertain_mutation(result)
        await asyncio.wait_for(cancellation_observed.wait(), timeout=1.0)
        assert coordinator.snapshot()["ordinary_admitted"] == 1
        assert finished.is_set() is False

        release.set()
        await asyncio.wait_for(finished.wait(), timeout=1.0)
        deadline = time.monotonic() + 1.0
        while coordinator.snapshot()["ordinary_admitted"] != 0 and time.monotonic() < deadline:
            await asyncio.sleep(0)
        assert coordinator.snapshot()["ordinary_admitted"] == 0
    finally:
        release.set()
        if not returned_future.done():
            returned_future.cancel()
        if not running_future.done():
            running_future.cancel()
        await asyncio.gather(returned_future, running_future, return_exceptions=True)
        session.close()
        coordinator.shutdown()


@pytest.mark.parametrize(
    ("case_name", "tool_name", "source_module", "expected_permit"),
    [
        (
            "pure_async_mutation",
            "gc_async_write",
            "tests.tool_timeout_runtime",
            "ordinary_admitted",
        ),
        ("pure_async_read", "calculate", "voice_agent.tools.server", "ordinary_admitted"),
        (
            "pure_async_local_control",
            "end_call",
            "voice_agent.tools.crm_call_management",
            "control_admitted",
        ),
        (
            "sync_returned_awaitable_mutation",
            "gc_returned_write",
            "tests.tool_timeout_runtime",
            "ordinary_admitted",
        ),
        (
            "async_returned_awaitable_mutation",
            "gc_async_returned_write",
            "tests.tool_timeout_runtime",
            "ordinary_admitted",
        ),
    ],
)
@pytest.mark.asyncio
async def test_unfinished_work_keeps_weakly_referenced_session_until_actual_completion(
    monkeypatch: pytest.MonkeyPatch,
    case_name: str,
    tool_name: str,
    source_module: str,
    expected_permit: str,
) -> None:
    async def start_and_drop_owner_refs() -> tuple[dict[str, Any], Any]:
        monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", f"calculate,end_call,{tool_name}")
        execution = _execution_module()
        coordinator = execution.ToolWorkCoordinator(
            ordinary_admission_limit=1,
            ordinary_max_workers=1,
            local_control_admission_limit=1,
        )
        base_context = ToolRuntimeContext(allowlist=frozenset({"calculate", "end_call", tool_name}))
        session = execution.ToolExecutionSession.from_runtime_context(
            base_context,
            coordinator=coordinator,
        )
        context = replace(base_context, execution_session=session)
        server = _server_without_autoload(monkeypatch, context=context, coordinator=coordinator)
        release = asyncio.Event()
        finished = asyncio.Event()
        entered = asyncio.Event()
        cancellation_observed = asyncio.Event()
        running_task: asyncio.Task[dict[str, Any]] | None = None

        async def held_phase(value: str = "held") -> dict[str, Any]:
            entered.set()
            try:
                await release.wait()
            except asyncio.CancelledError:
                cancellation_observed.set()
                await release.wait()
                raise
            finally:
                finished.set()
            return {"success": True, "value": value}

        async def pure_async_handler(value: str = "held", **_: Any) -> dict[str, Any]:
            return await held_phase(value)

        def returned_awaitable_handler(value: str = "held", **_: Any):
            return held_phase(value)

        async def async_returned_awaitable_handler(value: str = "held", **_: Any):
            nonlocal running_task
            running_task = asyncio.create_task(held_phase(value))
            return running_task

        if case_name == "pure_async_read":
            server.tools["calculate"]["handler"] = pure_async_handler
        elif case_name == "pure_async_local_control":
            server.register_tool(
                name=tool_name,
                description=tool_name,
                parameters={"value": {"type": "string"}},
                handler=pure_async_handler,
                source_module=source_module,
            )
        elif case_name == "sync_returned_awaitable_mutation":
            _register_mutation(server, tool_name, returned_awaitable_handler)
        elif case_name == "async_returned_awaitable_mutation":
            _register_mutation(server, tool_name, async_returned_awaitable_handler)
        else:
            _register_mutation(server, tool_name, pure_async_handler)

        refs: dict[str, Any] = {
            "session": weakref.ref(session),
            "server": weakref.ref(server),
            "release": weakref.ref(release),
            "finished": weakref.ref(finished),
            "cancellation_observed": weakref.ref(cancellation_observed),
        }
        arguments = (
            {"operation": "add", "a": 1, "b": 2}
            if tool_name == "calculate"
            else {"value": "held"}
        )
        caller = asyncio.create_task(
            server.call_tool_async(
                tool_name,
                arguments,
                context,
                invocation_id=f"gc-{case_name}",
            )
        )
        await asyncio.wait_for(entered.wait(), timeout=1.0)
        if case_name == "async_returned_awaitable_mutation":
            while running_task is None:
                await asyncio.sleep(0)
        assert coordinator.snapshot()[expected_permit] == 1
        caller.cancel()
        with pytest.raises(asyncio.CancelledError):
            await caller

        if running_task is not None:
            refs["work"] = weakref.ref(running_task)
        elif session.snapshot().pending_mutations:
            attempt = next(iter(session._attempts.values()))
            if attempt.task is not None:
                refs["work"] = weakref.ref(attempt.task)
            elif attempt.future is not None:
                refs["work"] = weakref.ref(attempt.future)
        refs["cached_mutations"] = session.snapshot().cached_mutations
        refs["pending_mutations"] = session.snapshot().pending_mutations
        return refs, coordinator

    refs, coordinator = await start_and_drop_owner_refs()
    try:
        await _force_gc()

        release_ref = refs["release"]()
        finished_ref = refs["finished"]()
        cancellation_ref = refs["cancellation_observed"]()
        session_ref = refs["session"]()
        assert session_ref is not None
        assert refs["server"]() is not None
        assert release_ref is not None
        assert finished_ref is not None
        assert cancellation_ref is not None
        assert cancellation_ref.is_set() is True
        if "work" in refs:
            assert refs["work"]() is not None
        if refs["cached_mutations"]:
            assert refs["pending_mutations"] == 1
            assert session_ref.snapshot().pending_mutations == 1
        assert coordinator.snapshot()[expected_permit] == 1

        release_ref.set()
        await asyncio.wait_for(finished_ref.wait(), timeout=1.0)
        del release_ref
        del finished_ref
        del cancellation_ref
        del session_ref

        deadline = time.monotonic() + 1.0
        while coordinator.snapshot()[expected_permit] != 0 and time.monotonic() < deadline:
            await asyncio.sleep(0)
        assert coordinator.snapshot()[expected_permit] == 0

        await _force_gc()
        assert refs["session"]() is None
        assert refs["server"]() is None
        assert refs["release"]() is None
        assert refs["finished"]() is None
        assert refs["cancellation_observed"]() is None
        if "work" in refs:
            assert refs["work"]() is None
    finally:
        release_ref = refs["release"]()
        if release_ref is not None:
            release_ref.set()
        finished_ref = refs["finished"]()
        if finished_ref is not None:
            with suppress(asyncio.TimeoutError):
                await asyncio.wait_for(finished_ref.wait(), timeout=0.2)
        deadline = time.monotonic() + 0.5
        while coordinator.snapshot()[expected_permit] != 0 and time.monotonic() < deadline:
            await asyncio.sleep(0)
        coordinator.shutdown()


@pytest.mark.asyncio
async def test_pure_async_saturation_denies_mutation_before_entry_and_allows_control(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", "calculate,async_write,end_call")
    execution = _execution_module()
    coordinator = execution.ToolWorkCoordinator(
        ordinary_admission_limit=1,
        ordinary_max_workers=1,
        local_control_admission_limit=1,
    )
    base_context = ToolRuntimeContext(
        allowlist=frozenset({"calculate", "async_write", "end_call"}),
    )
    read_session = execution.ToolExecutionSession.from_runtime_context(
        base_context,
        coordinator=coordinator,
    )
    write_session = execution.ToolExecutionSession.from_runtime_context(
        base_context,
        coordinator=coordinator,
    )
    read_context = replace(base_context, execution_session=read_session)
    write_context = replace(base_context, execution_session=write_session)
    server = _server_without_autoload(monkeypatch, context=read_context, coordinator=coordinator)
    read_entered = asyncio.Event()
    release_read = asyncio.Event()
    write_entered = asyncio.Event()

    async def held_calculate(**_: Any) -> dict[str, Any]:
        read_entered.set()
        await release_read.wait()
        return {"success": True, "value": "read"}

    async def async_write(value: str) -> dict[str, Any]:
        write_entered.set()
        return {"success": True, "value": value}

    async def end_call(value: str = "done") -> dict[str, Any]:
        return {"success": True, "status": "ending_call", "value": value}

    server.tools["calculate"]["handler"] = held_calculate
    _register_mutation(server, "async_write", async_write)
    server.register_tool(
        name="end_call",
        description="control",
        parameters={"value": {"type": "string"}},
        handler=end_call,
        source_module="voice_agent.tools.crm_call_management",
    )

    read_task = asyncio.create_task(
        server.call_tool_async(
            "calculate",
            {"operation": "add", "a": 1, "b": 2},
            read_context,
            invocation_id="async-read-held",
        )
    )
    try:
        await asyncio.wait_for(read_entered.wait(), timeout=1.0)
        mutation = await server.call_tool_async(
            "async_write",
            {"value": "denied"},
            write_context,
            invocation_id="async-write-denied",
        )
        control = await server.call_tool_async(
            "end_call",
            {"value": "hangup"},
            write_context,
            invocation_id="control-allowed",
        )

        assert mutation == {
            "success": False,
            "error": "tool_execution_capacity_exceeded",
            "operation_status": "failed",
            "effect_status": "not_started",
            "uncertain": False,
            "retryable": False,
        }
        assert write_entered.is_set() is False
        assert control["success"] is True
        assert control["result"]["status"] == "ending_call"
        assert coordinator.snapshot()["ordinary_admitted"] == 1
        assert coordinator.snapshot()["control_admitted"] == 0
    finally:
        release_read.set()
        await asyncio.wait_for(read_task, timeout=1.0)
        read_session.close()
        write_session.close()
        coordinator.shutdown()


@pytest.mark.asyncio
async def test_async_call_tool_releases_admission_when_queued_sync_mutation_is_cancelled_by_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", "first_write,second_write")
    execution = _execution_module()
    coordinator = execution.ToolWorkCoordinator(
        ordinary_admission_limit=2,
        ordinary_max_workers=1,
        local_control_admission_limit=1,
    )
    base_context = ToolRuntimeContext(allowlist=frozenset({"first_write", "second_write"}))
    first_session = execution.ToolExecutionSession.from_runtime_context(
        base_context,
        coordinator=coordinator,
    )
    second_session = execution.ToolExecutionSession.from_runtime_context(
        base_context,
        coordinator=coordinator,
    )
    first_context = replace(base_context, execution_session=first_session)
    second_context = replace(base_context, execution_session=second_session)
    server = _server_without_autoload(monkeypatch, context=first_context, coordinator=coordinator)
    first_entered = threading.Event()
    release_first = threading.Event()
    second_entered = threading.Event()

    def first_write(value: str) -> dict[str, Any]:
        assert value == "first"
        first_entered.set()
        release_first.wait(timeout=2.0)
        return {"success": True, "value": value}

    def second_write(value: str) -> dict[str, Any]:
        second_entered.set()
        return {"success": True, "value": value}

    _register_mutation(server, "first_write", first_write)
    _register_mutation(server, "second_write", second_write)
    first_task = asyncio.create_task(
        server.call_tool_async(
            "first_write",
            {"value": "first"},
            first_context,
            invocation_id="queued-first",
        )
    )
    second_task: asyncio.Task[dict[str, Any]] | None = None

    try:
        await asyncio.to_thread(_wait_for_thread_event, first_entered)
        second_task = asyncio.create_task(
            server.call_tool_async(
                "second_write",
                {"value": "second"},
                second_context,
                invocation_id="queued-second",
            )
        )
        deadline = time.monotonic() + 1.0
        while coordinator.snapshot()["ordinary_admitted"] != 2 and time.monotonic() < deadline:
            await asyncio.sleep(0)
        assert coordinator.snapshot()["ordinary_admitted"] == 2
        assert second_entered.is_set() is False

        second_session.close()

        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(second_task, timeout=1.0)
        assert second_entered.is_set() is False

        release_first.set()
        first_result = await asyncio.wait_for(first_task, timeout=1.0)
        assert first_result["success"] is True

        deadline = time.monotonic() + 1.0
        while coordinator.snapshot()["ordinary_admitted"] != 0 and time.monotonic() < deadline:
            await asyncio.sleep(0)
        assert coordinator.snapshot()["ordinary_admitted"] == 0
        assert second_session.snapshot().pending_mutations == 0
    finally:
        release_first.set()
        if second_task is not None and not second_task.done():
            second_task.cancel()
            with suppress(asyncio.CancelledError, TimeoutError):
                await asyncio.wait_for(second_task, timeout=0.2)
        if not first_task.done():
            first_task.cancel()
            with suppress(asyncio.CancelledError, TimeoutError):
                await asyncio.wait_for(first_task, timeout=0.2)
        first_session.close()
        second_session.close()
        coordinator.shutdown()


@pytest.mark.asyncio
async def test_async_call_tool_releases_admission_when_attached_task_is_cancelled_before_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", "async_write")
    context, session, coordinator = _session_context(allowlist=["async_write"])
    server = _server_without_autoload(monkeypatch, context=context, coordinator=coordinator)
    execution = _execution_module()
    original_attach_task = execution.ToolExecutionSession.attach_task
    entered = asyncio.Event()

    def cancel_at_attach(self: Any, record: Any, task: asyncio.Task[Any]) -> None:
        original_attach_task(self, record, task)
        task.cancel()

    async def async_write(value: str) -> dict[str, Any]:
        entered.set()
        return {"success": True, "value": value}

    monkeypatch.setattr(execution.ToolExecutionSession, "attach_task", cancel_at_attach)
    _register_mutation(server, "async_write", async_write)

    try:
        task = asyncio.create_task(
            server.call_tool_async(
                "async_write",
                {"value": "cancel-before-entry"},
                context,
                invocation_id="attach-cancel",
            )
        )

        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(task, timeout=1.0)
        assert entered.is_set() is False
        deadline = time.monotonic() + 1.0
        while coordinator.snapshot()["ordinary_admitted"] != 0 and time.monotonic() < deadline:
            await asyncio.sleep(0)
        assert coordinator.snapshot()["ordinary_admitted"] == 0
        assert session.snapshot().pending_mutations == 0
    finally:
        session.close()
        coordinator.shutdown()


@pytest.mark.asyncio
async def test_observe_returned_completed_future_on_closed_loop_releases_admission_without_leak(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", "closed_future_write")
    context, session, coordinator = _session_context(allowlist=["closed_future_write"])
    server = _server_without_autoload(monkeypatch, context=context, coordinator=coordinator)
    execution = _execution_module()
    _register_mutation(
        server,
        "closed_future_write",
        lambda value: {"success": True, "value": value},
    )
    metadata = server.tools["closed_future_write"]["metadata"]
    action, record, cached = session.reserve_mutation(
        metadata=metadata,
        invocation_id="closed-future",
        arguments={"value": "done"},
    )
    assert action == "reserved"
    assert record is not None
    assert cached is None
    session.mark_started(record)
    admission = coordinator.try_admit(execution.ToolEffectClass.MUTATION_OR_UNKNOWN)
    assert admission is not None
    future_loop = asyncio.new_event_loop()
    returned_future = future_loop.create_future()
    returned_future.set_result({"success": True, "value": "done"})
    future_loop.close()
    future_id = id(returned_future)
    error: RuntimeError | None = None

    try:
        try:
            server._observe_returned_future(
                returned_future,
                record,
                session,
                metadata,
                execution.ToolEffectClass.MUTATION_OR_UNKNOWN,
                coordinator,
                admission,
            )
        except RuntimeError as exc:
            error = exc

        assert error is None
        assert coordinator.snapshot()["ordinary_admitted"] == 0
        assert session.snapshot().pending_mutations == 0
        assert future_id not in execution.ToolWorkCoordinator._ROOTED_WORK
    finally:
        if coordinator.snapshot()["ordinary_admitted"] != 0:
            coordinator.release(admission)
        del returned_future
        await _force_gc()
        session.close()
        coordinator.shutdown()


@pytest.mark.asyncio
async def test_retain_until_done_handles_completion_loop_close_registration_race(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", "calculate")
    execution = _execution_module()
    coordinator = execution.ToolWorkCoordinator()
    future_loop = asyncio.new_event_loop()
    callback_registration_entered = threading.Event()
    callback_registration_released = threading.Event()

    class RacingFuture(asyncio.Future[Any]):
        def add_done_callback(self, fn: Any, *, context: Any = None) -> None:
            callback_registration_entered.set()
            if not self.done():
                self.set_result({"success": True})
            future_loop.close()
            callback_registration_released.set()
            super().add_done_callback(fn, context=context)

    future = RacingFuture(loop=future_loop)
    future_id = id(future)
    owner = object()
    error: RuntimeError | None = None

    try:
        assert future.done() is False
        try:
            coordinator.retain_until_done(future, owner)
        except RuntimeError as exc:
            error = exc

        assert callback_registration_entered.is_set() is True
        assert callback_registration_released.is_set() is True
        assert error is None
        assert future_id not in execution.ToolWorkCoordinator._ROOTED_WORK
    finally:
        with suppress(Exception):
            if not future_loop.is_closed():
                future_loop.close()
        with execution.ToolWorkCoordinator._ROOTED_WORK_LOCK:
            execution.ToolWorkCoordinator._ROOTED_WORK.pop(future_id, None)
        del future
        await _force_gc()
        coordinator.shutdown()


@pytest.mark.asyncio
async def test_reject_sync_returned_future_releases_when_completion_closes_loop_during_retain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", "retain_close_write")
    context, session, coordinator = _session_context(allowlist=["retain_close_write"])
    server = _server_without_autoload(monkeypatch, context=context, coordinator=coordinator)
    execution = _execution_module()
    _register_mutation(
        server,
        "retain_close_write",
        lambda value: {"success": True, "value": value},
    )
    metadata = server.tools["retain_close_write"]["metadata"]
    action, record, cached = session.reserve_mutation(
        metadata=metadata,
        invocation_id="retain-close",
        arguments={"value": "done"},
    )
    assert action == "reserved"
    assert record is not None
    assert cached is None
    session.mark_started(record)
    admission = coordinator.try_admit(execution.ToolEffectClass.MUTATION_OR_UNKNOWN)
    assert admission is not None
    future_loop = asyncio.new_event_loop()
    callback_registration_entered = threading.Event()

    class RacingFuture(asyncio.Future[Any]):
        def add_done_callback(self, fn: Any, *, context: Any = None) -> None:
            callback_registration_entered.set()
            if not self.done():
                self.set_result({"success": True, "value": "done"})
            future_loop.close()
            super().add_done_callback(fn, context=context)

    returned_future = RacingFuture(loop=future_loop)
    future_id = id(returned_future)
    error: RuntimeError | None = None

    try:
        assert returned_future.done() is False
        try:
            server._reject_sync_returned_future(
                returned_future,
                coordinator,
                admission,
                context,
                session,
                record,
            )
        except RuntimeError as exc:
            error = exc

        assert callback_registration_entered.is_set() is True
        assert error is None
        assert returned_future.done() is True
        assert coordinator.snapshot()["ordinary_admitted"] == 0
        assert session.snapshot().pending_mutations == 0
        assert future_id not in execution.ToolWorkCoordinator._ROOTED_WORK
    finally:
        if coordinator.snapshot()["ordinary_admitted"] != 0:
            coordinator.release(admission)
        with execution.ToolWorkCoordinator._ROOTED_WORK_LOCK:
            execution.ToolWorkCoordinator._ROOTED_WORK.pop(future_id, None)
        with suppress(Exception):
            if not future_loop.is_closed():
                future_loop.close()
        del returned_future
        await _force_gc()
        session.close()
        coordinator.shutdown()


@pytest.mark.asyncio
async def test_reject_sync_returned_future_releases_when_loop_closes_during_queue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", "queue_close_write")
    context, session, coordinator = _session_context(allowlist=["queue_close_write"])
    server = _server_without_autoload(monkeypatch, context=context, coordinator=coordinator)
    execution = _execution_module()
    _register_mutation(
        server,
        "queue_close_write",
        lambda value: {"success": True, "value": value},
    )
    metadata = server.tools["queue_close_write"]["metadata"]
    action, record, cached = session.reserve_mutation(
        metadata=metadata,
        invocation_id="queue-close",
        arguments={"value": "done"},
    )
    assert action == "reserved"
    assert record is not None
    assert cached is None
    session.mark_started(record)
    admission = coordinator.try_admit(execution.ToolEffectClass.MUTATION_OR_UNKNOWN)
    assert admission is not None
    future_loop = asyncio.new_event_loop()
    returned_future = future_loop.create_future()
    future_id = id(returned_future)
    future_holder: list[asyncio.Future[dict[str, Any]] | None] = [returned_future]
    original_call_soon_threadsafe = future_loop.call_soon_threadsafe
    error: RuntimeError | None = None

    def close_during_queue(callback: Any, *args: Any) -> Any:
        assert future_holder[0] is not None
        future_holder[0].set_result({"success": True, "value": "done"})
        future_loop.close()
        raise RuntimeError("Event loop is closed")

    monkeypatch.setattr(future_loop, "call_soon_threadsafe", close_during_queue)

    try:
        try:
            server._reject_sync_returned_future(
                returned_future,
                coordinator,
                admission,
                context,
                session,
                record,
            )
        except RuntimeError as exc:
            error = exc

        assert error is None
        assert returned_future.done() is True
        assert coordinator.snapshot()["ordinary_admitted"] == 0
        assert session.snapshot().pending_mutations == 0
        assert future_id not in execution.ToolWorkCoordinator._ROOTED_WORK
    finally:
        monkeypatch.setattr(future_loop, "call_soon_threadsafe", original_call_soon_threadsafe)
        if coordinator.snapshot()["ordinary_admitted"] != 0:
            coordinator.release(admission)
        with execution.ToolWorkCoordinator._ROOTED_WORK_LOCK:
            execution.ToolWorkCoordinator._ROOTED_WORK.pop(future_id, None)
        if not returned_future.done():
            returned_future.cancel()
        future_holder[0] = None
        del returned_future
        await _force_gc()
        with suppress(Exception):
            if not future_loop.is_closed():
                future_loop.close()
        session.close()
        coordinator.shutdown()


@pytest.mark.parametrize("outcome", ["success", "exception", "malformed"])
@pytest.mark.asyncio
async def test_async_call_tool_releases_completed_task_when_cancelled_after_entry(
    monkeypatch: pytest.MonkeyPatch,
    outcome: str,
) -> None:
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", "async_after_entry_write")
    context, session, coordinator = _session_context(allowlist=["async_after_entry_write"])
    server = _server_without_autoload(monkeypatch, context=context, coordinator=coordinator)
    execution = _execution_module()
    original_attach_task = execution.ToolExecutionSession.attach_task
    entered = asyncio.Event()
    caller_task: asyncio.Task[dict[str, Any]] | None = None
    attached_task: asyncio.Task[Any] | None = None

    def cancel_caller_after_terminal_task(
        self: Any,
        record: Any,
        task: asyncio.Task[Any],
    ) -> None:
        nonlocal attached_task
        original_attach_task(self, record, task)
        attached_task = task

        def cancel_caller(_done_task: asyncio.Task[Any]) -> None:
            assert caller_task is not None
            caller_task.cancel()

        task.add_done_callback(cancel_caller)

    async def async_after_entry_write(value: str) -> dict[str, Any]:
        entered.set()
        if outcome == "exception":
            raise RuntimeError("after entry boom")
        if outcome == "malformed":
            return {"success": True, "value": threading.Lock()}
        return {"success": True, "value": value}

    monkeypatch.setattr(
        execution.ToolExecutionSession,
        "attach_task",
        cancel_caller_after_terminal_task,
    )
    _register_mutation(server, "async_after_entry_write", async_after_entry_write)

    try:
        caller_task = asyncio.create_task(
            server.call_tool_async(
                "async_after_entry_write",
                {"value": outcome},
                context,
                invocation_id=f"async-after-entry-{outcome}",
            )
        )

        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(caller_task, timeout=1.0)

        assert entered.is_set() is True
        assert attached_task is not None
        assert attached_task.done() is True
        with suppress(asyncio.CancelledError, Exception):
            attached_task.result()
        assert coordinator.snapshot()["ordinary_admitted"] == 0
        assert session.snapshot().pending_mutations == 0
        assert session.snapshot().mutation_fenced is True
        stored = session.get_result(
            f"async-after-entry-{outcome}",
            "tests.tool_timeout_runtime",
            "async_after_entry_write",
        )
        assert stored is not None
        _assert_uncertain_mutation(stored)
        assert id(attached_task) not in execution.ToolWorkCoordinator._ROOTED_WORK
    finally:
        session.close()
        coordinator.shutdown()


@pytest.mark.parametrize("outcome", ["success", "exception", "malformed"])
@pytest.mark.asyncio
async def test_async_call_tool_releases_completed_sync_future_when_cancelled_after_entry(
    monkeypatch: pytest.MonkeyPatch,
    outcome: str,
) -> None:
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", "sync_after_entry_write")
    context, session, coordinator = _session_context(allowlist=["sync_after_entry_write"])
    server = _server_without_autoload(monkeypatch, context=context, coordinator=coordinator)
    execution = _execution_module()
    original_attach_future = execution.ToolExecutionSession.attach_future
    server_module = importlib.import_module("voice_agent.tools.server")
    original_wrap_future = server_module.asyncio.wrap_future
    loop = asyncio.get_running_loop()
    original_exception_handler = loop.get_exception_handler()
    loop_diagnostics: list[dict[str, Any]] = []
    entered = threading.Event()
    release_handler = threading.Event()
    caller_task: asyncio.Task[dict[str, Any]] | None = None
    attached_future: Any | None = None
    wrapped_future: asyncio.Future[Any] | None = None

    def capture_loop_diagnostic(_loop: asyncio.AbstractEventLoop, context: dict[str, Any]) -> None:
        loop_diagnostics.append(context)

    def capture_wrapped_future(future: Any, *args: Any, **kwargs: Any) -> asyncio.Future[Any]:
        nonlocal wrapped_future
        wrapped = original_wrap_future(future, *args, **kwargs)
        if future is attached_future:
            wrapped_future = wrapped
        return wrapped

    def cancel_caller_after_terminal_future(self: Any, record: Any, future: Any) -> None:
        nonlocal attached_future
        original_attach_future(self, record, future)
        attached_future = future

        def cancel_caller(_done_future: Any) -> None:
            assert caller_task is not None
            loop.call_soon_threadsafe(caller_task.cancel)

        future.add_done_callback(cancel_caller)
        release_handler.set()

    def sync_after_entry_write(value: str) -> dict[str, Any]:
        entered.set()
        _wait_for_thread_event(release_handler)
        if outcome == "exception":
            raise RuntimeError("after entry boom")
        if outcome == "malformed":
            return {"success": True, "value": threading.Lock()}
        return {"success": True, "value": value}

    monkeypatch.setattr(
        execution.ToolExecutionSession,
        "attach_future",
        cancel_caller_after_terminal_future,
    )
    monkeypatch.setattr(server_module.asyncio, "wrap_future", capture_wrapped_future)
    _register_mutation(server, "sync_after_entry_write", sync_after_entry_write)
    loop.set_exception_handler(capture_loop_diagnostic)

    try:
        caller_task = asyncio.create_task(
            server.call_tool_async(
                "sync_after_entry_write",
                {"value": outcome},
                context,
                invocation_id=f"sync-after-entry-{outcome}",
            )
        )

        await asyncio.to_thread(_wait_for_thread_event, entered)
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(caller_task, timeout=1.0)

        assert attached_future is not None
        assert attached_future.done() is True
        with suppress(Exception):
            attached_future.result()
        assert wrapped_future is not None
        deadline = time.monotonic() + 1.0
        while not wrapped_future.done() and time.monotonic() < deadline:
            await asyncio.sleep(0)
        assert wrapped_future.done() is True
        await asyncio.sleep(0)
        if outcome == "exception":
            assert getattr(wrapped_future, "_log_traceback", False) is False
        unretrieved_future_errors = [
            diagnostic
            for diagnostic in loop_diagnostics
            if diagnostic.get("message") == "Future exception was never retrieved"
        ]
        assert unretrieved_future_errors == []
        assert coordinator.snapshot()["ordinary_admitted"] == 0
        assert session.snapshot().pending_mutations == 0
        assert session.snapshot().mutation_fenced is True
        stored = session.get_result(
            f"sync-after-entry-{outcome}",
            "tests.tool_timeout_runtime",
            "sync_after_entry_write",
        )
        assert stored is not None
        _assert_uncertain_mutation(stored)
        assert id(attached_future) not in execution.ToolWorkCoordinator._ROOTED_WORK
    finally:
        loop.set_exception_handler(original_exception_handler)
        release_handler.set()
        session.close()
        coordinator.shutdown()


@pytest.mark.asyncio
async def test_sync_call_tool_does_not_mark_queued_close_before_entry_as_uncertain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", "first_sync_write,queued_sync_write")
    execution = _execution_module()
    coordinator = execution.ToolWorkCoordinator(
        ordinary_admission_limit=2,
        ordinary_max_workers=1,
        local_control_admission_limit=1,
    )
    base_context = ToolRuntimeContext(
        allowlist=frozenset({"first_sync_write", "queued_sync_write"}),
    )
    first_session = execution.ToolExecutionSession.from_runtime_context(
        base_context,
        coordinator=coordinator,
    )
    second_session = execution.ToolExecutionSession.from_runtime_context(
        base_context,
        coordinator=coordinator,
    )
    first_context = replace(base_context, execution_session=first_session)
    second_context = replace(base_context, execution_session=second_session)
    server = _server_without_autoload(monkeypatch, context=first_context, coordinator=coordinator)
    first_entered = threading.Event()
    release_first = threading.Event()
    queued_entered = threading.Event()

    def first_sync_write(value: str) -> dict[str, Any]:
        assert value == "first"
        first_entered.set()
        _wait_for_thread_event(release_first, timeout=2.0)
        return {"success": True, "value": value}

    def queued_sync_write(value: str) -> dict[str, Any]:
        queued_entered.set()
        return {"success": True, "value": value}

    _register_mutation(server, "first_sync_write", first_sync_write)
    _register_mutation(server, "queued_sync_write", queued_sync_write)
    first_call = asyncio.create_task(
        asyncio.to_thread(
            server.call_tool,
            "first_sync_write",
            {"value": "first"},
            first_context,
            invocation_id="first-sync-close",
        )
    )
    queued_call: asyncio.Task[dict[str, Any]] | None = None

    try:
        await asyncio.to_thread(_wait_for_thread_event, first_entered)
        queued_call = asyncio.create_task(
            asyncio.to_thread(
                server.call_tool,
                "queued_sync_write",
                {"value": "queued"},
                second_context,
                invocation_id="queued-sync-close",
            )
        )
        deadline = time.monotonic() + 1.0
        while coordinator.snapshot()["ordinary_admitted"] != 2 and time.monotonic() < deadline:
            await asyncio.sleep(0)
        assert coordinator.snapshot()["ordinary_admitted"] == 2
        assert queued_entered.is_set() is False

        second_session.close()
        queued_result = await asyncio.wait_for(queued_call, timeout=1.0)

        assert queued_entered.is_set() is False
        assert queued_result["success"] is False
        assert queued_result.get("error") != "tool_execution_uncertain"
        assert queued_result.get("uncertain") is not True
        if "effect_status" in queued_result:
            assert queued_result["effect_status"] == "not_started"
        assert second_session.snapshot().closed is True
        assert second_session.snapshot().mutation_fenced is False
        assert second_session.snapshot().pending_mutations == 0
        assert (
            second_session.get_result(
                "queued-sync-close",
                "tests.tool_timeout_runtime",
                "queued_sync_write",
            )
            is None
        )

        release_first.set()
        first_result = await asyncio.wait_for(first_call, timeout=1.0)
        assert first_result["success"] is True
        deadline = time.monotonic() + 1.0
        while coordinator.snapshot()["ordinary_admitted"] != 0 and time.monotonic() < deadline:
            await asyncio.sleep(0)
        assert coordinator.snapshot()["ordinary_admitted"] == 0
    finally:
        release_first.set()
        if queued_call is not None and not queued_call.done():
            queued_call.cancel()
            with suppress(asyncio.CancelledError, TimeoutError):
                await asyncio.wait_for(queued_call, timeout=0.2)
        if not first_call.done():
            first_call.cancel()
            with suppress(asyncio.CancelledError, TimeoutError):
                await asyncio.wait_for(first_call, timeout=0.2)
        first_session.close()
        second_session.close()
        coordinator.shutdown()


@pytest.mark.asyncio
async def test_sync_call_tool_marks_running_mutation_uncertain_when_timeout_hits_before_started(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", "sync_acquire_gap_write")
    monkeypatch.setenv("VOICE_AGENT_TOOL_TIMEOUT_SECONDS", "0.02")
    context, session, coordinator = _session_context(allowlist=["sync_acquire_gap_write"])
    server = _server_without_autoload(monkeypatch, context=context, coordinator=coordinator)
    execution = _execution_module()
    original_mark_started = execution.ToolExecutionSession.mark_started
    acquired_before_started = threading.Event()
    release_started = threading.Event()
    handler_entered = threading.Event()
    handler_finished = threading.Event()
    effects: list[str] = []

    def hold_before_started(self: Any, record: Any) -> None:
        if record.tool_name == "sync_acquire_gap_write":
            acquired_before_started.set()
            _wait_for_thread_event(release_started, timeout=2.0)
        original_mark_started(self, record)

    def sync_acquire_gap_write(value: str) -> dict[str, Any]:
        handler_entered.set()
        effects.append(value)
        handler_finished.set()
        return {"success": True, "value": value}

    monkeypatch.setattr(execution.ToolExecutionSession, "mark_started", hold_before_started)
    _register_mutation(server, "sync_acquire_gap_write", sync_acquire_gap_write)
    call_task = asyncio.create_task(
        asyncio.to_thread(
            server.call_tool,
            "sync_acquire_gap_write",
            {"value": "first"},
            context,
            invocation_id="sync-acquire-gap",
        )
    )

    try:
        await asyncio.to_thread(_wait_for_thread_event, acquired_before_started)
        result = await asyncio.wait_for(call_task, timeout=1.0)

        _assert_uncertain_mutation(result)
        assert handler_entered.is_set() is False
        assert coordinator.snapshot()["ordinary_admitted"] == 1
        assert session.snapshot().pending_mutations == 1

        replay = server.call_tool(
            "sync_acquire_gap_write",
            {"value": "first"},
            context,
            invocation_id="sync-acquire-gap",
        )
        _assert_uncertain_mutation(replay)
        fenced = server.call_tool(
            "sync_acquire_gap_write",
            {"value": "second"},
            context,
            invocation_id="sync-acquire-gap-new",
        )
        assert fenced["error"] == "tool_execution_reconciliation_required"
        assert effects == []

        release_started.set()
        await asyncio.to_thread(_wait_for_thread_event, handler_finished)
        deadline = time.monotonic() + 1.0
        while coordinator.snapshot()["ordinary_admitted"] != 0 and time.monotonic() < deadline:
            await asyncio.sleep(0)
        assert coordinator.snapshot()["ordinary_admitted"] == 0
        assert session.snapshot().pending_mutations == 0
        assert effects == ["first"]
        replay_after_completion = server.call_tool(
            "sync_acquire_gap_write",
            {"value": "first"},
            context,
            invocation_id="sync-acquire-gap",
        )
        assert replay_after_completion == replay
        fenced_after_completion = server.call_tool(
            "sync_acquire_gap_write",
            {"value": "second"},
            context,
            invocation_id="sync-acquire-gap-late-new",
        )
        assert fenced_after_completion["error"] == "tool_execution_reconciliation_required"
        assert effects == ["first"]
    finally:
        release_started.set()
        if not call_task.done():
            call_task.cancel()
            with suppress(asyncio.CancelledError, TimeoutError):
                await asyncio.wait_for(call_task, timeout=0.2)
        session.close()
        coordinator.shutdown()


@pytest.mark.asyncio
async def test_async_call_tool_marks_running_sync_mutation_uncertain_on_prestarted_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", "async_acquire_gap_write")
    monkeypatch.setenv("VOICE_AGENT_TOOL_TIMEOUT_SECONDS", "0.02")
    context, session, coordinator = _session_context(allowlist=["async_acquire_gap_write"])
    server = _server_without_autoload(monkeypatch, context=context, coordinator=coordinator)
    execution = _execution_module()
    original_mark_started = execution.ToolExecutionSession.mark_started
    acquired_before_started = threading.Event()
    release_started = threading.Event()
    handler_entered = threading.Event()
    handler_finished = threading.Event()
    effects: list[str] = []

    def hold_before_started(self: Any, record: Any) -> None:
        if record.tool_name == "async_acquire_gap_write":
            acquired_before_started.set()
            _wait_for_thread_event(release_started, timeout=2.0)
        original_mark_started(self, record)

    def async_acquire_gap_write(value: str) -> dict[str, Any]:
        handler_entered.set()
        effects.append(value)
        handler_finished.set()
        return {"success": True, "value": value}

    monkeypatch.setattr(execution.ToolExecutionSession, "mark_started", hold_before_started)
    _register_mutation(server, "async_acquire_gap_write", async_acquire_gap_write)
    call_task = asyncio.create_task(
        server.call_tool_async(
            "async_acquire_gap_write",
            {"value": "first"},
            context,
            invocation_id="async-acquire-gap",
        )
    )

    try:
        await asyncio.to_thread(_wait_for_thread_event, acquired_before_started)
        result = await asyncio.wait_for(call_task, timeout=1.0)

        _assert_uncertain_mutation(result)
        assert handler_entered.is_set() is False
        assert coordinator.snapshot()["ordinary_admitted"] == 1
        assert session.snapshot().pending_mutations == 1

        replay = await server.call_tool_async(
            "async_acquire_gap_write",
            {"value": "first"},
            context,
            invocation_id="async-acquire-gap",
        )
        _assert_uncertain_mutation(replay)
        fenced = await server.call_tool_async(
            "async_acquire_gap_write",
            {"value": "second"},
            context,
            invocation_id="async-acquire-gap-new",
        )
        assert fenced["error"] == "tool_execution_reconciliation_required"
        assert effects == []

        release_started.set()
        await asyncio.to_thread(_wait_for_thread_event, handler_finished)
        deadline = time.monotonic() + 1.0
        while coordinator.snapshot()["ordinary_admitted"] != 0 and time.monotonic() < deadline:
            await asyncio.sleep(0)
        assert coordinator.snapshot()["ordinary_admitted"] == 0
        assert session.snapshot().pending_mutations == 0
        assert effects == ["first"]
        replay_after_completion = await server.call_tool_async(
            "async_acquire_gap_write",
            {"value": "first"},
            context,
            invocation_id="async-acquire-gap",
        )
        assert replay_after_completion == replay
        fenced_after_completion = await server.call_tool_async(
            "async_acquire_gap_write",
            {"value": "second"},
            context,
            invocation_id="async-acquire-gap-late-new",
        )
        assert fenced_after_completion["error"] == "tool_execution_reconciliation_required"
        assert effects == ["first"]
    finally:
        release_started.set()
        if not call_task.done():
            call_task.cancel()
            with suppress(asyncio.CancelledError, TimeoutError):
                await asyncio.wait_for(call_task, timeout=0.2)
        session.close()
        coordinator.shutdown()


@pytest.mark.asyncio
async def test_async_call_tool_marks_running_sync_mutation_uncertain_when_cancelled_before_started(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", "cancel_acquire_gap_write")
    context, session, coordinator = _session_context(allowlist=["cancel_acquire_gap_write"])
    server = _server_without_autoload(monkeypatch, context=context, coordinator=coordinator)
    execution = _execution_module()
    original_mark_started = execution.ToolExecutionSession.mark_started
    acquired_before_started = threading.Event()
    release_started = threading.Event()
    handler_entered = threading.Event()
    handler_finished = threading.Event()
    effects: list[str] = []

    def hold_before_started(self: Any, record: Any) -> None:
        if record.tool_name == "cancel_acquire_gap_write":
            acquired_before_started.set()
            _wait_for_thread_event(release_started, timeout=2.0)
        original_mark_started(self, record)

    def cancel_acquire_gap_write(value: str) -> dict[str, Any]:
        handler_entered.set()
        effects.append(value)
        handler_finished.set()
        return {"success": True, "value": value}

    monkeypatch.setattr(execution.ToolExecutionSession, "mark_started", hold_before_started)
    _register_mutation(server, "cancel_acquire_gap_write", cancel_acquire_gap_write)
    call_task = asyncio.create_task(
        server.call_tool_async(
            "cancel_acquire_gap_write",
            {"value": "first"},
            context,
            invocation_id="cancel-acquire-gap",
        )
    )

    try:
        await asyncio.to_thread(_wait_for_thread_event, acquired_before_started)
        call_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(call_task, timeout=1.0)

        stored = session.get_result(
            "cancel-acquire-gap",
            "tests.tool_timeout_runtime",
            "cancel_acquire_gap_write",
        )
        assert stored is not None
        _assert_uncertain_mutation(stored)
        assert handler_entered.is_set() is False
        assert coordinator.snapshot()["ordinary_admitted"] == 1
        assert session.snapshot().pending_mutations == 1

        replay = await server.call_tool_async(
            "cancel_acquire_gap_write",
            {"value": "first"},
            context,
            invocation_id="cancel-acquire-gap",
        )
        _assert_uncertain_mutation(replay)
        fenced = await server.call_tool_async(
            "cancel_acquire_gap_write",
            {"value": "second"},
            context,
            invocation_id="cancel-acquire-gap-new",
        )
        assert fenced["error"] == "tool_execution_reconciliation_required"
        assert effects == []

        release_started.set()
        await asyncio.to_thread(_wait_for_thread_event, handler_finished)
        deadline = time.monotonic() + 1.0
        while coordinator.snapshot()["ordinary_admitted"] != 0 and time.monotonic() < deadline:
            await asyncio.sleep(0)
        assert coordinator.snapshot()["ordinary_admitted"] == 0
        assert session.snapshot().pending_mutations == 0
        assert effects == ["first"]
        replay_after_completion = await server.call_tool_async(
            "cancel_acquire_gap_write",
            {"value": "first"},
            context,
            invocation_id="cancel-acquire-gap",
        )
        assert replay_after_completion == replay
        fenced_after_completion = await server.call_tool_async(
            "cancel_acquire_gap_write",
            {"value": "second"},
            context,
            invocation_id="cancel-acquire-gap-late-new",
        )
        assert fenced_after_completion["error"] == "tool_execution_reconciliation_required"
        assert effects == ["first"]
    finally:
        release_started.set()
        if not call_task.done():
            call_task.cancel()
            with suppress(asyncio.CancelledError, TimeoutError):
                await asyncio.wait_for(call_task, timeout=0.2)
        session.close()
        coordinator.shutdown()


@pytest.mark.asyncio
async def test_pure_async_timeout_cancels_once_and_holds_permit_until_task_finishes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", "async_write")
    monkeypatch.setenv("VOICE_AGENT_TOOL_TIMEOUT_SECONDS", "0.01")
    context, session, coordinator = _session_context(allowlist=["async_write"])
    server = _server_without_autoload(monkeypatch, context=context, coordinator=coordinator)
    entered = asyncio.Event()
    cancellation_observed = asyncio.Event()
    release = asyncio.Event()
    finished = asyncio.Event()
    cancel_count = 0

    async def async_write(value: str) -> dict[str, Any]:
        nonlocal cancel_count
        entered.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            cancel_count += 1
            cancellation_observed.set()
            await release.wait()
            raise
        finally:
            finished.set()
        return {"success": True, "value": value}

    _register_mutation(server, "async_write", async_write)

    try:
        result = await server.call_tool_async(
            "async_write",
            {"value": "timeout"},
            context,
            invocation_id="async-timeout",
        )

        _assert_uncertain_mutation(result)
        await asyncio.wait_for(entered.wait(), timeout=1.0)
        await asyncio.wait_for(cancellation_observed.wait(), timeout=1.0)
        assert cancel_count == 1
        assert coordinator.snapshot()["ordinary_admitted"] == 1
        assert finished.is_set() is False

        release.set()
        await asyncio.wait_for(finished.wait(), timeout=1.0)
        deadline = time.monotonic() + 1.0
        while coordinator.snapshot()["ordinary_admitted"] != 0 and time.monotonic() < deadline:
            await asyncio.sleep(0)
        assert coordinator.snapshot()["ordinary_admitted"] == 0
    finally:
        release.set()
        session.close()
        coordinator.shutdown()


@pytest.mark.asyncio
async def test_pure_async_caller_cancellation_holds_permit_until_task_finishes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", "async_write")
    monkeypatch.setenv("VOICE_AGENT_TOOL_TIMEOUT_SECONDS", "1.0")
    context, session, coordinator = _session_context(allowlist=["async_write"])
    server = _server_without_autoload(monkeypatch, context=context, coordinator=coordinator)
    entered = asyncio.Event()
    cancellation_observed = asyncio.Event()
    release = asyncio.Event()
    finished = asyncio.Event()
    cancel_count = 0

    async def async_write(value: str) -> dict[str, Any]:
        nonlocal cancel_count
        entered.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            cancel_count += 1
            cancellation_observed.set()
            await release.wait()
            raise
        finally:
            finished.set()
        return {"success": True, "value": value}

    _register_mutation(server, "async_write", async_write)
    task = asyncio.create_task(
        server.call_tool_async(
            "async_write",
            {"value": "cancel"},
            context,
            invocation_id="async-cancel",
        )
    )

    try:
        await asyncio.wait_for(entered.wait(), timeout=1.0)
        assert coordinator.snapshot()["ordinary_admitted"] == 1

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        await asyncio.wait_for(cancellation_observed.wait(), timeout=1.0)
        assert cancel_count == 1
        assert coordinator.snapshot()["ordinary_admitted"] == 1
        assert finished.is_set() is False

        release.set()
        await asyncio.wait_for(finished.wait(), timeout=1.0)
        deadline = time.monotonic() + 1.0
        while coordinator.snapshot()["ordinary_admitted"] != 0 and time.monotonic() < deadline:
            await asyncio.sleep(0)
        assert coordinator.snapshot()["ordinary_admitted"] == 0
    finally:
        release.set()
        session.close()
        coordinator.shutdown()


@pytest.mark.parametrize(
    ("case_name", "session_factory"),
    [
        ("different_authority", "different_authority"),
        ("stale_a_callback_under_b", "stale_a_callback_under_b"),
        ("different_same_authority_session", "different_same_authority_session"),
    ],
)
@pytest.mark.asyncio
async def test_create_bot_pipeline_rejects_invalid_callback_provenance_matrix(
    monkeypatch: pytest.MonkeyPatch,
    case_name: str,
    session_factory: str,
) -> None:
    bot_module = importlib.import_module("voice_agent.bot")
    execution = _execution_module()
    provider_touched = False

    class FakeOpenAILLMService:
        def __init__(self, **_: Any) -> None:
            nonlocal provider_touched
            provider_touched = True

    monkeypatch.setitem(
        sys.modules,
        "pipecat.services.openai.llm",
        type("M", (), {"OpenAILLMService": FakeOpenAILLMService}),
    )

    base_context = ToolRuntimeContext(
        crm_scope=None,
        allowlist=frozenset({"calculate"}),
    )
    target_session = execution.ToolExecutionSession.from_runtime_context(base_context)
    stale_session = execution.ToolExecutionSession.from_runtime_context(base_context)

    if session_factory == "different_authority":
        target_context = ToolRuntimeContext(
            crm_scope=None,
            allowlist=frozenset({"calculate"}),
            tenant_id="tenant-b",
            execution_session=target_session,
        )
        target_session = execution.ToolExecutionSession.from_runtime_context(target_context)
        handler_session = target_session
        expected = "tool_execution_authority_mismatch"
    elif session_factory == "stale_a_callback_under_b":
        target_context = replace(base_context, execution_session=target_session)
        handler_session = stale_session
        expected = "tool_handler_invalid_execution_provenance"
    else:
        target_context = replace(base_context, execution_session=target_session)
        handler_session = stale_session
        expected = "tool_handler_invalid_execution_provenance"

    async def handler(params: ParamsStub) -> None:
        await params.result_callback({"ok": True})

    execution.bind_handler_provenance(handler, handler_session)

    with pytest.raises(RuntimeError, match=expected):
        await bot_module.create_bot_pipeline(
            object(),
            caller_phone="+15550001001",
            call_sid=f"CA-{case_name}",
            tools=[{"type": "function", "function": {"name": "calculate"}}],
            tool_handlers={"calculate": handler},
            crm_scope=target_context.crm_scope,
            execution_session=target_session,
        )

    assert provider_touched is False
    target_session.close()
    stale_session.close()


@pytest.mark.asyncio
async def test_run_bot_closes_execution_session_when_constructor_is_cancelled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bot_module = importlib.import_module("voice_agent.bot")
    captured_session = None

    class FakeTransport:
        def event_handler(self, name: str):
            def decorate(handler):
                return handler

            return decorate

    def fake_get_tool_handlers(*, execution_session: Any = None, **_: Any):
        nonlocal captured_session
        captured_session = execution_session
        return {}

    async def cancelled_create_bot_pipeline(*args: Any, **kwargs: Any):
        raise asyncio.CancelledError

    tools_module = importlib.import_module("voice_agent.tools")
    monkeypatch.setattr(tools_module, "get_tool_handlers", fake_get_tool_handlers)
    monkeypatch.setattr(bot_module, "create_bot_pipeline", cancelled_create_bot_pipeline)
    monkeypatch.setattr(bot_module.SETTINGS, "auto_save_call_summary", False)
    monkeypatch.setattr(bot_module.SETTINGS, "recording_enabled", False)
    monkeypatch.setattr(bot_module.SETTINGS, "greeting_audio_enabled", False)

    with pytest.raises(asyncio.CancelledError):
        await bot_module.run_bot(
            FakeTransport(),
            caller_phone="+15550001001",
            call_sid="CA-CANCEL-CONSTRUCTOR",
            tools=[],
            tool_handlers={},
            skip_greeting=True,
        )

    assert captured_session is not None
    assert captured_session.is_closed is True


@pytest.mark.asyncio
async def test_run_bot_closes_execution_session_when_binding_is_cancelled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bot_module = importlib.import_module("voice_agent.bot")
    captured_session = None

    class FakeTransport:
        def event_handler(self, name: str):
            def decorate(handler):
                return handler

            return decorate

    async def handler(params: ParamsStub) -> None:
        await params.result_callback({"ok": True})

    def fake_get_tool_handlers(*, execution_session: Any = None, **_: Any):
        nonlocal captured_session
        captured_session = execution_session
        return {"custom": handler}

    def cancelled_wrapper(*args: Any, **kwargs: Any):
        raise asyncio.CancelledError

    tools_module = importlib.import_module("voice_agent.tools")
    monkeypatch.setattr(tools_module, "get_tool_handlers", fake_get_tool_handlers)
    monkeypatch.setattr(bot_module, "_wrap_tool_handlers_for_call_termination", cancelled_wrapper)
    monkeypatch.setattr(bot_module.SETTINGS, "auto_save_call_summary", False)
    monkeypatch.setattr(bot_module.SETTINGS, "recording_enabled", False)
    monkeypatch.setattr(bot_module.SETTINGS, "greeting_audio_enabled", False)

    with pytest.raises(asyncio.CancelledError):
        await bot_module.run_bot(
            FakeTransport(),
            caller_phone="+15550001001",
            call_sid="CA-CANCEL-BINDING",
            tools=[],
            tool_handlers={},
            skip_greeting=True,
        )

    assert captured_session is not None
    assert captured_session.is_closed is True
