from __future__ import annotations

import argparse
import importlib
import json
import logging
import socket
import sys
import types
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, TextIO, cast
from uuid import UUID, uuid4

import pytest

from voice_agent.config import Settings
from voice_agent.tools._crm_scope import ResolvedCrmScope
from voice_agent.tools.policy import ToolRuntimeContext

ORG_A = "11111111-1111-4111-8111-111111111111"


@pytest.fixture(autouse=True)
def _deny_network(monkeypatch: pytest.MonkeyPatch) -> Any:
    attempts: list[str] = []

    def blocked_connect(self: socket.socket, address: Any) -> None:
        attempts.append(f"socket.connect:{address!r}")
        raise AssertionError("network access is not allowed in CLI boundary tests")

    def blocked_create_connection(*args: Any, **kwargs: Any) -> socket.socket:
        attempts.append("socket.create_connection")
        raise AssertionError("network access is not allowed in CLI boundary tests")

    monkeypatch.setattr(socket.socket, "connect", blocked_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", blocked_connect)
    monkeypatch.setattr(socket, "create_connection", blocked_create_connection)
    try:
        httpx = importlib.import_module("httpx")
    except ImportError:
        yield
        assert attempts == []
        return

    async def blocked_async_send(self: Any, request: Any, **kwargs: Any) -> Any:
        attempts.append(f"httpx.AsyncClient.send:{request!r}")
        raise AssertionError("httpx.AsyncClient is not allowed in CLI boundary tests")

    def blocked_sync_send(self: Any, request: Any, **kwargs: Any) -> Any:
        attempts.append(f"httpx.Client.send:{request!r}")
        raise AssertionError("httpx.Client is not allowed in CLI boundary tests")

    monkeypatch.setattr(httpx.AsyncClient, "send", blocked_async_send)
    monkeypatch.setattr(httpx.Client, "send", blocked_sync_send)
    yield
    assert attempts == []

def _install_settings(monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.setenv("CRM_DEFAULT_ORG_ID", ORG_A)
    monkeypatch.delenv("ESTABLISHMENT_ID", raising=False)
    settings = Settings(_env_file=None)
    config_module = importlib.import_module("voice_agent.config")
    monkeypatch.setattr(config_module, "SETTINGS", settings)
    return settings


def _assert_org_a_scope(scope: Any) -> None:
    assert isinstance(scope, ResolvedCrmScope)
    assert scope.org_id == UUID(ORG_A)


def _install_real_synthetic_server(
    monkeypatch: pytest.MonkeyPatch,
    *,
    handler: Callable[..., Any],
    name: str = "create_task",
    source_module: str = "voice_agent.tools.crm_tasks",
) -> Any:
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", name)
    monkeypatch.setattr(
        "voice_agent.tools.server.MCPToolsServer._load_custom_tools",
        lambda self: None,
    )
    server_module = importlib.import_module("voice_agent.tools.server")
    server = server_module.MCPToolsServer(
        context=ToolRuntimeContext(allowlist=frozenset({name}))
    )
    server.register_tool(
        name=name,
        description="synthetic mutation",
        parameters={"value": {"type": "string"}},
        required=["value"] if name == "create_task" else None,
        handler=handler,
        source_module=source_module,
    )
    tools_module = importlib.import_module("voice_agent.tools")
    monkeypatch.setattr(tools_module, "get_mcp_server", lambda: server)
    return server


def _install_callback_only_handler(
    monkeypatch: pytest.MonkeyPatch,
    *,
    callback_payload: dict[str, Any],
) -> list[dict[str, Any]]:
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", "create_task")
    calls: list[dict[str, Any]] = []

    async def handler(params: Any) -> None:
        calls.append(dict(params.arguments))
        await params.result_callback(callback_payload)

    tools_module = importlib.import_module("voice_agent.tools")
    execution = importlib.import_module("voice_agent.tools._execution")

    def get_tool_handlers(**kwargs: Any) -> dict[str, Any]:
        session = kwargs.get("execution_session")
        if session is not None:
            execution.bind_handler_provenance(handler, session)
        return {"create_task": handler}

    monkeypatch.setattr(
        tools_module,
        "get_all_tools",
        lambda **_: [
            {
                "type": "function",
                "function": {
                    "name": "create_task",
                    "description": "synthetic mutation",
                    "parameters": {
                        "type": "object",
                        "properties": {"value": {"type": "string"}},
                        "additionalProperties": False,
                    },
                },
            }
        ],
    )
    monkeypatch.setattr(tools_module, "get_tool_handlers", get_tool_handlers)
    return calls


def _install_callback_payload_server(
    monkeypatch: pytest.MonkeyPatch,
    payload: dict[str, Any],
) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    async def handler(value: str, **kwargs: Any) -> dict[str, Any]:
        calls.append({"value": value})
        return payload

    _install_real_synthetic_server(monkeypatch, handler=handler)
    return calls


def _install_legacy_pipecat_modules(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeOpenAILLMContext:
        def __init__(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> None:
            self.messages = messages
            self.tools = tools

        def add_message(self, message: dict[str, Any]) -> None:
            self.messages.append(message)

    class FakeOpenAILLMService:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            self.registered: list[str] = []

        def register_function(self, name: str, handler: Any) -> None:
            self.registered.append(name)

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


def _prepare_chat_agent(
    monkeypatch: pytest.MonkeyPatch,
    script: Any,
    settings: Settings,
    client_class: type[FakeAsyncOpenAI],
) -> Any:
    context_module = importlib.import_module("voice_agent.context")
    _install_legacy_pipecat_modules(monkeypatch)
    monkeypatch.setattr(
        context_module,
        "build_system_prompt_with_context",
        lambda base_prompt, **_: base_prompt,
    )
    monkeypatch.setattr(type(settings), "get_system_prompt", lambda self: "base prompt")
    openai_module = importlib.import_module("openai")
    monkeypatch.setattr(openai_module, "AsyncOpenAI", client_class)
    return script.PipecatChatAgent()


@pytest.mark.asyncio
async def test_tool_tester_invokes_generated_adapter_with_exact_callback_arguments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_settings(monkeypatch)
    script = importlib.import_module("scripts.test_tools")
    server = _install_real_synthetic_server(
        monkeypatch,
        handler=lambda value, **_: {"answer": value},
    )
    original_call_tool_async = server.call_tool_async
    calls: list[tuple[str | None, object | None]] = []

    async def wrapped_call_tool_async(
        name: str,
        arguments: dict[str, Any],
        context: ToolRuntimeContext | None = None,
        *,
        invocation_id: str | None = None,
    ) -> dict[str, Any]:
        calls.append((invocation_id, None if context is None else context.execution_session))
        result = await original_call_tool_async(
            name,
            arguments,
            context,
            invocation_id=invocation_id,
        )
        return cast(dict[str, Any], result)

    monkeypatch.setattr(server, "call_tool_async", wrapped_call_tool_async)

    tester = script.PipecatToolTester()
    result = await tester.test_tool(
        "create_task",
        {"value": "one"},
        invocation_id="provider-call-1",
    )

    assert result.success is True
    assert result.result == {"answer": "one"}
    assert result.error is None
    assert calls == [("provider-call-1", tester.execution_session)]


@pytest.mark.asyncio
async def test_tool_tester_preserves_uncertain_callback_metadata_as_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_settings(monkeypatch)
    script = importlib.import_module("scripts.test_tools")
    callback_payload = {
        "error": "tool_execution_uncertain",
        "operation_status": "uncertain",
        "effect_status": "unknown",
        "attempt_id": "attempt-1",
        "uncertain": True,
        "retryable": False,
    }
    _install_callback_only_handler(monkeypatch, callback_payload=callback_payload)

    tester = script.PipecatToolTester()
    result = await tester.test_tool(
        "create_task",
        {"value": "one"},
    )

    assert result.success is False
    assert result.result == callback_payload
    assert result.error == "tool_execution_uncertain"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "payload",
    [
        {
            "success": False,
            "operation_status": "completed",
            "effect_status": "changed",
            "attempt_id": "attempt-success-false",
            "uncertain": False,
            "retryable": False,
        },
        {
            "operation_status": "pending",
            "effect_status": "unknown",
            "attempt_id": "attempt-pending",
            "uncertain": False,
            "retryable": False,
        },
        {
            "operation_status": "failed",
            "effect_status": "not_started",
            "attempt_id": "attempt-failed",
            "uncertain": False,
            "retryable": False,
        },
        {
            "operation_status": "unknown",
            "effect_status": "unknown",
            "attempt_id": "attempt-unknown",
            "uncertain": False,
            "retryable": False,
        },
        {
            "operation_status": "uncertain",
            "effect_status": "unknown",
            "attempt_id": "attempt-uncertain-status",
            "uncertain": False,
            "retryable": False,
        },
        {
            "operation_status": "completed",
            "effect_status": "changed",
            "attempt_id": "attempt-uncertain-flag",
            "uncertain": True,
            "retryable": False,
        },
        {
            "operation_status": "completed",
            "effect_status": "unknown",
            "attempt_id": "attempt-unknown-effect",
            "uncertain": False,
            "retryable": False,
        },
    ],
)
async def test_tool_tester_classifies_status_only_results_as_failures_without_rewriting_payload(
    monkeypatch: pytest.MonkeyPatch,
    payload: dict[str, Any],
) -> None:
    _install_settings(monkeypatch)
    script = importlib.import_module("scripts.test_tools")
    _install_callback_only_handler(monkeypatch, callback_payload=payload)

    tester = script.PipecatToolTester()
    result = await tester.test_tool(
        "create_task",
        {"value": "status-only"},
        invocation_id="provider-call-1",
    )

    assert result.success is False
    assert result.result == payload


@pytest.mark.asyncio
async def test_tool_tester_logs_bounded_attempt_metadata_without_raw_arguments(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    _install_settings(monkeypatch)
    script = importlib.import_module("scripts.test_tools")
    payload = {
        "operation_status": "uncertain",
        "effect_status": "unknown",
        "attempt_id": "attempt-1",
        "uncertain": True,
        "retryable": False,
    }
    _install_callback_payload_server(monkeypatch, payload)
    caplog.set_level(logging.INFO, logger="pipecat_tool_tests")

    tester = script.PipecatToolTester()
    await tester.test_tool(
        "create_task",
        {"value": "raw-secret-value"},
        invocation_id="provider-call-1",
    )

    messages = "\n".join(record.getMessage() for record in caplog.records)
    assert "create_task" in messages
    assert "provider-call-1" in messages
    assert "attempt-1" in messages
    assert "uncertain" in messages
    assert "raw-secret-value" not in messages


@pytest.mark.asyncio
async def test_tool_tester_treats_omitted_arguments_as_empty_object(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_settings(monkeypatch)
    script = importlib.import_module("scripts.test_tools")
    calls: list[dict[str, Any]] = []

    async def handler(**kwargs: Any) -> dict[str, Any]:
        calls.append({})
        return {"ok": True}

    _install_real_synthetic_server(
        monkeypatch,
        handler=handler,
        name="get_pending_tasks",
    )

    tester = script.PipecatToolTester()
    result = await tester.test_tool("get_pending_tasks")

    assert result.success is True
    assert result.result == {"ok": True}
    assert calls == [{}]


@pytest.mark.asyncio
async def test_tool_tester_rejects_explicit_null_arguments_without_handler_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_settings(monkeypatch)
    script = importlib.import_module("scripts.test_tools")
    calls = _install_callback_payload_server(monkeypatch, {"ok": True})

    tester = script.PipecatToolTester()
    result = await tester.test_tool(
        "create_task",
        None,
    )

    assert result.success is False
    assert result.result["effect_status"] == "not_started"
    assert result.result["retryable"] is False
    assert calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("bad_id", ["", " ", " provider-call-1 ", 123])
async def test_tool_tester_rejects_invalid_explicit_invocation_id_without_entry(
    monkeypatch: pytest.MonkeyPatch,
    bad_id: object,
) -> None:
    _install_settings(monkeypatch)
    script = importlib.import_module("scripts.test_tools")
    calls = _install_callback_payload_server(monkeypatch, {"ok": True})

    tester = script.PipecatToolTester()
    result = await tester.test_tool(
        "create_task",
        {"value": "one"},
        invocation_id=bad_id,
    )

    assert result.success is False
    assert result.result["operation_status"] == "failed"
    assert result.result["effect_status"] == "not_started"
    assert result.result["retryable"] is False
    assert calls == []


@pytest.mark.asyncio
async def test_tool_tester_generates_one_uuid_for_call_without_explicit_invocation_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_settings(monkeypatch)
    script = importlib.import_module("scripts.test_tools")
    generated_ids = [uuid4()]
    uuid_calls: list[bool] = []
    observed_ids: list[str] = []

    async def handler(params: Any) -> None:
        observed_ids.append(params.tool_call_id)
        await params.result_callback({"ok": True})

    def generate_uuid() -> object:
        uuid_calls.append(True)
        return generated_ids[0]

    monkeypatch.setattr(script.uuid, "uuid4", generate_uuid)
    _install_direct_handler(monkeypatch, handler)

    tester = script.PipecatToolTester()
    result = await tester.test_tool("create_task", {"value": "one"})

    assert result.success is True
    assert uuid_calls == [True]
    assert observed_ids == [str(generated_ids[0])]


@pytest.mark.asyncio
async def test_tool_tester_replays_same_id_and_arguments_without_second_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_settings(monkeypatch)
    script = importlib.import_module("scripts.test_tools")
    effects: list[str] = []

    async def handler(value: str, **kwargs: Any) -> dict[str, Any]:
        effects.append(value)
        return {"value": value}

    _install_real_synthetic_server(monkeypatch, handler=handler)

    tester = script.PipecatToolTester()
    first = await tester.test_tool(
        "create_task",
        {"value": "one"},
        invocation_id="provider-call-1",
    )
    second = await tester.test_tool(
        "create_task",
        {"value": "one"},
        invocation_id="provider-call-1",
    )

    assert first.success is True
    assert second.success is True
    assert first.result == second.result
    assert effects == ["one"]


@pytest.mark.asyncio
async def test_tool_tester_denies_changed_arguments_for_same_invocation_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_settings(monkeypatch)
    script = importlib.import_module("scripts.test_tools")
    effects: list[str] = []

    async def handler(value: str, **kwargs: Any) -> dict[str, Any]:
        effects.append(value)
        return {"value": value}

    _install_real_synthetic_server(monkeypatch, handler=handler)

    tester = script.PipecatToolTester()
    await tester.test_tool(
        "create_task",
        {"value": "one"},
        invocation_id="provider-call-1",
    )
    conflict = await tester.test_tool(
        "create_task",
        {"value": "two"},
        invocation_id="provider-call-1",
    )

    assert conflict.success is False
    assert conflict.result["error"] == "tool_invocation_conflict"
    assert conflict.result["effect_status"] == "not_started"
    assert effects == ["one"]


def test_pipecat_chat_import_does_not_load_dotenv(monkeypatch: pytest.MonkeyPatch) -> None:
    sys.modules.pop("scripts.pipecat_chat", None)
    dotenv_calls: list[Any] = []

    def fail_on_import_dotenv(*args: Any, **kwargs: Any) -> None:
        dotenv_calls.append((args, kwargs))
        raise AssertionError("scripts.pipecat_chat must not load dotenv during import")

    monkeypatch.setitem(
        sys.modules,
        "dotenv",
        types.SimpleNamespace(load_dotenv=fail_on_import_dotenv),
    )

    importlib.import_module("scripts.pipecat_chat")

    assert dotenv_calls == []


def test_tool_tester_import_does_not_load_dotenv(monkeypatch: pytest.MonkeyPatch) -> None:
    sys.modules.pop("scripts.test_tools", None)
    dotenv_calls: list[Any] = []

    def fail_on_import_dotenv(*args: Any, **kwargs: Any) -> None:
        dotenv_calls.append((args, kwargs))
        raise AssertionError("scripts.test_tools must not load dotenv during import")

    monkeypatch.setitem(
        sys.modules,
        "dotenv",
        types.SimpleNamespace(load_dotenv=fail_on_import_dotenv),
    )

    importlib.import_module("scripts.test_tools")

    assert dotenv_calls == []


@dataclass
class FakeFunction:
    name: object
    arguments: object


@dataclass
class FakeToolCall:
    id: object
    function: FakeFunction
    type: str = "function"


class FakeMessage:
    def __init__(
        self,
        content: str | None = None,
        tool_calls: list[FakeToolCall] | None = None,
        reasoning_content: str | None = None,
    ) -> None:
        self.content = content
        self.tool_calls = tool_calls
        self.reasoning_content = reasoning_content

    def model_dump(self) -> dict[str, Any]:
        dumped: dict[str, Any] = {"role": "assistant", "content": self.content}
        if self.tool_calls:
            dumped["tool_calls"] = [
                {
                    "id": call.id,
                    "type": call.type,
                    "function": {
                        "name": call.function.name,
                        "arguments": call.function.arguments,
                    },
                }
                for call in self.tool_calls
            ]
        return dumped


class FakeChoice:
    def __init__(self, message: FakeMessage) -> None:
        self.message = message


class FakeCompletion:
    def __init__(self, message: FakeMessage) -> None:
        self.choices = [FakeChoice(message)]


class FakeChatCompletions:
    def __init__(self, owner: "FakeAsyncOpenAI") -> None:
        self.owner = owner

    async def create(self, **kwargs: Any) -> FakeCompletion:
        self.owner.requests.append(deepcopy(kwargs))
        if len(self.owner.requests) == 1:
            return FakeCompletion(
                FakeMessage(
                    tool_calls=[
                        FakeToolCall(
                            id="provider-call-1",
                            function=FakeFunction(
                                name="create_task",
                                arguments=json.dumps({"value": "one"}),
                            ),
                        )
                    ]
                )
            )
        return FakeCompletion(FakeMessage(content="done"))


class FakeAsyncOpenAI:
    instances: list["FakeAsyncOpenAI"] = []

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.requests: list[dict[str, Any]] = []
        self.closed = False
        self.chat = types.SimpleNamespace(completions=FakeChatCompletions(self))
        FakeAsyncOpenAI.instances.append(self)

    async def aclose(self) -> None:
        self.closed = True

    async def close(self) -> None:
        self.closed = True


class SequenceChatCompletions:
    def __init__(self, owner: "SequenceAsyncOpenAI", responses: list[FakeMessage]) -> None:
        self.owner = owner
        self.responses = responses

    async def create(self, **kwargs: Any) -> FakeCompletion:
        self.owner.requests.append(deepcopy(kwargs))
        if self.responses:
            return FakeCompletion(self.responses.pop(0))
        return FakeCompletion(FakeMessage(content="done"))


class SequenceAsyncOpenAI(FakeAsyncOpenAI):
    responses: list[FakeMessage] = []

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.chat = types.SimpleNamespace(
            completions=SequenceChatCompletions(self, list(type(self).responses))
        )


class FakeContext:
    def __init__(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> None:
        self.messages = messages
        self.tools = tools

    def add_message(self, message: dict[str, Any]) -> None:
        self.messages.append(message)


@pytest.mark.asyncio
@pytest.mark.parametrize("timezone", ["Asia/Kolkata", "America/Sao_Paulo", "Not/A_Zone"])
async def test_actual_chat_context_uses_configured_timezone_before_model_request(
    monkeypatch: pytest.MonkeyPatch, timezone: str,
) -> None:
    settings = _install_settings(monkeypatch)
    settings.timezone = timezone
    script = importlib.import_module("scripts.pipecat_chat")
    context_module = importlib.import_module("voice_agent.context")
    actual_builder = context_module.build_system_prompt_with_context
    FakeAsyncOpenAI.instances.clear()
    _install_callback_payload_server(monkeypatch, {"answer": 42})
    agent = _prepare_chat_agent(monkeypatch, script, settings, FakeAsyncOpenAI)
    monkeypatch.setattr(context_module, "build_system_prompt_with_context", actual_builder)
    try:
        if timezone == "Not/A_Zone":
            with pytest.raises(ValueError, match="service_timezone"):
                await agent.chat("synthetic turn")
            assert FakeAsyncOpenAI.instances == []
            assert agent.execution_session is not None and agent.execution_session.is_closed
        else:
            assert await agent.chat("synthetic turn") == "done"
            requests = FakeAsyncOpenAI.instances[-1].requests
            assert len(requests) == 2
            for request in requests:
                prompt = request["messages"][0]["content"]
                assert f"Fuso operacional configurado do atendimento: {timezone}" in prompt
    finally:
        await agent.aclose()


def _configure_chat(
    monkeypatch: pytest.MonkeyPatch,
    settings: Settings,
    client_class: type[FakeAsyncOpenAI],
) -> Any:
    settings.openai_model = "test-model"
    settings.openai_api_key = "test-key"
    settings.openai_base_url = ""
    FakeAsyncOpenAI.instances.clear()
    context_module = importlib.import_module("voice_agent.context")
    script = importlib.import_module("scripts.pipecat_chat")
    _install_legacy_pipecat_modules(monkeypatch)
    monkeypatch.setattr(
        context_module,
        "build_system_prompt_with_context",
        lambda base_prompt, **_: base_prompt,
    )
    monkeypatch.setattr(type(settings), "get_system_prompt", lambda self: "base prompt")
    openai_module = importlib.import_module("openai")
    monkeypatch.setattr(openai_module, "AsyncOpenAI", client_class)
    return script


@pytest.mark.asyncio
async def test_chat_uses_provider_tool_call_id_and_persists_tool_history(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _install_settings(monkeypatch)
    settings.openai_model = "test-model"
    settings.openai_api_key = "test-key"
    settings.openai_base_url = ""
    FakeAsyncOpenAI.instances.clear()
    context_module = importlib.import_module("voice_agent.context")
    script = importlib.import_module("scripts.pipecat_chat")
    calls = _install_callback_payload_server(monkeypatch, {"answer": 42})
    _install_legacy_pipecat_modules(monkeypatch)
    monkeypatch.setattr(
        context_module,
        "build_system_prompt_with_context",
        lambda base_prompt, **_: base_prompt,
    )
    monkeypatch.setattr(type(settings), "get_system_prompt", lambda self: "base prompt")
    openai_module = importlib.import_module("openai")
    monkeypatch.setattr(openai_module, "AsyncOpenAI", FakeAsyncOpenAI)

    agent = script.PipecatChatAgent()
    await agent.initialize()
    response = await agent.chat("run it")
    await agent.aclose()

    assert response == "done"
    assert len(FakeAsyncOpenAI.instances) == 1
    assert FakeAsyncOpenAI.instances[0].closed is True
    assert calls == [{"value": "one"}]
    assert any(
        message.get("role") == "tool"
        and message.get("tool_call_id") == "provider-call-1"
        and json.loads(message.get("content", "{}")) == {"answer": 42}
        for message in agent.messages
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("service_tier", ["auto", "default", "fast"])
async def test_chat_sends_configured_controls_in_every_tool_round(
    monkeypatch: pytest.MonkeyPatch, service_tier: str,
) -> None:
    settings = _install_settings(monkeypatch)
    settings.openai_model = "deepseek-v4-flash"
    settings.openai_base_url = "https://api.deepseek.com"
    settings.openai_max_output_tokens = 4096
    settings.llm_thinking_enabled = False
    settings.llm_service_tier = service_tier
    if service_tier != "auto":
        settings.openai_model = "gpt-6-luna"
        settings.openai_base_url = "https://api.openai.com/v1"
    FakeAsyncOpenAI.instances.clear()
    script = importlib.import_module("scripts.pipecat_chat")
    _install_callback_payload_server(monkeypatch, {"answer": 42})
    agent = _prepare_chat_agent(monkeypatch, script, settings, FakeAsyncOpenAI)
    try:
        assert await agent.chat("run it") == "done"
        requests = FakeAsyncOpenAI.instances[-1].requests
        assert len(requests) == 2
        for request in requests:
            assert request["model"] == settings.openai_model
            if service_tier == "auto":
                assert request["max_tokens"] == 4096
                assert request["extra_body"] == {"thinking": {"type": "disabled"}}
                assert "max_completion_tokens" not in request
                assert "service_tier" not in request
            else:
                assert request["max_completion_tokens"] == 4096
                assert request["reasoning_effort"] == "none"
                assert request["service_tier"] == service_tier
    finally:
        await agent.aclose()


@pytest.mark.asyncio
async def test_chat_preserves_provider_reasoning_across_tools_and_turns(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    settings = _install_settings(monkeypatch)
    _install_callback_payload_server(monkeypatch, {"answer": 42})

    class ReasoningClient(SequenceAsyncOpenAI):
        responses = [
            FakeMessage(
                content="Vou conferir.",
                reasoning_content="private-provider-step-1",
                tool_calls=[FakeToolCall(
                    "provider-call-1",
                    FakeFunction("create_task", json.dumps({"value": "one"})),
                )],
            ),
            FakeMessage(content="Pronto.", reasoning_content="private-provider-step-2"),
            FakeMessage(content="Continuando.", reasoning_content="private-provider-step-3"),
        ]

    script = _configure_chat(monkeypatch, settings, ReasoningClient)
    transcript = tmp_path / "transcript.log"
    agent = script.PipecatChatAgent(log_file=transcript)
    try:
        assert await agent.chat("Execute.") == "Pronto."
        assert await agent.chat("Continue.") == "Continuando."
        requests = FakeAsyncOpenAI.instances[-1].requests
        tool_message = requests[1]["messages"][2]
        assert tool_message["content"] == "Vou conferir."
        assert tool_message["reasoning_content"] == "private-provider-step-1"
        assistant_history = [
            message for message in requests[2]["messages"]
            if message["role"] == "assistant"
        ]
        assert [message["reasoning_content"] for message in assistant_history] == [
            "private-provider-step-1", "private-provider-step-2",
        ]
    finally:
        await agent.aclose()
    assert "private-provider-step" not in transcript.read_text()


@pytest.mark.asyncio
async def test_chat_rejects_duplicate_tool_call_ids_before_any_handler_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _install_settings(monkeypatch)
    settings.openai_model = "test-model"
    settings.openai_api_key = "test-key"
    FakeAsyncOpenAI.instances.clear()
    context_module = importlib.import_module("voice_agent.context")
    script = importlib.import_module("scripts.pipecat_chat")
    calls = _install_callback_payload_server(monkeypatch, {"ok": True})
    _install_legacy_pipecat_modules(monkeypatch)
    monkeypatch.setattr(
        context_module,
        "build_system_prompt_with_context",
        lambda base_prompt, **_: base_prompt,
    )
    monkeypatch.setattr(type(settings), "get_system_prompt", lambda self: "base prompt")

    class DuplicateCompletions(FakeChatCompletions):
        async def create(self, **kwargs: Any) -> FakeCompletion:
            self.owner.requests.append(deepcopy(kwargs))
            if len(self.owner.requests) > 1:
                return FakeCompletion(FakeMessage(content="done"))
            return FakeCompletion(
                FakeMessage(
                    tool_calls=[
                        FakeToolCall(
                            "provider-call-2",
                            FakeFunction("create_task", json.dumps({"value": "executable"})),
                        ),
                        FakeToolCall(
                            "provider-call-2",
                            FakeFunction("create_task", json.dumps({"value": "duplicate"})),
                        ),
                    ]
                )
            )

    class DuplicateClient(FakeAsyncOpenAI):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self.chat = types.SimpleNamespace(completions=DuplicateCompletions(self))

    openai_module = importlib.import_module("openai")
    monkeypatch.setattr(openai_module, "AsyncOpenAI", DuplicateClient)

    agent = script.PipecatChatAgent()
    await agent.initialize()
    with pytest.raises(Exception, match="duplicate"):
        await agent.chat("run it")

    assert calls == []
    assert agent.execution_session.is_closed is True
    assert FakeAsyncOpenAI.instances[-1].closed is True
    await agent.aclose()


@pytest.mark.asyncio
async def test_chat_returns_not_started_reply_for_unknown_tool_with_same_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _install_settings(monkeypatch)
    settings.openai_model = "test-model"
    settings.openai_api_key = "test-key"
    FakeAsyncOpenAI.instances.clear()
    context_module = importlib.import_module("voice_agent.context")
    script = importlib.import_module("scripts.pipecat_chat")
    calls = _install_callback_payload_server(monkeypatch, {"ok": True})
    _install_legacy_pipecat_modules(monkeypatch)
    monkeypatch.setattr(
        context_module,
        "build_system_prompt_with_context",
        lambda base_prompt, **_: base_prompt,
    )
    monkeypatch.setattr(type(settings), "get_system_prompt", lambda self: "base prompt")

    class UnknownToolCompletions(FakeChatCompletions):
        async def create(self, **kwargs: Any) -> FakeCompletion:
            self.owner.requests.append(deepcopy(kwargs))
            if len(self.owner.requests) > 1:
                return FakeCompletion(FakeMessage(content="done"))
            return FakeCompletion(
                FakeMessage(
                    tool_calls=[
                        FakeToolCall(
                            "provider-call-unknown",
                            FakeFunction("unknown_but_syntactic", "{}"),
                        )
                    ]
                )
            )

    class UnknownToolClient(FakeAsyncOpenAI):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self.chat = types.SimpleNamespace(completions=UnknownToolCompletions(self))

    openai_module = importlib.import_module("openai")
    monkeypatch.setattr(openai_module, "AsyncOpenAI", UnknownToolClient)

    agent = script.PipecatChatAgent()
    await agent.initialize()
    response = await agent.chat("run it")
    await agent.aclose()

    assert response == "done"
    assert calls == []
    tool_messages = [
        message
        for message in agent.messages
        if message.get("role") == "tool"
        and message.get("tool_call_id") == "provider-call-unknown"
    ]
    assert len(tool_messages) == 1
    payload = json.loads(tool_messages[0]["content"])
    assert payload["operation_status"] == "failed"
    assert payload["effect_status"] == "not_started"
    assert payload["retryable"] is False


@pytest.mark.asyncio
async def test_chat_returns_not_started_reply_for_non_object_arguments_without_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _install_settings(monkeypatch)
    settings.openai_model = "test-model"
    settings.openai_api_key = "test-key"
    FakeAsyncOpenAI.instances.clear()
    context_module = importlib.import_module("voice_agent.context")
    script = importlib.import_module("scripts.pipecat_chat")
    calls = _install_callback_payload_server(monkeypatch, {"ok": True})
    _install_legacy_pipecat_modules(monkeypatch)
    monkeypatch.setattr(
        context_module,
        "build_system_prompt_with_context",
        lambda base_prompt, **_: base_prompt,
    )
    monkeypatch.setattr(type(settings), "get_system_prompt", lambda self: "base prompt")

    class NonObjectCompletions(FakeChatCompletions):
        async def create(self, **kwargs: Any) -> FakeCompletion:
            self.owner.requests.append(deepcopy(kwargs))
            if len(self.owner.requests) > 1:
                return FakeCompletion(FakeMessage(content="done"))
            return FakeCompletion(
                FakeMessage(
                    tool_calls=[
                        FakeToolCall(
                            "provider-call-1",
                            FakeFunction("create_task", "[1, 2, 3]"),
                        )
                    ]
                )
            )

    class NonObjectClient(FakeAsyncOpenAI):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self.chat = types.SimpleNamespace(completions=NonObjectCompletions(self))

    openai_module = importlib.import_module("openai")
    monkeypatch.setattr(openai_module, "AsyncOpenAI", NonObjectClient)

    agent = script.PipecatChatAgent()
    await agent.initialize()
    response = await agent.chat("run it")

    assert response == "done"
    assert calls == []
    assert agent.execution_session.is_closed is False
    tool_messages = [
        message
        for message in agent.messages
        if message.get("role") == "tool" and message.get("tool_call_id") == "provider-call-1"
    ]
    assert len(tool_messages) == 1
    payload = json.loads(tool_messages[0]["content"])
    assert payload["operation_status"] == "failed"
    assert payload["effect_status"] == "not_started"
    assert payload["retryable"] is False
    assert FakeAsyncOpenAI.instances[-1].closed is False
    await agent.aclose()


@pytest.mark.asyncio
async def test_chat_forwards_uncertainty_metadata_in_subsequent_model_request(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _install_settings(monkeypatch)
    payload = {
        "operation_status": "uncertain",
        "effect_status": "unknown",
        "attempt_id": "attempt-1",
        "uncertain": True,
        "retryable": False,
    }
    _install_callback_payload_server(monkeypatch, payload)

    class UncertainThenFinalClient(SequenceAsyncOpenAI):
        responses = [
            FakeMessage(
                tool_calls=[
                    FakeToolCall(
                        "provider-call-1",
                        FakeFunction("create_task", json.dumps({"value": "one"})),
                    )
                ]
            ),
            FakeMessage(content="done"),
        ]

    script = _configure_chat(monkeypatch, settings, UncertainThenFinalClient)
    agent = script.PipecatChatAgent()
    await agent.initialize()
    response = await agent.chat("run")
    await agent.aclose()

    assert response == "done"
    subsequent_messages = FakeAsyncOpenAI.instances[-1].requests[1]["messages"]
    tool_messages = [
        message
        for message in subsequent_messages
        if message.get("role") == "tool" and message.get("tool_call_id") == "provider-call-1"
    ]
    assert len(tool_messages) == 1
    assert json.loads(tool_messages[0]["content"]) == payload


@pytest.mark.asyncio
async def test_chat_transcript_logs_bounded_attempt_metadata_without_raw_arguments(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    settings = _install_settings(monkeypatch)
    payload = {
        "operation_status": "uncertain",
        "effect_status": "unknown",
        "attempt_id": "attempt-1",
        "uncertain": True,
        "retryable": False,
    }
    _install_callback_payload_server(monkeypatch, payload)

    class LoggedToolClient(SequenceAsyncOpenAI):
        responses = [
            FakeMessage(
                tool_calls=[
                    FakeToolCall(
                        "provider-call-1",
                        FakeFunction("create_task", json.dumps({"value": "raw-secret-value"})),
                    )
                ]
            ),
            FakeMessage(content="done"),
        ]

    script = _configure_chat(monkeypatch, settings, LoggedToolClient)
    log_path = tmp_path / "chat.log"
    agent = script.PipecatChatAgent(log_file=log_path)
    await agent.initialize()
    assert await agent.chat("run") == "done"
    await agent.aclose()

    transcript = log_path.read_text(encoding="utf-8")
    assert "create_task" in transcript
    assert "provider-call-1" in transcript
    assert "attempt-1" in transcript
    assert "uncertain" in transcript
    assert "raw-secret-value" not in transcript


@pytest.mark.asyncio
async def test_chat_rejects_more_than_thirty_two_tool_calls_before_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _install_settings(monkeypatch)
    settings.openai_model = "test-model"
    settings.openai_api_key = "test-key"
    FakeAsyncOpenAI.instances.clear()
    context_module = importlib.import_module("voice_agent.context")
    script = importlib.import_module("scripts.pipecat_chat")
    calls = _install_callback_payload_server(monkeypatch, {"ok": True})
    _install_legacy_pipecat_modules(monkeypatch)
    monkeypatch.setattr(
        context_module,
        "build_system_prompt_with_context",
        lambda base_prompt, **_: base_prompt,
    )
    monkeypatch.setattr(type(settings), "get_system_prompt", lambda self: "base prompt")

    class OversizedBatchCompletions(FakeChatCompletions):
        async def create(self, **kwargs: Any) -> FakeCompletion:
            self.owner.requests.append(deepcopy(kwargs))
            if len(self.owner.requests) > 1:
                return FakeCompletion(FakeMessage(content="done"))
            return FakeCompletion(
                FakeMessage(
                    tool_calls=[
                        FakeToolCall(
                            f"provider-call-{index}",
                            FakeFunction("create_task", json.dumps({"value": str(index)})),
                        )
                        for index in range(33)
                    ]
                )
            )

    class OversizedBatchClient(FakeAsyncOpenAI):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self.chat = types.SimpleNamespace(completions=OversizedBatchCompletions(self))

    openai_module = importlib.import_module("openai")
    monkeypatch.setattr(openai_module, "AsyncOpenAI", OversizedBatchClient)

    agent = script.PipecatChatAgent()
    await agent.initialize()
    with pytest.raises(Exception, match="32"):
        await agent.chat("run it")

    assert calls == []
    assert agent.execution_session.is_closed is True
    assert FakeAsyncOpenAI.instances[-1].closed is True
    await agent.aclose()


@pytest.mark.asyncio
async def test_chat_stops_tool_dispatch_after_eight_rounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _install_settings(monkeypatch)
    settings.openai_model = "test-model"
    settings.openai_api_key = "test-key"
    FakeAsyncOpenAI.instances.clear()
    context_module = importlib.import_module("voice_agent.context")
    script = importlib.import_module("scripts.pipecat_chat")
    calls = _install_callback_payload_server(monkeypatch, {"ok": True})
    _install_legacy_pipecat_modules(monkeypatch)
    monkeypatch.setattr(
        context_module,
        "build_system_prompt_with_context",
        lambda base_prompt, **_: base_prompt,
    )
    monkeypatch.setattr(type(settings), "get_system_prompt", lambda self: "base prompt")

    class RepeatedToolCompletions(FakeChatCompletions):
        async def create(self, **kwargs: Any) -> FakeCompletion:
            self.owner.requests.append(deepcopy(kwargs))
            request_number = len(self.owner.requests)
            if request_number <= 9:
                return FakeCompletion(
                    FakeMessage(
                        tool_calls=[
                            FakeToolCall(
                                f"provider-call-{request_number}",
                            FakeFunction(
                                "create_task",
                                json.dumps({"value": str(request_number)}),
                            ),
                            )
                        ]
                    )
                )
            return FakeCompletion(FakeMessage(content="done"))

    class RepeatedToolClient(FakeAsyncOpenAI):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self.chat = types.SimpleNamespace(completions=RepeatedToolCompletions(self))

    openai_module = importlib.import_module("openai")
    monkeypatch.setattr(openai_module, "AsyncOpenAI", RepeatedToolClient)

    agent = script.PipecatChatAgent()
    await agent.initialize()
    with pytest.raises(Exception, match="tool"):
        await agent.chat("run it")

    assert len(calls) == 8
    assert FakeAsyncOpenAI.instances[-1].requests[-1]["tool_choice"] == "none"
    assert agent.execution_session.is_closed is True
    assert FakeAsyncOpenAI.instances[-1].closed is True
    await agent.aclose()


@pytest.mark.asyncio
async def test_tool_tester_timeout_fences_new_invocation_without_second_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_settings(monkeypatch)
    monkeypatch.setenv("VOICE_AGENT_TOOL_TIMEOUT_SECONDS", "0.01")
    script = importlib.import_module("scripts.test_tools")
    entered: list[str] = []

    async def handler(value: str, **kwargs: Any) -> dict[str, Any]:
        entered.append(value)
        import asyncio

        await asyncio.sleep(0.05)
        return {"value": value}

    _install_real_synthetic_server(monkeypatch, handler=handler)

    tester = script.PipecatToolTester()
    first = await tester.test_tool(
        "create_task",
        {"value": "one"},
        invocation_id="provider-call-1",
    )
    second = await tester.test_tool(
        "create_task",
        {"value": "two"},
        invocation_id="provider-call-2",
    )

    assert first.success is False
    assert first.result["operation_status"] == "uncertain"
    assert first.result["effect_status"] == "unknown"
    assert second.success is False
    assert second.result["error"] == "tool_execution_reconciliation_required"
    assert second.result["effect_status"] == "not_started"
    assert entered == ["one"]


@pytest.mark.asyncio
async def test_tool_tester_rejects_handler_without_matching_provenance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_settings(monkeypatch)
    script = importlib.import_module("scripts.test_tools")
    entered: list[dict[str, Any]] = []

    async def unbound_handler(params: Any) -> None:
        entered.append(dict(params.arguments))
        await params.result_callback({"ok": True})

    tools_module = importlib.import_module("voice_agent.tools")
    monkeypatch.setattr(
        tools_module,
        "get_all_tools",
        lambda **_: [
            {
                "type": "function",
                "function": {
                    "name": "create_task",
                    "description": "synthetic mutation",
                    "parameters": {
                        "type": "object",
                        "properties": {"value": {"type": "string"}},
                        "additionalProperties": False,
                    },
                },
            }
        ],
    )
    monkeypatch.setattr(
        tools_module,
        "get_tool_handlers",
        lambda **_: {"create_task": unbound_handler},
    )

    tester = script.PipecatToolTester()
    result = await tester.test_tool(
        "create_task",
        {"value": "one"},
        invocation_id="provider-call-1",
    )

    assert result.success is False
    assert result.result["operation_status"] == "unknown"
    assert result.result["effect_status"] == "unknown"
    assert result.result["uncertain"] is True
    assert tester.execution_session.is_closed is True
    assert entered == []


@pytest.mark.asyncio
async def test_tool_tester_rejects_closed_execution_session_without_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_settings(monkeypatch)
    script = importlib.import_module("scripts.test_tools")
    calls = _install_callback_payload_server(monkeypatch, {"ok": True})

    tester = script.PipecatToolTester()
    tester.initialize()
    tester.close()
    with pytest.raises(RuntimeError, match="closed"):
        await tester.test_tool(
            "create_task",
            {"value": "one"},
            invocation_id="provider-call-1",
        )

    assert calls == []


@pytest.mark.asyncio
async def test_tool_tester_does_not_replay_cached_payload_to_wrong_owner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_settings(monkeypatch)
    script = importlib.import_module("scripts.test_tools")
    effects: list[str] = []

    async def handler(value: str, **kwargs: Any) -> dict[str, Any]:
        effects.append(value)
        return {"value": value}

    _install_real_synthetic_server(monkeypatch, handler=handler)
    first_tester = script.PipecatToolTester()
    first = await first_tester.test_tool(
        "create_task",
        {"value": "one"},
        invocation_id="provider-call-1",
    )
    wrong_owner_handler = first_tester.handlers["create_task"]
    tools_module = importlib.import_module("voice_agent.tools")
    monkeypatch.setattr(
        tools_module,
        "get_tool_handlers",
        lambda **_: {"create_task": wrong_owner_handler},
    )

    second_tester = script.PipecatToolTester()
    second = await second_tester.test_tool(
        "create_task",
        {"value": "one"},
        invocation_id="provider-call-1",
    )

    assert first.success is True
    assert first.result == {"value": "one"}
    assert second.success is False
    assert second.result != first.result
    assert second.result["error"] == "tool_handler_provenance_invalid"
    assert effects == ["one"]


@pytest.mark.asyncio
async def test_tool_tester_does_not_replay_cached_payload_after_owner_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_settings(monkeypatch)
    script = importlib.import_module("scripts.test_tools")
    effects: list[str] = []

    async def handler(value: str, **kwargs: Any) -> dict[str, Any]:
        effects.append(value)
        return {"value": value}

    _install_real_synthetic_server(monkeypatch, handler=handler)
    tester = script.PipecatToolTester()
    first = await tester.test_tool(
        "create_task",
        {"value": "one"},
        invocation_id="provider-call-1",
    )
    tester.close()

    assert first.success is True
    with pytest.raises(RuntimeError, match="closed"):
        await tester.test_tool(
            "create_task",
            {"value": "one"},
            invocation_id="provider-call-1",
        )
    assert effects == ["one"]


@pytest.mark.asyncio
async def test_tool_tester_instances_do_not_share_mutation_sessions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_settings(monkeypatch)
    script = importlib.import_module("scripts.test_tools")
    effects: list[str] = []

    async def handler(value: str, **kwargs: Any) -> dict[str, Any]:
        effects.append(value)
        return {"value": value}

    _install_real_synthetic_server(monkeypatch, handler=handler)

    first_tester = script.PipecatToolTester()
    second_tester = script.PipecatToolTester()
    first = await first_tester.test_tool(
        "create_task",
        {"value": "one"},
        invocation_id="provider-call-1",
    )
    second = await second_tester.test_tool(
        "create_task",
        {"value": "one"},
        invocation_id="provider-call-1",
    )

    assert first.success is True
    assert second.success is True
    assert effects == ["one", "one"]


@pytest.mark.asyncio
async def test_chat_reuses_one_client_across_two_turns(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _install_settings(monkeypatch)
    settings.openai_model = "test-model"
    settings.openai_api_key = "test-key"
    FakeAsyncOpenAI.instances.clear()
    context_module = importlib.import_module("voice_agent.context")
    script = importlib.import_module("scripts.pipecat_chat")
    _install_callback_payload_server(monkeypatch, {"ok": True})
    _install_legacy_pipecat_modules(monkeypatch)
    monkeypatch.setattr(
        context_module,
        "build_system_prompt_with_context",
        lambda base_prompt, **_: base_prompt,
    )
    monkeypatch.setattr(type(settings), "get_system_prompt", lambda self: "base prompt")

    class TextOnlyCompletions(FakeChatCompletions):
        async def create(self, **kwargs: Any) -> FakeCompletion:
            self.owner.requests.append(deepcopy(kwargs))
            return FakeCompletion(FakeMessage(content=f"done-{len(self.owner.requests)}"))

    class TextOnlyClient(FakeAsyncOpenAI):
        def __init__(self, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            self.chat = types.SimpleNamespace(completions=TextOnlyCompletions(self))

    openai_module = importlib.import_module("openai")
    monkeypatch.setattr(openai_module, "AsyncOpenAI", TextOnlyClient)

    agent = script.PipecatChatAgent()
    await agent.initialize()
    assert await agent.chat("first") == "done-1"
    assert await agent.chat("second") == "done-2"
    await agent.aclose()

    assert len(FakeAsyncOpenAI.instances) == 1
    assert len(FakeAsyncOpenAI.instances[0].requests) == 2
    assert FakeAsyncOpenAI.instances[0].closed is True


@pytest.mark.asyncio
async def test_chat_clear_keeps_session_and_fence_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _install_settings(monkeypatch)
    monkeypatch.setenv("VOICE_AGENT_TOOL_TIMEOUT_SECONDS", "0.01")
    entered: list[str] = []

    async def handler(value: str, **kwargs: Any) -> dict[str, Any]:
        entered.append(value)
        import asyncio

        await asyncio.sleep(0.05)
        return {"value": value}

    _install_real_synthetic_server(monkeypatch, handler=handler)

    class TimeoutThenFenceClient(SequenceAsyncOpenAI):
        responses = [
            FakeMessage(
                tool_calls=[
                    FakeToolCall(
                        "provider-call-1",
                        FakeFunction("create_task", json.dumps({"value": "one"})),
                    )
                ]
            ),
            FakeMessage(content="first done"),
            FakeMessage(
                tool_calls=[
                    FakeToolCall(
                        "provider-call-2",
                        FakeFunction("create_task", json.dumps({"value": "two"})),
                    )
                ]
            ),
            FakeMessage(content="second done"),
        ]

    script = _configure_chat(monkeypatch, settings, TimeoutThenFenceClient)

    agent = script.PipecatChatAgent()
    await agent.initialize()
    session = agent.execution_session
    assert await agent.chat("first") == "first done"
    agent.clear_history()
    assert [message["role"] for message in agent.messages] == ["system"]
    assert await agent.chat("second") == "second done"
    await agent.aclose()

    assert agent.execution_session is session
    assert session.snapshot().mutation_fenced is True
    fenced_messages = [
        message
        for message in agent.messages
        if message.get("role") == "tool" and message.get("tool_call_id") == "provider-call-2"
    ]
    assert len(fenced_messages) == 1
    fenced_payload = json.loads(fenced_messages[0]["content"])
    assert fenced_payload["error"] == "tool_execution_reconciliation_required"
    assert fenced_payload["effect_status"] == "not_started"
    assert entered == ["one"]


@pytest.mark.asyncio
async def test_chat_replays_same_id_and_arguments_without_second_mutation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _install_settings(monkeypatch)
    effects: list[str] = []

    async def handler(value: str, **kwargs: Any) -> dict[str, Any]:
        effects.append(value)
        return {"value": value}

    _install_real_synthetic_server(monkeypatch, handler=handler)

    class ReplayClient(SequenceAsyncOpenAI):
        responses = [
            FakeMessage(
                tool_calls=[
                    FakeToolCall(
                        "provider-call-1",
                        FakeFunction("create_task", json.dumps({"value": "one"})),
                    )
                ]
            ),
            FakeMessage(content="first done"),
            FakeMessage(
                tool_calls=[
                    FakeToolCall(
                        "provider-call-1",
                        FakeFunction("create_task", json.dumps({"value": "one"})),
                    )
                ]
            ),
            FakeMessage(content="second done"),
        ]

    script = _configure_chat(monkeypatch, settings, ReplayClient)
    agent = script.PipecatChatAgent()
    await agent.initialize()
    first = await agent.chat("first")
    second = await agent.chat("second")
    await agent.aclose()

    assert (first, second) == ("first done", "second done")
    replay_payloads = [
        json.loads(message["content"])
        for message in agent.messages
        if message.get("role") == "tool" and message.get("tool_call_id") == "provider-call-1"
    ]
    assert len(replay_payloads) == 2
    assert replay_payloads[0] == replay_payloads[1]
    assert effects == ["one"]


@pytest.mark.asyncio
async def test_chat_reports_conflict_for_same_id_with_changed_arguments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _install_settings(monkeypatch)
    effects: list[str] = []

    async def handler(value: str, **kwargs: Any) -> dict[str, Any]:
        effects.append(value)
        return {"value": value}

    _install_real_synthetic_server(monkeypatch, handler=handler)

    class ConflictClient(SequenceAsyncOpenAI):
        responses = [
            FakeMessage(
                tool_calls=[
                    FakeToolCall(
                        "provider-call-1",
                        FakeFunction("create_task", json.dumps({"value": "one"})),
                    )
                ]
            ),
            FakeMessage(content="first done"),
            FakeMessage(
                tool_calls=[
                    FakeToolCall(
                        "provider-call-1",
                        FakeFunction("create_task", json.dumps({"value": "two"})),
                    )
                ]
            ),
            FakeMessage(content="second done"),
        ]

    script = _configure_chat(monkeypatch, settings, ConflictClient)
    agent = script.PipecatChatAgent()
    await agent.initialize()
    assert await agent.chat("first") == "first done"
    assert await agent.chat("second") == "second done"
    await agent.aclose()

    conflict_messages = [
        message
        for message in agent.messages
        if message.get("role") == "tool" and message.get("tool_call_id") == "provider-call-1"
    ]
    payload = json.loads(conflict_messages[-1]["content"])
    assert payload["error"] == "tool_invocation_conflict"
    assert payload["effect_status"] == "not_started"
    assert effects == ["one"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("first_preface", "second_preface"),
    [(None, None), ("Vou conferir esse dado.", "Vou conferir o outro dado.")],
)
async def test_chat_preserves_complete_tool_history_across_turns(
    monkeypatch: pytest.MonkeyPatch,
    first_preface: str | None,
    second_preface: str | None,
) -> None:
    settings = _install_settings(monkeypatch)
    _install_callback_payload_server(monkeypatch, {"answer": 42})

    class HistoryClient(SequenceAsyncOpenAI):
        responses = [
            FakeMessage(
                content=first_preface,
                tool_calls=[
                    FakeToolCall(
                        "provider-call-1",
                        FakeFunction("create_task", json.dumps({"value": "one"})),
                    )
                ]
            ),
            FakeMessage(content="first done"),
            FakeMessage(
                content=second_preface,
                tool_calls=[
                    FakeToolCall(
                        "provider-call-2",
                        FakeFunction("create_task", json.dumps({"value": "two"})),
                    )
                ]
            ),
            FakeMessage(content="second done"),
        ]

    script = _configure_chat(monkeypatch, settings, HistoryClient)
    agent = script.PipecatChatAgent()
    await agent.initialize()
    assert await agent.chat("first") == "first done"
    assert await agent.chat("second") == "second done"
    await agent.aclose()

    assert [message["role"] for message in agent.messages] == [
        "system",
        "user",
        "assistant",
        "tool",
        "assistant",
        "user",
        "assistant",
        "tool",
        "assistant",
    ]
    assert agent.messages[2]["tool_calls"] == [
        {
            "id": "provider-call-1",
            "type": "function",
            "function": {
                "name": "create_task",
                "arguments": json.dumps({"value": "one"}),
            },
        }
    ]
    assert agent.messages[6]["tool_calls"] == [
        {
            "id": "provider-call-2",
            "type": "function",
            "function": {
                "name": "create_task",
                "arguments": json.dumps({"value": "two"}),
            },
        }
    ]
    assert json.loads(agent.messages[3]["content"]) == {"answer": 42}
    assert json.loads(agent.messages[7]["content"]) == {"answer": 42}
    assistant_contents = [
        message.get("content") for message in agent.messages if message["role"] == "assistant"
    ]
    assert assistant_contents == [
        first_preface,
        "first done",
        second_preface,
        "second done",
    ]
    second_turn_messages = FakeAsyncOpenAI.instances[-1].requests[2]["messages"]
    assert second_turn_messages == agent.messages[:6]
    assert second_turn_messages[-2:] == [
        {"role": "assistant", "content": "first done"},
        {"role": "user", "content": "second"},
    ]


@pytest.mark.asyncio
async def test_chat_rejects_invalid_second_tool_id_before_first_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _install_settings(monkeypatch)
    effects: list[str] = []

    async def handler(value: str, **kwargs: Any) -> dict[str, Any]:
        effects.append(value)
        return {"value": value}

    _install_real_synthetic_server(monkeypatch, handler=handler)

    class InvalidSecondIdClient(SequenceAsyncOpenAI):
        responses = [
            FakeMessage(
                tool_calls=[
                    FakeToolCall(
                        "provider-call-1",
                        FakeFunction("create_task", json.dumps({"value": "one"})),
                    ),
                    FakeToolCall(
                        "",
                        FakeFunction("create_task", json.dumps({"value": "two"})),
                    ),
                ]
            )
        ]

    script = _configure_chat(monkeypatch, settings, InvalidSecondIdClient)
    agent = script.PipecatChatAgent()
    await agent.initialize()
    with pytest.raises(Exception, match="invalid_tool_call_id"):
        await agent.chat("run")

    assert effects == []
    assert agent.execution_session.is_closed is True
    assert FakeAsyncOpenAI.instances[-1].closed is True
    await agent.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tool_call",
    [
        FakeToolCall("provider-call-1", FakeFunction("create_task", "{}"), type="custom"),
        FakeToolCall("", FakeFunction("create_task", "{}")),
        FakeToolCall(" provider-call-1 ", FakeFunction("create_task", "{}")),
        FakeToolCall(123, FakeFunction("create_task", "{}")),
        FakeToolCall("provider-call-1", FakeFunction("", "{}")),
        FakeToolCall("provider-call-1", FakeFunction(" create_task", "{}")),
        FakeToolCall("provider-call-1", FakeFunction(123, "{}")),
    ],
)
async def test_chat_rejects_invalid_tool_call_envelope_before_entry(
    monkeypatch: pytest.MonkeyPatch,
    tool_call: FakeToolCall,
) -> None:
    settings = _install_settings(monkeypatch)
    calls = _install_callback_payload_server(monkeypatch, {"ok": True})

    class InvalidEnvelopeClient(SequenceAsyncOpenAI):
        responses = [FakeMessage(tool_calls=[tool_call])]

    script = _configure_chat(monkeypatch, settings, InvalidEnvelopeClient)
    agent = script.PipecatChatAgent()
    await agent.initialize()
    with pytest.raises(Exception, match="tool"):
        await agent.chat("run")

    assert calls == []
    assert agent.execution_session.is_closed is True
    assert FakeAsyncOpenAI.instances[-1].closed is True
    await agent.aclose()


@pytest.mark.asyncio
async def test_chat_rejects_handler_without_matching_provenance(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _install_settings(monkeypatch)
    entered: list[dict[str, Any]] = []

    async def unbound_handler(params: Any) -> None:
        entered.append(dict(params.arguments))
        await params.result_callback({"ok": True})

    tools_module = importlib.import_module("voice_agent.tools")
    monkeypatch.setattr(
        tools_module,
        "get_all_tools",
        lambda **_: [
            {
                "type": "function",
                "function": {
                    "name": "create_task",
                    "description": "synthetic mutation",
                    "parameters": {
                        "type": "object",
                        "properties": {"value": {"type": "string"}},
                        "additionalProperties": False,
                    },
                },
            }
        ],
    )
    monkeypatch.setattr(
        tools_module,
        "get_tool_handlers",
        lambda **_: {"create_task": unbound_handler},
    )

    class UnboundHandlerClient(SequenceAsyncOpenAI):
        responses = [
            FakeMessage(
                tool_calls=[
                    FakeToolCall(
                        "provider-call-1",
                        FakeFunction("create_task", json.dumps({"value": "one"})),
                    )
                ]
            )
        ]

    script = _configure_chat(monkeypatch, settings, UnboundHandlerClient)
    agent = script.PipecatChatAgent()
    await agent.initialize()
    with pytest.raises(Exception, match="tool_handler_provenance_invalid"):
        await agent.chat("run")

    assert entered == []
    assert agent.execution_session.is_closed is True
    assert FakeAsyncOpenAI.instances[-1].closed is True
    await agent.aclose()


@pytest.mark.asyncio
async def test_chat_rejects_closed_execution_session_without_entry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _install_settings(monkeypatch)
    calls = _install_callback_payload_server(monkeypatch, {"ok": True})

    class ClosedSessionClient(SequenceAsyncOpenAI):
        responses = [
            FakeMessage(
                tool_calls=[
                    FakeToolCall(
                        "provider-call-1",
                        FakeFunction("create_task", json.dumps({"value": "one"})),
                    )
                ]
            )
        ]

    script = _configure_chat(monkeypatch, settings, ClosedSessionClient)
    agent = script.PipecatChatAgent()
    await agent.initialize()
    agent.execution_session.close()
    with pytest.raises(Exception, match="tool_execution_session_closed"):
        await agent.chat("run")

    assert calls == []
    assert agent.execution_session.is_closed is True
    assert FakeAsyncOpenAI.instances[-1].closed is True
    await agent.aclose()


@pytest.mark.asyncio
async def test_chat_does_not_replay_cached_payload_to_wrong_owner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _install_settings(monkeypatch)
    effects: list[str] = []

    async def handler(value: str, **kwargs: Any) -> dict[str, Any]:
        effects.append(value)
        return {"value": value}

    _install_real_synthetic_server(monkeypatch, handler=handler)

    class SingleToolTurnClient(SequenceAsyncOpenAI):
        responses = [
            FakeMessage(
                tool_calls=[
                    FakeToolCall(
                        "provider-call-1",
                        FakeFunction("create_task", json.dumps({"value": "one"})),
                    )
                ]
            ),
            FakeMessage(content="done"),
        ]

    script = _configure_chat(monkeypatch, settings, SingleToolTurnClient)
    first_agent = script.PipecatChatAgent()
    await first_agent.initialize()
    assert await first_agent.chat("first") == "done"
    wrong_owner_handler = first_agent.handlers["create_task"]

    second_agent = script.PipecatChatAgent()
    await second_agent.initialize()
    second_agent.handlers["create_task"] = wrong_owner_handler
    with pytest.raises(Exception, match="tool_handler_provenance_invalid"):
        await second_agent.chat("second")

    assert first_agent.execution_session is not second_agent.execution_session
    assert effects == ["one"]
    assert second_agent.execution_session.is_closed is True
    assert FakeAsyncOpenAI.instances[-1].closed is True
    await first_agent.aclose()
    await second_agent.aclose()


@pytest.mark.asyncio
async def test_chat_does_not_replay_cached_payload_after_owner_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = _install_settings(monkeypatch)
    effects: list[str] = []

    async def handler(value: str, **kwargs: Any) -> dict[str, Any]:
        effects.append(value)
        return {"value": value}

    _install_real_synthetic_server(monkeypatch, handler=handler)

    class ReusedIdClient(SequenceAsyncOpenAI):
        responses = [
            FakeMessage(
                tool_calls=[
                    FakeToolCall(
                        "provider-call-1",
                        FakeFunction("create_task", json.dumps({"value": "one"})),
                    )
                ]
            ),
            FakeMessage(content="done"),
            FakeMessage(
                tool_calls=[
                    FakeToolCall(
                        "provider-call-1",
                        FakeFunction("create_task", json.dumps({"value": "one"})),
                    )
                ]
            ),
        ]

    script = _configure_chat(monkeypatch, settings, ReusedIdClient)
    agent = script.PipecatChatAgent()
    await agent.initialize()
    assert await agent.chat("first") == "done"
    agent.execution_session.close()
    with pytest.raises(Exception, match="tool_execution_session_closed"):
        await agent.chat("second")

    assert effects == ["one"]
    assert agent.execution_session.is_closed is True
    assert FakeAsyncOpenAI.instances[-1].closed is True
    await agent.aclose()


def _install_direct_handler(monkeypatch: pytest.MonkeyPatch, handler: Callable[..., Any]) -> None:
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", "create_task")
    tools_module = importlib.import_module("voice_agent.tools")
    execution = importlib.import_module("voice_agent.tools._execution")

    def get_tool_handlers(**kwargs: Any) -> dict[str, Any]:
        session = kwargs.get("execution_session")
        if session is not None:
            execution.bind_handler_provenance(handler, session)
        return {"create_task": handler}

    monkeypatch.setattr(
        tools_module,
        "get_all_tools",
        lambda **_: [
            {
                "type": "function",
                "function": {
                    "name": "create_task",
                    "description": "synthetic mutation",
                    "parameters": {
                        "type": "object",
                        "properties": {"value": {"type": "string"}},
                        "additionalProperties": False,
                    },
                },
            }
        ],
    )
    monkeypatch.setattr(tools_module, "get_tool_handlers", get_tool_handlers)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "expected_error"),
    [
        ("missing_callback", "tool_callback_count_invalid"),
        ("multiple_callbacks", "tool_callback_count_invalid"),
        ("intermediate_callback", "tool_callback_properties_unsupported"),
        ("after_entry_exception", "tool_execution_protocol_fault"),
    ],
)
async def test_tool_tester_protocol_fault_closes_owner(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    expected_error: str,
) -> None:
    _install_settings(monkeypatch)
    script = importlib.import_module("scripts.test_tools")
    entered: list[str] = []

    async def handler(params: Any) -> None:
        entered.append(mode)
        if mode == "multiple_callbacks":
            await params.result_callback({"first": True})
            await params.result_callback({"second": True})
        if mode == "intermediate_callback":
            await params.result_callback({"first": True}, properties={"transient": True})
        if mode == "after_entry_exception":
            raise RuntimeError("synthetic boom")

    _install_direct_handler(monkeypatch, handler)

    tester = script.PipecatToolTester()
    result = await tester.test_tool(
        "create_task",
        {"value": "one"},
        invocation_id="provider-call-1",
    )

    assert result.success is False
    assert result.error == expected_error
    assert result.result["operation_status"] == "unknown"
    assert result.result["effect_status"] == "unknown"
    assert result.result["uncertain"] is True
    assert result.result["retryable"] is False
    assert tester.execution_session.is_closed is True
    assert entered == [mode]
    with pytest.raises(RuntimeError, match="closed"):
        await tester.test_tool(
            "create_task",
            {"value": "two"},
            invocation_id="provider-call-2",
        )
    assert entered == [mode]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "expected_error"),
    [
        ("missing_callback", "tool_callback_count_invalid"),
        ("multiple_callbacks", "tool_callback_count_invalid"),
        ("intermediate_callback", "tool_callback_properties_unsupported"),
    ],
)
@pytest.mark.parametrize("close_fails", [False, True])
async def test_chat_protocol_fault_closes_owner(
    monkeypatch: pytest.MonkeyPatch,
    mode: str,
    expected_error: str,
    close_fails: bool,
) -> None:
    settings = _install_settings(monkeypatch)
    entered: list[str] = []

    async def handler(params: Any) -> None:
        entered.append(mode)
        if mode == "multiple_callbacks":
            await params.result_callback({"first": True})
            await params.result_callback({"second": True})
        if mode == "intermediate_callback":
            await params.result_callback({"first": True}, properties={"transient": True})

    _install_direct_handler(monkeypatch, handler)

    class ProtocolFaultClient(SequenceAsyncOpenAI):
        responses = [
            FakeMessage(
                tool_calls=[
                    FakeToolCall(
                        "provider-call-1",
                        FakeFunction("create_task", json.dumps({"value": "one"})),
                    )
                ]
            )
        ]

        async def close(self) -> None:
            await super().close()
            if close_fails:
                raise RuntimeError("synthetic SDK close failure")

    script = _configure_chat(monkeypatch, settings, ProtocolFaultClient)
    agent = script.PipecatChatAgent()
    await agent.initialize()
    with pytest.raises(script.ToolProtocolFault, match=expected_error) as caught:
        await agent.chat("run")

    assert caught.value.payload["operation_status"] == "unknown"
    assert caught.value.payload["effect_status"] == "unknown"
    assert caught.value.payload["uncertain"] is True
    assert caught.value.payload["retryable"] is False
    assert entered == [mode]
    assert agent.execution_session.is_closed is True
    assert FakeAsyncOpenAI.instances[-1].closed is True
    assert len(FakeAsyncOpenAI.instances[-1].requests) == 1
    with pytest.raises(RuntimeError, match="closed"):
        await agent.chat("again")
    assert entered == [mode]
    await agent.aclose()


@pytest.mark.asyncio
async def test_tool_tester_preserves_callback_diagnostic_when_handler_returns_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_settings(monkeypatch)
    script = importlib.import_module("scripts.test_tools")
    callback_payload = {
        "error": "tool_execution_uncertain",
        "operation_status": "uncertain",
        "effect_status": "unknown",
        "attempt_id": "attempt-1",
        "uncertain": True,
        "retryable": False,
    }

    async def handler(params: Any) -> dict[str, bool]:
        await params.result_callback(callback_payload)
        return {"invalid_return": True}

    _install_direct_handler(monkeypatch, handler)

    tester = script.PipecatToolTester()
    result = await tester.test_tool(
        "create_task",
        {"value": "one"},
        invocation_id="provider-call-1",
    )

    assert result.success is False
    assert result.error == "tool_handler_returned_value"
    assert result.result["operation_status"] == "unknown"
    assert result.result["effect_status"] == "unknown"
    assert result.result["callback_payload"] == callback_payload
    assert tester.execution_session.is_closed is True


@pytest.mark.asyncio
async def test_tool_tester_invalid_callback_payload_is_unknown_not_not_started(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_settings(monkeypatch)
    script = importlib.import_module("scripts.test_tools")

    async def handler(params: Any) -> None:
        await params.result_callback({"value": float("nan")})

    _install_direct_handler(monkeypatch, handler)

    tester = script.PipecatToolTester()
    result = await tester.test_tool(
        "create_task",
        {"value": "one"},
        invocation_id="provider-call-1",
    )

    assert result.success is False
    assert result.error == "tool_callback_payload_invalid"
    assert result.result["operation_status"] == "unknown"
    assert result.result["effect_status"] == "unknown"
    assert result.result["uncertain"] is True
    assert tester.execution_session.is_closed is True


@pytest.mark.asyncio
async def test_tool_tester_cancellation_propagates_after_owner_revocation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_settings(monkeypatch)
    script = importlib.import_module("scripts.test_tools")
    import asyncio

    entered = asyncio.Event()
    release = asyncio.Event()

    async def handler(params: Any) -> None:
        entered.set()
        await release.wait()
        await params.result_callback({"ok": True})

    _install_direct_handler(monkeypatch, handler)

    tester = script.PipecatToolTester()
    task = asyncio.create_task(
        tester.test_tool(
            "create_task",
            {"value": "one"},
            invocation_id="provider-call-1",
        )
    )
    await asyncio.wait_for(entered.wait(), timeout=1)
    task.cancel()
    try:
        with pytest.raises(asyncio.CancelledError):
            await task
        assert tester.execution_session.is_closed is True
    finally:
        release.set()


@pytest.mark.asyncio
@pytest.mark.parametrize("raw_args", ["null", "[1, 2]", '"text"', '{"value": NaN}'])
async def test_main_async_rejects_non_object_or_non_finite_args_without_entry(
    monkeypatch: pytest.MonkeyPatch,
    raw_args: str,
) -> None:
    script = importlib.import_module("scripts.test_tools")
    entered: list[bool] = []
    closed: list[bool] = []

    class FakeTester:
        async def test_tool(self, tool_name: str, arguments: dict[str, Any]) -> Any:
            entered.append(True)
            return script.ToolTestResult(
                tool_name=tool_name,
                success=True,
                duration_ms=0,
                result=arguments,
            )

        def close(self) -> None:
            closed.append(True)

    monkeypatch.setattr(script, "PipecatToolTester", FakeTester)

    exit_code = await script.main_async(
        argparse.Namespace(
            list=False,
            tool="create_task",
            args=raw_args,
            category=None,
            verbose=False,
        )
    )

    assert exit_code == 1
    assert entered == []
    assert closed == [True]


@pytest.mark.asyncio
async def test_main_async_closes_tester_when_argument_parsing_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    script = importlib.import_module("scripts.test_tools")
    closed: list[bool] = []

    class FakeTester:
        def close(self) -> None:
            closed.append(True)

    monkeypatch.setattr(script, "PipecatToolTester", FakeTester)

    exit_code = await script.main_async(
        argparse.Namespace(
            list=False,
            tool="synthetic_mutation",
            args="{not-json",
            category=None,
            verbose=False,
        )
    )

    assert exit_code == 1
    assert closed == [True]


# Parent-owned command-path regressions. Keep independent of adapter fixtures.


@pytest.mark.parametrize("script_name", ["test_tools.py", "pipecat_chat.py"])
def test_command_script_import_resolves_shared_bridge_without_pythonpath(
    script_name: str,
) -> None:
    import subprocess

    repo_root = Path(__file__).resolve().parents[1]
    probe = """
import runpy
import socket
import sys
from dotenv.main import DotEnv
from pydantic_settings import BaseSettings

def forbidden(*args, **kwargs):
    raise AssertionError('isolated CLI import attempted dotenv or network I/O')

original_init = BaseSettings.__init__
def isolated_init(self, *args, **kwargs):
    kwargs['_env_file'] = None
    original_init(self, *args, **kwargs)

BaseSettings.__init__ = isolated_init
DotEnv._get_stream = forbidden
socket.socket.connect = forbidden
socket.socket.connect_ex = forbidden
socket.create_connection = forbidden
runpy.run_path(sys.argv[1], run_name='cli_import_probe')
"""
    result = subprocess.run(
        [sys.executable, "-I", "-B", "-c", probe, str(repo_root / "scripts" / script_name)],
        cwd=repo_root,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("stage", ["catalog", "handlers"])
def test_command_actual_tester_partial_initialization_closes_acquired_session(
    monkeypatch: pytest.MonkeyPatch,
    stage: str,
) -> None:
    _install_settings(monkeypatch)
    script = importlib.import_module("scripts.test_tools")
    tools_module = importlib.import_module("voice_agent.tools")

    def catalog(**kwargs: object) -> list[dict[str, object]]:
        if stage == "catalog":
            raise RuntimeError("synthetic catalog acquisition failure")
        return []

    def handlers(**kwargs: object) -> dict[str, object]:
        raise RuntimeError("synthetic handlers acquisition failure")

    monkeypatch.setattr(tools_module, "get_all_tools", catalog)
    monkeypatch.setattr(tools_module, "get_tool_handlers", handlers)
    tester = script.PipecatToolTester()
    try:
        with pytest.raises(RuntimeError, match="acquisition failure"):
            tester.initialize()
        session = tester.execution_session
        assert session is not None and session.is_closed
        with pytest.raises(RuntimeError, match="closed"):
            tester.initialize()
        assert tester.execution_session is session
    finally:
        tester.close()
@dataclass
class _CommandResult:
    success: bool
    tool_name: str = "synthetic"
    duration_ms: float = 0.0
    result: object = None
    error: str | None = None


class _CommandTester:
    def __init__(self, results: list[_CommandResult]) -> None:
        self.results = results
        self.close_count = 0
        self.operations: list[str] = []
        self.arguments_received: list[object] = []
        self.failure: str | None = None

    def initialize(self) -> None:
        if self.failure == "initialize":
            raise RuntimeError("synthetic initialization failure")

    def list_tools_by_category(self) -> dict[str, list[str]]:
        self.initialize()
        self.operations.append("list")
        return {"utility": ["synthetic"]}

    async def test_tool(self, name: str, arguments: object = None) -> _CommandResult:
        self.initialize()
        self.operations.append("tool")
        self.arguments_received.append(arguments)
        if self.failure == "dispatch":
            raise RuntimeError("synthetic dispatch failure")
        return self.results[0]

    async def test_category(self, category: str) -> list[_CommandResult]:
        self.initialize()
        self.operations.append(category)
        return self.results

    def close(self) -> None:
        self.close_count += 1
        if self.failure == "close":
            raise RuntimeError("synthetic cleanup failure")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("branch", "outcomes", "expected_status"),
    [
        ("list", [], 0),
        ("tool", [True], 0),
        ("tool", [False], 1),
        ("category", [True, True], 0),
        ("category", [True, False], 1),
        ("category", [], 1),
        ("default", [True], 0),
        ("default", [False], 1),
        ("default", [], 1),
    ],
)
async def test_command_tester_status_and_finalization_for_all_branches(
    monkeypatch: pytest.MonkeyPatch,
    branch: str,
    outcomes: list[bool],
    expected_status: int,
) -> None:
    script = importlib.import_module("scripts.test_tools")
    tester = _CommandTester([_CommandResult(success=value) for value in outcomes])
    monkeypatch.setattr(script, "PipecatToolTester", lambda: tester)
    status = await script.main_async(
        argparse.Namespace(
            list=branch == "list",
            tool="synthetic" if branch == "tool" else None,
            args=None,
            category="crm" if branch == "category" else None,
            verbose=False,
        )
    )
    assert status == expected_status
    assert tester.close_count == 1
    assert tester.operations == [
        {"list": "list", "tool": "tool", "category": "crm", "default": "utility"}[branch]
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("arguments", [{}, {"value": "one", "nested": [False, None, 3.5]}])
async def test_command_tester_forwards_explicit_valid_argument_object(
    monkeypatch: pytest.MonkeyPatch,
    arguments: dict[str, object],
) -> None:
    script = importlib.import_module("scripts.test_tools")
    tester = _CommandTester([_CommandResult(success=True)])
    monkeypatch.setattr(script, "PipecatToolTester", lambda: tester)
    status = await script.main_async(
        argparse.Namespace(
            list=False, tool="synthetic", args=json.dumps(arguments), category=None, verbose=False
        )
    )
    assert status == 0
    assert tester.arguments_received == [arguments]
    assert tester.close_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "raw_arguments",
    [
        "{bad", "null", "[]", "42", '"text"', "true",
        '{"n": NaN}', '{"n": Infinity}', '{"a": [1, -Infinity]}',
    ],
)
async def test_command_tester_rejects_invalid_json_without_dispatch_and_closes(
    monkeypatch: pytest.MonkeyPatch,
    raw_arguments: str,
) -> None:
    script = importlib.import_module("scripts.test_tools")
    tester = _CommandTester([_CommandResult(success=True)])
    monkeypatch.setattr(script, "PipecatToolTester", lambda: tester)
    status = await script.main_async(
        argparse.Namespace(
            list=False, tool="synthetic", args=raw_arguments, category=None, verbose=False
        )
    )
    assert status != 0
    assert tester.operations == []
    assert tester.close_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["initialize", "dispatch", "close"])
async def test_command_tester_resource_failures_cannot_report_success(
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    script = importlib.import_module("scripts.test_tools")
    tester = _CommandTester([_CommandResult(success=True)])
    tester.failure = failure
    monkeypatch.setattr(script, "PipecatToolTester", lambda: tester)
    try:
        status = await script.main_async(
            argparse.Namespace(
                list=False, tool="synthetic", args=None, category=None, verbose=False
            )
        )
    except RuntimeError:
        # Propagating a fatal error also makes the actual CLI exit nonzero.
        pass
    else:
        assert status != 0
    assert tester.close_count == 1


class _CommandChat:
    def __init__(self, failure: str | None = None) -> None:
        self.actions: list[str] = []
        self.failure = failure

    async def initialize(self) -> None:
        self.actions.append("initialize")
        if self.failure == "initialize":
            raise RuntimeError("synthetic initialization failure")

    async def chat(self, message: str) -> str:
        self.actions.append("chat:" + message)
        if self.failure == "request":
            raise RuntimeError("synthetic completion failure")
        if self.failure == "cancel":
            import asyncio

            raise asyncio.CancelledError
        return "synthetic answer"

    def show_history(self) -> None:
        self.actions.append("history")

    def show_tools(self) -> None:
        self.actions.append("tools")

    def show_context(self) -> None:
        self.actions.append("context")

    def clear_history(self) -> None:
        self.actions.append("clear")

    async def aclose(self) -> None:
        self.actions.append("aclose")

    def close(self) -> None:
        raise AssertionError("run_chat must await full async cleanup")


def _command_install_chat(
    monkeypatch: pytest.MonkeyPatch,
    chat: _CommandChat,
    inputs: list[str],
) -> types.ModuleType:
    script = importlib.import_module("scripts.pipecat_chat")
    remaining = iter(inputs)

    def construct(*, caller_phone: str, log_file: object) -> _CommandChat:
        assert caller_phone == ""
        assert log_file is None
        return chat

    def ask(*args: object, **kwargs: object) -> str:
        try:
            return next(remaining)
        except StopIteration as exc:
            raise EOFError from exc

    monkeypatch.setattr(script, "PipecatChatAgent", construct)
    monkeypatch.setattr(script.Prompt, "ask", ask)
    return script


@pytest.mark.asyncio
@pytest.mark.parametrize("exit_command", ["/quit", "/exit", ":q", ":quit"])
async def test_command_chat_preserves_interactive_commands_and_awaits_cleanup(
    monkeypatch: pytest.MonkeyPatch,
    exit_command: str,
) -> None:
    chat = _CommandChat()
    script = _command_install_chat(
        monkeypatch,
        chat,
        ["", "/history", "/tools", "/context", "/clear", "/unknown", "hello", exit_command],
    )
    await script.run_chat(argparse.Namespace(caller_phone=None, log_file=None))
    assert chat.actions == [
        "initialize", "history", "tools", "context", "clear", "chat:hello", "aclose"
    ]


@pytest.mark.asyncio
async def test_command_chat_eof_awaits_cleanup(monkeypatch: pytest.MonkeyPatch) -> None:
    chat = _CommandChat()
    script = _command_install_chat(monkeypatch, chat, [])
    await script.run_chat(argparse.Namespace(caller_phone=None, log_file=None))
    assert chat.actions == ["initialize", "aclose"]


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["initialize", "request", "cancel"])
async def test_command_chat_failure_and_cancellation_await_cleanup(
    monkeypatch: pytest.MonkeyPatch,
    failure: str,
) -> None:
    import asyncio

    chat = _CommandChat(failure=failure)
    script = _command_install_chat(monkeypatch, chat, ["hello"])
    expected_exception = asyncio.CancelledError if failure == "cancel" else RuntimeError
    with pytest.raises(expected_exception):
        await script.run_chat(argparse.Namespace(caller_phone=None, log_file=None))
    assert chat.actions[-1] == "aclose"
    assert chat.actions.count("aclose") == 1


class _CommandSDK:
    def __init__(self) -> None:
        self.close_count = 0
        self.fail_close = False
        self.request_error: BaseException | None = None
        self.chat = types.SimpleNamespace(completions=self)

    async def create(self, **kwargs: object) -> object:
        if self.request_error is not None:
            raise self.request_error
        return types.SimpleNamespace(
            choices=[types.SimpleNamespace(message=types.SimpleNamespace(
                content="synthetic answer", tool_calls=None
            ))]
        )

    async def close(self) -> None:
        self.close_count += 1
        if self.fail_close:
            raise RuntimeError("synthetic SDK close failure")


def _command_configure_actual_chat(
    monkeypatch: pytest.MonkeyPatch,
    sdk: _CommandSDK,
) -> types.ModuleType:
    settings = _install_settings(monkeypatch)
    settings.openai_api_key = "synthetic-key"
    settings.openai_model = "synthetic-model"
    monkeypatch.setattr(type(settings), "get_system_prompt", lambda self: "synthetic prompt")
    tools_module = importlib.import_module("voice_agent.tools")
    context_module = importlib.import_module("voice_agent.context")
    monkeypatch.setattr(tools_module, "get_all_tools", lambda **kwargs: [])
    monkeypatch.setattr(tools_module, "get_tool_handlers", lambda **kwargs: {})
    monkeypatch.setattr(
        context_module, "build_system_prompt_with_context", lambda *args, **kwargs: "synthetic"
    )
    sdk_module = importlib.import_module("openai")
    monkeypatch.setattr(sdk_module, "AsyncOpenAI", lambda **kwargs: sdk)
    return importlib.import_module("scripts.pipecat_chat")


@pytest.mark.asyncio
async def test_command_actual_chat_close_failure_still_releases_session_and_log_once(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    sdk = _CommandSDK()
    script = _command_configure_actual_chat(monkeypatch, sdk)
    agent = script.PipecatChatAgent(log_file=tmp_path / "transcript.log")
    await agent.initialize()
    session = agent.execution_session
    handle = agent.log_handle
    assert session is not None and not session.is_closed
    assert handle is not None and not handle.closed
    sdk.fail_close = True
    with pytest.raises(RuntimeError, match="SDK close"):
        await agent.aclose()
    assert session.is_closed
    assert handle.closed
    assert sdk.close_count == 1
    await agent.aclose()
    assert sdk.close_count == 1
    with pytest.raises(RuntimeError, match="closed"):
        await agent.initialize()
    with pytest.raises(RuntimeError, match="closed"):
        await agent.chat("must not reopen")


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["open", "header", "user_write", "assistant_write"])
async def test_command_actual_chat_transcript_io_failure_closes_owner(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
    stage: str,
) -> None:
    from io import StringIO

    sdk = _CommandSDK()
    script = _command_configure_actual_chat(monkeypatch, sdk)

    class FailingLog(StringIO):
        def write(self, value: str) -> int:
            if (
                stage == "header"
                or (stage == "user_write" and value.startswith("[user]"))
                or (stage == "assistant_write" and value.startswith("[assistant]"))
            ):
                raise OSError("synthetic log write failure")
            return super().write(value)

    handle = FailingLog()

    def open_log(path: Path, *args: object, **kwargs: object) -> FailingLog:
        if stage == "open":
            raise OSError("synthetic log open failure")
        return handle

    monkeypatch.setattr(Path, "open", open_log)
    agent = script.PipecatChatAgent(log_file=tmp_path / "transcript.log")
    try:
        with pytest.raises(OSError, match="synthetic log"):
            await agent.initialize()
            await agent.chat("synthetic turn")
        if stage != "open":
            assert handle.closed
        assert sdk.close_count == (1 if stage in {"user_write", "assistant_write"} else 0)
        if agent.execution_session is not None:
            assert agent.execution_session.is_closed
        with pytest.raises(RuntimeError, match="closed"):
            await agent.initialize()
    finally:
        # Only test-owned cleanup after the product closure assertions.
        handle.close()
    with pytest.raises(RuntimeError, match="closed"):
        await agent.chat("must not reopen")


@pytest.mark.asyncio
async def test_command_actual_chat_cancelled_sdk_close_still_closes_transcript(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    import asyncio

    class CancelledSDK(_CommandSDK):
        async def close(self) -> None:
            self.close_count += 1
            raise asyncio.CancelledError()

    sdk = CancelledSDK()
    script = _command_configure_actual_chat(monkeypatch, sdk)
    agent = script.PipecatChatAgent(log_file=tmp_path / "transcript.log")
    await agent.initialize()
    handle = agent.log_handle
    try:
        with pytest.raises(asyncio.CancelledError):
            await agent.aclose()
        assert agent.execution_session.is_closed
        assert handle is not None and handle.closed
        assert sdk.close_count == 1
        await agent.aclose()
        assert sdk.close_count == 1
    finally:
        if handle is not None:
            handle.close()


@pytest.mark.asyncio
async def test_command_actual_chat_initialization_cancel_preserved_when_cleanup_fails(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
) -> None:
    import asyncio

    sdk = _CommandSDK()
    sdk.fail_close = True
    script = _command_configure_actual_chat(monkeypatch, sdk)

    def cancel_after_sdk(*args: object, **kwargs: object) -> None:
        if any("LLM:" in str(item) for item in args):
            raise asyncio.CancelledError()

    monkeypatch.setattr(script.console, "print", cancel_after_sdk)
    agent = script.PipecatChatAgent(log_file=tmp_path / "transcript.log")
    with pytest.raises(asyncio.CancelledError):
        await agent.initialize()
    assert agent.execution_session.is_closed
    assert agent.log_handle.closed
    assert sdk.close_count == 1
    with pytest.raises(RuntimeError, match="closed"):
        await agent.initialize()


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["request", "cancel", "cancel_and_close"])
async def test_command_actual_chat_fatal_turn_closes_resources_without_masking_cancellation(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
    failure: str,
) -> None:
    import asyncio

    sdk = _CommandSDK()
    script = _command_configure_actual_chat(monkeypatch, sdk)
    agent = script.PipecatChatAgent(log_file=tmp_path / "transcript.log")
    await agent.initialize()
    session = agent.execution_session
    handle = agent.log_handle
    sdk.request_error = (
        RuntimeError("synthetic request failed")
        if failure == "request"
        else asyncio.CancelledError()
    )
    sdk.fail_close = failure == "cancel_and_close"
    expected_error = RuntimeError if failure == "request" else asyncio.CancelledError
    with pytest.raises(expected_error):
        await agent.chat("synthetic turn")
    # Assertions intentionally precede any explicit test-owned cleanup.
    assert session is not None and session.is_closed
    assert handle is not None and handle.closed
    assert sdk.close_count == 1
    await agent.aclose()
    assert sdk.close_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("stage", ["catalog", "handlers", "prompt", "sdk", "after_sdk"])
async def test_command_actual_chat_partial_initialization_revokes_acquired_resources(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: "Path",
    stage: str,
) -> None:
    sdk = _CommandSDK()
    script = _command_configure_actual_chat(monkeypatch, sdk)
    opened_logs: list[TextIO] = []
    original_open = Path.open
    log_path = tmp_path / "transcript.log"

    def record_open(path: Path, *args: Any, **kwargs: Any) -> TextIO:
        handle = cast(TextIO, original_open(path, *args, **kwargs))
        if path == log_path:
            opened_logs.append(handle)
        return handle

    monkeypatch.setattr(Path, "open", record_open)

    def fail(*args: object, **kwargs: object) -> None:
        raise RuntimeError("synthetic acquisition failure")

    tools_module = importlib.import_module("voice_agent.tools")
    context_module = importlib.import_module("voice_agent.context")
    if stage in {"catalog", "handlers"}:
        monkeypatch.setattr(
            tools_module, "get_all_tools" if stage == "catalog" else "get_tool_handlers", fail
        )
    elif stage == "prompt":
        monkeypatch.setattr(context_module, "build_system_prompt_with_context", fail)
    elif stage == "sdk":
        monkeypatch.setattr(importlib.import_module("openai"), "AsyncOpenAI", fail)
    else:
        def fail_after_sdk(*args: object, **kwargs: object) -> None:
            if any("LLM:" in str(item) for item in args):
                fail()

        monkeypatch.setattr(script.console, "print", fail_after_sdk)

    agent = script.PipecatChatAgent(log_file=log_path)
    with pytest.raises(RuntimeError, match="acquisition"):
        await agent.initialize()
    assert agent.execution_session is not None and agent.execution_session.is_closed
    assert len(opened_logs) == 1 and opened_logs[0].closed
    assert sdk.close_count == (1 if stage == "after_sdk" else 0)
    with pytest.raises(RuntimeError, match="closed"):
        await agent.initialize()
