"""Exercise the real MCP dispatch and Pipecat callback bridge without providers."""

from __future__ import annotations

import json
from dataclasses import replace
from typing import Any
from uuid import UUID

import pytest
from pipecat.frames.frames import FunctionCallResultProperties
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.services.llm_service import FunctionCallParams

from voice_agent.processors.call_continuation import CallContinuationCoordinator
from voice_agent.tools import _create_handler
from voice_agent.tools._crm_scope import ResolvedCrmScope
from voice_agent.tools._execution import ToolExecutionSession, ToolWorkCoordinator
from voice_agent.tools.policy import ToolRuntimeContext
from voice_agent.tools.server import MCPToolsServer


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(MCPToolsServer, "_load_custom_tools", lambda self: None)
    coordinator = ToolWorkCoordinator()
    context = ToolRuntimeContext(environment="testing")
    session = ToolExecutionSession.from_runtime_context(context, coordinator=coordinator)
    instance = MCPToolsServer(
        context=replace(context, execution_session=session), coordinator=coordinator,
    )
    try:
        yield instance
    finally:
        session.close()
        coordinator.shutdown()


async def invoke_callback(server: MCPToolsServer, name: str, arguments: dict[str, Any]):
    callbacks = []

    async def receive(result: Any, **kwargs: Any) -> None:
        callbacks.append((result, kwargs))

    params = FunctionCallParams(
        function_name=name,
        tool_call_id="callback-invocation",
        arguments=arguments,
        llm=None,
        pipeline_worker=None,
        context=LLMContext(),
        result_callback=receive,
    )
    await _create_handler(server, name, server.context)(params)
    assert len(callbacks) == 1
    result, kwargs = callbacks[0]
    # The bridge must keep Pipecat's existing final/run_llm policy defaults.
    assert kwargs == {}
    return result


async def invoke_callback_with_kwargs(
    server: MCPToolsServer,
    name: str,
    arguments: dict[str, Any],
    *,
    coordinator: CallContinuationCoordinator,
    context: ToolRuntimeContext | None = None,
):
    callbacks = []

    async def receive(result: Any, **kwargs: Any) -> None:
        callbacks.append((result, kwargs))

    params = FunctionCallParams(
        function_name=name,
        tool_call_id="callback-invocation",
        arguments=arguments,
        llm=None,
        pipeline_worker=None,
        context=LLMContext(),
        result_callback=receive,
    )
    await _create_handler(
        server,
        name,
        context or server.context,
        continuation_coordinator=coordinator,
    )(params)
    assert len(callbacks) == 1
    return callbacks[0]


@pytest.mark.parametrize(
    ("name", "arguments", "expected"),
    [
        (
            "format_date", {"date_string": "2026-02-30", "format": "brazilian"},
            "Invalid date string: expected a valid YYYY-MM-DD date",
        ),
        (
            "calculate", {"operation": "divide", "a": 10, "b": 0},
            "Division by zero",
        ),
        (
            "calculate", {"operation": "multiply", "a": 1e308, "b": 1e308},
            "Calculation result is not finite",
        ),
    ],
)
async def test_nested_utility_failure_reaches_callback(server, name, arguments, expected):
    assert await invoke_callback(server, name, arguments) == {"error": expected}


@pytest.mark.parametrize(
    "payload",
    [
        {"success": False},
        None,
        {"error": ""},
        {"error": {"token": "top-secret"}},
        {
            "success": False,
            "error": "Database error: token=top-secret phone=+5511999999999",
            "phone": "+5511999999999",
            "operation_status": "succeeded",
            "retryable": True,
            "attempt_id": "untrusted-provider-id",
        },
    ],
)
async def test_read_failure_is_nonempty_without_exposing_provider_payload(server, payload):
    server.tools["get_current_time"]["handler"] = lambda: payload
    result = await invoke_callback(server, "get_current_time", {})
    assert result == {"error": "tool_execution_failed"}
    assert "top-secret" not in json.dumps(result)
    assert "+5511999999999" not in json.dumps(result)


async def test_raised_read_exception_stays_controlled_in_callback_and_logs(server, caplog):
    def fail():
        raise RuntimeError("token=top-secret phone=+5511999999999")

    server.tools["get_current_time"]["handler"] = fail
    result = await invoke_callback(server, "get_current_time", {})
    assert result == {"error": "Tool execution failed: get_current_time"}
    assert "top-secret" not in json.dumps(result) + caplog.text
    assert "+5511999999999" not in json.dumps(result) + caplog.text


async def test_argument_failure_retains_not_started_status_in_callback(server):
    result = await invoke_callback(
        server, "calculate", {"operation": "add", "a": "private-invalid-number", "b": 3},
    )
    assert result["error"]
    assert result["operation_status"] == "failed"
    assert result["effect_status"] == "not_started"
    assert result["uncertain"] is False
    assert result["retryable"] is False
    assert "private-invalid-number" not in json.dumps(result)


@pytest.mark.parametrize(
    ("name", "arguments", "expected"),
    [
        (
            "calculate", {"operation": "add", "a": 2, "b": 3},
            {"operation": "add", "a": 2, "b": 3, "result": 5},
        ),
        (
            "format_date", {"date_string": "2024-02-29", "format": "brazilian"},
            {"value": "29/02/2024"},
        ),
    ],
)
async def test_success_payload_is_unchanged_in_callback(server, name, arguments, expected):
    assert await invoke_callback(server, name, arguments) == expected


async def test_explicit_success_with_unconfigured_sentinel_is_preserved(server):
    sentinel = {
        "success": True,
        "error": "crm_scope_unconfigured",
        "provider_available": False,
        "results": [],
    }
    server.tools["get_current_time"]["handler"] = lambda: sentinel
    assert await invoke_callback(server, "get_current_time", {}) == sentinel


async def test_silent_success_add_customer_fact_sets_callback_properties(server):
    received_arguments: dict[str, Any] = {}
    server.register_tool(
        name="add_customer_fact",
        description="Store customer fact",
        parameters={
            "content": {"type": "string"},
            "fact_type": {"type": "string"},
            "response_mode": {
                "type": "string",
                "enum": ["normal", "silent_on_success"],
                "default": "normal",
            },
        },
        handler=lambda **kwargs: received_arguments.update(kwargs) or {"success": True},
        required=["content", "fact_type"],
        source_module="voice_agent.tools.crm_facts",
    )
    coordinator = CallContinuationCoordinator()
    scoped_context_base = replace(
        server.context,
        crm_scope=ResolvedCrmScope(UUID("11111111-1111-4111-8111-111111111111")),
    )
    execution_session = ToolExecutionSession.from_runtime_context(
        scoped_context_base,
        coordinator=server._coordinator,
    )
    scoped_context = replace(scoped_context_base, execution_session=execution_session)

    try:
        result, kwargs = await invoke_callback_with_kwargs(
            server,
            "add_customer_fact",
            {
                "content": "Prefere jardinagem",
                "fact_type": "preference",
                "response_mode": "silent_on_success",
            },
            coordinator=coordinator,
            context=scoped_context,
        )
    finally:
        execution_session.close()

    assert result == {"success": True}
    assert received_arguments["content"] == "Prefere jardinagem"
    props = kwargs["properties"]
    assert isinstance(props, FunctionCallResultProperties)
    assert props.run_llm is False
    assert props.is_final is True


@pytest.mark.parametrize(
    "payload",
    [
        {"error": "database_unavailable"},
        {"success": False},
        {"success": True, "uncertain": True, "operation_status": "uncertain"},
    ],
)
async def test_silent_mode_does_not_suppress_error_or_uncertain_result(server, payload):
    server.register_tool(
        name="add_customer_fact",
        description="Store customer fact",
        parameters={
            "content": {"type": "string"},
            "fact_type": {"type": "string"},
            "response_mode": {
                "type": "string",
                "enum": ["normal", "silent_on_success"],
                "default": "normal",
            },
        },
        handler=lambda **_kwargs: payload,
        required=["content", "fact_type"],
        source_module="voice_agent.tools.crm_facts",
    )
    coordinator = CallContinuationCoordinator()
    scoped_context_base = replace(
        server.context,
        crm_scope=ResolvedCrmScope(UUID("11111111-1111-4111-8111-111111111111")),
    )
    execution_session = ToolExecutionSession.from_runtime_context(
        scoped_context_base,
        coordinator=server._coordinator,
    )
    scoped_context = replace(scoped_context_base, execution_session=execution_session)

    try:
        _result, kwargs = await invoke_callback_with_kwargs(
            server,
            "add_customer_fact",
            {
                "content": "Prefere jardinagem",
                "fact_type": "preference",
                "response_mode": "silent_on_success",
            },
            coordinator=coordinator,
            context=scoped_context,
        )
    finally:
        execution_session.close()

    props = kwargs["properties"]
    assert isinstance(props, FunctionCallResultProperties)
    assert props.run_llm is None
