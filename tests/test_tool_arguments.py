"""Validate advertised tool arguments before any handler or mutation starts."""

from __future__ import annotations

import copy
import json
from dataclasses import replace
from typing import Any

import pytest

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


async def invoke(server: MCPToolsServer, dispatch: str, name: str, arguments: Any):
    if dispatch == "async":
        return await server.call_tool_async(name, arguments, invocation_id="test-invocation")
    return server.call_tool(name, arguments, invocation_id="test-invocation")


def assert_rejected(result: dict[str, Any]) -> None:
    assert result["success"] is False
    assert result.get("error") or result.get("result", {}).get("error")


@pytest.mark.parametrize("dispatch", ["sync", "async"])
@pytest.mark.parametrize(
    ("name", "arguments"),
    [
        ("get_current_time", {"unexpected": True}),
        ("calculate", {"operation": "add", "a": "2", "b": "3"}),
        ("format_date", {"date_string": "2026-02-30", "format": "brazilian"}),
        ("format_date", {"date_string": "2026-09-21", "format": "unknown"}),
    ],
)
async def test_live_suite_utility_regressions(server, dispatch, name, arguments):
    assert_rejected(await invoke(server, dispatch, name, arguments))


@pytest.mark.parametrize("dispatch", ["sync", "async"])
@pytest.mark.parametrize(
    ("schema", "value"),
    [
        ({"type": "number"}, True),
        ({"type": "number"}, False),
        ({"type": "number"}, "2"),
        ({"type": "number"}, None),
        ({"type": "number"}, float("nan")),
        ({"type": "number"}, float("inf")),
        ({"type": "number"}, float("-inf")),
        ({"type": "integer"}, True),
        ({"type": "integer"}, 1.5),
        ({"type": "string"}, 123),
        ({"type": "boolean"}, 1),
        ({"type": "null"}, "null"),
        ({"type": "object"}, []),
        ({"type": "array"}, {}),
        ({"enum": [1]}, True),
        ({"type": "string", "enum": ["pending", "completed"]}, "unknown-secret"),
        ({}, {"child": float("nan")}),
        ({}, {1: "non-string-key"}),
        ({}, (1, 2)),
        ({}, object()),
    ],
)
async def test_invalid_values_do_not_enter_mutation_handler(server, dispatch, schema, value):
    entered = []
    server.register_tool(
        name="probe", description="Synthetic local mutation",
        parameters={"value": schema}, required=["value"],
        handler=lambda **kwargs: entered.append(kwargs),
        source_module="tests.tool_arguments",
    )
    result = await invoke(server, dispatch, "probe", {"value": value})
    assert_rejected(result)
    assert result["effect_status"] == "not_started"
    assert result["uncertain"] is False
    assert "unknown-secret" not in json.dumps(result)
    assert entered == []
    assert server._coordinator.snapshot()["ordinary_admitted"] == 0


NESTED_SCHEMA = {
    "type": "object",
    "properties": {
        "entries": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"label": {"type": "string"}, "count": {"type": "integer"}},
                "required": ["label", "count"],
                "additionalProperties": False,
            },
        },
        "enabled": {"type": "boolean", "default": True},
    },
    "required": ["entries"],
    "additionalProperties": False,
}


@pytest.mark.parametrize("dispatch", ["sync", "async"])
@pytest.mark.parametrize(
    "arguments",
    [
        {},
        {"payload": {"entries": []}, "undeclared-secret": "secret-value"},
        {"payload": {}},
        {"payload": {"entries": [], "undeclared-secret": "secret-value"}},
        {"payload": {"entries": "not-an-array"}},
        {"payload": {"entries": [{"label": "first"}]}},
        {"payload": {"entries": [{"label": "first", "count": True}]}},
        {"payload": {"entries": [{"label": "first", "count": 1, "extra": 0}]}},
    ],
)
async def test_nested_schema_rejects_before_handler(server, dispatch, arguments):
    entered = []
    server.register_tool(
        name="probe", description="Synthetic nested arguments",
        parameters={"payload": NESTED_SCHEMA}, required=["payload"],
        handler=lambda **kwargs: entered.append(kwargs),
        source_module="tests.tool_arguments",
    )
    result = await invoke(server, dispatch, "probe", arguments)
    assert_rejected(result)
    assert result["effect_status"] == "not_started"
    assert "secret" not in json.dumps(result)
    assert entered == []


@pytest.mark.parametrize("dispatch", ["sync", "async"])
@pytest.mark.parametrize("arguments", [None, [], "private-input", 1])
async def test_argument_root_must_be_object(server, dispatch, arguments):
    result = await invoke(server, dispatch, "get_current_time", arguments)
    assert_rejected(result)
    assert result["effect_status"] == "not_started"
    assert "private-input" not in json.dumps(result)


@pytest.mark.parametrize("dispatch", ["sync", "async"])
async def test_nested_values_are_preserved_without_coercion_or_default_insertion(server, dispatch):
    observed = []

    def handler(**kwargs):
        observed.append(kwargs)
        return {"received": kwargs}

    server.register_tool(
        name="probe", description="Synthetic nested arguments",
        parameters={
            "payload": NESTED_SCHEMA,
            "extra": {"type": "object"},
            "nullable": {"type": ["string", "null"]},
        },
        required=["payload"], handler=handler, source_module="tests.tool_arguments",
    )
    arguments = {
        "payload": {"entries": [{"label": "zero", "count": 0}, {"label": "float", "count": 2.0}]},
        "extra": {"unrestricted": [None, False, 1, 2.5, {"value": "007"}]},
        "nullable": None,
    }
    before = copy.deepcopy(arguments)
    result = await invoke(server, dispatch, "probe", arguments)
    assert result["success"] is True
    assert observed == [before]
    assert arguments == before
    assert result["result"] == {"received": before}
    assert "enabled" not in observed[0]["payload"]


@pytest.mark.parametrize("dispatch", ["sync", "async"])
@pytest.mark.parametrize(
    ("name", "arguments", "expected"),
    [
        (
            "calculate", {"operation": "multiply", "a": 12.5, "b": 8},
            {"operation": "multiply", "a": 12.5, "b": 8, "result": 100.0},
        ),
        (
            "format_date", {"date_string": "2024-02-29", "format": "brazilian"},
            {"value": "29/02/2024"},
        ),
    ],
)
async def test_valid_utility_payloads_stay_unchanged(server, dispatch, name, arguments, expected):
    assert await invoke(server, dispatch, name, arguments) == {"success": True, "result": expected}


@pytest.mark.parametrize("dispatch", ["sync", "async"])
async def test_calculation_overflow_does_not_return_non_json_number(server, dispatch):
    result = await invoke(
        server, dispatch, "calculate", {"operation": "multiply", "a": 1e308, "b": 1e308},
    )
    assert_rejected(result)
    json.dumps(result, allow_nan=False)


async def test_async_handler_validation_precedes_coroutine_entry(server):
    entered = []

    async def handler(value):
        entered.append(value)
        return {"value": value}

    server.register_tool(
        name="probe", description="Synthetic async mutation",
        parameters={"value": {"type": "number"}},
        required=["value"], handler=handler, source_module="tests.tool_arguments",
    )
    rejected = await invoke(server, "async", "probe", {"value": "2"})
    assert_rejected(rejected)
    assert entered == []
    accepted = await invoke(server, "async", "probe", {"value": 2})
    assert accepted["success"] is True
    assert entered == [2]


@pytest.mark.parametrize("dispatch", ["sync", "async"])
async def test_unsupported_schema_assertion_does_not_execute_unvalidated_input(server, dispatch):
    entered = []
    server.register_tool(
        name="probe", description="Unsupported schema constraint",
        parameters={"value": {"type": "number", "minimum": 10}},
        handler=lambda **kwargs: entered.append(kwargs), source_module="tests.tool_arguments",
    )
    result = await invoke(server, dispatch, "probe", {"value": 0})
    assert result["error"] == "tool_argument_schema_unsupported"
    assert result["effect_status"] == "not_started"
    assert entered == []


@pytest.mark.parametrize("dispatch", ["sync", "async"])
async def test_recursive_python_value_is_rejected_without_starting_handler(server, dispatch):
    value: list[Any] = []
    value.append(value)
    result = await invoke(server, dispatch, "calculate", {"operation": "add", "a": value, "b": 1})
    assert result["error"] == "tool_arguments_not_json"
    assert result["effect_status"] == "not_started"
