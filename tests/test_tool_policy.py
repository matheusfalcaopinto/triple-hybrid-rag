from __future__ import annotations

import importlib
import sys
import time
from unittest.mock import MagicMock, patch
from uuid import UUID

import pytest

from voice_agent.tools._crm_scope import ResolvedCrmScope
from voice_agent.tools.policy import ToolRuntimeContext

ORG_A = "11111111-1111-4111-8111-111111111111"


def _fresh_server(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("VOICE_AGENT_TOOL_ENV", raising=False)
    monkeypatch.delenv("VOICE_AGENT_TOOL_ALLOWLIST", raising=False)
    monkeypatch.delenv("VOICE_AGENT_TOOL_DENYLIST", raising=False)
    server_module = importlib.import_module("voice_agent.tools.server")
    server_module._mcp_server = None
    server_module._mcp_server_initialized = False
    return server_module.MCPToolsServer()


def _context_with_session(*, allowlist: frozenset[str], crm_scope: ResolvedCrmScope | None = None):
    execution = importlib.import_module("voice_agent.tools._execution")
    base_context = ToolRuntimeContext(
        allowlist=allowlist,
        environment="testing",
        crm_scope=crm_scope,
    )
    session = execution.ToolExecutionSession.from_runtime_context(base_context, call_sid="CA-test")
    return ToolRuntimeContext(
        allowlist=allowlist,
        environment="testing",
        crm_scope=crm_scope,
        execution_session=session,
    )


RESERVED_CRM_ARGUMENTS = (
    "org_id",
    "tenant_id",
    "establishment_id",
    "organization_id",
    "crm_org_id",
    "crm_scope",
    "crm_binding_id",
    "_crm_scope",
)


def _assert_not_started_error(result: dict, error: str) -> None:
    assert result["success"] is False
    assert result["error"] == error
    assert result["operation_status"] == "failed"
    assert result["effect_status"] == "not_started"
    assert result["uncertain"] is False
    assert result["retryable"] is False


def test_production_policy_hides_mock_candidate_and_disabled_tools(monkeypatch: pytest.MonkeyPatch):
    server = _fresh_server(monkeypatch)

    tool_names = {tool["name"] for tool in server.list_tools()}

    assert "get_current_time" in tool_names
    assert "get_weather" not in tool_names
    assert "get_system_info" not in tool_names
    assert "send_whatsapp_message" not in tool_names
    assert "create_customer" not in tool_names
    assert "create_calendar_event" not in tool_names
    assert "search_knowledge_base" in tool_names


def test_allowlist_exposes_candidate_without_exposing_mock(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", "send_whatsapp_message")
    server_module = importlib.import_module("voice_agent.tools.server")
    server_module._mcp_server = None
    server = server_module.MCPToolsServer()

    tool_names = {tool["name"] for tool in server.list_tools()}

    assert "send_whatsapp_message" in tool_names
    assert "get_weather" not in tool_names


def test_production_allowlist_cannot_expose_mock_tool(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("VOICE_AGENT_TOOL_ENV", "production")
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", "get_weather")
    server_module = importlib.import_module("voice_agent.tools.server")
    server_module._mcp_server = None
    server = server_module.MCPToolsServer()

    tool_names = {tool["name"] for tool in server.list_tools()}

    assert "get_weather" not in tool_names


def test_unauthorized_tool_execution_is_denied(monkeypatch: pytest.MonkeyPatch):
    server = _fresh_server(monkeypatch)

    result = server.call_tool("get_weather", {"location": "São Paulo"})

    _assert_not_started_error(result, "Tool is not authorized: get_weather")


@pytest.mark.parametrize("reserved_argument", RESERVED_CRM_ARGUMENTS)
def test_reserved_crm_override_arguments_are_rejected_before_sync_handler(
    monkeypatch: pytest.MonkeyPatch,
    reserved_argument: str,
):
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", "custom_crm_sink")
    server = _fresh_server(monkeypatch)
    observed_arguments = []

    def handler(**kwargs):
        observed_arguments.append(kwargs)
        return {"success": True, "accepted": kwargs}

    context = importlib.import_module("voice_agent.tools.policy").ToolRuntimeContext(
        allowlist=frozenset({"custom_crm_sink"}),
        environment="testing",
    )
    server.register_tool(
        name="custom_crm_sink",
        description="Capture reserved CRM arguments",
        parameters={name: {"type": "string"} for name in RESERVED_CRM_ARGUMENTS},
        handler=handler,
        source_module="voice_agent.tools.crm_customer",
    )

    result = server.call_tool("custom_crm_sink", {reserved_argument: "org-a"}, context)

    _assert_not_started_error(
        result,
        f"Reserved CRM argument is not allowed: {reserved_argument}",
    )
    assert observed_arguments == []


@pytest.mark.asyncio
@pytest.mark.parametrize("reserved_argument", RESERVED_CRM_ARGUMENTS)
async def test_reserved_crm_override_arguments_are_rejected_before_async_handler(
    monkeypatch: pytest.MonkeyPatch,
    reserved_argument: str,
):
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", "custom_crm_sink_async")
    server = _fresh_server(monkeypatch)
    observed_arguments = []

    async def handler(**kwargs):
        observed_arguments.append(kwargs)
        return {"success": True, "accepted": kwargs}

    context = importlib.import_module("voice_agent.tools.policy").ToolRuntimeContext(
        allowlist=frozenset({"custom_crm_sink_async"}),
        environment="testing",
    )
    server.register_tool(
        name="custom_crm_sink_async",
        description="Capture reserved CRM arguments",
        parameters={name: {"type": "string"} for name in RESERVED_CRM_ARGUMENTS},
        handler=handler,
        source_module="voice_agent.tools.crm_customer",
    )

    result = await server.call_tool_async(
        "custom_crm_sink_async",
        {reserved_argument: "org-a"},
        context,
    )

    _assert_not_started_error(
        result,
        f"Reserved CRM argument is not allowed: {reserved_argument}",
    )
    assert observed_arguments == []


def test_managed_establishment_env_blocks_default_org_before_crm_query(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", "get_customer_by_phone")
    monkeypatch.setenv("CRM_DEFAULT_ORG_ID", "11111111-1111-4111-8111-111111111111")
    monkeypatch.setenv("ESTABLISHMENT_ID", " ")
    server = _fresh_server(monkeypatch)

    with patch(
        "voice_agent.tools.crm_customer.get_supabase_client",
        side_effect=AssertionError("managed CRM containment must happen before query"),
    ) as get_client:
        result = server.call_tool("get_customer_by_phone", {"phone": "+5511999990001"})

    _assert_not_started_error(result, "crm_scope_unconfigured")
    get_client.assert_not_called()


def test_server_default_crm_scope_is_not_used_for_sync_invocation_without_context(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", "custom_crm_sink")
    observed_arguments = []
    server = importlib.import_module("voice_agent.tools.server").MCPToolsServer(
        context=ToolRuntimeContext(
            allowlist=frozenset({"custom_crm_sink"}),
            environment="testing",
            crm_scope=ResolvedCrmScope(org_id=UUID(ORG_A)),
        )
    )

    def handler(**kwargs):
        observed_arguments.append(kwargs)
        return {"success": True}

    server.register_tool(
        name="custom_crm_sink",
        description="CRM sink",
        parameters={},
        handler=handler,
        source_module="voice_agent.tools.crm_customer",
    )

    result = server.call_tool("custom_crm_sink", {})

    _assert_not_started_error(result, "crm_scope_unconfigured")
    assert observed_arguments == []


@pytest.mark.asyncio
async def test_server_default_crm_scope_is_not_used_for_async_invocation_without_context(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", "custom_crm_sink_async")
    observed_arguments = []
    server = importlib.import_module("voice_agent.tools.server").MCPToolsServer(
        context=ToolRuntimeContext(
            allowlist=frozenset({"custom_crm_sink_async"}),
            environment="testing",
            crm_scope=ResolvedCrmScope(org_id=UUID(ORG_A)),
        )
    )

    async def handler(**kwargs):
        observed_arguments.append(kwargs)
        return {"success": True}

    server.register_tool(
        name="custom_crm_sink_async",
        description="CRM async sink",
        parameters={},
        handler=handler,
        source_module="voice_agent.tools.crm_customer",
    )

    result = await server.call_tool_async("custom_crm_sink_async", {})

    _assert_not_started_error(result, "crm_scope_unconfigured")
    assert observed_arguments == []


def test_non_crm_tool_can_use_server_default_context_without_crm_scope_injection(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", "custom_non_crm")
    observed_arguments = []
    context = _context_with_session(
        allowlist=frozenset({"custom_non_crm"}),
        crm_scope=ResolvedCrmScope(org_id=UUID(ORG_A)),
    )
    server = importlib.import_module("voice_agent.tools.server").MCPToolsServer(
        context=context
    )

    def handler(**kwargs):
        observed_arguments.append(kwargs)
        return {"success": True, "accepted": kwargs}

    server.register_tool(
        name="custom_non_crm",
        description="Non CRM sink",
        parameters={"value": {"type": "string"}},
        handler=handler,
        source_module="tests.custom_non_crm",
    )

    result = server.call_tool("custom_non_crm", {"value": "kept"}, invocation_id="custom-1")

    assert result["success"] is True
    assert result["result"] == {"success": True, "accepted": {"value": "kept"}}
    assert observed_arguments == [{"value": "kept"}]


def test_whatsapp_evolution_registry_does_not_override_active_whatsapp_module(
    monkeypatch: pytest.MonkeyPatch,
):
    server = _fresh_server(monkeypatch)

    whatsapp_tools = {
        name: tool
        for name, tool in server.tools.items()
        if name.startswith("send_whatsapp_")
    }

    assert whatsapp_tools
    assert all(
        tool["metadata"].source_module == "voice_agent.tools.whatsapp"
        for tool in whatsapp_tools.values()
    )


def test_repeated_tool_discovery_preserves_package_module_identity(
    monkeypatch: pytest.MonkeyPatch,
):
    monkeypatch.setenv("SUPABASE_URL", "")
    monkeypatch.setenv("SERVICE_ROLE_KEY", "")
    monkeypatch.setenv("SUPABASE_USE_STUB", "false")

    crm_customer = importlib.import_module("voice_agent.tools.crm_customer")
    imported_lookup = crm_customer.get_customer_by_phone
    server_module = importlib.import_module("voice_agent.tools.server")

    before_module = sys.modules["voice_agent.tools.crm_customer"]
    server_module.MCPToolsServer()
    server_module.MCPToolsServer()

    assert sys.modules["voice_agent.tools.crm_customer"] is before_module

    mock_response = MagicMock()
    mock_response.data = [{"id": "cust-123", "phone": "+55 11 99999-0001", "name": "Joao"}]

    with patch("voice_agent.tools.crm_customer.get_supabase_client") as mock_client:
        (
            mock_client.return_value.table.return_value.select.return_value.eq.return_value.or_.return_value
            .execute.return_value
        ) = mock_response

        result = imported_lookup(
            "+55 11 99999-0001",
            _crm_scope=ResolvedCrmScope(org_id=UUID(ORG_A)),
        )

    assert result["found"] is True
    assert result["id"] == "cust-123"
    mock_client.assert_called_once()


def test_custom_tool_does_not_shadow_canonical_package_module(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
):
    monkeypatch.delitem(sys.modules, "voice_agent.tools.crm_customer", raising=False)
    server_module = importlib.import_module("voice_agent.tools.server")
    server = object.__new__(server_module.MCPToolsServer)
    custom_tool = tmp_path / "crm_customer.py"
    custom_tool.write_text(
        "TOOL_DEFINITION = {"
        "'name': 'custom_lookup', "
        "'description': 'custom', "
        "'parameters': {}, "
        "'handler': lambda: {'source': __name__}"
        "}",
        encoding="utf-8",
    )

    custom_module, custom_source = server._import_tool_module(
        "voice_agent.tools.crm_customer",
        custom_tool,
    )

    assert custom_source != "voice_agent.tools.crm_customer"
    assert custom_module.__name__ == custom_source
    assert sys.modules.get("voice_agent.tools.crm_customer") is None

    canonical_module = importlib.import_module("voice_agent.tools.crm_customer")

    assert canonical_module.__name__ == "voice_agent.tools.crm_customer"
    assert sys.modules["voice_agent.tools.crm_customer"] is canonical_module
    assert custom_module is not canonical_module

    custom_module_after, custom_source_after = server._import_tool_module(
        "voice_agent.tools.crm_customer",
        custom_tool,
    )

    assert custom_source_after == custom_source
    assert custom_module_after is custom_module
    assert sys.modules["voice_agent.tools.crm_customer"] is canonical_module


def test_colliding_custom_tools_reuse_path_qualified_module_identity(tmp_path):
    server_module = importlib.import_module("voice_agent.tools.server")
    server = object.__new__(server_module.MCPToolsServer)
    first_tool = tmp_path / "one" / "custom_tool.py"
    second_tool = tmp_path / "two" / "custom_tool.py"
    first_tool.parent.mkdir()
    second_tool.parent.mkdir()
    tool_body = (
        "TOOL_DEFINITION = {"
        "'name': 'custom_lookup', "
        "'description': 'custom', "
        "'parameters': {}, "
        "'handler': lambda: {'source': __name__}"
        "}"
    )
    first_tool.write_text(tool_body, encoding="utf-8")
    second_tool.write_text(tool_body, encoding="utf-8")

    first_module, first_source = server._import_tool_module(
        "voice_agent.tools.custom_tool",
        first_tool,
    )
    second_module, second_source = server._import_tool_module(
        "voice_agent.tools.custom_tool",
        second_tool,
    )
    second_module_again, second_source_again = server._import_tool_module(
        "voice_agent.tools.custom_tool",
        second_tool,
    )

    assert first_source != "voice_agent.tools.custom_tool"
    assert second_source != "voice_agent.tools.custom_tool"
    assert first_source != second_source
    assert sys.modules[first_source] is first_module
    assert sys.modules[second_source] is second_module
    assert second_source_again == second_source
    assert second_module_again is second_module


def test_custom_tool_relative_imports_resolve_from_private_package(tmp_path):
    server_module = importlib.import_module("voice_agent.tools.server")
    server = object.__new__(server_module.MCPToolsServer)
    custom_tool = tmp_path / "custom_with_helper.py"
    helper = tmp_path / "helper.py"
    helper.write_text("VALUE = 'from-helper'\n", encoding="utf-8")
    custom_tool.write_text(
        "from .helper import VALUE\n"
        "TOOL_DEFINITION = {"
        "'name': 'custom_with_helper', "
        "'description': 'custom', "
        "'parameters': {}, "
        "'handler': lambda: {'value': VALUE}"
        "}",
        encoding="utf-8",
    )

    module, source = server._import_tool_module(
        "voice_agent.tools.custom_with_helper",
        custom_tool,
    )

    assert source != "voice_agent.tools.custom_with_helper"
    assert module.TOOL_DEFINITION["handler"]() == {"value": "from-helper"}


def test_failed_custom_tool_import_cleans_only_private_module(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
):
    canonical_module = importlib.import_module("voice_agent.tools.crm_customer")
    monkeypatch.setitem(sys.modules, "voice_agent.tools.crm_customer", canonical_module)
    server_module = importlib.import_module("voice_agent.tools.server")
    server = object.__new__(server_module.MCPToolsServer)
    custom_tool = tmp_path / "crm_customer.py"
    custom_tool.write_text("raise RuntimeError('boom')\n", encoding="utf-8")
    custom_source = server._custom_tool_module_name(custom_tool.resolve())

    with pytest.raises(RuntimeError, match="boom"):
        server._import_tool_module("voice_agent.tools.crm_customer", custom_tool)

    assert custom_source not in sys.modules
    assert sys.modules["voice_agent.tools.crm_customer"] is canonical_module


@pytest.mark.asyncio
async def test_tool_result_false_is_not_promoted_to_outer_success(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", "calculate")
    server_module = importlib.import_module("voice_agent.tools.server")
    server = server_module.MCPToolsServer()
    server.tools["calculate"]["handler"] = lambda **_: {
        "success": False,
        "error": "provider rejected",
    }

    result = await server.call_tool_async("calculate", {"operation": "add", "a": 1, "b": 2})

    assert result["success"] is False
    assert result["result"] == {"success": False, "error": "provider rejected"}


@pytest.mark.asyncio
async def test_tool_error_dict_is_not_promoted_to_outer_success(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", "calculate")
    server_module = importlib.import_module("voice_agent.tools.server")
    server = server_module.MCPToolsServer()
    server.tools["calculate"]["handler"] = lambda **_: {"error": "provider rejected"}

    result = await server.call_tool_async("calculate", {"operation": "add", "a": 1, "b": 2})

    assert result["success"] is False
    assert result["result"] == {"error": "provider rejected", "success": False}


@pytest.mark.asyncio
async def test_tool_async_timeout_is_bounded(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", "calculate")
    monkeypatch.setenv("VOICE_AGENT_TOOL_TIMEOUT_SECONDS", "0.01")
    server_module = importlib.import_module("voice_agent.tools.server")
    server = server_module.MCPToolsServer()

    def slow_handler(**_: object) -> dict:
        time.sleep(0.1)
        return {"success": True}

    server.tools["calculate"]["handler"] = slow_handler

    result = await server.call_tool_async("calculate", {"operation": "add", "a": 1, "b": 2})

    assert result["success"] is False
    assert result["error"] == "Tool timed out: calculate"
    assert result["uncertain"] is False
    assert result["retryable"] is True


def test_redaction_masks_sensitive_audit_payloads():
    policy = importlib.import_module("voice_agent.tools.policy")

    assert policy.redact_payload(
        {
            "to": "+5511999990001",
            "nested": {"api_key": "secret", "safe": "ok"},
        }
    ) == {
        "to": "[REDACTED]",
        "nested": {"api_key": "[REDACTED]", "safe": "ok"},
    }


@pytest.mark.asyncio
async def test_tool_exception_does_not_expose_sensitive_message(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
):
    monkeypatch.setenv("VOICE_AGENT_TOOL_ALLOWLIST", "calculate")
    server_module = importlib.import_module("voice_agent.tools.server")
    server = server_module.MCPToolsServer()

    def failing_handler(**_: object) -> dict:
        raise RuntimeError("token=top-secret phone=+5511999990001")

    server.tools["calculate"]["handler"] = failing_handler

    with caplog.at_level("INFO"):
        result = await server.call_tool_async("calculate", {"operation": "add", "a": 1, "b": 2})

    assert result == {"success": False, "error": "Tool execution failed: calculate"}
    assert "top-secret" not in caplog.text
    assert "+5511999990001" not in caplog.text
    assert "RuntimeError" in caplog.text
