# MCP Tools package
"""
MCP Tools for Pipecat Voice Agent

This package provides all tool implementations:
- CRM tools (customer, facts, knowledge, tasks, calls)
- Calendar tools (Google Calendar)
- Communication tools (WhatsApp, Email)
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Any

from voice_agent.runtime_profiles import MVP_CORE_TOOL_NAMES
from voice_agent.tools._execution import (
    ToolExecutionSession,
    bind_handler_provenance,
)
from voice_agent.tools.policy import build_runtime_context
from voice_agent.tools.server import MCPToolsServer, get_mcp_server

if TYPE_CHECKING:
    from pipecat.services.llm_service import FunctionCallParams

    from voice_agent.processors.call_continuation import CallContinuationCoordinator
    from voice_agent.tools._crm_scope import ResolvedCrmScope

__all__ = ["MCPToolsServer", "get_mcp_server"]


# ──────────────────────────────────────────────────────────────────────────────
# Public API for Pipecat integration
# ──────────────────────────────────────────────────────────────────────────────

def get_all_tools(
    *,
    tenant_id: str | None = None,
    agent_id: str | None = None,
    crm_scope: ResolvedCrmScope | None = None,
    call_test_scope: Any | None = None,
    execution_session: ToolExecutionSession | None = None,
    allowlist: list[str] | None = None,
    denylist: list[str] | None = None,
    operation_origin: str = "llm",
) -> list[dict[str, Any]]:
    """Get all tool definitions in OpenAI function calling format."""
    server = get_mcp_server()
    context = build_runtime_context(
        tenant_id=tenant_id,
        agent_id=agent_id,
        crm_scope=crm_scope,
        call_test_scope=call_test_scope,
        execution_session=execution_session,
        allowlist=allowlist,
        denylist=denylist,
        operation_origin=operation_origin,
    )
    tools = []
    required_names = MVP_CORE_TOOL_NAMES if tuple(allowlist or ()) == MVP_CORE_TOOL_NAMES else None
    for tool in server.list_tools(context, required_names=required_names):
        tools.append({
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool["description"],
                "parameters": tool["parameters"],
            }
        })
    return tools


def get_tool_handlers(
    *,
    tenant_id: str | None = None,
    agent_id: str | None = None,
    crm_scope: ResolvedCrmScope | None = None,
    call_test_scope: Any | None = None,
    execution_session: ToolExecutionSession | None = None,
    allowlist: list[str] | None = None,
    denylist: list[str] | None = None,
    operation_origin: str = "llm",
    continuation_coordinator: CallContinuationCoordinator | None = None,
) -> dict[str, Callable[["FunctionCallParams"], Any]]:
    """Get handler functions for all tools."""
    server = get_mcp_server()
    context = build_runtime_context(
        tenant_id=tenant_id,
        agent_id=agent_id,
        crm_scope=crm_scope,
        call_test_scope=call_test_scope,
        execution_session=execution_session,
        allowlist=allowlist,
        denylist=denylist,
        operation_origin=operation_origin,
    )
    handlers = {}
    
    required_names = MVP_CORE_TOOL_NAMES if tuple(allowlist or ()) == MVP_CORE_TOOL_NAMES else None
    for tool in server.list_tools(context, required_names=required_names):
        tool_name = tool["name"]
        handlers[tool_name] = _create_handler(
            server,
            tool_name,
            context,
            continuation_coordinator=continuation_coordinator,
        )
    
    return handlers


def _create_handler(
    server: MCPToolsServer,
    tool_name: str,
    context: Any = None,
    *,
    continuation_coordinator: CallContinuationCoordinator | None = None,
) -> Callable[["FunctionCallParams"], Any]:
    """Create an async handler for a specific tool.
    
    Args:
        server: The MCP server instance
        tool_name: Name of the tool to create a handler for
        
    Returns:
        An async function that accepts FunctionCallParams and calls the tool
    """
    async def handler(params: "FunctionCallParams") -> None:
        """Handler that accepts Pipecat FunctionCallParams.
        
        Uses params.result_callback() to properly notify Pipecat of the result,
        which updates the LLM context and triggers the next LLM inference.
        """
        invocation_id = str(getattr(params, "tool_call_id", "") or "").strip()
        if not invocation_id:
            await params.result_callback(
                {
                    "error": "tool_invocation_id_required",
                    "operation_status": "failed",
                    "effect_status": "not_started",
                    "uncertain": False,
                    "retryable": False,
                }
            )
            return

        arguments = dict(params.arguments)
        response_mode = str(arguments.get("response_mode") or "normal")

        result = await server.call_tool_async(
            tool_name,
            arguments,
            context,
            invocation_id=invocation_id,
        )
        if result.get("success"):
            payload = result.get("result", {})
            if continuation_coordinator is not None:
                await params.result_callback(
                    payload,
                    properties=continuation_coordinator.properties_for_tool_result(
                        function_name=tool_name,
                        tool_call_id=invocation_id,
                        result=payload,
                        response_mode=response_mode,
                        origin=getattr(context, "operation_origin", None),
                        execution_result=result,
                        arguments=arguments,
                    ),
                )
            else:
                await params.result_callback(payload)
        else:
            failure = {
                key: value
                for key, value in result.items()
                if key
                in {
                    "error",
                    "operation_status",
                    "effect_status",
                    "attempt_id",
                    "uncertain",
                    "retryable",
                }
            }
            if not failure.get("error"):
                nested_result = result.get("result")
                nested_error = (
                    nested_result.get("error") if isinstance(nested_result, dict) else None
                )
                # Handler errors may embed raw provider exceptions. Only known,
                # fixed utility messages are safe to forward from this envelope.
                failure["error"] = (
                    nested_error
                    if isinstance(nested_error, str)
                    and nested_error
                    in {
                        "Division by zero",
                        "Calculation result is not finite",
                        "Invalid date string: expected a valid YYYY-MM-DD date",
                    }
                    else "tool_execution_failed"
                )
            if continuation_coordinator is not None:
                await params.result_callback(
                    failure,
                    properties=continuation_coordinator.properties_for_tool_result(
                        function_name=tool_name,
                        tool_call_id=invocation_id,
                        result=failure,
                        response_mode=response_mode,
                        origin=getattr(context, "operation_origin", None),
                        execution_result=result,
                        arguments=arguments,
                    ),
                )
            else:
                await params.result_callback(failure)
    
    handler.__name__ = f"handler_{tool_name}"
    if context is not None and getattr(context, "execution_session", None) is not None:
        bind_handler_provenance(handler, context.execution_session)
    return handler


def get_tool_count() -> int:
    """Get the number of available tools."""
    server = get_mcp_server()
    return len(server.list_tools())


# Essential tools subset for constrained contexts
ESSENTIAL_TOOL_NAMES = [
    "get_customer_by_phone",
    "create_customer",
    "update_customer_status",
    "get_customer_facts",
    "add_customer_fact",
    "list_calendar_attendees",
    "get_calendar_availability_for_attendee",
    "book_appointment",
    "cancel_calendar_event",
    "send_whatsapp_message",
    "end_call",
    "get_current_time",
]


def get_essential_tools(*, crm_scope: ResolvedCrmScope | None = None) -> list[dict[str, Any]]:
    """Get only essential tools for reduced token usage."""
    all_tools = get_all_tools(crm_scope=crm_scope)
    return [t for t in all_tools if t.get("function", {}).get("name") in ESSENTIAL_TOOL_NAMES]


def get_essential_handlers(
    *,
    crm_scope: ResolvedCrmScope | None = None,
    execution_session: ToolExecutionSession | None = None,
) -> dict[str, Callable[["FunctionCallParams"], Any]]:
    """Get handlers for essential tools only."""
    all_handlers = get_tool_handlers(crm_scope=crm_scope, execution_session=execution_session)
    return {n: h for n, h in all_handlers.items() if n in ESSENTIAL_TOOL_NAMES}
