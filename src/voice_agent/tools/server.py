"""
Simple MCP Tools Server for Voice Agent v4

Exposes useful tools that the LLM can invoke during conversations.
Uses the Model Context Protocol (MCP) specification.
"""

from __future__ import annotations

import asyncio
import datetime
import hashlib
import importlib
import importlib.util
import inspect
import json
import logging
import math
import os
import platform
import sys
import time
from collections.abc import Callable
from concurrent.futures import CancelledError as FutureCancelledError
from concurrent.futures import Future as ConcurrentFuture
from concurrent.futures import TimeoutError as FutureTimeoutError
from dataclasses import replace
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any, Dict, List, cast

from voice_agent.tools._arguments import validate_tool_arguments
from voice_agent.tools._crm_scope import CrmScopeError, require_crm_scope
from voice_agent.tools._execution import (
    EffectStatus,
    ToolEffectClass,
    ToolExecutionSession,
    ToolWorkCoordinator,
    audit_execution_event,
    classify_effect,
    close_if_coroutine,
    default_coordinator,
    normalize_timeout_seconds,
)
from voice_agent.tools._execution import (
    response as execution_response,
)
from voice_agent.tools.policy import (
    ToolMetadata,
    ToolRateLimiter,
    ToolRuntimeContext,
    audit_tool_event,
    build_runtime_context,
    classify_tool,
    is_authorized,
    validate_tool_result,
)

if TYPE_CHECKING:
    from pipecat.services.llm_service import FunctionCallParams

logger = logging.getLogger("voice_agent.tools.server")

try:  # Private call-suite runtime; not a public test endpoint.
    from voice_agent.call_validation.manifest import CAPABILITIES as CALL_TEST_CAPABILITIES
    from voice_agent.call_validation.store import SuiteStore
except ImportError:  # pragma: no cover - exercised by tests through monkeypatching.
    CALL_TEST_CAPABILITIES = {}  # type: ignore[assignment]
    SuiteStore = None  # type: ignore[assignment]


def _audit_argument_markers(arguments: Any) -> Dict[str, str]:
    """Emit key-level audit evidence without raw tool argument values."""
    if not isinstance(arguments, dict):
        return {"arguments": "[INVALID]"}
    return {str(key): "[REDACTED]" for key in arguments}


CRM_DATA_TOOL_MODULES = {
    "voice_agent.tools.crm_customer",
    "voice_agent.tools.crm_facts",
    "voice_agent.tools.crm_calls",
    "voice_agent.tools.crm_tasks",
    "voice_agent.tools.crm_scripts",
    "voice_agent.tools.crm_knowledge",
}

CALL_TEST_FIXTURE_TOOLS = frozenset(
    {
        "add_customer_fact",
        "create_task",
        "get_customer_facts",
        "get_customer_by_phone",
        "get_customer_by_id",
        "get_last_call",
        "get_call_history",
        "get_pending_tasks",
        "save_call_summary",
        "update_call_transcript",
    }
)

CONTROL_ARGUMENTS = {"response_mode"}

RESERVED_CRM_ARGUMENTS = {
    "org_id",
    "tenant_id",
    "establishment_id",
    "organization_id",
    "crm_org_id",
    "crm_scope",
    "crm_binding_id",
    "_crm_scope",
}


class MCPToolsServer:
    """
    Simple MCP Tools Server that exposes callable tools to LLMs.
    
    Tools are discovered and invoked by the LLM during conversations.
    Each tool has a name, description, and parameter schema.
    """
    
    def __init__(
        self,
        *,
        context: ToolRuntimeContext | None = None,
        coordinator: ToolWorkCoordinator | None = None,
    ) -> None:
        self.tools: Dict[str, Dict[str, Any]] = {}
        self.mcp_manager: Any | None = None
        self.context = context or build_runtime_context()
        self._coordinator = coordinator or default_coordinator()
        self._detached_work: set[Any] = set()
        self._rate_limiter = ToolRateLimiter()
        self._register_default_tools()
        self._load_custom_tools()
        logger.info("MCP Tools Server initialized with %d registered tools", len(self.tools))
    
    def _register_default_tools(self) -> None:
        """Register built-in tools."""
        self.register_tool(
            name="get_current_time",
            description="Get the current date and time",
            parameters={},
            handler=self._get_current_time
        )
        
        self.register_tool(
            name="calculate",
            description="Perform basic arithmetic calculations (add, subtract, multiply, divide)",
            parameters={
                "operation": {
                    "type": "string",
                    "enum": ["add", "subtract", "multiply", "divide"],
                    "description": "The arithmetic operation to perform"
                },
                "a": {
                    "type": "number",
                    "description": "First number"
                },
                "b": {
                    "type": "number",
                    "description": "Second number"
                }
            },
            required=["operation", "a", "b"],
            handler=self._calculate
        )
        
        self.register_tool(
            name="get_system_info",
            description="Get information about the system (OS, Python version, etc.)",
            parameters={},
            handler=self._get_system_info
        )
        
        self.register_tool(
            name="format_date",
            description="Format a date string in different formats",
            parameters={
                "date_string": {
                    "type": "string",
                    "description": "Date string to format (YYYY-MM-DD)"
                },
                "format": {
                    "type": "string",
                    "enum": ["full", "short", "iso", "brazilian"],
                    "description": "Output format"
                }
            },
            required=["date_string", "format"],
            handler=self._format_date
        )
    
    def _load_custom_tools(self) -> None:
        """Load custom tools from same directory as this module."""
        # Tools are in the same directory as this server.py
        tools_dir = Path(__file__).parent
        
        if not tools_dir.exists():
            logger.debug("Tools directory not found: %s", tools_dir)
            return
        
        python_files = list(tools_dir.glob("*.py"))
        if not python_files:
            logger.debug("No custom tool files found in %s", tools_dir)
            return
        
        logger.info("Loading custom tools from %s", tools_dir)
        
        for py_file in python_files:
            if py_file.name.startswith("_"):
                continue
            # Skip this file and __init__.py
            if py_file.name in ("server.py", "__init__.py", "policy.py"):
                continue
            
            try:
                self._load_tool_from_file(py_file)
            except Exception as e:
                logger.error("Failed to load tools from %s: %s", py_file.name, e, exc_info=True)
    
    def _load_tool_from_file(self, file_path: Path) -> None:
        """Load tool definitions from a Python file."""
        module_name = f"voice_agent.tools.{file_path.stem}"
        module_info = self._import_tool_module(module_name, file_path)
        if module_info is None:
            return
        module, source_module = module_info
        
        definitions = []
        if hasattr(module, "TOOL_DEFINITION"):
            definitions = [module.TOOL_DEFINITION]
        elif hasattr(module, "TOOL_DEFINITIONS"):
            definitions = module.TOOL_DEFINITIONS
        else:
            logger.warning("No TOOL_DEFINITION or TOOL_DEFINITIONS found in %s", file_path.name)
            return
        
        for tool_def in definitions:
            try:
                self.register_tool(
                    name=tool_def["name"],
                    description=tool_def["description"],
                    parameters=tool_def.get("parameters", {}),
                    handler=tool_def["handler"],
                    required=tool_def.get("required"),
                    source_module=source_module,
                )
                logger.info("Loaded custom tool: %s from %s", tool_def["name"], file_path.name)
            except Exception as e:
                logger.error("Failed to register tool from %s: %s", file_path.name, e)

    def _import_tool_module(self, module_name: str, file_path: Path) -> tuple[Any, str] | None:
        """Import package tools without replacing existing module identity."""
        tools_dir = Path(__file__).parent.resolve()
        resolved_file = file_path.resolve()

        if resolved_file.parent == tools_dir:
            return importlib.import_module(module_name), module_name

        source_module = self._custom_tool_module_name(resolved_file)
        existing_module = sys.modules.get(source_module)
        existing_file = getattr(existing_module, "__file__", None)
        if existing_module is not None and existing_file is not None:
            try:
                if Path(existing_file).resolve() == resolved_file:
                    return existing_module, source_module
            except OSError:
                pass

        self._ensure_custom_tool_package(resolved_file.parent, source_module.rpartition(".")[0])
        spec = importlib.util.spec_from_file_location(source_module, file_path)
        if spec is None or spec.loader is None:
            logger.warning("Could not load spec for %s", file_path)
            return None

        module = importlib.util.module_from_spec(spec)
        sys.modules[source_module] = module
        try:
            spec.loader.exec_module(module)
        except Exception:
            sys.modules.pop(source_module, None)
            raise
        return module, source_module

    def _custom_tool_module_name(self, file_path: Path) -> str:
        digest = hashlib.sha1(str(file_path).encode("utf-8")).hexdigest()[:12]
        return f"voice_agent.tools._custom.p_{digest}.{file_path.stem}"

    def _ensure_custom_tool_package(self, tool_dir: Path, package_name: str) -> None:
        root_name = "voice_agent.tools._custom"
        if root_name not in sys.modules:
            root_module = ModuleType(root_name)
            root_module.__path__ = []  # type: ignore[attr-defined]
            root_module.__package__ = root_name
            sys.modules[root_name] = root_module
            sys.modules["voice_agent.tools"]._custom = root_module  # type: ignore[attr-defined]

        if package_name not in sys.modules:
            package_module = ModuleType(package_name)
            package_module.__path__ = [str(tool_dir)]  # type: ignore[attr-defined]
            package_module.__package__ = package_name
            sys.modules[package_name] = package_module
    
    async def _load_external_mcp_servers(self) -> None:
        """Load tools from external MCP servers via mcp_client"""
        try:
            from mcp_client import get_mcp_manager  # type: ignore
            
            self.mcp_manager = get_mcp_manager()
            await self.mcp_manager.load_config()
            
            external_tools = self.mcp_manager.get_all_tools()
            
            for tool in external_tools:
                server_name = tool.pop("_mcp_server", "unknown")
                tool_name = tool.get("name")
                
                if not tool_name:
                    logger.warning("External tool missing name from %s", server_name)
                    continue
                
                def make_handler(tn: str) -> Callable[["FunctionCallParams"], Any]:
                    async def handler(params: "FunctionCallParams") -> None:
                        """Handler that accepts Pipecat FunctionCallParams.
                        
                        Uses params.result_callback() to properly notify Pipecat of the result.
                        """
                        if self.mcp_manager is None:
                            await params.result_callback({"error": "MCP manager not initialized"})
                            return
                        result = await self.mcp_manager.call_tool(tn, params.arguments)
                        if result.get("success"):
                            await params.result_callback(result.get("result", {}))
                        else:
                            await params.result_callback(
                                {"error": result.get("error", "Unknown error")}
                            )
                    return handler
                
                self.register_tool(
                    name=tool_name,
                    description=tool.get("description", "External MCP tool"),
                    parameters=tool.get("inputSchema", {}).get("properties", {}),
                    handler=make_handler(tool_name),
                    required=tool.get("inputSchema", {}).get("required", []),
                    source_module=f"external_mcp.{server_name}",
                )
                
                logger.info("Loaded external MCP tool: %s from %s", tool_name, server_name)
            
            logger.info("Loaded %d external MCP tools", len(external_tools))
            
        except ImportError:
            logger.debug("mcp_client not available, skipping external MCP servers")
        except Exception as e:
            logger.error("Failed to load external MCP servers: %s", e, exc_info=True)
    
    def register_tool(
        self,
        name: str,
        description: str,
        parameters: Dict[str, Any],
        handler: Any,  # Callable type
        required: List[str] | None = None,
        source_module: str = "voice_agent.tools.server",
    ) -> None:
        """
        Register a new tool.
        
        Args:
            name: Tool name (unique identifier)
            description: Human-readable description
            parameters: JSON Schema for parameters
            handler: Function to execute when tool is called
            required: List of required parameter names
        """
        if "properties" in parameters:
            schema = dict(parameters)
            schema["type"] = schema.get("type", "object")
            schema["properties"] = self._augment_parameters_for_runtime_controls(
                name,
                dict(schema.get("properties") or {}),
            )
            schema.setdefault("additionalProperties", False)
            if required:
                schema["required"] = required
        else:
            schema = {
                "type": "object",
                "properties": self._augment_parameters_for_runtime_controls(name, parameters),
                "additionalProperties": False,
            }
            if required:
                schema["required"] = required

        metadata = classify_tool(name, source_module)
        if metadata.tier.value == "disabled":
            audit_tool_event("registration_disabled", metadata, context=self.context)
            logger.warning("Tool %s from %s is disabled by policy", name, source_module)
            return

        if name in self.tools:
            existing = self.tools[name].get("metadata")
            audit_tool_event("registration_duplicate", metadata, context=self.context)
            logger.warning(
                "Duplicate tool %s from %s ignored; active source is %s",
                name,
                source_module,
                existing.source_module if isinstance(existing, ToolMetadata) else "unknown",
            )
            return

        self.tools[name] = {
            "name": name,
            "description": description,
            "parameters": schema,
            "handler": handler,
            "metadata": metadata,
        }
        logger.info(
            "Registered tool: %s tier=%s source=%s",
            name,
            metadata.tier.value,
            source_module,
        )
    
    def list_tools(
        self,
        context: ToolRuntimeContext | None = None,
        *,
        required_names: tuple[str, ...] | None = None,
    ) -> List[Dict[str, Any]]:
        """
        Get list of all available tools.
        
        Returns:
            List of tool definitions (name, description, parameters)
        """
        runtime_context = context or self.context
        exposed = []
        for tool in self.tools.values():
            metadata = tool["metadata"]
            if not is_authorized(metadata, runtime_context):
                audit_tool_event("exposure_denied", metadata, context=runtime_context)
                continue
            if (
                runtime_context.call_test_scope is not None
                and metadata.name not in self._call_test_capabilities()
            ):
                audit_tool_event(
                    "call_test_capability_unavailable",
                    metadata,
                    context=runtime_context,
                )
                continue
            if (
                runtime_context.call_test_scope is not None
                and metadata.source_module in CRM_DATA_TOOL_MODULES
                and metadata.name not in self._call_test_fixture_tools(runtime_context)
            ):
                audit_tool_event("fixture_unavailable", metadata, context=runtime_context)
                continue
            exposed.append(
                {
                    "name": tool["name"],
                    "description": tool["description"],
                    "parameters": tool["parameters"],
                    "tier": metadata.tier.value,
                }
            )
        if required_names is None:
            return exposed
        from ..runtime_profiles import ProfilePreparationError

        available = {tool["name"]: tool for tool in exposed}
        if any(name not in available for name in required_names):
            raise ProfilePreparationError("mvp-core", "required call tools are unavailable")
        return [available[name] for name in required_names]
    
    def call_tool(
        self,
        name: str,
        arguments: Dict[str, Any],
        context: ToolRuntimeContext | None = None,
        *,
        invocation_id: str | None = None,
    ) -> Dict[str, Any]:
        """
        Call a tool by name with arguments.
        
        Args:
            name: Tool name
            arguments: Tool arguments as dictionary
            
        Returns:
            Tool execution result
        """
        if name not in self.tools:
            return {
                "success": False,
                "error": f"Unknown tool: {name}"
            }
        
        tool = self.tools[name]
        metadata = tool["metadata"]
        effect = classify_effect(metadata)
        runtime_context = context or self.context
        if runtime_context.call_test_scope is not None:
            return execution_response("tool_test_scope_requires_async_dispatch")
        if not is_authorized(metadata, runtime_context):
            audit_tool_event(
                "execution_denied",
                metadata,
                arguments=_audit_argument_markers(arguments),
                result=execution_response(f"Tool is not authorized: {name}"),
                context=runtime_context,
            )
            return execution_response(f"Tool is not authorized: {name}")

        if not self._rate_limiter.allow(self._rate_limit_key(name, runtime_context)):
            audit_tool_event(
                "rate_limited",
                metadata,
                arguments=_audit_argument_markers(arguments),
                result=execution_response(f"Tool rate limit exceeded: {name}"),
                context=runtime_context,
            )
            return execution_response(f"Tool rate limit exceeded: {name}")

        if not isinstance(arguments, dict):
            return execution_response("Invalid tool arguments: expected object")

        capability_error = self._call_test_capability_error(metadata, runtime_context)
        if capability_error is not None:
            return capability_error

        invocation_context = (
            runtime_context if context is not None else replace(runtime_context, crm_scope=None)
        )
        prepared = self._prepare_arguments_for_handler(metadata, arguments, invocation_context)
        if prepared.get("error"):
            return execution_response(prepared["error"])
        handler_arguments = prepared["arguments"]

        try:
            argument_error = validate_tool_arguments(arguments, tool["parameters"])
            if argument_error:
                return execution_response(argument_error)

            if inspect.iscoroutinefunction(tool["handler"]):
                return execution_response("tool_requires_async_dispatch")

            session = self._execution_session_for(effect, runtime_context)
            if isinstance(session, dict):
                return session

            if session is not None and not session.validate_context(runtime_context):
                return execution_response("tool_execution_authority_mismatch")

            record = None
            owned_session: ToolExecutionSession | None = None
            if effect == ToolEffectClass.MUTATION_OR_UNKNOWN:
                if session is None:
                    return execution_response("tool_execution_context_required")
                owned_session = session
                invocation_id = str(invocation_id or "").strip()
                if not invocation_id:
                    return execution_response("tool_invocation_id_required")
                action, record, cached = owned_session.reserve_mutation(
                    metadata=metadata,
                    invocation_id=invocation_id,
                    arguments=arguments,
                )
                audit_execution_event(
                    action,
                    metadata,
                    effect=effect,
                    session=session,
                    attempt_id=record.attempt_id if record is not None else None,
                    operation_status=cached.get("operation_status") if cached else "reserved",
                    effect_status=cached.get("effect_status") if cached else None,
                )
                if action != "reserved":
                    return cached or execution_response("tool_execution_failed")

            started = time.perf_counter()
            timeout = self._timeout_seconds(name)
            deadline = started + timeout
            coordinator = session.coordinator if session is not None else self._coordinator
            admission = coordinator.try_admit(effect)
            if admission is None:
                if record is not None:
                    assert owned_session is not None
                    owned_session.abandon_not_started(record)
                return execution_response("tool_execution_capacity_exceeded")
            admission_ref = admission

            def run_handler() -> Any:
                if record is not None:
                    assert owned_session is not None
                    owned_session.mark_started(record)
                result = tool["handler"](**handler_arguments)
                return time.monotonic(), result

            future = coordinator.submit(admission_ref, run_handler, {}, release_on_done=False)
            if record is not None:
                assert owned_session is not None
                owned_session.attach_future(record, future)

            try:
                completed_at, result = future.result(timeout=timeout)
            except FutureCancelledError:
                if record is not None and not record.started:
                    assert owned_session is not None
                    owned_session.abandon_not_started(record)
                    coordinator.release(admission_ref)
                    return self._not_started_cancelled_result(name)
                if record is not None:
                    assert owned_session is not None
                    result_payload = owned_session.mark_uncertain(record)
                    self._observe_late_sync(
                        future,
                        record,
                        owned_session,
                        metadata,
                        effect,
                        coordinator,
                        admission_ref,
                    )
                    return result_payload
                coordinator.release(admission_ref)
                return self._not_started_cancelled_result(name)
            except FutureTimeoutError:
                if record is not None and record.started:
                    assert owned_session is not None
                    if owned_session.mark_cancel_requested(record):
                        future.cancel()
                    result_payload = owned_session.mark_uncertain(record)
                    audit_execution_event(
                        "timeout",
                        metadata,
                        effect=effect,
                        session=session,
                        attempt_id=record.attempt_id,
                        operation_status=result_payload["operation_status"],
                        effect_status=result_payload["effect_status"],
                        duration_ms=(time.perf_counter() - started) * 1000,
                    )
                    future.add_done_callback(
                        lambda done_future: self._observe_late_sync(
                            done_future,
                            record,
                            owned_session,
                            metadata,
                            effect,
                            coordinator,
                            admission_ref,
                        )
                    )
                    self._retain_owned_work(
                        coordinator,
                        future,
                        runtime_context,
                        owned_session,
                        admission_ref,
                    )
                    return result_payload
                if record is not None:
                    assert owned_session is not None
                    if owned_session.mark_cancel_requested(record):
                        cancelled = future.cancel()
                    else:
                        cancelled = future.cancelled()
                    if not cancelled and not future.cancelled():
                        result_payload = owned_session.mark_uncertain(record)
                        audit_execution_event(
                            "timeout",
                            metadata,
                            effect=effect,
                            session=session,
                            attempt_id=record.attempt_id,
                            operation_status=result_payload["operation_status"],
                            effect_status=result_payload["effect_status"],
                            duration_ms=(time.perf_counter() - started) * 1000,
                        )
                        future.add_done_callback(
                            lambda done_future: self._observe_late_sync(
                                done_future,
                                record,
                                owned_session,
                                metadata,
                                effect,
                                coordinator,
                                admission_ref,
                            )
                        )
                        self._retain_owned_work(
                            coordinator,
                            future,
                            runtime_context,
                            owned_session,
                            admission_ref,
                        )
                        return result_payload
                    owned_session.abandon_not_started(record)
                else:
                    future.cancel()
                future.add_done_callback(lambda _future: coordinator.release(admission_ref))
                self._retain_owned_work(
                    coordinator, future, runtime_context, session, admission_ref
                )
                return {
                    "success": False,
                    "error": f"Tool timed out: {name}",
                    "uncertain": False,
                    "retryable": True,
                    "operation_status": "failed",
                    "effect_status": EffectStatus.NOT_STARTED.value,
                }

            if self._is_sync_boundary_async_result(result):
                if record is not None:
                    assert owned_session is not None
                    if isinstance(result, asyncio.Future):
                        if result.done():
                            result_payload = owned_session.mark_failed_after_entry(record)
                        else:
                            result_payload = owned_session.mark_uncertain(record)
                        self._reject_sync_returned_future(
                            result,
                            coordinator,
                            admission_ref,
                            runtime_context,
                            owned_session,
                            record,
                        )
                    else:
                        close_if_coroutine(result)
                        result_payload = owned_session.mark_failed_after_entry(record)
                        coordinator.release(admission_ref)
                    audit_execution_event(
                        "sync_returned_awaitable",
                        metadata,
                        effect=effect,
                        session=session,
                        attempt_id=record.attempt_id,
                        operation_status=result_payload["operation_status"],
                        effect_status=result_payload["effect_status"],
                    )
                    return result_payload
                if isinstance(result, asyncio.Future):
                    self._reject_sync_returned_future(
                        result,
                        coordinator,
                        admission_ref,
                        runtime_context,
                        session if isinstance(session, ToolExecutionSession) else None,
                        None,
                    )
                else:
                    close_if_coroutine(result)
                    coordinator.release(admission_ref)
                return execution_response("tool_requires_async_dispatch")

            normalized = validate_tool_result(result)
            coordinator.release(admission_ref)
            response_payload = None
            if record is not None:
                assert owned_session is not None
                envelope = {
                    "success": normalized.get("success", True) is not False,
                    "result": normalized,
                }
                if completed_at > deadline:
                    stored = owned_session.mark_uncertain(record)
                else:
                    stored = owned_session.mark_completed(
                        record,
                        envelope,
                        completed_at=completed_at,
                    )
                if stored.get("success") is False:
                    return stored
                response_payload = stored
            duration_ms = (time.perf_counter() - started) * 1000
            audit_execution_event(
                "execution_completed",
                metadata,
                effect=effect,
                session=session,
                attempt_id=record.attempt_id if record is not None else None,
                operation_status="succeeded",
                effect_status=EffectStatus.REPORTED_COMPLETE.value,
                duration_ms=duration_ms,
            )
            
            return response_payload or {
                "success": normalized.get("success", True) is not False,
                "result": normalized
            }
        
        except asyncio.TimeoutError:
            return {
                "success": False,
                "error": f"Tool timed out: {name}",
                "uncertain": False,
                "retryable": True,
                "operation_status": "failed",
                "effect_status": EffectStatus.NOT_STARTED.value,
            }
        except Exception as exc:
            logger.error("Tool %s execution failed (%s)", name, type(exc).__name__)
            if "admission" in locals() and "coordinator" in locals():
                coordinator.release(admission_ref)
            if "record" in locals() and record is not None:
                assert owned_session is not None
                return owned_session.mark_failed_after_entry(record)
            audit_session = (
                session if "session" in locals() and not isinstance(session, dict) else None
            )
            audit_attempt_id = (
                record.attempt_id if "record" in locals() and record is not None else None
            )
            audit_execution_event(
                "execution_failed",
                metadata,
                effect=effect,
                session=audit_session,
                attempt_id=audit_attempt_id,
                operation_status="failed",
                effect_status=EffectStatus.NOT_STARTED.value,
            )
            return {"success": False, "error": f"Tool execution failed: {name}"}
    
    async def call_tool_async(
        self,
        name: str,
        arguments: Dict[str, Any],
        context: ToolRuntimeContext | None = None,
        *,
        invocation_id: str | None = None,
    ) -> Dict[str, Any]:
        """
        Call a tool by name with arguments (async version).
        
        Args:
            name: Tool name
            arguments: Tool arguments as dictionary
            
        Returns:
            Tool execution result
        """
        if name not in self.tools:
            return {
                "success": False,
                "error": f"Unknown tool: {name}"
            }
        
        tool = self.tools[name]
        metadata = tool["metadata"]
        effect = classify_effect(metadata)
        runtime_context = context or self.context
        if not is_authorized(metadata, runtime_context):
            audit_tool_event(
                "execution_denied",
                metadata,
                arguments=_audit_argument_markers(arguments),
                result=execution_response(f"Tool is not authorized: {name}"),
                context=runtime_context,
            )
            return execution_response(f"Tool is not authorized: {name}")

        if not self._rate_limiter.allow(self._rate_limit_key(name, runtime_context)):
            audit_tool_event(
                "rate_limited",
                metadata,
                arguments=_audit_argument_markers(arguments),
                result=execution_response(f"Tool rate limit exceeded: {name}"),
                context=runtime_context,
            )
            return execution_response(f"Tool rate limit exceeded: {name}")

        if not isinstance(arguments, dict):
            return execution_response("Invalid tool arguments: expected object")

        capability_error = self._call_test_capability_error(metadata, runtime_context)
        if capability_error is not None:
            return capability_error

        invocation_context = (
            runtime_context if context is not None else replace(runtime_context, crm_scope=None)
        )
        prepared = self._prepare_arguments_for_handler(metadata, arguments, invocation_context)
        if prepared.get("error"):
            return execution_response(prepared["error"])
        handler_arguments = prepared["arguments"]
        
        try:
            argument_error = validate_tool_arguments(arguments, tool["parameters"])
            if argument_error:
                return execution_response(argument_error)

            handler = self._handler_for_async_invocation(
                metadata, tool, runtime_context, arguments,
            )
            is_coroutine_handler = inspect.iscoroutinefunction(handler)

            session = self._execution_session_for(effect, runtime_context)
            if isinstance(session, dict):
                return session

            if session is not None and not session.validate_context(runtime_context):
                return execution_response("tool_execution_authority_mismatch")

            scope_error = self._validate_call_test_scope(runtime_context, session)
            if scope_error is not None:
                return scope_error

            record = None
            owned_session: ToolExecutionSession | None = None
            if effect == ToolEffectClass.MUTATION_OR_UNKNOWN:
                if session is None:
                    return execution_response("tool_execution_context_required")
                owned_session = session
                invocation_id = str(invocation_id or "").strip()
                if not invocation_id:
                    return execution_response("tool_invocation_id_required")
                action, record, cached = owned_session.reserve_mutation(
                    metadata=metadata,
                    invocation_id=invocation_id,
                    arguments=arguments,
                )
                audit_execution_event(
                    action,
                    metadata,
                    effect=effect,
                    session=session,
                    attempt_id=record.attempt_id if record is not None else None,
                    operation_status=cached.get("operation_status") if cached else "reserved",
                    effect_status=cached.get("effect_status") if cached else None,
                )
                if action != "reserved":
                    return cached or execution_response("tool_execution_failed")

            started = time.perf_counter()
            timeout = self._timeout_seconds(name)
            deadline = started + timeout
            coordinator = session.coordinator if session is not None else self._coordinator
            admission = coordinator.try_admit(effect)
            if admission is None:
                if record is not None:
                    assert owned_session is not None
                    owned_session.abandon_not_started(record)
                return execution_response("tool_execution_capacity_exceeded")
            admission_ref = admission
            if is_coroutine_handler:
                async def run_async_handler() -> Any:
                    if record is not None:
                        assert owned_session is not None
                        owned_session.mark_started(record)
                    result = await handler(**handler_arguments)
                    return time.monotonic(), result

                task = asyncio.create_task(run_async_handler(), name=f"tool-{name}")
                if record is not None:
                    assert owned_session is not None
                    owned_session.attach_task(record, task)
                done, _pending = await asyncio.wait({task}, timeout=timeout)
                if not done:
                    if record is not None and record.started:
                        assert owned_session is not None
                        result_payload = owned_session.mark_uncertain(record)
                        if owned_session.mark_cancel_requested(record):
                            task.cancel()
                        task.add_done_callback(
                            lambda done_task: self._observe_late_task(
                                done_task,
                                record,
                                owned_session,
                                metadata,
                                effect,
                                coordinator,
                                admission_ref,
                            )
                        )
                        self._retain_owned_work(
                            coordinator,
                            task,
                            runtime_context,
                            owned_session,
                            admission_ref,
                        )
                        return result_payload
                    task.cancel()
                    if record is not None:
                        assert owned_session is not None
                        owned_session.abandon_not_started(record)
                    task.add_done_callback(lambda _task: coordinator.release(admission_ref))
                    self._retain_owned_work(
                        coordinator, task, runtime_context, session, admission_ref
                    )
                    return self._read_timeout_result(name)
                completed_at, result = task.result()
            else:
                def run_handler() -> Any:
                    if record is not None:
                        assert owned_session is not None
                        owned_session.mark_started(record)
                    result = handler(**handler_arguments)
                    return time.monotonic(), result

                future = coordinator.submit(admission_ref, run_handler, {}, release_on_done=False)
                if record is not None:
                    assert owned_session is not None
                    owned_session.attach_future(record, future)
                wrapped = asyncio.wrap_future(future)
                wrapped.add_done_callback(self._consume_asyncio_future_result)
                done, _pending = await asyncio.wait({cast(Any, wrapped)}, timeout=timeout)
                if not done:
                    if record is not None and record.started:
                        assert owned_session is not None
                        result_payload = owned_session.mark_uncertain(record)
                        if owned_session.mark_cancel_requested(record):
                            future.cancel()
                        future.add_done_callback(
                            lambda done_future: self._observe_late_sync(
                                done_future,
                                record,
                                owned_session,
                                metadata,
                                effect,
                                coordinator,
                                admission_ref,
                            )
                        )
                        audit_execution_event(
                            "timeout",
                            metadata,
                            effect=effect,
                            session=owned_session,
                            attempt_id=record.attempt_id,
                            operation_status=result_payload["operation_status"],
                            effect_status=result_payload["effect_status"],
                            duration_ms=(time.perf_counter() - started) * 1000,
                        )
                        self._retain_owned_work(
                            coordinator,
                            future,
                            runtime_context,
                            owned_session,
                            admission_ref,
                        )
                        return result_payload
                    if record is not None:
                        assert owned_session is not None
                        if owned_session.mark_cancel_requested(record):
                            cancelled = future.cancel()
                        else:
                            cancelled = future.cancelled()
                        if not cancelled and not future.cancelled():
                            result_payload = owned_session.mark_uncertain(record)
                            audit_execution_event(
                                "timeout",
                                metadata,
                                effect=effect,
                                session=owned_session,
                                attempt_id=record.attempt_id,
                                operation_status=result_payload["operation_status"],
                                effect_status=result_payload["effect_status"],
                                duration_ms=(time.perf_counter() - started) * 1000,
                            )
                            future.add_done_callback(
                                lambda done_future: self._observe_late_sync(
                                    done_future,
                                    record,
                                    owned_session,
                                    metadata,
                                    effect,
                                    coordinator,
                                    admission_ref,
                                )
                            )
                            self._retain_owned_work(
                                coordinator,
                                future,
                                runtime_context,
                                owned_session,
                                admission_ref,
                            )
                            return result_payload
                        owned_session.abandon_not_started(record)
                    else:
                        future.cancel()
                    future.add_done_callback(lambda _future: coordinator.release(admission_ref))
                    self._retain_owned_work(
                        coordinator, future, runtime_context, session, admission_ref
                    )
                    return self._read_timeout_result(name)
                completed_at, result = wrapped.result()

            if asyncio.isfuture(result) or inspect.isawaitable(result):
                source_awaitable = result
                if isinstance(result, asyncio.Future) and self._is_foreign_loop_future(result):
                    foreign_cancel_handled = False
                    try:
                        foreign_result = await self._handle_foreign_loop_returned_future(
                            result,
                            name,
                            runtime_context,
                            session,
                            record,
                            owned_session,
                            metadata,
                            effect,
                            coordinator,
                            admission_ref,
                            timeout=timeout,
                            started=started,
                        )
                    except asyncio.CancelledError:
                        foreign_cancel_handled = True
                        raise
                    if isinstance(foreign_result, dict):
                        return foreign_result
                    completed_at, result = foreign_result
                else:

                    async def await_with_completion(awaitable_result: Any) -> tuple[float, Any]:
                        value = await awaitable_result
                        return time.monotonic(), value

                    awaitable = asyncio.ensure_future(await_with_completion(result))
                    if record is not None:
                        assert owned_session is not None
                        owned_session.attach_task(record, awaitable)
                    if "admission" in locals():
                        awaitable.add_done_callback(
                            lambda _task: coordinator.release(admission_ref)
                        )
                    remaining = timeout - (time.perf_counter() - started)
                    if remaining <= 0:
                        if record is not None and record.started:
                            assert owned_session is not None
                            result_payload = owned_session.mark_uncertain(record)
                            if owned_session.mark_cancel_requested(record):
                                if asyncio.isfuture(source_awaitable):
                                    source_awaitable.cancel()
                                else:
                                    awaitable.cancel()
                            awaitable.add_done_callback(
                                lambda done_task: self._observe_late_task(
                                    done_task, record, owned_session, metadata, effect
                                )
                            )
                            self._retain_owned_work(
                                coordinator,
                                awaitable,
                                runtime_context,
                                owned_session,
                                admission_ref,
                            )
                            return result_payload
                        if asyncio.isfuture(source_awaitable):
                            source_awaitable.cancel()
                        else:
                            awaitable.cancel()
                        if "admission" in locals():
                            awaitable.add_done_callback(
                                lambda _task: coordinator.release(admission_ref)
                            )
                        self._retain_owned_work(
                            coordinator, awaitable, runtime_context, session, admission_ref
                        )
                        return self._read_timeout_result(name)
                    done, _pending = await asyncio.wait({awaitable}, timeout=remaining)
                    if not done:
                        if record is not None and record.started:
                            assert owned_session is not None
                            result_payload = owned_session.mark_uncertain(record)
                            if owned_session.mark_cancel_requested(record):
                                if asyncio.isfuture(source_awaitable):
                                    source_awaitable.cancel()
                                else:
                                    awaitable.cancel()
                            awaitable.add_done_callback(
                                lambda done_task: self._observe_late_task(
                                    done_task, record, owned_session, metadata, effect
                                )
                            )
                            self._retain_owned_work(
                                coordinator,
                                awaitable,
                                runtime_context,
                                owned_session,
                                admission_ref,
                            )
                            return result_payload
                        if asyncio.isfuture(source_awaitable):
                            source_awaitable.cancel()
                        else:
                            awaitable.cancel()
                        if "admission" in locals():
                            awaitable.add_done_callback(
                                lambda _task: coordinator.release(admission_ref)
                            )
                        self._retain_owned_work(
                            coordinator, awaitable, runtime_context, session, admission_ref
                        )
                        return self._read_timeout_result(name)
                    completed_at, result = awaitable.result()
            elif "admission" in locals():
                coordinator.release(admission_ref)

            normalized = validate_tool_result(result)
            response_payload = None
            if record is not None:
                assert owned_session is not None
                envelope = {
                    "success": normalized.get("success", True) is not False,
                    "result": normalized,
                }
                if completed_at > deadline:
                    stored = owned_session.mark_uncertain(record)
                else:
                    stored = owned_session.mark_completed(
                        record,
                        envelope,
                        completed_at=completed_at,
                    )
                if stored.get("success") is False:
                    return stored
                response_payload = stored
            duration_ms = (time.perf_counter() - started) * 1000
            audit_execution_event(
                "execution_completed",
                metadata,
                effect=effect,
                session=session,
                attempt_id=record.attempt_id if record is not None else None,
                operation_status="succeeded",
                effect_status=EffectStatus.REPORTED_COMPLETE.value,
                duration_ms=duration_ms,
            )
            
            return response_payload or {
                "success": normalized.get("success", True) is not False,
                "result": normalized
            }
        
        except asyncio.CancelledError:
            if locals().get("foreign_cancel_handled"):
                raise
            if "record" in locals() and record is not None:
                if not record.started:
                    record_task = record.task
                    record_future = record.future
                    assert owned_session is not None
                    should_abandon = True
                    if record_task is not None:
                        if record_task.done():
                            if record_task.cancelled():
                                self._consume_asyncio_future_result(record_task)
                                if "coordinator" in locals() and "admission" in locals():
                                    coordinator.release(admission_ref)
                            else:
                                owned_session.mark_uncertain(record)
                                self._observe_late_task(
                                    record_task,
                                    record,
                                    owned_session,
                                    metadata,
                                    effect,
                                    coordinator if "coordinator" in locals() else None,
                                    admission_ref if "admission" in locals() else None,
                                )
                                should_abandon = False
                        else:
                            cancel_already_requested = not owned_session.mark_cancel_requested(
                                record
                            )
                            cancellation_pending = (
                                record_task.cancelled()
                                or getattr(record_task, "cancelling", lambda: 0)() > 0
                            )
                            if not cancel_already_requested:
                                cancellation_pending = record_task.cancel()
                            if cancel_already_requested or cancellation_pending:
                                if "coordinator" in locals() and "admission" in locals():
                                    record_task.add_done_callback(
                                        lambda _task: coordinator.release(admission_ref)
                                    )
                                self._retain_owned_work(
                                    coordinator,
                                    record_task,
                                    runtime_context,
                                    owned_session,
                                    admission_ref,
                                )
                            else:
                                owned_session.mark_uncertain(record)
                                record_task.add_done_callback(
                                    lambda done_task: self._observe_late_task(
                                        done_task,
                                        record,
                                        owned_session,
                                        metadata,
                                        effect,
                                        coordinator,
                                        admission_ref,
                                    )
                                )
                                self._retain_owned_work(
                                    coordinator,
                                    record_task,
                                    runtime_context,
                                    owned_session,
                                    admission_ref,
                                )
                                should_abandon = False
                    if record_future is not None:
                        if record_future.done():
                            if record_future.cancelled():
                                self._consume_concurrent_future_result(record_future)
                                if "coordinator" in locals() and "admission" in locals():
                                    coordinator.release(admission_ref)
                            else:
                                owned_session.mark_uncertain(record)
                                self._observe_late_sync(
                                    record_future,
                                    record,
                                    owned_session,
                                    metadata,
                                    effect,
                                    coordinator if "coordinator" in locals() else None,
                                    admission_ref if "admission" in locals() else None,
                                )
                                should_abandon = False
                        else:
                            if owned_session.mark_cancel_requested(record):
                                cancelled = record_future.cancel()
                            else:
                                cancelled = record_future.cancelled()
                            if cancelled or record_future.cancelled():
                                if "coordinator" in locals() and "admission" in locals():
                                    record_future.add_done_callback(
                                        lambda _future: coordinator.release(admission_ref)
                                    )
                                self._retain_owned_work(
                                    coordinator,
                                    record_future,
                                    runtime_context,
                                    owned_session,
                                    admission_ref,
                                )
                            else:
                                result_payload = owned_session.mark_uncertain(record)
                                audit_execution_event(
                                    "cancel",
                                    metadata,
                                    effect=effect,
                                    session=owned_session,
                                    attempt_id=record.attempt_id,
                                    operation_status=result_payload["operation_status"],
                                    effect_status=result_payload["effect_status"],
                                )
                                record_future.add_done_callback(
                                    lambda done_future: self._observe_late_sync(
                                        done_future,
                                        record,
                                        owned_session,
                                        metadata,
                                        effect,
                                        coordinator,
                                        admission_ref,
                                    )
                                )
                                self._retain_owned_work(
                                    coordinator,
                                    record_future,
                                    runtime_context,
                                    owned_session,
                                    admission_ref,
                                )
                                should_abandon = False
                    if should_abandon:
                        owned_session.abandon_not_started(record)
                    raise
                assert owned_session is not None
                result_payload = owned_session.mark_uncertain(record)
                audit_execution_event(
                    "cancel",
                    metadata,
                    effect=effect,
                    session=owned_session,
                    attempt_id=record.attempt_id,
                    operation_status=result_payload["operation_status"],
                    effect_status=result_payload["effect_status"],
                )
                if record.task is not None and not record.task.done():
                    if owned_session.mark_cancel_requested(record):
                        if "source_awaitable" in locals() and asyncio.isfuture(source_awaitable):
                            source_awaitable.cancel()
                        else:
                            record.task.cancel()
                    record.task.add_done_callback(
                        lambda done_task: self._observe_late_task(
                            done_task,
                            record,
                            owned_session,
                            metadata,
                            effect,
                            coordinator,
                            admission_ref,
                        )
                    )
                    self._retain_owned_work(
                        coordinator,
                        record.task,
                        runtime_context,
                        owned_session,
                        admission_ref,
                    )
                elif "awaitable" in locals() and not awaitable.done():
                    if owned_session.mark_cancel_requested(record):
                        if "source_awaitable" in locals() and asyncio.isfuture(source_awaitable):
                            source_awaitable.cancel()
                        else:
                            awaitable.cancel()
                    awaitable.add_done_callback(
                        lambda done_task: self._observe_late_task(
                            done_task,
                            record,
                            owned_session,
                            metadata,
                            effect,
                            coordinator if "coordinator" in locals() else None,
                            admission_ref if "admission" in locals() else None,
                        )
                    )
                    if "coordinator" in locals() and "admission" in locals():
                        self._retain_owned_work(
                            coordinator,
                            awaitable,
                            runtime_context,
                            owned_session,
                            admission_ref,
                        )
                    else:
                        self._retain_until_done(awaitable)
                elif record.task is not None and record.task.done():
                    self._request_returned_future_cancel_from_task(
                        record.task,
                        owned_session,
                        record,
                    )
                    self._observe_late_task(
                        record.task,
                        record,
                        owned_session,
                        metadata,
                        effect,
                        coordinator if "coordinator" in locals() else None,
                        admission_ref if "admission" in locals() else None,
                    )
                record_future = record.future
                if record.task is None and record_future is not None:
                    if record_future.done():
                        self._request_returned_future_cancel_from_sync_future(
                            record_future,
                            owned_session,
                            record,
                        )
                        self._observe_late_sync(
                            record_future,
                            record,
                            owned_session,
                            metadata,
                            effect,
                            coordinator if "coordinator" in locals() else None,
                            admission_ref if "admission" in locals() else None,
                        )
                    else:
                        if owned_session.mark_cancel_requested(record):
                            record_future.cancel()
                        record_future.add_done_callback(
                            lambda done_future: self._observe_late_sync(
                                done_future,
                                record,
                                owned_session,
                                metadata,
                                effect,
                                coordinator,
                                admission_ref,
                            )
                        )
                        self._retain_owned_work(
                            coordinator,
                            record_future,
                            runtime_context,
                            owned_session,
                            admission_ref,
                        )
            elif "awaitable" in locals() and not awaitable.done():
                awaitable.cancel()
                if "coordinator" in locals() and "admission" in locals():
                    awaitable.add_done_callback(lambda _task: coordinator.release(admission_ref))
                    retained_session = (
                        session if isinstance(session, ToolExecutionSession) else None
                    )
                    self._retain_owned_work(
                        coordinator, awaitable, runtime_context, retained_session, admission_ref
                    )
                else:
                    self._retain_until_done(awaitable)
            elif "future" in locals():
                if "coordinator" in locals() and "admission" in locals():
                    retained_session = (
                        session if isinstance(session, ToolExecutionSession) else None
                    )
                    if future.done():
                        try:
                            _completed_at, returned_result = future.result()
                        except (FutureCancelledError, Exception):
                            coordinator.release(admission_ref)
                        else:
                            if isinstance(returned_result, asyncio.Future):
                                self._request_asyncio_future_cancel_once(returned_result)
                                self._observe_foreign_read_future(
                                    returned_result,
                                    coordinator,
                                    admission_ref,
                                    runtime_context,
                                    retained_session,
                                )
                            elif inspect.isawaitable(returned_result):
                                close_if_coroutine(returned_result)
                                coordinator.release(admission_ref)
                            else:
                                coordinator.release(admission_ref)
                    else:
                        future.cancel()
                        future.add_done_callback(lambda _future: coordinator.release(admission_ref))
                        self._retain_owned_work(
                            coordinator, future, runtime_context, retained_session, admission_ref
                        )
                else:
                    future.cancel()
                    self._retain_until_done(future)
            elif "task" in locals():
                task.cancel()
                if "coordinator" in locals():
                    if "admission" in locals():
                        task.add_done_callback(lambda _task: coordinator.release(admission_ref))
                    retained_session = (
                        session if isinstance(session, ToolExecutionSession) else None
                    )
                    self._retain_owned_work(coordinator, task, runtime_context, retained_session)
                else:
                    self._retain_until_done(task)
            raise
        except TimeoutError:
            logger.warning("Tool %s execution timed out", name)
            if "admission" in locals() and "coordinator" in locals():
                coordinator.release(admission_ref)
            if "record" in locals() and record is not None and record.started:
                assert owned_session is not None
                return owned_session.mark_failed_after_entry(record)
            audit_session = (
                session if "session" in locals() and not isinstance(session, dict) else None
            )
            audit_attempt_id = (
                record.attempt_id if "record" in locals() and record is not None else None
            )
            audit_execution_event(
                "execution_timeout",
                metadata,
                effect=effect,
                session=audit_session,
                attempt_id=audit_attempt_id,
                operation_status="failed",
                effect_status=EffectStatus.NOT_STARTED.value,
            )
            return self._read_timeout_result(name)
        except Exception as exc:
            logger.error("Tool %s execution failed (%s)", name, type(exc).__name__)
            if "admission" in locals() and "coordinator" in locals():
                coordinator.release(admission_ref)
            if "record" in locals() and record is not None:
                assert owned_session is not None
                return owned_session.mark_failed_after_entry(record)
            audit_session = (
                session if "session" in locals() and not isinstance(session, dict) else None
            )
            audit_attempt_id = (
                record.attempt_id if "record" in locals() and record is not None else None
            )
            audit_execution_event(
                "execution_failed",
                metadata,
                effect=effect,
                session=audit_session,
                attempt_id=audit_attempt_id,
                operation_status="failed",
                effect_status=EffectStatus.NOT_STARTED.value,
            )
            return {"success": False, "error": f"Tool execution failed: {name}"}

    def _execution_session_for(
        self,
        effect: ToolEffectClass,
        context: ToolRuntimeContext,
    ) -> ToolExecutionSession | dict[str, Any] | None:
        session = context.execution_session
        if session is not None and session.is_closed:
            return execution_response("tool_execution_session_closed")
        if effect == ToolEffectClass.MUTATION_OR_UNKNOWN and session is None:
            return execution_response("tool_execution_context_required")
        return session

    def _augment_parameters_for_runtime_controls(
        self,
        name: str,
        parameters: Dict[str, Any],
    ) -> Dict[str, Any]:
        if name != "add_customer_fact" or "response_mode" in parameters:
            return parameters
        augmented = dict(parameters)
        augmented["response_mode"] = {
            "type": "string",
            "enum": ["normal", "silent_on_success"],
            "description": (
                "Controls whether a successful final write should cause a spoken follow-up. "
                "This runtime control is not stored as customer data."
            ),
        }
        return augmented

    def _handler_for_async_invocation(
        self,
        metadata: ToolMetadata,
        tool: Dict[str, Any],
        context: ToolRuntimeContext,
        arguments: Dict[str, Any],
    ) -> Callable[..., Any]:
        if context.call_test_scope is None:
            return cast(Callable[..., Any], tool["handler"])
        if metadata.source_module not in CRM_DATA_TOOL_MODULES:
            return cast(Callable[..., Any], tool["handler"])
        if metadata.name not in self._call_test_fixture_tools(context):
            return self._fixture_unavailable_handler(metadata.name)
        return self._call_test_fixture_handler(
            metadata.name, context,
            response_mode=arguments.get("response_mode", "normal"),
        )

    def _call_test_capability_error(
        self,
        metadata: ToolMetadata,
        context: ToolRuntimeContext,
    ) -> dict[str, Any] | None:
        if context.call_test_scope is None:
            return None
        if metadata.name in self._call_test_capabilities():
            return None
        return execution_response(f"call_test_capability_unavailable: {metadata.name}")

    def _call_test_capabilities(self) -> frozenset[str]:
        try:
            return frozenset(str(name) for name in CALL_TEST_CAPABILITIES)
        except TypeError:
            return frozenset()

    def _call_test_fixture_tools(self, context: ToolRuntimeContext) -> frozenset[str]:
        if context.call_test_scope is None:
            return frozenset()
        store_cls = SuiteStore
        if store_cls is None:
            return frozenset()
        capabilities = self._manifest_fixture_tools()
        if capabilities:
            return capabilities & CALL_TEST_FIXTURE_TOOLS
        scope = context.call_test_scope
        try:
            store = store_cls(scope.run_dir)
        except Exception:
            return frozenset()
        try:
            for method_name in ("fixture_capabilities", "list_fixture_tools", "controlled_tools"):
                method = getattr(store, method_name, None)
                if not callable(method):
                    continue
                try:
                    capabilities = method()
                except Exception:
                    continue
                if isinstance(capabilities, dict):
                    capabilities = capabilities.keys()
                try:
                    return frozenset(str(item) for item in capabilities) & CALL_TEST_FIXTURE_TOOLS
                except TypeError:
                    continue
            return frozenset()
        finally:
            close = getattr(store, "close", None)
            if callable(close):
                close()

    def _manifest_fixture_tools(self) -> frozenset[str]:
        try:
            return frozenset(
                name
                for name, spec in CALL_TEST_CAPABILITIES.items()
                if isinstance(spec, dict) and spec.get("kind") in {"read", "write"}
            )
        except AttributeError:
            return frozenset()

    def _call_test_fixture_handler(
        self,
        name: str,
        context: ToolRuntimeContext,
        *,
        response_mode: str,
    ) -> Callable[..., Any]:
        async def handler(**handler_arguments: Any) -> dict[str, Any]:
            store_cls = SuiteStore
            if store_cls is None:
                return execution_response("call_test_store_unavailable")
            scope = context.call_test_scope
            store = None
            try:
                store = store_cls(scope.run_dir)
                result = store.execute_fixture(
                    scope,
                    name,
                    dict(handler_arguments),
                    origin=context.operation_origin or "llm",
                    tool_timeout_seconds=self._timeout_seconds(name),
                    response_mode=response_mode,
                )
                if inspect.isawaitable(result):
                    result = await result
                return validate_tool_result(result)
            except Exception as exc:
                logger.error("Call test fixture %s failed (%s)", name, type(exc).__name__)
                raise
            finally:
                if store is not None:
                    close = getattr(store, "close", None)
                    if callable(close):
                        close()

        return handler

    def _validate_call_test_scope(
        self,
        context: ToolRuntimeContext,
        session: ToolExecutionSession | None,
    ) -> dict[str, Any] | None:
        scope = context.call_test_scope
        if scope is None:
            return None
        store_cls = SuiteStore
        if store_cls is None:
            return execution_response("call_test_store_unavailable")
        if session is None:
            return execution_response("tool_execution_context_required")
        try:
            store = store_cls(scope.run_dir)
            try:
                claim_execution = getattr(store, "claim_execution", None)
                if callable(claim_execution):
                    claim_execution(
                        scope,
                        session.session_id,
                        allow_closed=(context.operation_origin == "post_call"),
                    )
                elif store.get_scope(scope.call_sid) != scope:
                    return execution_response("call_test_scope_invalid")
            finally:
                close = getattr(store, "close", None)
                if callable(close):
                    close()
        except Exception:
            return execution_response("call_test_scope_invalid")
        return None

    def _fixture_unavailable_handler(self, name: str) -> Callable[..., dict[str, Any]]:
        def handler(**_handler_arguments: Any) -> dict[str, Any]:
            return execution_response(f"call_test_fixture_unavailable: {name}")

        return handler

    def _read_timeout_result(self, name: str) -> dict[str, Any]:
        return {
            "success": False,
            "error": f"Tool timed out: {name}",
            "uncertain": False,
            "retryable": True,
            "operation_status": "failed",
            "effect_status": EffectStatus.NOT_STARTED.value,
        }

    def _not_started_cancelled_result(self, name: str) -> dict[str, Any]:
        return {
            "success": False,
            "error": f"Tool cancelled before start: {name}",
            "uncertain": False,
            "retryable": False,
            "operation_status": "failed",
            "effect_status": EffectStatus.NOT_STARTED.value,
        }

    def _retain_until_done(self, work: Any) -> None:
        if work.done():
            self._consume_future_result(work)
            return
        default_coordinator().retain_until_done(work, self)
        self._detached_work.add(work)

        def release(done_work: Any) -> None:
            self._detached_work.discard(done_work)
            self._consume_future_result(done_work)

        try:
            work.add_done_callback(release)
        except RuntimeError:
            if work.done():
                release(work)
            return
        if work.done():
            release(work)

    def _retain_owned_work(
        self,
        coordinator: ToolWorkCoordinator,
        work: Any,
        runtime_context: ToolRuntimeContext | None = None,
        session: ToolExecutionSession | None = None,
        admission: Any | None = None,
    ) -> None:
        coordinator.retain_until_done(work, self, runtime_context, session, admission)

    def _is_sync_boundary_async_result(self, result: Any) -> bool:
        return isinstance(result, asyncio.Future) or inspect.isawaitable(result)

    def _future_owner_loop(
        self, future: asyncio.Future[Any]
    ) -> asyncio.AbstractEventLoop | None:
        try:
            return future.get_loop()
        except RuntimeError:
            return None

    def _is_foreign_loop_future(self, future: asyncio.Future[Any]) -> bool:
        owner_loop = self._future_owner_loop(future)
        if owner_loop is None:
            return False
        try:
            return owner_loop is not asyncio.get_running_loop()
        except RuntimeError:
            return False

    def _request_asyncio_future_cancel_once(self, future: asyncio.Future[Any]) -> None:
        marker = "_voice_agent_source_cancel_requested"
        if getattr(future, marker, False):
            return
        try:
            setattr(future, marker, True)
        except Exception:
            pass

        def cancel_source() -> None:
            if not future.done():
                future.cancel()

        owner_loop = self._future_owner_loop(future)
        if owner_loop is not None and not owner_loop.is_closed():
            try:
                owner_loop.call_soon_threadsafe(cancel_source)
                return
            except RuntimeError:
                if future.done():
                    self._consume_asyncio_future_result(future)
                return
        if future.done():
            self._consume_asyncio_future_result(future)

    def _observe_foreign_read_future(
        self,
        returned_future: asyncio.Future[Any],
        coordinator: ToolWorkCoordinator,
        admission: Any,
        runtime_context: ToolRuntimeContext,
        session: ToolExecutionSession | None,
    ) -> None:
        def finish(done_future: asyncio.Future[Any]) -> None:
            coordinator.release_retained_work(done_future)
            self._consume_asyncio_future_result(done_future)
            coordinator.release(admission)

        if returned_future.done():
            finish(returned_future)
            return

        self._retain_owned_work(
            coordinator,
            returned_future,
            runtime_context,
            session,
            admission,
        )

        def wire_completion() -> None:
            if returned_future.done():
                finish(returned_future)
                return
            returned_future.add_done_callback(finish)

        owner_loop = self._future_owner_loop(returned_future)
        if owner_loop is not None and not owner_loop.is_closed():
            try:
                owner_loop.call_soon_threadsafe(wire_completion)
            except RuntimeError:
                if returned_future.done():
                    finish(returned_future)
            return
        if returned_future.done():
            finish(returned_future)

    async def _handle_foreign_loop_returned_future(
        self,
        returned_future: asyncio.Future[Any],
        name: str,
        runtime_context: ToolRuntimeContext,
        session: ToolExecutionSession | None,
        record: Any | None,
        owned_session: ToolExecutionSession | None,
        metadata: ToolMetadata,
        effect: ToolEffectClass,
        coordinator: ToolWorkCoordinator,
        admission: Any,
        *,
        timeout: float,
        started: float,
    ) -> tuple[float, Any] | dict[str, Any]:
        local_loop = asyncio.get_running_loop()
        bridge: asyncio.Future[tuple[float, Any]] = local_loop.create_future()
        self._retain_owned_work(coordinator, returned_future, runtime_context, session, admission)

        def settle_bridge(done_future: asyncio.Future[Any]) -> None:
            completed_at = time.monotonic()

            def settle_on_local_loop() -> None:
                if bridge.done():
                    return
                try:
                    result = done_future.result()
                except asyncio.CancelledError as exc:
                    bridge.set_exception(exc)
                except Exception as exc:
                    bridge.set_exception(exc)
                else:
                    bridge.set_result((completed_at, result))

            try:
                local_loop.call_soon_threadsafe(settle_on_local_loop)
            except RuntimeError:
                self._consume_asyncio_future_result(done_future)

        def wire_source_completion() -> None:
            if returned_future.done():
                settle_bridge(returned_future)
                return
            returned_future.add_done_callback(settle_bridge)

        owner_loop = self._future_owner_loop(returned_future)
        if owner_loop is not None and not owner_loop.is_closed():
            try:
                owner_loop.call_soon_threadsafe(wire_source_completion)
            except RuntimeError:
                if returned_future.done():
                    settle_bridge(returned_future)
        elif returned_future.done():
            settle_bridge(returned_future)

        async def await_bridge() -> tuple[float, Any]:
            return await bridge

        bridge_task = asyncio.create_task(await_bridge(), name=f"tool-{name}-foreign-return")
        bridge_task.add_done_callback(self._consume_asyncio_future_result)
        if record is not None:
            assert owned_session is not None
            owned_session.attach_task(record, bridge_task)

        def handle_timeout_or_local_cancel(*, propagate_cancel: bool) -> dict[str, Any]:
            if record is not None:
                assert owned_session is not None
                result_payload = owned_session.mark_uncertain(record)
                owned_session.mark_cancel_requested(record)
                self._request_asyncio_future_cancel_once(returned_future)
                self._observe_returned_future(
                    returned_future,
                    record,
                    owned_session,
                    metadata,
                    effect,
                    coordinator,
                    admission,
                )
                audit_execution_event(
                    "cancel" if propagate_cancel else "timeout",
                    metadata,
                    effect=effect,
                    session=owned_session,
                    attempt_id=record.attempt_id,
                    operation_status=result_payload["operation_status"],
                    effect_status=result_payload["effect_status"],
                    duration_ms=(time.perf_counter() - started) * 1000,
                )
                return result_payload

            self._request_asyncio_future_cancel_once(returned_future)
            self._observe_foreign_read_future(
                returned_future,
                coordinator,
                admission,
                runtime_context,
                session,
            )
            return self._read_timeout_result(name)

        remaining = timeout - (time.perf_counter() - started)
        if remaining <= 0:
            if not bridge_task.done():
                bridge_task.cancel()
            return handle_timeout_or_local_cancel(propagate_cancel=False)

        try:
            done, _pending = await asyncio.wait({bridge_task}, timeout=remaining)
        except asyncio.CancelledError:
            if not bridge_task.done():
                bridge_task.cancel()
            handle_timeout_or_local_cancel(propagate_cancel=True)
            raise

        if not done:
            if not bridge_task.done():
                bridge_task.cancel()
            return handle_timeout_or_local_cancel(propagate_cancel=False)

        try:
            completed = bridge_task.result()
        except asyncio.CancelledError:
            return handle_timeout_or_local_cancel(propagate_cancel=False)
        except Exception:
            if record is not None:
                assert owned_session is not None
                result_payload = owned_session.mark_failed_after_entry(record)
                coordinator.release(admission)
                return result_payload
            coordinator.release(admission)
            return execution_response(f"Tool execution failed: {name}")

        coordinator.release_retained_work(returned_future)
        coordinator.release(admission)
        return completed

    def _reject_sync_returned_future(
        self,
        returned_future: asyncio.Future[Any],
        coordinator: ToolWorkCoordinator,
        admission: Any,
        runtime_context: ToolRuntimeContext,
        session: ToolExecutionSession | None,
        record: Any | None,
    ) -> None:
        def finish_returned_future(done_future: asyncio.Future[Any]) -> None:
            coordinator.release_retained_work(done_future)
            self._consume_asyncio_future_result(done_future)
            if record is not None and session is not None:
                session.mark_failed_after_entry(record)
            coordinator.release(admission)

        if returned_future.done():
            finish_returned_future(returned_future)
            return

        self._retain_owned_work(
            coordinator,
            returned_future,
            runtime_context,
            session,
            admission,
        )

        def wire_and_cancel() -> None:
            if returned_future.done():
                finish_returned_future(returned_future)
                return
            returned_future.add_done_callback(finish_returned_future)
            should_cancel = True
            if record is not None and session is not None:
                should_cancel = session.mark_cancel_requested(record)
            if should_cancel:
                returned_future.cancel()

        try:
            owner_loop = returned_future.get_loop()
        except RuntimeError:
            owner_loop = None

        if owner_loop is not None and not owner_loop.is_closed():
            try:
                owner_loop.call_soon_threadsafe(wire_and_cancel)
            except RuntimeError:
                if returned_future.done():
                    finish_returned_future(returned_future)
                pass
            return

        if returned_future.done():
            finish_returned_future(returned_future)
            return

        # The owner loop may be open but temporarily paused, or closed before an
        # unfinished Future reaches a terminal state. In both cases the physical
        # async work is not known done, so preserve the conservative uncertain
        # attempt and keep the admission/owner refs rooted until actual
        # completion. We deliberately do not create a private loop for sync API.

    def _consume_asyncio_future_result(self, future: asyncio.Future[Any]) -> None:
        self._consume_future_result(future)

    def _consume_concurrent_future_result(self, future: ConcurrentFuture[Any]) -> None:
        self._consume_future_result(future)

    def _consume_future_result(self, future: Any) -> None:
        if not future.done():
            return
        try:
            future.result()
        except (asyncio.CancelledError, Exception):
            pass

    def _release_late_admission(
        self,
        coordinator: ToolWorkCoordinator | None,
        admission: Any | None,
    ) -> None:
        if coordinator is not None and admission is not None:
            coordinator.release(admission)

    def _complete_late_result(
        self,
        result: Any,
        record: Any,
        session: ToolExecutionSession,
        metadata: ToolMetadata,
        effect: ToolEffectClass,
        *,
        completed_at: float | None = None,
    ) -> None:
        try:
            normalized = validate_tool_result(result)
            session.mark_completed(
                record,
                {
                    "success": normalized.get("success", True) is not False,
                    "result": normalized,
                },
                completed_at=completed_at if completed_at is not None else time.monotonic(),
            )
        except Exception:
            session.mark_failed_after_entry(record)
        audit_execution_event(
            "late_completion",
            metadata,
            effect=effect,
            session=session,
            attempt_id=record.attempt_id,
            operation_status=record.state.value,
            effect_status=record.effect_status.value,
        )

    def _observe_returned_future(
        self,
        returned_future: asyncio.Future[Any],
        record: Any,
        session: ToolExecutionSession,
        metadata: ToolMetadata,
        effect: ToolEffectClass,
        coordinator: ToolWorkCoordinator | None,
        admission: Any | None,
    ) -> None:
        retention_coordinator = coordinator or default_coordinator()

        def complete_returned(done_future: asyncio.Future[Any]) -> None:
            retention_coordinator.release_retained_work(done_future)
            try:
                result = done_future.result()
            except (asyncio.CancelledError, Exception):
                session.mark_failed_after_entry(record)
            else:
                self._complete_late_result(
                    result,
                    record,
                    session,
                    metadata,
                    effect,
                    completed_at=time.monotonic(),
                )
            finally:
                self._release_late_admission(coordinator, admission)

        if returned_future.done():
            complete_returned(returned_future)
            return

        self._retain_owned_work(
            retention_coordinator,
            returned_future,
            None,
            session,
            admission,
        )

        def wire_completion() -> None:
            if returned_future.done():
                complete_returned(returned_future)
                return
            returned_future.add_done_callback(complete_returned)

        try:
            owner_loop = returned_future.get_loop()
        except RuntimeError:
            owner_loop = None

        if owner_loop is not None and not owner_loop.is_closed():
            try:
                owner_loop.call_soon_threadsafe(wire_completion)
            except RuntimeError:
                if returned_future.done():
                    complete_returned(returned_future)
            return

        if returned_future.done():
            complete_returned(returned_future)

    def _request_returned_future_cancel_from_task(
        self,
        task: asyncio.Task[Any],
        session: ToolExecutionSession,
        record: Any,
    ) -> None:
        try:
            task_result = task.result()
        except (asyncio.CancelledError, Exception):
            return
        returned_result = (
            task_result[1]
            if isinstance(task_result, tuple) and len(task_result) == 2
            else task_result
        )
        if isinstance(returned_result, asyncio.Future) and not returned_result.done():
            session.mark_cancel_requested(record)
            self._request_asyncio_future_cancel_once(returned_result)

    def _request_returned_future_cancel_from_sync_future(
        self,
        future: ConcurrentFuture[Any],
        session: ToolExecutionSession,
        record: Any,
    ) -> None:
        try:
            _completed_at, returned_result = future.result()
        except (FutureCancelledError, Exception):
            return
        if isinstance(returned_result, asyncio.Future) and not returned_result.done():
            session.mark_cancel_requested(record)
            self._request_asyncio_future_cancel_once(returned_result)

    def _observe_late_sync(
        self,
        future: Any,
        record: Any,
        session: ToolExecutionSession,
        metadata: ToolMetadata,
        effect: ToolEffectClass,
        coordinator: ToolWorkCoordinator | None = None,
        admission: Any | None = None,
    ) -> None:
        try:
            completed_at, result = future.result()
        except (FutureCancelledError, Exception):
            session.mark_failed_after_entry(record)
            self._release_late_admission(coordinator, admission)
            return
        if isinstance(result, asyncio.Future):
            self._observe_returned_future(
                result,
                record,
                session,
                metadata,
                effect,
                coordinator,
                admission,
            )
            return
        if asyncio.iscoroutine(result):
            close_if_coroutine(result)
            session.mark_failed_after_entry(record)
            self._release_late_admission(coordinator, admission)
            return
        self._complete_late_result(
            result,
            record,
            session,
            metadata,
            effect,
            completed_at=completed_at,
        )
        self._release_late_admission(coordinator, admission)

    def _observe_late_task(
        self,
        task: asyncio.Task[Any],
        record: Any,
        session: ToolExecutionSession,
        metadata: ToolMetadata,
        effect: ToolEffectClass,
        coordinator: ToolWorkCoordinator | None = None,
        admission: Any | None = None,
    ) -> None:
        try:
            task_result = task.result()
        except asyncio.CancelledError:
            session.mark_failed_after_entry(record)
            self._release_late_admission(coordinator, admission)
            return
        except Exception:
            session.mark_failed_after_entry(record)
            self._release_late_admission(coordinator, admission)
            return
        if isinstance(task_result, tuple) and len(task_result) == 2:
            completed_at, result = task_result
        else:
            completed_at, result = time.monotonic(), task_result
        if isinstance(result, asyncio.Future):
            self._observe_returned_future(
                result,
                record,
                session,
                metadata,
                effect,
                coordinator,
                admission,
            )
            return
        if asyncio.iscoroutine(result):
            close_if_coroutine(result)
            session.mark_failed_after_entry(record)
            self._release_late_admission(coordinator, admission)
            return
        self._complete_late_result(
            result,
            record,
            session,
            metadata,
            effect,
            completed_at=completed_at,
        )
        self._release_late_admission(coordinator, admission)

    def _prepare_arguments_for_handler(
        self,
        metadata: ToolMetadata,
        arguments: Dict[str, Any],
        context: ToolRuntimeContext,
    ) -> Dict[str, Any]:
        if metadata.source_module not in CRM_DATA_TOOL_MODULES:
            return {"arguments": self._strip_control_arguments(metadata, arguments)}

        for reserved in RESERVED_CRM_ARGUMENTS:
            if reserved in arguments:
                return {"error": f"Reserved CRM argument is not allowed: {reserved}"}

        if context.call_test_scope is not None:
            if metadata.name not in self._call_test_fixture_tools(context):
                return {"error": f"call_test_fixture_unavailable: {metadata.name}"}
            if "customer_id" in arguments and (
                arguments["customer_id"] != context.call_test_scope.contact_id
            ):
                return {"error": "call_test_contact_mismatch"}
            return {"arguments": self._strip_control_arguments(metadata, arguments)}

        if metadata.name == "search_knowledge_base" and context.crm_scope is None:
            return {"arguments": arguments}

        try:
            scope = require_crm_scope(context.crm_scope)
        except CrmScopeError as exc:
            return {"error": exc.code}

        handler_arguments = self._strip_control_arguments(metadata, arguments)
        handler_arguments["_crm_scope"] = scope
        return {"arguments": handler_arguments}

    def _strip_control_arguments(
        self,
        metadata: ToolMetadata,
        arguments: Dict[str, Any],
    ) -> Dict[str, Any]:
        if metadata.name != "add_customer_fact":
            return dict(arguments)
        return {key: value for key, value in arguments.items() if key not in CONTROL_ARGUMENTS}

    def _rate_limit_key(self, name: str, context: ToolRuntimeContext) -> str:
        tenant = context.tenant_id or "global"
        agent = context.agent_id or "default"
        return f"{tenant}:{agent}:{name}"

    def _timeout_seconds(self, name: str) -> float:
        raw = os.getenv("VOICE_AGENT_TOOL_TIMEOUT_SECONDS", "12")
        return normalize_timeout_seconds(raw, tool_name=name)
    
    # Tool Handlers
    
    def _get_current_time(self, **_: Any) -> str:
        """Get current date and time."""
        now = datetime.datetime.now()
        return now.strftime("%Y-%m-%d %H:%M:%S")
    
    def _calculate(self, operation: str, a: float, b: float) -> Dict[str, Any]:
        """Perform arithmetic calculation."""
        operations = {
            "add": lambda x, y: x + y,
            "subtract": lambda x, y: x - y,
            "multiply": lambda x, y: x * y,
            "divide": lambda x, y: x / y if y != 0 else None
        }
        
        if operation not in operations:
            return {"error": f"Unknown operation: {operation}"}
        
        result = operations[operation](a, b)
        
        if result is None:
            return {"error": "Division by zero"}
        if isinstance(result, float) and not math.isfinite(result):
            return {"error": "Calculation result is not finite"}
        
        return {
            "operation": operation,
            "a": a,
            "b": b,
            "result": result
        }
    
    def _get_system_info(self) -> Dict[str, str]:
        """Get system information."""
        return {
            "os": platform.system(),
            "os_version": platform.release(),
            "python_version": platform.python_version(),
            "machine": platform.machine(),
            "processor": platform.processor()
        }
    
    def _format_date(self, date_string: str, format: str) -> str | Dict[str, str]:
        """Format a date string."""
        try:
            date = datetime.datetime.strptime(date_string, "%Y-%m-%d")
            
            formats = {
                "full": "%A, %B %d, %Y",
                "short": "%m/%d/%Y",
                "iso": "%Y-%m-%d",
                "brazilian": "%d/%m/%Y"
            }
            
            if format not in formats:
                return {"error": "Unknown date format"}
            
            return date.strftime(formats[format])
        
        except ValueError:
            return {"error": "Invalid date string: expected a valid YYYY-MM-DD date"}


# Global instance
_mcp_server: MCPToolsServer | None = None
_mcp_server_initialized = False


def get_mcp_server() -> MCPToolsServer:
    """Get or create global MCP tools server instance."""
    global _mcp_server
    if _mcp_server is None:
        _mcp_server = MCPToolsServer()
    return _mcp_server


async def get_mcp_server_async() -> MCPToolsServer:
    """Get or create global MCP tools server instance with async initialization."""
    global _mcp_server, _mcp_server_initialized
    if _mcp_server is None:
        _mcp_server = MCPToolsServer()
    
    if not _mcp_server_initialized:
        await _mcp_server._load_external_mcp_servers()
        _mcp_server_initialized = True
    
    return _mcp_server


if __name__ == "__main__":
    # Example usage
    logging.basicConfig(level=logging.INFO)
    
    server = MCPToolsServer()
    
    # List tools
    print("Available tools:")
    for tool in server.list_tools():
        print(f"  - {tool['name']}: {tool['description']}")
    
    # Test tools
    print("\nTesting tools:")
    
    result = server.call_tool("get_current_time", {})
    print(f"Current time: {result}")
    
    result = server.call_tool("calculate", {"operation": "add", "a": 5, "b": 3})
    print(f"Calculate 5 + 3: {result}")
    
    result = server.call_tool("get_system_info", {})
    print(f"System info: {json.dumps(result, indent=2)}")
    
    result = server.call_tool("format_date", {"date_string": "2025-10-06", "format": "brazilian"})
    print(f"Format date: {result}")
