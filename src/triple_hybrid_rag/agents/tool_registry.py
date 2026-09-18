"""Structured registry for agent-visible tools.

The registry keeps tool metadata, handlers, per-agent visibility, and capability
gates separate from the Agentic RAG sandbox. It is intentionally dependency-light
and exposes a small adapter seam for the existing ``AgenticRAG`` tool protocol.
"""

from __future__ import annotations

import inspect
import json
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, Protocol, cast

from triple_hybrid_rag.tool_validator import (
    ToolArgumentValidationError,
    provider_tool_schemas,
    validate_tool_arguments,
)


class ToolCategory(str, Enum):
    """High-level categories for agent tools."""

    RETRIEVAL = "retrieval"
    SEARCH = "search"
    GRAPH = "graph"
    WRITE = "write"
    ADMIN = "admin"


type ToolHandler = Callable[..., Any | Awaitable[Any]]
type CapabilityPredicate = Callable[[str], bool]
type CapabilityGate = Mapping[str, bool] | CapabilityPredicate | None


class AgenticToolProtocol(Protocol):
    """Structural subset consumed by ``AgenticRAG``."""

    name: str
    description: str

    async def execute(self, input_text: str) -> Any:
        """Execute a tool with Agentic RAG's string input."""


@dataclass(frozen=True)
class ToolSchema:
    """Structured metadata exposed to planners and provider tool adapters."""

    name: str
    description: str
    category: ToolCategory
    parameters_schema: Mapping[str, Any]
    capabilities: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return a stable JSON-compatible schema dictionary."""

        return {
            "name": self.name,
            "description": self.description,
            "category": self.category.value,
            "parameters": dict(self.parameters_schema),
            "capabilities": list(self.capabilities),
            "metadata": dict(self.metadata),
        }

    def provider_schemas(self, *, strict_description: bool = False) -> dict[str, dict[str, Any]]:
        """Return MCP/OpenAI/Anthropic projections for this registry schema."""

        return cast(
            dict[str, dict[str, Any]],
            provider_tool_schemas(
                name=self.name,
                description=self.description,
                parameters_schema=dict(self.parameters_schema),
                strict_description=strict_description,
            ),
        )


@dataclass(frozen=True)
class RegisteredTool:
    """A validated tool schema plus executable handler."""

    schema: ToolSchema
    handler: ToolHandler


@dataclass(frozen=True)
class AgentToolAssignment:
    """Allowed tool names for one agent role or identifier."""

    agent_id: str
    tool_names: tuple[str, ...]


class ToolRegistry:
    """Deterministic registry for schemas, handlers, assignments, and gates."""

    def __init__(
        self,
        *,
        capability_gate: CapabilityGate = None,
        agent_tool_assignments: Mapping[str, Sequence[str]] | None = None,
    ) -> None:
        self._tools: dict[str, RegisteredTool] = {}
        self._capability_gate = capability_gate
        self._assignments: dict[str, tuple[str, ...]] = {}
        for agent_id, tool_names in (agent_tool_assignments or {}).items():
            self.assign_tools(agent_id, tool_names)

    def register(
        self,
        *,
        name: str,
        description: str,
        category: ToolCategory | str,
        parameters_schema: Mapping[str, Any],
        handler: ToolHandler,
        capabilities: Sequence[str] = (),
        metadata: Mapping[str, Any] | None = None,
        replace_existing: bool = False,
    ) -> RegisteredTool:
        """Register a tool and reject duplicate names unless replacement is explicit."""

        schema = ToolSchema(
            name=_normalize_name(name),
            description=description.strip(),
            category=_coerce_category(category),
            parameters_schema=dict(parameters_schema),
            capabilities=tuple(sorted(_normalize_capability(item) for item in capabilities)),
            metadata=dict(metadata or {}),
        )
        self._validate_tool(schema, handler)

        if schema.name in self._tools and not replace_existing:
            raise ValueError(f"Tool already registered: {schema.name}")

        registered = RegisteredTool(schema=schema, handler=handler)
        self._tools[schema.name] = registered
        return registered

    def update(self, name: str, **changes: Any) -> RegisteredTool:
        """Update a registered tool schema or handler deterministically."""

        tool_name = _normalize_name(name)
        current = self.get(tool_name)
        handler = changes.pop("handler", current.handler)
        schema_changes = dict(changes)
        if "category" in schema_changes:
            schema_changes["category"] = _coerce_category(schema_changes["category"])
        if "parameters_schema" in schema_changes:
            schema_changes["parameters_schema"] = dict(schema_changes["parameters_schema"])
        if "capabilities" in schema_changes:
            schema_changes["capabilities"] = tuple(
                sorted(_normalize_capability(item) for item in schema_changes["capabilities"])
            )
        if "metadata" in schema_changes:
            schema_changes["metadata"] = dict(schema_changes["metadata"])

        schema = replace(current.schema, **schema_changes)
        self._validate_tool(schema, handler)
        updated = RegisteredTool(schema=schema, handler=handler)
        self._tools[tool_name] = updated
        return updated

    def get(self, name: str) -> RegisteredTool:
        """Return a registered tool by normalized name."""

        tool_name = _normalize_name(name)
        try:
            return self._tools[tool_name]
        except KeyError as exc:
            raise KeyError(f"Unknown tool: {tool_name}") from exc

    def assign_tools(self, agent_id: str, tool_names: Sequence[str]) -> AgentToolAssignment:
        """Set the complete visible-tool assignment for one agent."""

        normalized_agent = agent_id.strip()
        if not normalized_agent:
            raise ValueError("Agent id is required")
        normalized_tools = tuple(sorted({_normalize_name(tool_name) for tool_name in tool_names}))
        self._assignments[normalized_agent] = normalized_tools
        return AgentToolAssignment(agent_id=normalized_agent, tool_names=normalized_tools)

    def visible_tools(
        self,
        agent_id: str,
        *,
        capability_gate: CapabilityGate = None,
    ) -> tuple[RegisteredTool, ...]:
        """Return registered tools visible to an agent after capability gating."""

        requested = self._assignments.get(agent_id.strip())
        candidate_names = requested if requested is not None else tuple(sorted(self._tools))
        gate = self._capability_gate if capability_gate is None else capability_gate
        return tuple(
            self._tools[name]
            for name in candidate_names
            if name in self._tools and self._is_visible(self._tools[name], gate)
        )

    def visible_schemas(
        self,
        agent_id: str,
        *,
        capability_gate: CapabilityGate = None,
    ) -> list[dict[str, Any]]:
        """Return stable schema dictionaries visible to one agent."""

        return [
            tool.schema.to_dict()
            for tool in self.visible_tools(agent_id, capability_gate=capability_gate)
        ]

    async def invoke(
        self,
        name: str,
        arguments: Mapping[str, Any] | str,
        *,
        agent_id: str | None = None,
        capability_gate: CapabilityGate = None,
    ) -> Any:
        """Validate and execute a registered tool with structured arguments.

        ``arguments`` should be a mapping for structured callers. A string is
        accepted for the legacy AgenticRAG seam only when the schema has a
        single ``input`` or ``query`` string property; that path keeps existing
        string handlers working.
        """

        tool = self.get(name)
        gate = self._capability_gate if capability_gate is None else capability_gate
        if agent_id is not None:
            visible_names = {
                visible.schema.name
                for visible in self.visible_tools(agent_id, capability_gate=capability_gate)
            }
            if tool.schema.name not in visible_names:
                raise PermissionError(f"Tool is not visible to agent: {tool.schema.name}")
        elif not self._is_visible(tool, gate):
            raise PermissionError(f"Tool capability gate is disabled: {tool.schema.name}")

        invocation = _prepare_invocation(tool, arguments)
        return await _call_handler(tool.handler, invocation)

    def to_agentic_tools(
        self,
        agent_id: str,
        *,
        capability_gate: CapabilityGate = None,
    ) -> list[AgenticToolProtocol]:
        """Expose selected registry tools in the shape consumed by ``AgenticRAG``."""

        return [
            _RegistryAgenticTool(tool)
            for tool in self.visible_tools(agent_id, capability_gate=capability_gate)
        ]

    def names(self) -> tuple[str, ...]:
        """Return registered tool names in deterministic order."""

        return tuple(sorted(self._tools))

    def _is_visible(self, tool: RegisteredTool, gate: CapabilityGate) -> bool:
        for capability in tool.schema.capabilities:
            if not _capability_enabled(capability, gate):
                return False
        return True

    def _validate_tool(self, schema: ToolSchema, handler: ToolHandler) -> None:
        if not schema.name:
            raise ValueError("Tool name is required")
        if not schema.description:
            raise ValueError("Tool description is required")
        if not isinstance(schema.category, ToolCategory):
            raise ValueError("Tool category is required")
        if not callable(handler):
            raise ValueError("Tool handler is required")
        if schema.parameters_schema.get("type") != "object":
            raise ValueError("Tool parameters schema root must be type=object")
        schema.provider_schemas(strict_description=False)


@dataclass(frozen=True)
class _PreparedInvocation:
    arguments: dict[str, Any]
    legacy_input: str | None = None


def _prepare_invocation(
    registered_tool: RegisteredTool, arguments: Mapping[str, Any] | str
) -> _PreparedInvocation:
    schema = dict(registered_tool.schema.parameters_schema)
    legacy_input: str | None = None
    if isinstance(arguments, str):
        property_name = _legacy_text_property(schema)
        if property_name is None:
            raise ToolArgumentValidationError(
                f"Tool {registered_tool.schema.name!r} does not accept legacy string input"
            )
        legacy_input = arguments
        raw_arguments: dict[str, Any] = {property_name: arguments}
    elif isinstance(arguments, Mapping):
        raw_arguments = dict(arguments)
    else:
        raise ToolArgumentValidationError("Tool arguments must be a mapping or string")

    return _PreparedInvocation(
        arguments=validate_tool_arguments(schema, raw_arguments),
        legacy_input=legacy_input,
    )


def _legacy_text_property(schema: Mapping[str, Any]) -> str | None:
    properties = schema.get("properties")
    if not isinstance(properties, Mapping):
        return None
    candidates = [name for name in ("input", "query") if name in properties]
    if len(candidates) != 1 or len(properties) != 1:
        return None
    property_schema = properties[candidates[0]]
    if isinstance(property_schema, Mapping) and property_schema.get("type") == "string":
        return candidates[0]
    return None


async def _call_handler(handler: ToolHandler, invocation: _PreparedInvocation) -> Any:
    if invocation.legacy_input is not None and _accepts_single_positional(handler):
        result = handler(invocation.legacy_input)
    elif _accepts_keyword_arguments(handler, invocation.arguments):
        result = handler(**invocation.arguments)
    elif _accepts_single_positional(handler):
        result = handler(invocation.arguments)
    else:
        raise ToolArgumentValidationError("Tool handler cannot accept validated arguments")
    if inspect.isawaitable(result):
        result = await result
    return result


def _accepts_keyword_arguments(handler: ToolHandler, arguments: Mapping[str, Any]) -> bool:
    try:
        signature = inspect.signature(handler)
    except (TypeError, ValueError):
        return False
    names: set[str] = set()
    required_names: set[str] = set()
    accepts_var_keyword = False
    for parameter in signature.parameters.values():
        if parameter.kind is inspect.Parameter.VAR_KEYWORD:
            accepts_var_keyword = True
            continue
        if parameter.kind is inspect.Parameter.POSITIONAL_ONLY:
            if parameter.default is inspect.Parameter.empty:
                return False
            continue
        if parameter.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        ):
            names.add(parameter.name)
            if parameter.default is inspect.Parameter.empty:
                required_names.add(parameter.name)
    argument_names = set(arguments)
    if not required_names.issubset(argument_names):
        return False
    return accepts_var_keyword or argument_names.issubset(names)


def _accepts_single_positional(handler: ToolHandler) -> bool:
    try:
        signature = inspect.signature(handler)
    except (TypeError, ValueError):
        return True
    positional = [
        parameter
        for parameter in signature.parameters.values()
        if parameter.kind
        in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]
    required_keyword_only = [
        parameter
        for parameter in signature.parameters.values()
        if parameter.kind is inspect.Parameter.KEYWORD_ONLY
        and parameter.default is inspect.Parameter.empty
    ]
    return len(positional) == 1 and not required_keyword_only


class _RegistryAgenticTool:
    """Small adapter from registry handlers to Agentic RAG's tool shape."""

    def __init__(self, registered_tool: RegisteredTool) -> None:
        self._registered_tool = registered_tool
        self.name = registered_tool.schema.name
        self.description = registered_tool.schema.description
        if _legacy_text_property(registered_tool.schema.parameters_schema) is None:
            self.description += " Action Input must be a JSON object matching: " + json.dumps(
                dict(registered_tool.schema.parameters_schema), sort_keys=True
            )

    async def execute(self, input_text: str) -> Any:
        from triple_hybrid_rag.retrieval.agentic_rag import ToolResult

        started = time.perf_counter()
        try:
            arguments: Mapping[str, Any] | str = input_text
            if _legacy_text_property(self._registered_tool.schema.parameters_schema) is None:
                try:
                    decoded = json.loads(input_text)
                except json.JSONDecodeError as exc:
                    raise ToolArgumentValidationError(
                        "Tool does not accept legacy string input; provide a JSON object"
                    ) from exc
                if not isinstance(decoded, dict):
                    raise ToolArgumentValidationError("Tool Action Input must be a JSON object")
                arguments = decoded
            invocation = _prepare_invocation(self._registered_tool, arguments)
            result = await _call_handler(self._registered_tool.handler, invocation)
            return ToolResult(
                tool_name=self.name,
                success=True,
                result=result,
                execution_time_ms=(time.perf_counter() - started) * 1000,
            )
        except Exception as exc:
            return ToolResult(
                tool_name=self.name,
                success=False,
                result=None,
                error=str(exc),
                execution_time_ms=(time.perf_counter() - started) * 1000,
            )


def register_tool(
    registry: ToolRegistry,
    *,
    name: str,
    description: str,
    category: ToolCategory | str,
    parameters_schema: Mapping[str, Any],
    capabilities: Sequence[str] = (),
    metadata: Mapping[str, Any] | None = None,
    replace_existing: bool = False,
) -> Callable[[ToolHandler], ToolHandler]:
    """Return a decorator that registers a function as a structured tool."""

    def decorator(handler: ToolHandler) -> ToolHandler:
        registry.register(
            name=name,
            description=description,
            category=category,
            parameters_schema=parameters_schema,
            handler=handler,
            capabilities=capabilities,
            metadata=metadata,
            replace_existing=replace_existing,
        )
        return handler

    return decorator


def _normalize_name(name: str) -> str:
    normalized = name.strip().lower()
    if not normalized:
        raise ValueError("Tool name is required")
    return normalized


def _normalize_capability(capability: str) -> str:
    normalized = capability.strip()
    if not normalized:
        raise ValueError("Capability id is required")
    return normalized


def _coerce_category(category: ToolCategory | str) -> ToolCategory:
    if isinstance(category, ToolCategory):
        return category
    return ToolCategory(str(category).strip().lower())


def _capability_enabled(capability: str, gate: CapabilityGate) -> bool:
    if gate is None:
        return True
    if callable(gate):
        return bool(gate(capability))
    return bool(gate.get(capability, False))
