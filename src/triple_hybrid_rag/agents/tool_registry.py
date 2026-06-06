"""Structured registry for agent-visible tools.

The registry keeps tool metadata, handlers, per-agent visibility, and capability
gates separate from the Agentic RAG sandbox. It is intentionally dependency-light
and exposes a small adapter seam for the existing ``AgenticRAG`` tool protocol.
"""

from __future__ import annotations

import inspect
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from typing import Any, Protocol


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

        return [tool.schema.to_dict() for tool in self.visible_tools(agent_id, capability_gate=capability_gate)]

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


class _RegistryAgenticTool:
    """Small adapter from registry handlers to Agentic RAG's tool shape."""

    def __init__(self, registered_tool: RegisteredTool) -> None:
        self._registered_tool = registered_tool
        self.name = registered_tool.schema.name
        self.description = registered_tool.schema.description

    async def execute(self, input_text: str) -> Any:
        from triple_hybrid_rag.retrieval.agentic_rag import ToolResult

        started = time.perf_counter()
        try:
            result = self._registered_tool.handler(input_text)
            if inspect.isawaitable(result):
                result = await result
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
