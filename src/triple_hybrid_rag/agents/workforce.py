"""Multi-agent workforce orchestration with explicit execution dependencies.

The workforce routes local tasks to specialized agents that each expose their
own structured-tool subset from :mod:`triple_hybrid_rag.agents.tool_registry`.
Execution requires a configured callable; schemas alone cannot complete work.
"""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol, cast, override

from triple_hybrid_rag.agents.tool_registry import RegisteredTool, ToolCategory, ToolRegistry


class WorkforceTaskType(str, Enum):
    """Supported specialized task families for the workforce."""

    CODE = "code"
    SEARCH = "search"
    DOCUMENT = "document"
    MULTIMODAL = "multimodal"


@dataclass(frozen=True)
class WorkforceTask:
    """One deterministic unit of work for a specialized agent.

    Args:
        task_id: Stable caller-provided identifier used for result ordering.
        task_type: Specialized task family used for dispatch.
        objective: Natural-language objective or payload summary.
        content: Optional content to analyze or operate on.
        metadata: Safe caller-provided metadata copied into agent inputs.
    """

    task_id: str
    task_type: WorkforceTaskType | str
    objective: str
    content: str = ""
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.task_id.strip():
            raise ValueError("task_id is required")
        if not self.objective.strip():
            raise ValueError("objective is required")

    @property
    def normalized_task_id(self) -> str:
        """Return the stripped task identifier."""

        return self.task_id.strip()

    @property
    def normalized_type(self) -> WorkforceTaskType:
        """Return the coerced task type."""

        if isinstance(self.task_type, WorkforceTaskType):
            return self.task_type
        return WorkforceTaskType(str(self.task_type).strip().lower())


@dataclass(frozen=True)
class WorkforceAgentInput:
    """Structured input passed to a workforce agent callable."""

    agent_id: str
    task: WorkforceTask
    tools: tuple[RegisteredTool, ...]


@dataclass(frozen=True)
class WorkforceAgentResult:
    """Stable output from one specialized workforce agent."""

    task_id: str
    task_type: WorkforceTaskType | str
    agent_id: str
    output: str
    tool_names: tuple[str, ...]
    metadata: Mapping[str, Any] = field(default_factory=dict)
    success: bool = True
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return a deterministic JSON-compatible representation."""

        return {
            "task_id": self.task_id,
            "task_type": _task_type_value(self.task_type),
            "agent_id": self.agent_id,
            "output": self.output,
            "tool_names": list(self.tool_names),
            "metadata": dict(self.metadata),
            "success": self.success,
            "error": self.error,
        }


@dataclass(frozen=True)
class WorkforceRunResult:
    """Aggregated workforce execution result in stable task order."""

    results: tuple[WorkforceAgentResult, ...]
    metadata: Mapping[str, Any] = field(default_factory=dict)

    @property
    def success(self) -> bool:
        """Return whether every dispatched task succeeded."""

        return all(result.success for result in self.results)

    def to_dict(self) -> dict[str, Any]:
        """Return a deterministic JSON-compatible representation."""

        return {
            "success": self.success,
            "results": [result.to_dict() for result in self.results],
            "metadata": dict(self.metadata),
        }


type WorkforceCallable = Callable[
    [WorkforceAgentInput], str | Mapping[str, Any] | WorkforceAgentResult | Awaitable[Any]
]


class WorkforceAgentProtocol(Protocol):
    """Structural protocol for specialized workforce agents."""

    agent_id: str
    task_type: WorkforceTaskType

    def visible_tools(self) -> tuple[RegisteredTool, ...]:
        """Return tools visible to this agent."""
        ...

    async def run(self, task: WorkforceTask) -> WorkforceAgentResult:
        """Execute one workforce task."""
        ...


class BaseWorkforceAgent:
    """Base class for deterministic specialized workforce agents."""

    agent_id: str = "base_agent"
    task_type: WorkforceTaskType = WorkforceTaskType.CODE
    tool_names: tuple[str, ...] = ()

    def __init__(
        self,
        *,
        registry: ToolRegistry | None = None,
        callable_agent: WorkforceCallable | None = None,
    ) -> None:
        self._registry = registry or default_workforce_tool_registry()
        self._callable_agent = callable_agent
        self._registry.assign_tools(self.agent_id, self.tool_names)

    def visible_tools(self) -> tuple[RegisteredTool, ...]:
        """Return the structured registry tools assigned to this agent."""

        return self._registry.visible_tools(self.agent_id)

    async def run(self, task: WorkforceTask) -> WorkforceAgentResult:
        """Run the task using the configured callable and validate its result."""

        task_type = _coerce_task_type(task.task_type)
        tools = self.visible_tools()
        if task_type is not self.task_type:
            return self._failure_result(
                task,
                tools,
                error=f"{self.agent_id} does not support task type: {task_type.value}",
            )

        agent_input = WorkforceAgentInput(agent_id=self.agent_id, task=task, tools=tools)
        if self._callable_agent is None:
            return self._failure_result(
                task, tools, error="dependency_unavailable: agent executor is not configured"
            )

        try:
            raw_output = self._callable_agent(agent_input)
            if inspect.isawaitable(raw_output):
                raw_output = await raw_output
        except Exception as exc:
            return self._failure_result(task, tools, error=str(exc))

        try:
            return _coerce_agent_result(raw_output, agent_input)
        except (ValueError, TypeError) as exc:
            return self._failure_result(task, tools, error=str(exc))

    def _fallback_result(
        self,
        agent_input: WorkforceAgentInput,
        *,
        source: str,
    ) -> WorkforceAgentResult:
        task = agent_input.task
        return WorkforceAgentResult(
            task_id=task.normalized_task_id,
            task_type=task.normalized_type,
            agent_id=self.agent_id,
            output=self._default_output(task, agent_input.tools),
            tool_names=tuple(tool.schema.name for tool in agent_input.tools),
            metadata={
                "source": source,
                "tool_count": len(agent_input.tools),
            },
        )

    def _failure_result(
        self,
        task: WorkforceTask,
        tools: Sequence[RegisteredTool],
        *,
        error: str,
    ) -> WorkforceAgentResult:
        return WorkforceAgentResult(
            task_id=task.normalized_task_id,
            task_type=_coerce_task_type(task.task_type),
            agent_id=self.agent_id,
            output="",
            tool_names=tuple(tool.schema.name for tool in tools),
            metadata={"source": "agent_error", "tool_count": len(tools)},
            success=False,
            error=error[:500],
        )

    def _default_output(self, task: WorkforceTask, tools: Sequence[RegisteredTool]) -> str:
        del task, tools
        raise NotImplementedError


class DeveloperAgent(BaseWorkforceAgent):
    """Specialized agent for deterministic code and implementation tasks."""

    agent_id = "developer"
    task_type = WorkforceTaskType.CODE
    tool_names = ("code_review", "code_search")

    @override
    def _default_output(self, task: WorkforceTask, tools: Sequence[RegisteredTool]) -> str:
        return _format_output("Developer analysis", task, tools)


class SearchAgent(BaseWorkforceAgent):
    """Specialized agent for retrieval and search tasks."""

    agent_id = "search"
    task_type = WorkforceTaskType.SEARCH
    tool_names = ("graph_lookup", "hybrid_search")

    @override
    def _default_output(self, task: WorkforceTask, tools: Sequence[RegisteredTool]) -> str:
        return _format_output("Search plan", task, tools)


class DocumentAgent(BaseWorkforceAgent):
    """Specialized agent for document analysis tasks."""

    agent_id = "document"
    task_type = WorkforceTaskType.DOCUMENT
    tool_names = ("document_extract", "document_summarize")

    @override
    def _default_output(self, task: WorkforceTask, tools: Sequence[RegisteredTool]) -> str:
        return _format_output("Document analysis", task, tools)


class MultimodalAgent(BaseWorkforceAgent):
    """Specialized agent for image and PDF multimodal tasks."""

    agent_id = "multimodal"
    task_type = WorkforceTaskType.MULTIMODAL
    tool_names = ("image_describe", "pdf_visual_extract")

    @override
    def _default_output(self, task: WorkforceTask, tools: Sequence[RegisteredTool]) -> str:
        return _format_output("Multimodal analysis", task, tools)


class WorkforceOrchestrator:
    """Dispatch workforce tasks to specialized agents and aggregate results."""

    def __init__(
        self,
        *,
        agents: Sequence[WorkforceAgentProtocol] | None = None,
    ) -> None:
        selected_agents: tuple[WorkforceAgentProtocol, ...] = tuple(
            agents or default_workforce_agents()
        )
        self._agents_by_type: dict[WorkforceTaskType, WorkforceAgentProtocol] = {}
        for agent in selected_agents:
            if agent.task_type in self._agents_by_type:
                raise ValueError(
                    f"Duplicate workforce agent for task type: {agent.task_type.value}"
                )
            self._agents_by_type[agent.task_type] = agent

    async def run(self, tasks: Sequence[WorkforceTask]) -> WorkforceRunResult:
        """Run tasks concurrently and return results in input order.

        Args:
            tasks: Tasks to dispatch to specialized agents.

        Returns:
            Aggregated result with deterministic ordering and summary metadata.
        """

        if not tasks:
            raise ValueError("at least one workforce task is required")
        task_ids = [task.normalized_task_id for task in tasks]
        if len(set(task_ids)) != len(task_ids):
            raise ValueError("workforce task ids must be unique")
        indexed_tasks = tuple(enumerate(tasks))
        gathered = await asyncio.gather(
            *(self._dispatch(index, task) for index, task in indexed_tasks),
        )
        ordered = tuple(result for _, result in sorted(gathered, key=lambda item: item[0]))
        return WorkforceRunResult(
            results=ordered,
            metadata={
                "task_count": len(ordered),
                "success_count": sum(1 for result in ordered if result.success),
                "agent_ids": sorted({result.agent_id for result in ordered}),
            },
        )

    async def dispatch(self, task: WorkforceTask) -> WorkforceAgentResult:
        """Dispatch one task to the matching specialized agent."""

        _, result = await self._dispatch(0, task)
        return result

    async def _dispatch(self, index: int, task: WorkforceTask) -> tuple[int, WorkforceAgentResult]:
        try:
            task_type = _coerce_task_type(task.task_type)
        except ValueError:
            task_type_value = _task_type_value(task.task_type)
            return index, WorkforceAgentResult(
                task_id=task.normalized_task_id,
                task_type=task_type_value,
                agent_id="unsupported",
                output="",
                tool_names=(),
                metadata={"source": "unsupported_task"},
                success=False,
                error=f"Unsupported workforce task type: {task_type_value}",
            )
        agent = self._agents_by_type.get(task_type)
        if agent is None:
            return index, WorkforceAgentResult(
                task_id=task.normalized_task_id,
                task_type=task_type,
                agent_id="unsupported",
                output="",
                tool_names=(),
                metadata={"source": "unsupported_task"},
                success=False,
                error=f"Unsupported workforce task type: {task_type.value}",
            )
        return index, await agent.run(task)


def default_workforce_tool_registry() -> ToolRegistry:
    """Return a registry preloaded with deterministic workforce tool schemas."""

    registry = ToolRegistry()
    _register_default_tools(registry)
    return registry


def default_workforce_agents(
    registry: ToolRegistry | None = None,
) -> tuple[WorkforceAgentProtocol, ...]:
    """Return the standard specialized workforce agents."""

    shared_registry = registry or default_workforce_tool_registry()
    return (
        DeveloperAgent(registry=shared_registry),
        SearchAgent(registry=shared_registry),
        DocumentAgent(registry=shared_registry),
        MultimodalAgent(registry=shared_registry),
    )


def _register_default_tools(registry: ToolRegistry) -> None:
    tool_definitions = (
        ("code_search", "Search source code symbols and references", ToolCategory.SEARCH),
        ("code_review", "Review code changes for defects", ToolCategory.WRITE),
        ("hybrid_search", "Run lexical semantic graph retrieval", ToolCategory.SEARCH),
        ("graph_lookup", "Inspect graph neighborhoods", ToolCategory.GRAPH),
        ("document_extract", "Extract document facts", ToolCategory.RETRIEVAL),
        ("document_summarize", "Summarize document content", ToolCategory.RETRIEVAL),
        ("image_describe", "Describe image content", ToolCategory.RETRIEVAL),
        ("pdf_visual_extract", "Extract visual PDF evidence", ToolCategory.RETRIEVAL),
    )
    for name, description, category in tool_definitions:
        registry.register(
            name=name,
            description=description,
            category=category,
            parameters_schema={"type": "object", "properties": {"input": {"type": "string"}}},
            handler=_deterministic_tool_handler(name),
            metadata={"workforce_default": True},
        )


def _deterministic_tool_handler(name: str) -> Callable[[str], str]:
    def handler(input_text: str) -> str:
        del input_text
        raise RuntimeError(f"dependency_unavailable: workforce tool {name!r} is not configured")

    return handler


def _coerce_task_type(value: WorkforceTaskType | str) -> WorkforceTaskType:
    if isinstance(value, WorkforceTaskType):
        return value
    try:
        return WorkforceTaskType(str(value).strip().lower())
    except ValueError as exc:
        raise ValueError(f"Unsupported workforce task type: {value}") from exc


def _task_type_value(value: WorkforceTaskType | str) -> str:
    if isinstance(value, WorkforceTaskType):
        return value.value
    return str(value).strip().lower()


def _format_output(prefix: str, task: WorkforceTask, tools: Sequence[RegisteredTool]) -> str:
    content = task.content.strip()
    detail = f" using tools: {', '.join(tool.schema.name for tool in tools)}"
    if content:
        return f"{prefix} for '{task.objective.strip()}' with content '{content}'{detail}."
    return f"{prefix} for '{task.objective.strip()}'{detail}."


def _coerce_agent_result(
    raw_output: Any,
    agent_input: WorkforceAgentInput,
) -> WorkforceAgentResult:
    if isinstance(raw_output, WorkforceAgentResult):
        if (
            raw_output.task_id != agent_input.task.normalized_task_id
            or raw_output.agent_id != agent_input.agent_id
            or _task_type_value(raw_output.task_type) != agent_input.task.normalized_type.value
        ):
            raise ValueError("workforce result identity does not match the dispatched task")
        if raw_output.success and not raw_output.output.strip():
            raise ValueError("successful workforce result requires non-empty output")
        return raw_output
    task = agent_input.task
    tool_names = tuple(tool.schema.name for tool in agent_input.tools)
    if isinstance(raw_output, str) and raw_output.strip():
        return WorkforceAgentResult(
            task_id=task.normalized_task_id,
            task_type=task.normalized_type,
            agent_id=agent_input.agent_id,
            output=raw_output.strip(),
            tool_names=tool_names,
            metadata={"source": "callable_text", "tool_count": len(tool_names)},
        )
    if isinstance(raw_output, Mapping):
        success = raw_output.get("success", True)
        if not isinstance(success, bool):
            raise ValueError("workforce success must be a boolean")
        error = raw_output.get("error")
        if error is not None and not isinstance(error, str):
            raise ValueError("workforce error must be text")
        output = raw_output.get("output", raw_output.get("content", raw_output.get("text")))
        if isinstance(output, str) and (output.strip() or not success):
            metadata = raw_output.get("metadata", {})
            return WorkforceAgentResult(
                task_id=task.normalized_task_id,
                task_type=task.normalized_type,
                agent_id=agent_input.agent_id,
                output=output.strip(),
                tool_names=tool_names,
                metadata={
                    **(
                        dict(cast(Mapping[str, Any], metadata))
                        if isinstance(metadata, Mapping)
                        else {}
                    ),
                    "source": "callable_mapping",
                    "tool_count": len(tool_names),
                },
                success=success,
                error=error,
            )
    raise ValueError("workforce executor returned malformed output")


__all__ = [
    "BaseWorkforceAgent",
    "DeveloperAgent",
    "DocumentAgent",
    "MultimodalAgent",
    "SearchAgent",
    "WorkforceAgentInput",
    "WorkforceAgentProtocol",
    "WorkforceAgentResult",
    "WorkforceOrchestrator",
    "WorkforceRunResult",
    "WorkforceTask",
    "WorkforceTaskType",
    "default_workforce_agents",
    "default_workforce_tool_registry",
]
