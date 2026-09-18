"""Executable chat agent selector for dashboard and API streaming surfaces.

The dashboard currently passes the selected chat agent as metadata. This module
turns that selection into a reusable execution seam without importing the
FastAPI app. The default mode stays canonical by delegating to an injected
retrieval/answer runner; researcher and critic modes use the existing AgenticRAG
runtime, tool registry, policy, budget and checkpoint contracts.
"""

from __future__ import annotations

import asyncio
import inspect
import time
from collections.abc import AsyncGenerator, Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Protocol, cast
from uuid import NAMESPACE_URL, uuid5

from triple_hybrid_rag.agents.tool_registry import ToolRegistry
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.policy import (
    BudgetEnforcer,
    RuntimeBudget,
    RuntimeBudgetEnforcer,
    ToolPolicy,
    ToolResourceLimits,
)
from triple_hybrid_rag.retrieval.agentic_rag import (
    AgentEvent,
    AgenticRAG,
    AgenticRAGConfig,
    AgenticRAGResult,
    Tool,
)
from triple_hybrid_rag.retrieval.agentic_rag_checkpointing import LangGraphCheckpointManager


class ChatAgentMode(str, Enum):
    """Supported chat agent selector values."""

    DEFAULT = "default"
    RESEARCHER = "researcher"
    CRITIC = "critic"


@dataclass(frozen=True)
class ChatAgentRequest:
    """Request for one chat-agent execution."""

    query: str
    tenant_id: str
    agent: str = ChatAgentMode.DEFAULT.value
    collection: str = "general"
    subject_id: str = "system"
    thread_id: str | None = None
    messages: Sequence[Mapping[str, str]] = ()
    collection_is_sensitive: bool = False
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ChatAgentEvent:
    """SSE-compatible chat event payload."""

    event: str
    payload: Mapping[str, Any]

    def to_sse_payload(self) -> dict[str, Any]:
        """Return a JSON-compatible event payload for an SSE frame."""

        return {"event": self.event, **dict(self.payload)}


@dataclass(frozen=True)
class ChatAgentResult:
    """Terminal chat-agent execution result."""

    answer: str
    status: str
    agent: ChatAgentMode
    tenant_id: str
    metadata: Mapping[str, Any] = field(default_factory=dict)
    evidence: Sequence[Mapping[str, Any]] = ()

    def to_payload(self) -> dict[str, Any]:
        """Return a JSON-compatible result payload."""

        return {
            "answer": self.answer,
            "status": self.status,
            "agent": self.agent.value,
            "tenant_id": self.tenant_id,
            "metadata": dict(self.metadata),
            "evidence": [dict(item) for item in self.evidence],
        }


class CheckpointStore(Protocol):
    async def load(self, *args: Any, **kwargs: Any) -> Any | None: ...
    async def save(self, *args: Any, **kwargs: Any) -> Any: ...


LLMFn = Callable[[str], Awaitable[str] | str]
DefaultRunner = Callable[[ChatAgentRequest], Awaitable[Mapping[str, Any]] | Mapping[str, Any]]


class ChatAgentExecutionService:
    """Dispatch selected chat modes to canonical or AgenticRAG execution."""

    def __init__(
        self,
        *,
        config: RAGConfig,
        llm_fn: LLMFn | None = None,
        default_runner: DefaultRunner | None = None,
        tool_registry: ToolRegistry | None = None,
        checkpoint_store: CheckpointStore | None = None,
        checkpoint_manager: LangGraphCheckpointManager | None = None,
        capability_gate: Mapping[str, bool] | Callable[[str], bool] | None = None,
        budget_enforcer: BudgetEnforcer | None = None,
        clock: Callable[[], float] | None = None,
    ) -> None:
        self.config = config
        self.llm_fn = llm_fn
        self.default_runner = default_runner
        self.tool_registry = tool_registry or ToolRegistry()
        self.checkpoint_store = checkpoint_store
        self.checkpoint_manager = checkpoint_manager
        self.capability_gate = capability_gate
        self.runtime_budget = RuntimeBudget.from_config(config)
        self.runtime_budget_enforcer = RuntimeBudgetEnforcer(self.runtime_budget)
        self.budget_enforcer = budget_enforcer or BudgetEnforcer(
            self.runtime_budget,
            audit_path=getattr(
                config, "rag_budget_audit_path", self.runtime_budget.budget_audit_path
            ),
            clock=clock,
        )

    async def stream(self, request: ChatAgentRequest) -> AsyncGenerator[ChatAgentEvent, None]:
        """Execute a chat request and yield events compatible with backend SSE frames."""

        mode = parse_chat_agent_mode(request.agent)
        metadata = _base_metadata(request, mode)
        yield ChatAgentEvent("metadata", metadata)
        usage = self.budget_enforcer.start_query(
            query_id=_query_id(request),
            tenant_id=request.tenant_id,
            subject_id=request.subject_id,
            metadata={"agent": mode.value, "thread_id": request.thread_id or ""},
        )
        started = time.perf_counter()
        finished = False
        try:
            async with asyncio.timeout(_execution_deadline_seconds(self.runtime_budget)):
                if mode is ChatAgentMode.DEFAULT:
                    result = await self._run_default(request, metadata)
                else:
                    result = await self._run_agentic(request, mode, metadata)
            latency_ms = (time.perf_counter() - started) * 1000
            self.budget_enforcer.record_llm_call(
                usage,
                tokens=_estimate_tokens(result.answer),
                latency_ms=latency_ms,
            )
            budget_snapshot = self.budget_enforcer.finish_query(usage)
            finished = True
            result_metadata = {**dict(result.metadata), "budget": budget_snapshot}
            if result.evidence:
                yield ChatAgentEvent(
                    "evidence",
                    {
                        "tenant_id": request.tenant_id,
                        "agent": mode.value,
                        "items": [dict(item) for item in result.evidence],
                    },
                )
            if result.answer:
                yield ChatAgentEvent("token", {"token": result.answer})
            yield ChatAgentEvent(
                "complete",
                ChatAgentResult(
                    answer=result.answer,
                    status=result.status,
                    agent=mode,
                    tenant_id=request.tenant_id,
                    metadata=result_metadata,
                    evidence=result.evidence,
                ).to_payload()
                | {"complete": True, "done": True, "query": request.query},
            )
            yield ChatAgentEvent(
                "done",
                {
                    "query": request.query,
                    "complete": True,
                    "done": True,
                    "stream_metadata": {"terminal": True, **metadata},
                },
            )
        except TimeoutError as exc:
            usage.mark_exhausted("latency_budget_exhausted")
            budget_snapshot = self.budget_enforcer.finish_query(usage)
            finished = True
            yield _error_event(
                exc,
                metadata=metadata,
                budget_snapshot=budget_snapshot,
                reason="chat execution exceeded runtime latency budget",
            )
        except asyncio.CancelledError:
            usage.mark_exhausted("cancelled")
            if not finished:
                self.budget_enforcer.finish_query(usage)
            raise
        except Exception as exc:  # noqa: BLE001 - API seam returns operator-visible errors
            usage.mark_exhausted(type(exc).__name__)
            budget_snapshot = self.budget_enforcer.finish_query(usage)
            finished = True
            yield _error_event(exc, metadata=metadata, budget_snapshot=budget_snapshot)

    async def _run_default(
        self, request: ChatAgentRequest, metadata: Mapping[str, Any]
    ) -> ChatAgentResult:
        if self.default_runner is None:
            raise RuntimeError("default chat runner is not configured")
        payload = self.default_runner(request)
        if inspect.isawaitable(payload):
            payload = await payload
        answer = str(payload.get("answer") or payload.get("response") or "").strip()
        if not answer:
            total_results = int(payload.get("total_results", 0) or 0)
            answer = (
                f"Retrieval completed without answer generation. Showing {total_results} result(s)."
            )
        return ChatAgentResult(
            answer=answer,
            status=str(payload.get("status") or payload.get("answer_status") or "complete"),
            agent=ChatAgentMode.DEFAULT,
            tenant_id=request.tenant_id,
            metadata={
                **dict(metadata),
                "canonical": True,
                "runner_configured": True,
                "body": dict(payload),
            },
            evidence=_extract_evidence(payload),
        )

    async def _run_agentic(
        self, request: ChatAgentRequest, mode: ChatAgentMode, metadata: Mapping[str, Any]
    ) -> ChatAgentResult:
        if not bool(getattr(self.config, "rag_agentic_rag_enabled", False)):
            raise RuntimeError(f"chat agent '{mode.value}' requires rag_agentic_rag_enabled")
        if self.llm_fn is None:
            raise RuntimeError(f"chat agent '{mode.value}' requires an llm_fn")
        self.runtime_budget_enforcer.assert_agent_steps(_max_iterations(self.config))
        agentic_config = AgenticRAGConfig(
            max_iterations=_max_iterations(self.config),
            max_tool_calls=_max_tool_calls(self.config),
            allowed_tools=_allowed_tools_for_mode(mode, self.tool_registry, self.capability_gate),
            langgraph_checkpointing_enabled=bool(
                getattr(self.config, "rag_agentic_rag_checkpointing_enabled", False)
            ),
            require_langgraph_checkpoint_dependency=bool(
                getattr(self.config, "rag_agentic_require_langgraph_checkpoint_dependency", False)
            ),
            tool_timeout_seconds=float(
                getattr(self.config, "rag_agentic_tool_timeout_seconds", 30.0) or 30.0
            ),
        )
        policy = ToolPolicy(
            allowed_tools=agentic_config.allowed_tools,
            default_limits=ToolResourceLimits(
                max_calls=agentic_config.max_tool_calls,
                timeout_seconds=agentic_config.tool_timeout_seconds,
            ),
        )
        events: list[AgentEvent] = []
        agent = AgenticRAG(
            llm_fn=_persona_llm(self.llm_fn, mode),
            tools=cast(
                list[Tool],
                list(
                    self.tool_registry.to_agentic_tools(
                        mode.value, capability_gate=self.capability_gate
                    )
                ),
            ),
            config=agentic_config,
            tool_policy=policy,
            checkpoint_store=self._checkpoint_store(),
        )
        result = await agent.chat(
            _messages_for_request(request, mode),
            tenant_id=request.tenant_id,
            collection=request.collection,
            collection_is_sensitive=request.collection_is_sensitive,
            thread_id=request.thread_id,
            on_event=events.append,
        )
        if not result.success:
            raise RuntimeError(_agentic_failure_reason(result))
        for event in events:
            result.metadata.setdefault("chat_agent_events", []).append(
                {
                    "event_type": event.event_type,
                    "message": event.message,
                    "payload": event.payload or {},
                    "metadata": event.metadata,
                }
            )
        return ChatAgentResult(
            answer=result.answer,
            status="complete" if result.success else "error",
            agent=mode,
            tenant_id=request.tenant_id,
            metadata={**dict(metadata), **result.metadata, "tools_used": list(result.tools_used)},
            evidence=_evidence_from_agentic_result(result),
        )

    def _checkpoint_store(self) -> CheckpointStore | None:
        if self.checkpoint_store is not None:
            return self.checkpoint_store
        if self.checkpoint_manager is not None:
            return _CheckpointManagerStore(self.checkpoint_manager)
        return None


class CheckpointManagerStore:
    """Adapt LangGraphCheckpointManager to AgenticRAG's store protocol."""

    def __init__(self, manager: LangGraphCheckpointManager) -> None:
        self.manager = manager

    async def load(self, *args: Any, **kwargs: Any) -> Any | None:
        thread_id = str(kwargs.get("owner_id") or (args[0] if args else ""))
        if not thread_id:
            return None
        checkpoint = await self.manager.load(thread_id)
        if checkpoint is None:
            return None
        return checkpoint.agent_state

    async def save(self, *args: Any, **kwargs: Any) -> Any:
        if len(args) >= 2:
            thread_id = str(args[0])
            state = dict(args[1])
        else:
            thread_id = str(kwargs.get("owner_id") or "")
            state = dict(kwargs.get("state") or {})
        if not thread_id:
            return None
        step_index = len(state.get("steps", []) or [])
        tools_used = [
            str(step.get("action", {}).get("action"))
            for step in state.get("steps", []) or []
            if isinstance(step, Mapping) and step.get("tool_result")
        ]
        return await self.manager.save(
            thread_id,
            state,
            step_index=step_index,
            tools_used=tools_used,
            metadata=dict(kwargs.get("metadata") or {}),
        )


_CheckpointManagerStore = CheckpointManagerStore


def _execution_deadline_seconds(budget: RuntimeBudget) -> float:
    return max(0.001, float(budget.max_latency_ms) / 1000.0)


def _error_event(
    exc: Exception,
    *,
    metadata: Mapping[str, Any],
    budget_snapshot: Mapping[str, Any],
    reason: str | None = None,
) -> ChatAgentEvent:
    return ChatAgentEvent(
        "error",
        {
            "reason": reason or _safe_error(exc),
            "error": type(exc).__name__,
            "complete": False,
            "done": True,
            "stream_metadata": {"terminal": True, **metadata, "budget": dict(budget_snapshot)},
        },
    )


def parse_chat_agent_mode(value: str) -> ChatAgentMode:
    """Normalize UI agent selector values."""

    normalized = str(value or "default").strip().lower()
    aliases = {
        "": ChatAgentMode.DEFAULT,
        "default": ChatAgentMode.DEFAULT,
        "canonical": ChatAgentMode.DEFAULT,
        "research": ChatAgentMode.RESEARCHER,
        "researcher": ChatAgentMode.RESEARCHER,
        "critic": ChatAgentMode.CRITIC,
        "critique": ChatAgentMode.CRITIC,
    }
    try:
        return aliases[normalized]
    except KeyError as exc:
        raise ValueError(f"unsupported chat agent: {value}") from exc


def _allowed_tools_for_mode(
    mode: ChatAgentMode,
    registry: ToolRegistry,
    capability_gate: Mapping[str, bool] | Callable[[str], bool] | None,
) -> tuple[str, ...]:
    tools = registry.visible_tools(mode.value, capability_gate=capability_gate)
    if tools:
        return tuple(tool.schema.name for tool in tools)
    return ()


def _persona_llm(llm_fn: LLMFn, mode: ChatAgentMode) -> LLMFn:
    async def run(prompt: str) -> str:
        persona = _persona_instruction(mode)
        response = llm_fn(f"{persona}\n\n{prompt}")
        if inspect.isawaitable(response):
            response = await response
        return str(response)

    return run


def _persona_instruction(mode: ChatAgentMode) -> str:
    if mode is ChatAgentMode.RESEARCHER:
        return (
            "You are the Researcher chat agent. Use available local tools to gather evidence. "
            "Do not claim facts are verified unless a tool observation supports them."
        )
    if mode is ChatAgentMode.CRITIC:
        return (
            "You are the Critic chat agent. Challenge assumptions and identify unsupported claims. "
            "Do not certify a claim as verified; state what evidence is present or missing."
        )
    return "Use the canonical chat path."


def _messages_for_request(request: ChatAgentRequest, mode: ChatAgentMode) -> list[dict[str, str]]:
    messages = [
        {"role": str(item.get("role", "user")), "content": str(item.get("content", ""))}
        for item in request.messages
    ]
    if (
        not messages
        or messages[-1].get("role") != "user"
        or messages[-1].get("content") != request.query
    ):
        messages.append({"role": "user", "content": request.query})
    messages.insert(0, {"role": "system", "content": _persona_instruction(mode)})
    return messages


def _base_metadata(request: ChatAgentRequest, mode: ChatAgentMode) -> dict[str, Any]:
    return {
        "surface": "bidirectional_chat",
        "agent": mode.value,
        "tenant_id": request.tenant_id,
        "collection": request.collection,
        "thread_id": request.thread_id,
        **dict(request.metadata),
    }


def _query_id(request: ChatAgentRequest) -> str:
    return str(
        uuid5(
            NAMESPACE_URL,
            ":".join(
                (
                    "chat-agent-query",
                    request.tenant_id,
                    request.thread_id or "",
                    request.agent,
                    request.query,
                )
            ),
        )
    )


def _estimate_tokens(text: str) -> int:
    return max(1, len(text.split())) if text else 0


def _max_iterations(config: RAGConfig) -> int:
    return max(1, int(getattr(config, "rag_agentic_max_iterations", 5) or 5))


def _max_tool_calls(config: RAGConfig) -> int:
    return max(0, int(getattr(config, "rag_agentic_max_tool_calls", 10)))


def _extract_evidence(payload: Mapping[str, Any]) -> tuple[Mapping[str, Any], ...]:
    for key in ("evidence", "citations", "results"):
        value = payload.get(key)
        if isinstance(value, Sequence) and not isinstance(value, str | bytes):
            return tuple(item for item in value if isinstance(item, Mapping))
    return ()


def _agentic_failure_reason(result: AgenticRAGResult) -> str:
    code = str(result.metadata.get("error_code") or "agentic_chat_failed")
    if code == "agent_action_generation_failed":
        return "Action generation failed"
    if code == "agent_answer_generation_failed":
        return "Answer generation failed"
    return code


def _evidence_from_agentic_result(result: AgenticRAGResult) -> tuple[Mapping[str, Any], ...]:
    evidence: list[Mapping[str, Any]] = []
    for index, step in enumerate(result.steps):
        if step.tool_result is None or not step.tool_result.success:
            continue
        evidence.append(
            {
                "type": "tool_observation",
                "step_index": index,
                "tool_name": step.tool_result.tool_name,
                "observation": step.observation,
                "metadata": dict(step.tool_result.metadata),
            }
        )
    return tuple(evidence)


def _safe_error(exc: Exception) -> str:
    text = str(exc).strip()
    if not text:
        return type(exc).__name__
    lowered = text.lower()
    for token in ("sk-", "secret", "token", "password"):
        if token in lowered:
            return type(exc).__name__
    return text
