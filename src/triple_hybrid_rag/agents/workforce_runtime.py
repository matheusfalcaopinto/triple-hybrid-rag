"""Tenant-bound workforce execution through the existing AgenticRAG runtime."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import math
import re
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, cast
from uuid import NAMESPACE_URL, uuid5

from triple_hybrid_rag.agents.execution_binding import configuration_fingerprint
from triple_hybrid_rag.agents.tool_registry import CapabilityGate, RegisteredTool, ToolRegistry
from triple_hybrid_rag.agents.workforce import (
    DeveloperAgent,
    DocumentAgent,
    MultimodalAgent,
    SearchAgent,
    WorkforceAgentInput,
    WorkforceAgentResult,
    WorkforceOrchestrator,
    WorkforceRunResult,
    WorkforceTask,
)
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.policy import (
    DEFAULT_SUBJECT_ID,
    RuntimeBudget,
    ToolPolicy,
    ToolResourceLimits,
)
from triple_hybrid_rag.retrieval.agentic_rag import (
    AgenticRAG,
    AgenticRAGConfig,
    CheckpointStore,
    Tool,
    ToolResult,
)

LLMCallable = Callable[..., str | Awaitable[str]]
TaskResultCallback = Callable[[WorkforceAgentResult], None | Awaitable[None]]
BudgetCallback = Callable[[Mapping[str, int]], None | Awaitable[None]]


@dataclass
class _RunBudget:
    limits: RuntimeBudget
    llm_calls: int = 0
    tool_calls: int = 0
    elapsed_ms: int = 0
    on_update: BudgetCallback | None = None

    def __post_init__(self) -> None:
        self._lock = asyncio.Lock()
        self._started = time.monotonic()

    async def claim_llm(self) -> None:
        async with self._lock:
            if self.llm_calls >= self.limits.max_llm_calls:
                raise RuntimeError("workforce LLM call budget exhausted")
            self.llm_calls += 1
            await self._notify_locked()

    async def claim_tool(self) -> None:
        async with self._lock:
            if self.tool_calls >= self.limits.max_api_calls:
                raise RuntimeError("workforce tool call budget exhausted")
            self.tool_calls += 1
            await self._notify_locked()

    def snapshot(self) -> dict[str, int]:
        return {
            "llm_calls": self.llm_calls,
            "tool_calls": self.tool_calls,
            "elapsed_ms": self.elapsed_ms + math.ceil((time.monotonic() - self._started) * 1000),
        }

    async def persist(self) -> None:
        async with self._lock:
            await self._notify_locked()

    async def _notify_locked(self) -> None:
        if self.on_update is None:
            return
        value = self.on_update(self.snapshot())
        if inspect.isawaitable(value):
            await value


class _BudgetedTool(Tool):
    def __init__(self, tool: Tool, budget: _RunBudget) -> None:
        self.name = tool.name
        self.description = tool.description
        self._tool = tool
        self._budget = budget

    async def execute(self, input_text: str) -> ToolResult:
        await self._budget.claim_tool()
        return await self._tool.execute(input_text)


class _WorkforceLLMInvoker:
    def __init__(
        self,
        *,
        llm: LLMCallable,
        budget: _RunBudget,
        tenant_id: str,
        subject_id: str,
        collection: str,
        run_id: str,
        task: WorkforceTask,
        agent_id: str,
        config_fingerprint: str,
    ) -> None:
        self._llm = llm
        self._budget = budget
        self._tenant_id = tenant_id
        self._subject_id = subject_id
        self._collection = collection
        self._run_id = run_id
        self._task = task
        self._agent_id = agent_id
        self._config_fingerprint = config_fingerprint
        self._step = 0

    async def generate(self, prompt: str, *, role: str) -> str:
        self._step += 1
        invocation_id = _logical_llm_invocation_id(
            tenant_id=self._tenant_id,
            subject_id=self._subject_id,
            collection=self._collection,
            config_fingerprint=self._config_fingerprint,
            run_id=self._run_id,
            task=self._task,
            agent_id=self._agent_id,
            step_index=self._step,
            role=role,
            prompt=prompt,
        )
        await self._budget.claim_llm()
        response = _call_llm_with_optional_invocation_id(
            self._llm,
            prompt,
            invocation_id=invocation_id,
            tenant_id=self._tenant_id,
            subject_id=self._subject_id,
            collection=self._collection,
            context=(
                "workforce",
                self._run_id,
                self._agent_id,
                self._task.normalized_task_id,
                role,
            ),
        )
        if inspect.isawaitable(response):
            response = await response
        if not isinstance(response, str) or not response.strip():
            raise ValueError("workforce LLM returned an empty or invalid response")
        return response


class _BudgetedSummarizeTool(Tool):
    name = "document_summarize"

    def __init__(self, *, description: str, budget: _RunBudget, llm: _WorkforceLLMInvoker) -> None:
        self.description = description
        self._budget = budget
        self._llm = llm

    async def execute(self, input_text: str) -> ToolResult:
        start = time.time()
        try:
            await self._budget.claim_tool()
            response = await self._llm.generate(
                "Summarize the following tenant-scoped document evidence concisely. "
                "Do not add facts that are not present.\n\n" + input_text[:4000],
                role="document_summarize",
            )
            return ToolResult(
                tool_name=self.name,
                success=True,
                result=response.strip(),
                execution_time_ms=(time.time() - start) * 1000,
            )
        except Exception as exc:
            return ToolResult(
                tool_name=self.name,
                success=False,
                result=None,
                error=str(exc),
                execution_time_ms=(time.time() - start) * 1000,
            )


class ProviderWorkforceRuntime:
    """Execute configured specialist tools with shared per-run resource limits.

    The caller resolves provider policy, authenticates tenant membership, and
    supplies real tenant-bound tool handlers. This runtime never creates cloud
    clients or substitutes demonstration handlers. Reuse the existing workflow
    job store at the API boundary for durable job submission and result storage.
    """

    def __init__(
        self,
        *,
        config: RAGConfig,
        tenant_id: str,
        collection: str,
        llm_fn: LLMCallable,
        registry: ToolRegistry,
        subject_id: str | None = None,
        collection_is_sensitive: bool | None = None,
        checkpoint_store: CheckpointStore | None = None,
        capability_gate: CapabilityGate = None,
    ) -> None:
        if not tenant_id.strip() or not collection.strip():
            raise ValueError("workforce tenant_id and collection are required")
        if not callable(llm_fn):
            raise ValueError("workforce requires an LLM executor")
        self.config = config
        self.tenant_id = tenant_id
        self.collection = collection
        self.subject_id = (
            subject_id.strip() if subject_id and subject_id.strip() else DEFAULT_SUBJECT_ID
        )
        self.collection_is_sensitive = (
            bool(collection_is_sensitive)
            if collection_is_sensitive is not None
            else _collection_is_sensitive_from_config(config, collection)
        )
        self.llm_fn = llm_fn
        self.registry = registry
        self.checkpoint_store = checkpoint_store
        self.capability_gate = capability_gate

    async def run(
        self,
        tasks: Sequence[WorkforceTask],
        *,
        run_id: str,
        completed_results: Mapping[str, Mapping[str, object]] | None = None,
        on_task_result: TaskResultCallback | None = None,
        budget_state: Mapping[str, int] | None = None,
        on_budget_update: BudgetCallback | None = None,
    ) -> WorkforceRunResult:
        if not self.config.rag_agentic_rag_enabled:
            raise RuntimeError("workforce requires rag_agentic_rag_enabled")
        if not run_id.strip():
            raise ValueError("workforce run_id is required")
        if self.config.rag_agentic_rag_checkpointing_enabled and self.checkpoint_store is None:
            raise RuntimeError("dependency_unavailable: workforce checkpoint store is required")
        limits = RuntimeBudget.from_config(self.config)
        if not tasks:
            raise ValueError("workforce requires at least one task")
        if len({task.normalized_task_id for task in tasks}) != len(tasks):
            raise ValueError("workforce task IDs must be unique")
        if len(tasks) > limits.max_total_candidates:
            raise ValueError("workforce task count exceeds the runtime budget")
        for task in tasks:
            if task.metadata.get("tenant_id", self.tenant_id) != self.tenant_id:
                raise ValueError("workforce task tenant does not match the runtime tenant")
            if task.metadata.get("collection", self.collection) != self.collection:
                raise ValueError("workforce task collection does not match the runtime collection")
        previous_results = _completed_workforce_results(
            completed_results or {},
            tasks=tasks,
            tenant_id=self.tenant_id,
            collection=self.collection,
            run_id=run_id,
            subject_id=self.subject_id,
            collection_is_sensitive=self.collection_is_sensitive,
        )
        pending_tasks = tuple(
            task
            for task in tasks
            if not (
                (previous := previous_results.get(task.normalized_task_id)) is not None
                and previous.success
            )
        )
        raw_budget = dict(budget_state or {})
        for name, count in raw_budget.items():
            if (
                name not in {"llm_calls", "tool_calls", "elapsed_ms"}
                or type(count) is not int
                or count < 0
            ):
                raise ValueError("workforce checkpoint budget must contain nonnegative integers")
        budget = _RunBudget(
            limits,
            llm_calls=raw_budget.get("llm_calls", 0),
            tool_calls=raw_budget.get("tool_calls", 0),
            elapsed_ms=raw_budget.get("elapsed_ms", 0),
            on_update=on_budget_update,
        )
        semaphore = asyncio.Semaphore(limits.max_workflow_concurrency)

        async def execute(agent_input: WorkforceAgentInput) -> WorkforceAgentResult:
            async with semaphore:
                result = await self._execute(agent_input, budget=budget, run_id=run_id)
                if on_task_result is not None:
                    callback_result = on_task_result(result)
                    if inspect.isawaitable(callback_result):
                        await callback_result
                return result

        if pending_tasks:
            orchestrator = WorkforceOrchestrator(
                agents=tuple(
                    agent_class(registry=self.registry, callable_agent=execute)
                    for agent_class in (DeveloperAgent, SearchAgent, DocumentAgent, MultimodalAgent)
                )
            )
            remaining_ms = limits.max_latency_ms - budget.elapsed_ms
            if remaining_ms <= 0:
                raise RuntimeError("workforce latency budget exhausted")
            try:
                async with asyncio.timeout(remaining_ms / 1000):
                    result = await orchestrator.run(pending_tasks)
            finally:
                await budget.persist()
            merged_results = {**previous_results, **{item.task_id: item for item in result.results}}
            base_metadata = dict(result.metadata)
        else:
            merged_results = dict(previous_results)
            base_metadata = {
                "task_count": len(tasks),
                "success_count": sum(1 for item in merged_results.values() if item.success),
                "agent_ids": sorted({item.agent_id for item in merged_results.values()}),
                "resumed_from_completed_results": True,
            }
        ordered_results = tuple(
            merged_results[task.normalized_task_id]
            for task in tasks
            if task.normalized_task_id in merged_results
        )
        return WorkforceRunResult(
            results=ordered_results,
            metadata={
                **base_metadata,
                "tenant_id": self.tenant_id,
                "collection": self.collection,
                "subject_id": self.subject_id,
                "collection_is_sensitive": self.collection_is_sensitive,
                "run_id": run_id,
                **budget.snapshot(),
                "max_concurrency": limits.max_workflow_concurrency,
            },
        )

    async def dispatch(self, task: WorkforceTask, *, run_id: str) -> WorkforceAgentResult:
        return (await self.run((task,), run_id=run_id)).results[0]

    async def _execute(
        self, agent_input: WorkforceAgentInput, *, budget: _RunBudget, run_id: str
    ) -> WorkforceAgentResult:
        agent_id = agent_input.agent_id
        visible = self.registry.visible_tools(agent_id, capability_gate=self.capability_gate)
        if not visible:
            raise RuntimeError(f"dependency_unavailable: no permitted tools for {agent_id}")
        if any(tool.schema.metadata.get("workforce_default") for tool in visible):
            raise RuntimeError("dependency_unavailable: workforce tools require real handlers")
        limits = budget.limits
        task = agent_input.task
        llm_invoker = _WorkforceLLMInvoker(
            llm=self.llm_fn,
            budget=budget,
            tenant_id=self.tenant_id,
            subject_id=self.subject_id,
            collection=self.collection,
            run_id=run_id,
            task=task,
            agent_id=agent_id,
            config_fingerprint=configuration_fingerprint(self.config),
        )

        async def llm(prompt: str) -> str:
            return await llm_invoker.generate(
                f"You are the {agent_id} specialist. Use tools for evidence. "
                "Never claim an action was performed unless a tool observation confirms it.\n\n"
                + prompt,
                role="agent_step",
            )

        names = tuple(tool.schema.name for tool in visible)
        agentic_tools = {
            tool.name: tool
            for tool in self.registry.to_agentic_tools(
                agent_id, capability_gate=self.capability_gate
            )
        }
        tools = _budgeted_agentic_tools(visible, agentic_tools, budget=budget, llm=llm_invoker)
        agent = AgenticRAG(
            llm_fn=llm,
            tools=cast(list[Tool], tools),
            config=AgenticRAGConfig(
                max_iterations=limits.max_agent_steps,
                max_tool_calls=limits.max_api_calls,
                require_tool_observation=True,
                allowed_tools=names,
                tool_timeout_seconds=limits.provider_timeout_ms / 1000,
                langgraph_checkpointing_enabled=self.config.rag_agentic_rag_checkpointing_enabled,
                require_langgraph_checkpoint_dependency=self.config.rag_agentic_require_langgraph_checkpoint_dependency,
            ),
            tool_policy=ToolPolicy(
                allowed_tools=names,
                default_limits=ToolResourceLimits(
                    max_calls=limits.max_api_calls,
                    timeout_seconds=limits.provider_timeout_ms / 1000,
                    allow_sensitive_collections=not self.collection_is_sensitive,
                ),
            ),
            checkpoint_store=self.checkpoint_store,
        )
        result = await agent.chat(
            [{"role": "user", "content": f"{task.objective}\n\n{task.content}"}],
            tenant_id=self.tenant_id,
            collection=self.collection,
            subject_id=self.subject_id,
            collection_is_sensitive=self.collection_is_sensitive,
            thread_id=_task_thread_id(self.tenant_id, self.collection, run_id, task),
        )
        observed = any(
            step.tool_result is not None and step.tool_result.success for step in result.steps
        )
        successful = result.success and bool(result.answer.strip()) and observed
        return WorkforceAgentResult(
            task_id=task.normalized_task_id,
            task_type=task.normalized_type,
            agent_id=agent_id,
            output=result.answer,
            tool_names=tuple(result.tools_used),
            success=successful,
            error=(
                None
                if successful
                else "workforce agent has no successful tool observation"
                if not observed
                and result.metadata.get("error_code") == "required_tool_observation_missing"
                else "workforce agent did not complete the task"
            ),
            metadata={
                **result.metadata,
                "source": "agentic_runtime",
                "tenant_id": self.tenant_id,
                "collection": self.collection,
                "subject_id": self.subject_id,
                "collection_is_sensitive": self.collection_is_sensitive,
                "run_id": run_id,
                "task_fingerprint": _task_thread_id(self.tenant_id, self.collection, run_id, task),
                "tool_audit": result.tool_audit,
                "observations": [
                    {
                        "tool": step.tool_result.tool_name,
                        "success": step.tool_result.success,
                        "result": step.tool_result.result,
                        "error": step.tool_result.error,
                    }
                    for step in result.steps
                    if step.tool_result is not None
                ],
            },
        )


def _logical_llm_invocation_id(
    *,
    tenant_id: str,
    subject_id: str,
    collection: str,
    config_fingerprint: str,
    run_id: str,
    task: WorkforceTask,
    agent_id: str,
    step_index: int,
    role: str,
    prompt: str,
) -> str:
    payload = {
        "kind": "workforce_llm",
        "tenant_id": tenant_id,
        "subject_id": subject_id,
        "collection": collection,
        "config_fingerprint": config_fingerprint,
        "run_id": run_id,
        "task_fingerprint": _task_thread_id(tenant_id, collection, run_id, task),
        "task_id": task.normalized_task_id,
        "agent_id": agent_id,
        "step_index": step_index,
        "role": role,
        "prompt_hash": hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
    }
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
    return f"workforce-llm:{digest}"


def _call_llm_with_optional_invocation_id(
    llm: LLMCallable,
    prompt: str,
    *,
    invocation_id: str,
    tenant_id: str,
    subject_id: str,
    collection: str,
    context: Sequence[str],
) -> str | Awaitable[str]:
    supported = _llm_supported_budget_kwargs(llm)
    if "invocation_id" not in supported:
        return llm(prompt)
    available = {
        "invocation_id": invocation_id,
        "tenant_id": tenant_id,
        "subject_id": subject_id,
        "collection": collection,
        "context": context,
    }
    return llm(prompt, **{key: value for key, value in available.items() if key in supported})


def _llm_supported_budget_kwargs(llm: object) -> set[str]:
    marker = bool(getattr(llm, "__supports_budget_invocations__", False))
    try:
        signature = inspect.signature(cast(Callable[..., object], llm))
    except (TypeError, ValueError):
        return {"invocation_id"} if marker else set()
    parameters = signature.parameters
    if any(parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()):
        return {"invocation_id", "tenant_id", "subject_id", "collection", "context"}
    supported = {
        key
        for key in ("invocation_id", "tenant_id", "subject_id", "collection", "context")
        if key in parameters
    }
    if marker:
        supported.add("invocation_id")
    return supported


def _collection_is_sensitive_from_config(config: RAGConfig, collection: str) -> bool:
    policy = getattr(config, "policy", None)
    if not isinstance(policy, Mapping):
        return False
    sensitive = {str(item) for item in policy.get("sensitive_collections", [])}
    if collection in sensitive:
        return True
    for pattern in policy.get("sensitive_collection_patterns", []):
        try:
            if re.fullmatch(str(pattern), collection):
                return True
        except re.error:
            continue
    return False


def _task_thread_id(tenant_id: str, collection: str, run_id: str, task: WorkforceTask) -> str:
    content_digest = hashlib.sha256(
        json.dumps([task.objective, task.content], ensure_ascii=False).encode()
    ).hexdigest()
    return str(
        uuid5(
            NAMESPACE_URL,
            json.dumps(
                [
                    "workforce",
                    tenant_id,
                    collection,
                    run_id,
                    task.normalized_task_id,
                    content_digest,
                ]
            ),
        )
    )


def _completed_workforce_results(
    values: Mapping[str, Mapping[str, object]],
    *,
    tasks: Sequence[WorkforceTask],
    tenant_id: str,
    collection: str,
    run_id: str,
    subject_id: str,
    collection_is_sensitive: bool,
) -> dict[str, WorkforceAgentResult]:
    results: dict[str, WorkforceAgentResult] = {}
    task_map = {task.normalized_task_id: task for task in tasks}
    for key, value in values.items():
        task = task_map.get(key)
        if task is None or not isinstance(value, Mapping) or type(value.get("success")) is not bool:
            raise ValueError("workforce checkpoint contains an unknown or malformed task")
        if value["success"] is False:
            continue
        metadata = value.get("metadata")
        if (
            value.get("task_id") != key
            or value.get("task_type") != task.normalized_type.value
            or not isinstance(value.get("output"), str)
            or not str(value["output"]).strip()
            or not isinstance(metadata, Mapping)
            or metadata.get("tenant_id") != tenant_id
            or metadata.get("collection") != collection
            or metadata.get("run_id") != run_id
            or metadata.get("subject_id", subject_id) != subject_id
            or bool(metadata.get("collection_is_sensitive", collection_is_sensitive))
            != collection_is_sensitive
            or metadata.get("task_fingerprint")
            != _task_thread_id(tenant_id, collection, run_id, task)
        ):
            raise ValueError("workforce checkpoint does not match the task and runtime scope")
        try:
            result = WorkforceAgentResult(
                task_id=str(value.get("task_id") or key),
                task_type=str(value.get("task_type") or "search"),
                agent_id=str(value.get("agent_id") or "unknown"),
                output=str(value.get("output") or ""),
                tool_names=_coerce_tool_names(value.get("tool_names")),
                metadata=dict(cast(Mapping[str, object], value.get("metadata") or {})),
                success=True,
                error=str(value["error"]) if value.get("error") is not None else None,
            )
        except (TypeError, ValueError) as exc:
            raise ValueError("workforce checkpoint contains a malformed result") from exc
        results[result.task_id] = result
    return results


def _coerce_tool_names(value: object) -> tuple[str, ...]:
    if isinstance(value, (str, bytes)) or value is None:
        return ()
    if not isinstance(value, Sequence):
        return ()
    return tuple(str(item) for item in value)


def _budgeted_agentic_tools(
    visible: Sequence[RegisteredTool],
    agentic_tools: Mapping[str, Any],
    *,
    budget: _RunBudget,
    llm: _WorkforceLLMInvoker,
) -> list[Tool]:
    tools: list[Tool] = []
    for registered in visible:
        name = registered.schema.name
        if name == "document_summarize":
            tools.append(
                _BudgetedSummarizeTool(
                    description=registered.schema.description,
                    budget=budget,
                    llm=llm,
                )
            )
            continue
        tool = agentic_tools.get(name)
        if tool is not None:
            tools.append(_BudgetedTool(cast(Tool, tool), budget))
    return tools
