"""Dashboard dual-platform runtime backed by the provider workforce executor."""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable, Mapping
from typing import Any

from dashboard.backend.workforce_runtime import (
    LLMFactory,
    RetrievalServiceFactory,
    VisualProviderFactory,
    build_dashboard_workforce_executor,
)
from triple_hybrid_rag.agents.dual_platform import (
    DualPlatformExecutor,
    PlatformExecutionContext,
    PlatformTask,
)
from triple_hybrid_rag.agents.workforce import WorkforceTask, WorkforceTaskType
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.policy import TenantPolicyService

GraphPayloadBuilder = Callable[..., Awaitable[Mapping[str, Any]]]

_PLATFORM_TASK_TYPES: dict[str, WorkforceTaskType] = {
    "code": WorkforceTaskType.CODE,
    "search": WorkforceTaskType.SEARCH,
    "document": WorkforceTaskType.DOCUMENT,
    "multimodal": WorkforceTaskType.MULTIMODAL,
}


def build_dashboard_dual_platform_executor(
    *,
    config: RAGConfig,
    tenant_id: str,
    collection: str,
    pool: Any,
    subject_id: str,
    policy_service: TenantPolicyService | None = None,
    collection_is_sensitive: bool | None = None,
    llm_provider_factory: LLMFactory | None = None,
    retrieval_service_factory: RetrievalServiceFactory | None = None,
    graph_payload_builder: GraphPayloadBuilder | None = None,
    checkpoint_store: Any | None = None,
    visual_provider_factory: VisualProviderFactory | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> DualPlatformExecutor:
    """Create dual-platform handlers from the tenant-authorized workforce runtime."""

    workforce = build_dashboard_workforce_executor(
        config=config,
        tenant_id=tenant_id,
        collection=collection,
        pool=pool,
        subject_id=subject_id,
        policy_service=policy_service,
        collection_is_sensitive=collection_is_sensitive,
        llm_provider_factory=llm_provider_factory,
        retrieval_service_factory=retrieval_service_factory,
        graph_payload_builder=graph_payload_builder,
        checkpoint_store=checkpoint_store,
        visual_provider_factory=visual_provider_factory,
        metadata=metadata,
    )
    handlers = {
        platform: _workforce_platform_handler(
            platform=platform,
            task_type=task_type,
            tenant_id=tenant_id,
            collection=collection,
            subject_id=subject_id,
            workforce=workforce,
        )
        for platform, task_type in _PLATFORM_TASK_TYPES.items()
    }
    return DualPlatformExecutor(handlers)


def _workforce_platform_handler(
    *,
    platform: str,
    task_type: WorkforceTaskType,
    tenant_id: str,
    collection: str,
    subject_id: str,
    workforce: Any,
) -> Callable[[PlatformTask, PlatformExecutionContext], Awaitable[Mapping[str, Any]]]:
    async def handler(task: PlatformTask, context: PlatformExecutionContext) -> Mapping[str, Any]:
        if task.tenant_id != tenant_id:
            raise ValueError("dual-platform task tenant does not match the runtime tenant")
        context.log(
            "Dispatching platform task through dashboard workforce runtime",
            metadata={"workforce_task_type": task_type.value, "collection": collection},
        )
        content = _task_content(task)
        workforce_task = WorkforceTask(
            task_id=_workforce_task_id(task),
            task_type=task_type,
            objective=task.objective,
            content=content,
            metadata={
                **dict(task.metadata),
                "tenant_id": tenant_id,
                "collection": collection,
                "subject_id": subject_id,
                "dual_platform": platform,
            },
        )
        run_id = _run_id(tenant_id=tenant_id, collection=collection, task=task)
        result = await workforce.run((workforce_task,), run_id=run_id)
        agent_result = result.results[0]
        payload = {
            "success": agent_result.success,
            "output": agent_result.output,
            "error": agent_result.error,
            "metadata": {
                "runtime_source": "dashboard_workforce_runtime",
                "workforce_run": result.to_dict(),
                "workforce_task_type": task_type.value,
                "workforce_agent_id": agent_result.agent_id,
                "tool_names": list(agent_result.tool_names),
            },
        }
        context.remember(
            "workforce_result",
            {
                "success": agent_result.success,
                "task_type": task_type.value,
                "agent_id": agent_result.agent_id,
                "tool_names": list(agent_result.tool_names),
            },
            metadata={"collection": collection},
        )
        return payload

    return handler


def _task_content(task: PlatformTask) -> str:
    for key in ("content", "input", "text", "code", "query"):
        value = task.payload.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def _workforce_task_id(task: PlatformTask) -> str:
    task_id = re.sub(r"[^A-Za-z0-9_.:-]+", "-", f"{task.platform}:{task.task_id}").strip("-")
    return task_id[:120] or task.task_id[:120]


def _run_id(*, tenant_id: str, collection: str, task: PlatformTask) -> str:
    base = f"dual-platform:{tenant_id}:{collection}:{task.platform}:{task.task_id}"
    return re.sub(r"[^A-Za-z0-9_.:-]+", "-", base)[:160]


__all__ = ["build_dashboard_dual_platform_executor"]
