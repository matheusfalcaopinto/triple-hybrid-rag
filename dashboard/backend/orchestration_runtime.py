"""Dashboard autonomous orchestration-loop runtime assembly."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from triple_hybrid_rag.agents.orchestration_runtime import DurableOrchestrationRuntime
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.policy import TenantPolicyService

LLMFactory = Callable[..., object]
RetrievalServiceFactory = Callable[..., object]


def build_dashboard_orchestration_runtime(
    *,
    config: RAGConfig,
    tenant_id: str,
    subject_id: str,
    collection: str,
    pool: Any,
    policy_service: TenantPolicyService | None = None,
    llm_provider_factory: LLMFactory | None = None,
    retrieval_service_factory: RetrievalServiceFactory | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> DurableOrchestrationRuntime:
    """Create the tenant-bound durable orchestration runtime used by the API."""

    metadata = dict(metadata or {})
    return DurableOrchestrationRuntime(
        config=config,
        tenant_id=tenant_id,
        subject_id=subject_id,
        collection=collection,
        pool=pool,
        policy_service=policy_service,
        llm_provider_factory=llm_provider_factory or metadata.get("llm_provider_factory"),
        retrieval_service_factory=retrieval_service_factory
        or metadata.get("retrieval_service_factory"),
    )


__all__ = ["build_dashboard_orchestration_runtime"]
