"""Dashboard workforce runtime assembly.

This module wires the public workforce API to tenant-scoped providers and tools
without giving the router direct access to global dashboard state.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import json
import shutil
from collections.abc import Awaitable, Callable, Mapping
from typing import Any, cast

from dashboard.backend import graph_runtime, workforce_multimodal
from triple_hybrid_rag.agents.execution_binding import configuration_fingerprint
from triple_hybrid_rag.agents.tool_registry import ToolCategory, ToolRegistry
from triple_hybrid_rag.agents.workforce_runtime import ProviderWorkforceRuntime
from triple_hybrid_rag.chat.agent_service import CheckpointManagerStore
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.policy import RuntimeBudget, SubjectContext, TenantPolicyService
from triple_hybrid_rag.retrieval import service as retrieval_service
from triple_hybrid_rag.retrieval.agentic_rag_checkpointing import (
    LangGraphCheckpointManager,
    LangGraphPostgresCheckpointStore,
)
from triple_hybrid_rag.workflow_controls import resolve_workflow_database

LLMFactory = Callable[..., object]
RetrievalServiceFactory = Callable[..., object]
VisualProviderFactory = Callable[..., workforce_multimodal.VisualProviderLike]

_AGENT_TOOL_ASSIGNMENTS: dict[str, tuple[str, ...]] = {
    "developer": ("code_review", "code_search"),
    "search": ("graph_lookup", "hybrid_search"),
    "document": ("document_extract", "document_summarize"),
    "multimodal": ("image_describe", "pdf_visual_extract"),
}


def build_dashboard_workforce_executor(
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
    graph_payload_builder: Callable[..., Awaitable[Mapping[str, Any]]] | None = None,
    checkpoint_store: Any | None = None,
    visual_provider_factory: VisualProviderFactory | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> ProviderWorkforceRuntime:
    """Create the tenant-bound provider workforce executor used by the dashboard API."""

    if pool is None or not hasattr(pool, "acquire"):
        raise RuntimeError("dependency_unavailable: workforce requires tenant-scoped DB pool")

    async def llm(prompt: str, *, invocation_id: str | None = None) -> str:
        provider = _create_llm_provider(
            config=config,
            tenant_id=tenant_id,
            llm_provider_factory=llm_provider_factory,
        )
        try:
            generate = getattr(provider, "generate", None)
            if not callable(generate):
                raise RuntimeError("dependency_unavailable: workforce LLM provider cannot generate")
            call_kwargs: dict[str, Any] = {}
            parameters = inspect.signature(generate).parameters
            if invocation_id is not None and (
                "invocation_id" in parameters
                or any(item.kind == inspect.Parameter.VAR_KEYWORD for item in parameters.values())
            ):
                call_kwargs["invocation_id"] = invocation_id
            response = generate(
                prompt, tenant_id=tenant_id, context=(f"collection:{collection}",), **call_kwargs
            )
            if inspect.isawaitable(response):
                response = await response
            if not isinstance(response, str) or not response.strip():
                raise ValueError("workforce provider returned an empty or invalid response")
            return response
        finally:
            close = getattr(provider, "close", None)
            if callable(close):
                closed = close()
                if inspect.isawaitable(closed):
                    await closed

    registry = build_dashboard_workforce_tool_registry(
        config=config,
        tenant_id=tenant_id,
        collection=collection,
        pool=pool,
        subject_id=subject_id,
        policy_service=policy_service,
        retrieval_service_factory=retrieval_service_factory,
        graph_payload_builder=graph_payload_builder,
        visual_provider_factory=visual_provider_factory
        or (metadata.get("visual_provider_factory") if metadata else None),
    )
    if checkpoint_store is None:
        checkpoint_store = build_workforce_checkpoint_store(
            config=config,
            tenant_id=tenant_id,
            subject_id=subject_id,
            collection=collection,
        )
    return ProviderWorkforceRuntime(
        config=config,
        tenant_id=tenant_id,
        subject_id=subject_id,
        collection=collection,
        collection_is_sensitive=collection_is_sensitive,
        llm_fn=llm,
        registry=registry,
        checkpoint_store=checkpoint_store,
        capability_gate=dict(metadata.get("capability_gate", {})) if metadata else None,
    )


def build_workforce_checkpoint_store(
    *, config: RAGConfig, tenant_id: str, subject_id: str, collection: str
) -> CheckpointManagerStore | None:
    """Use preprovisioned LangGraph tables in the selected workflow database."""
    if not config.rag_agentic_rag_checkpointing_enabled:
        return None
    if not tenant_id.strip() or not subject_id.strip() or not collection.strip():
        raise ValueError(
            "workforce checkpoints require authenticated tenant, subject and collection"
        )
    binding = json.dumps(
        [tenant_id, subject_id, collection, configuration_fingerprint(config)],
        separators=(",", ":"),
    )
    namespace = f"workforce_v1:{hashlib.sha256(binding.encode()).hexdigest()}"
    store = LangGraphPostgresCheckpointStore.from_config(
        config,
        checkpoint_ns=namespace,
        tenant_id=tenant_id,
        database_url=resolve_workflow_database(config).value,
    )
    return CheckpointManagerStore(
        LangGraphCheckpointManager(config=config, store=store, session_id=namespace)
    )


def build_dashboard_workforce_tool_registry(
    *,
    config: RAGConfig,
    tenant_id: str,
    collection: str,
    pool: Any,
    subject_id: str,
    policy_service: TenantPolicyService | None = None,
    retrieval_service_factory: RetrievalServiceFactory | None = None,
    graph_payload_builder: Callable[..., Awaitable[Mapping[str, Any]]] | None = None,
    visual_provider_factory: VisualProviderFactory | None = None,
) -> ToolRegistry:
    """Register dashboard-backed workforce tools with honest unavailable handlers."""

    registry = ToolRegistry(agent_tool_assignments=_AGENT_TOOL_ASSIGNMENTS)
    registry.register(
        name="hybrid_search",
        description="Run tenant-scoped canonical hybrid retrieval for evidence.",
        category=ToolCategory.SEARCH,
        parameters_schema={"type": "object", "properties": {"input": {"type": "string"}}},
        metadata={"available": True},
        handler=_hybrid_search_handler(
            config=config,
            tenant_id=tenant_id,
            collection=collection,
            pool=pool,
            subject_id=subject_id,
            policy_service=policy_service,
            retrieval_service_factory=retrieval_service_factory,
        ),
    )
    registry.register(
        name="graph_lookup",
        description="Inspect the tenant-scoped knowledge graph dashboard payload.",
        category=ToolCategory.GRAPH,
        parameters_schema={"type": "object", "properties": {"input": {"type": "string"}}},
        metadata={
            "available": bool(getattr(config, "rag_graph_enabled", False)),
            "unavailable_reason": None
            if bool(getattr(config, "rag_graph_enabled", False))
            else "rag_graph_enabled is disabled",
        },
        handler=_graph_lookup_handler(
            config=config,
            tenant_id=tenant_id,
            pool=pool,
            graph_payload_builder=graph_payload_builder,
        ),
    )
    registry.register(
        name="code_search",
        description="Search tenant-scoped code ingestion results through canonical retrieval.",
        category=ToolCategory.SEARCH,
        parameters_schema={"type": "object", "properties": {"input": {"type": "string"}}},
        metadata={"available": True},
        handler=_canonical_filtered_retrieval_handler(
            tool_name="code_search",
            result_kind="code",
            config=config,
            tenant_id=tenant_id,
            collection=collection,
            pool=pool,
            subject_id=subject_id,
            policy_service=policy_service,
            retrieval_service_factory=retrieval_service_factory,
        ),
    )
    registry.register(
        name="code_review",
        description="Run native Python AST and syntax diagnostics on supplied code text.",
        category=ToolCategory.RETRIEVAL,
        parameters_schema={"type": "object", "properties": {"input": {"type": "string"}}},
        metadata={"available": True},
        handler=_code_review_handler,
    )
    registry.register(
        name="document_extract",
        description="Retrieve tenant-scoped document evidence through canonical retrieval.",
        category=ToolCategory.RETRIEVAL,
        parameters_schema={"type": "object", "properties": {"input": {"type": "string"}}},
        metadata={"available": True},
        handler=_canonical_filtered_retrieval_handler(
            tool_name="document_extract",
            result_kind="document",
            config=config,
            tenant_id=tenant_id,
            collection=collection,
            pool=pool,
            subject_id=subject_id,
            policy_service=policy_service,
            retrieval_service_factory=retrieval_service_factory,
        ),
    )
    registry.register(
        name="document_summarize",
        description="Summarize tenant-scoped document evidence with the workforce LLM budget.",
        category=ToolCategory.RETRIEVAL,
        parameters_schema={"type": "object", "properties": {"input": {"type": "string"}}},
        metadata={"available": True},
        handler=_runtime_budgeted_document_summarize_placeholder,
    )
    _register_multimodal_tools(
        registry=registry,
        config=config,
        tenant_id=tenant_id,
        collection=collection,
        pool=pool,
        visual_provider_factory=visual_provider_factory,
    )
    return registry


def _register_multimodal_tools(
    *,
    registry: ToolRegistry,
    config: RAGConfig,
    tenant_id: str,
    collection: str,
    pool: Any,
    visual_provider_factory: VisualProviderFactory | None,
) -> None:
    tools = workforce_multimodal.WorkforceMultimodalTools(
        pool=pool,
        tenant_id=tenant_id,
        collection=collection,
        visual_provider=_create_visual_provider(
            config=config,
            tenant_id=tenant_id,
            visual_provider_factory=visual_provider_factory,
        ),
        ocr_provider=_create_pdf_ocr_provider(),
        object_storage_root=str(getattr(config, "rag_object_storage_root", "") or ""),
        enabled=True,
    )

    visual_available, visual_reason = _visual_availability(config)
    pdf_available, pdf_reason = _pdf_visual_extract_availability()
    schemas = workforce_multimodal.structured_tool_schemas()
    registry.register(
        name="image_describe",
        description=(
            "Describe an authorized ingested image document using the configured local "
            "vision provider."
        ),
        category=ToolCategory.RETRIEVAL,
        parameters_schema=schemas["image_describe"],
        metadata={"available": visual_available, "unavailable_reason": visual_reason},
        handler=tools.image_describe
        if visual_available
        else _unavailable_structured_tool("image_describe", visual_reason),
    )
    registry.register(
        name="pdf_visual_extract",
        description="Render and OCR one authorized page from an ingested PDF document.",
        category=ToolCategory.RETRIEVAL,
        parameters_schema=schemas["pdf_visual_extract"],
        metadata={"available": pdf_available, "unavailable_reason": pdf_reason},
        handler=tools.pdf_visual_extract
        if pdf_available
        else _unavailable_structured_tool("pdf_visual_extract", pdf_reason),
    )


def _create_visual_provider(
    *,
    config: RAGConfig,
    tenant_id: str,
    visual_provider_factory: VisualProviderFactory | None,
) -> workforce_multimodal.VisualProviderLike | None:
    if not bool(getattr(config, "rag_workforce_visual_enabled", False)):
        return None
    provider_name = str(getattr(config, "rag_workforce_visual_provider", "") or "").strip().lower()
    if provider_name != "ollama":
        return None
    base_url = str(getattr(config, "rag_workforce_ollama_visual_base_url", "") or "").strip()
    model = str(getattr(config, "rag_workforce_ollama_visual_model", "") or "").strip()
    if not base_url or not model:
        return None
    factory = visual_provider_factory
    if factory is None:
        from dashboard.backend.workforce_visual_provider import (  # noqa: PLC0415
            build_ollama_visual_provider,
        )

        factory = build_ollama_visual_provider
    return _call_visual_provider_factory(
        factory,
        base_url=base_url,
        model=model,
        timeout=float(getattr(config, "rag_workforce_ollama_visual_timeout", 30.0) or 30.0),
        response_format=str(
            getattr(config, "rag_workforce_ollama_visual_response_format", "") or ""
        ).strip()
        or None,
        tenant_id=tenant_id,
    )


def _create_pdf_ocr_provider() -> workforce_multimodal.TesseractOCRProvider | None:
    if shutil.which("tesseract") is None:
        return None
    return workforce_multimodal.TesseractOCRProvider()


def _visual_availability(config: RAGConfig) -> tuple[bool, str | None]:
    if not bool(getattr(config, "rag_workforce_visual_enabled", False)):
        return False, "rag_workforce_visual_enabled is disabled"
    provider_name = str(getattr(config, "rag_workforce_visual_provider", "") or "").strip().lower()
    if provider_name != "ollama":
        return False, "rag_workforce_visual_provider must be ollama"
    if not str(getattr(config, "rag_workforce_ollama_visual_base_url", "") or "").strip():
        return False, "rag_workforce_ollama_visual_base_url is not configured"
    if not str(getattr(config, "rag_workforce_ollama_visual_model", "") or "").strip():
        return False, "rag_workforce_ollama_visual_model is not configured"
    return True, None


def _pdf_visual_extract_availability() -> tuple[bool, str | None]:
    if shutil.which("tesseract") is None:
        return False, "tesseract binary is not available"
    return True, None


def _call_visual_provider_factory(
    factory: VisualProviderFactory,
    *,
    base_url: str,
    model: str,
    timeout: float,
    response_format: str | None,
    tenant_id: str,
) -> workforce_multimodal.VisualProviderLike:
    arguments: dict[str, Any] = {"base_url": base_url, "model": model, "timeout": timeout}
    try:
        signature = inspect.signature(factory)
    except (TypeError, ValueError):
        return factory(**arguments)
    parameters = signature.parameters
    if any(parameter.kind is inspect.Parameter.VAR_KEYWORD for parameter in parameters.values()):
        if response_format:
            arguments["response_format"] = response_format
        return factory(**arguments, tenant_id=tenant_id)
    if "tenant_id" in parameters:
        arguments["tenant_id"] = tenant_id
    if response_format and "response_format" in parameters:
        arguments["response_format"] = response_format
    return factory(**arguments)


def _create_llm_provider(
    *,
    config: RAGConfig,
    tenant_id: str,
    llm_provider_factory: LLMFactory | None,
) -> object:
    factory = llm_provider_factory
    if factory is None:
        from triple_hybrid_rag.providers import create_llm_provider  # noqa: PLC0415

        factory = create_llm_provider
    provider = factory(config=config, tenant_id=tenant_id)
    if provider is None:
        raise RuntimeError("dependency_unavailable: workforce LLM provider is not configured")
    return provider


def _hybrid_search_handler(
    *,
    config: RAGConfig,
    tenant_id: str,
    collection: str,
    pool: Any,
    subject_id: str,
    policy_service: TenantPolicyService | None,
    retrieval_service_factory: RetrievalServiceFactory | None,
) -> Callable[[str], Awaitable[Mapping[str, Any]]]:
    async def handler(input_text: str) -> Mapping[str, Any]:
        query = input_text.strip()
        if not query:
            raise ValueError("hybrid_search requires a non-empty query")
        service_factory = retrieval_service_factory or retrieval_service.CanonicalRetrievalService
        service = cast(
            Any, service_factory(config=config, pool=pool, policy_service=policy_service)
        )
        try:
            budget = RuntimeBudget.from_config(config)
            result = await service.retrieve(
                retrieval_service.RetrievalServiceRequest(
                    query=query,
                    tenant_id=tenant_id,
                    collection=collection,
                    top_k=budget.max_candidates_per_route,
                    subject=SubjectContext(
                        subject_id=subject_id,
                        allowed_tenant_ids=(tenant_id,),
                    ),
                    explain=True,
                )
            )
            bounded_results = list(result.results[: budget.max_candidates_per_route])
            return {
                "query": result.query,
                "tenant_id": tenant_id,
                "collection": collection,
                "count": len(bounded_results),
                "results": [_workforce_search_result(item) for item in bounded_results],
                "metadata": dict(result.metadata),
            }
        finally:
            close = getattr(service, "close", None)
            if close is not None:
                value = close()
                if inspect.isawaitable(value):
                    await value

    return handler


def _workforce_search_result(item: Any) -> dict[str, Any]:
    """Preserve canonical content and occurrence identity in tool observations."""
    channel = getattr(item, "source_channel", getattr(item, "channel", ""))
    result = {
        "id": str(getattr(item, "chunk_id", getattr(item, "id", ""))),
        "title": getattr(item, "title", ""),
        "content": getattr(item, "text", getattr(item, "content", "")),
        "score": float(getattr(item, "final_score", getattr(item, "score", 0.0)) or 0.0),
        "channel": getattr(channel, "value", channel),
        "metadata": dict(getattr(item, "metadata", {}) or {}),
    }
    for key in ("chunk_id", "document_id", "occurrence_id", "parent_id"):
        value = getattr(item, key, None)
        if value is not None:
            result[key] = str(value)
    return result


def _canonical_filtered_retrieval_handler(
    *,
    tool_name: str,
    result_kind: str,
    config: RAGConfig,
    tenant_id: str,
    collection: str,
    pool: Any,
    subject_id: str,
    policy_service: TenantPolicyService | None,
    retrieval_service_factory: RetrievalServiceFactory | None,
) -> Callable[[str], Awaitable[Mapping[str, Any]]]:
    base_handler = _hybrid_search_handler(
        config=config,
        tenant_id=tenant_id,
        collection=collection,
        pool=pool,
        subject_id=subject_id,
        policy_service=policy_service,
        retrieval_service_factory=retrieval_service_factory,
    )

    async def handler(input_text: str) -> Mapping[str, Any]:
        payload = dict(await base_handler(input_text))
        candidates = list(payload.get("results", []))
        filtered = [
            item
            for item in candidates
            if isinstance(item, Mapping) and _result_matches_kind(item, result_kind)
        ]
        selected = filtered if filtered else candidates
        payload.update(
            {
                "tool": tool_name,
                "filter": {"kind": result_kind, "fallback_to_unfiltered": not bool(filtered)},
                "count": len(selected),
                "results": selected,
            }
        )
        return payload

    return handler


def _result_matches_kind(item: Mapping[str, Any], result_kind: str) -> bool:
    metadata = item.get("metadata")
    if not isinstance(metadata, Mapping):
        return False
    values = {
        str(metadata.get(key, "")).lower()
        for key in (
            "artifact_kind",
            "content_type",
            "file_type",
            "modality",
            "source_kind",
            "source_type",
        )
    }
    path = str(metadata.get("path") or metadata.get("file_path") or "").lower()
    if result_kind == "code":
        return (
            "code" in values
            or "source_code" in values
            or path.endswith((".py", ".ts", ".tsx", ".js", ".jsx", ".go", ".rs", ".java"))
        )
    if result_kind == "document":
        return any(value in values for value in {"document", "file", "pdf", "docx", "text"})
    return False


def _code_review_handler(input_text: str) -> Mapping[str, Any]:
    code = input_text.strip()
    if not code:
        raise ValueError("code_review requires supplied code text")
    diagnostics: list[dict[str, Any]] = []
    tree: ast.AST | None = None
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        diagnostics.append(
            {
                "severity": "error",
                "message": exc.msg,
                "line": exc.lineno,
                "column": exc.offset,
            }
        )
    functions: list[str] = []
    classes: list[str] = []
    imports: list[str] = []
    if tree is not None:
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                functions.append(node.name)
            elif isinstance(node, ast.ClassDef):
                classes.append(node.name)
            elif isinstance(node, ast.Import):
                imports.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                module = node.module or ""
                imports.extend(
                    f"{module}.{alias.name}" if module else alias.name for alias in node.names
                )
    return {
        "tool": "code_review",
        "syntax_ok": not diagnostics,
        "diagnostics": diagnostics,
        "summary": {
            "line_count": len(code.splitlines()),
            "function_count": len(functions),
            "class_count": len(classes),
            "import_count": len(imports),
        },
        "symbols": {
            "functions": functions[:50],
            "classes": classes[:50],
            "imports": imports[:50],
        },
    }


def _runtime_budgeted_document_summarize_placeholder(input_text: str) -> None:
    del input_text
    raise RuntimeError(
        "dependency_unavailable: document_summarize requires ProviderWorkforceRuntime budget wrapper"
    )


def _graph_lookup_handler(
    *,
    config: RAGConfig,
    tenant_id: str,
    pool: Any,
    graph_payload_builder: Callable[..., Awaitable[Mapping[str, Any]]] | None,
) -> Callable[[str], Awaitable[Mapping[str, Any]]]:
    async def handler(input_text: str) -> Mapping[str, Any]:
        if not bool(getattr(config, "rag_graph_enabled", False)):
            raise RuntimeError("dependency_unavailable: rag_graph_enabled is disabled")
        query = input_text.strip()
        if not query:
            raise ValueError("graph_lookup requires a non-empty query")
        builder = graph_payload_builder or graph_runtime.build_dashboard_graph_payload
        budget = RuntimeBudget.from_config(config)
        payload = await builder(
            config=config,
            tenant_id=tenant_id,
            pool=pool,
            filters={"query": query, "max_depth": budget.max_graph_depth},
            limit=budget.max_graph_paths,
            graph_store_metadata={"max_depth": budget.max_graph_depth},
        )
        return {
            "query": query,
            "tenant_id": tenant_id,
            "nodes": list(payload.get("nodes", []))[: budget.max_graph_paths],
            "edges": list(payload.get("edges", []))[: budget.max_graph_paths],
            "stats": dict(payload.get("stats", {}) or {}),
        }

    return handler


def _unavailable_tool(name: str) -> Callable[[str], None]:
    def handler(input_text: str) -> None:
        del input_text
        raise RuntimeError(f"dependency_unavailable: workforce tool {name!r} is not configured")

    return handler


def _unavailable_structured_tool(name: str, reason: str | None) -> Callable[..., None]:
    def handler(**arguments: Any) -> None:
        del arguments
        suffix = f": {reason}" if reason else ""
        raise RuntimeError(f"dependency_unavailable: workforce tool {name!r}{suffix}")

    return handler


__all__ = [
    "build_dashboard_workforce_executor",
    "build_dashboard_workforce_tool_registry",
]
