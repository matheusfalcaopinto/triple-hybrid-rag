"""Neutral provider and store factories for contract-first integrations.

Concrete SDK adapters are imported only inside selected factory callbacks. This
keeps package and factory module imports safe in no-network or minimal
dependency test environments while preserving existing runtime providers.
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib
import importlib.util
import inspect
import json
import logging
import mimetypes
import os
import sys
import tempfile
import uuid
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from math import isfinite
from pathlib import Path
from typing import Any, Protocol, cast

from pydantic import BaseModel

from triple_hybrid_rag.agents.budgeted_provider import LLMGenerationResult, LLMGenerationUsage
from triple_hybrid_rag.config import (
    CONFIG_ENV_FIELD_MAP,
    RAGConfig,
    get_settings,
    normalize_local_llm_api_base,
    normalize_local_vrag_api_base,
    should_verify_tls_for_url,
)
from triple_hybrid_rag.contracts import (
    ArtifactKind,
    DocumentReceipt,
    EmbeddingArtifact,
    EvidenceLink,
    PageArtifact,
    ProviderCapabilities,
    ProviderKind,
    QueryTrace,
    QueryTraceStep,
    SpanOffsets,
    TraceStepStatus,
    WebSearchResult,
)
from triple_hybrid_rag.memory import InMemoryTemporalMemoryStore
from triple_hybrid_rag.types import SearchChannel, SearchResult

FactoryCallback = Callable[["ProviderFactoryContext"], object]
ProviderReport = dict[str, object]
logger = logging.getLogger(__name__)


def _load_structured_output_module() -> Any:
    module_name = "triple_hybrid_rag.core.structured_output"
    existing = sys.modules.get(module_name)
    if existing is not None:
        return existing
    module_path = Path(__file__).parent / "core" / "structured_output.py"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to load structured output helpers")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _load_ollama_adapter_module() -> Any:
    module_name = "triple_hybrid_rag.core.ollama_adapter"
    existing = sys.modules.get(module_name)
    if existing is not None:
        return existing
    module_path = Path(__file__).parent / "core" / "ollama_adapter.py"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError("Unable to load Ollama adapter")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


class _LegacyEmbeddingClient(Protocol):
    async def embed_texts(self, texts: list[str]) -> Sequence[Sequence[float]]: ...


class _LegacyRerankClient(Protocol):
    async def rerank(self, query: str, documents: list[str]) -> Sequence[float]: ...


class ProviderCategory(Enum):
    """Provider posture categories for safe default reporting."""

    REQUIRED = "required"
    OPTIONAL_LOCAL = "optional_local"
    OPTIONAL_EXTERNAL = "optional_external"
    SCAFFOLD_ONLY = "scaffold_only"


class ProviderContract(Protocol):
    """Minimal provider lifecycle contract exposed by posture-aware providers."""

    def validate(self) -> list[str]: ...

    def is_ready(self) -> bool: ...

    def health_check(self) -> Mapping[str, object]: ...

    def capabilities(self) -> Mapping[str, object]: ...


@dataclass(frozen=True)
class ProviderRegistryEntry:
    """Static provider posture metadata used for no-import availability reports."""

    provider_id: str
    provider_kind: str
    provider_name: str
    category: ProviderCategory
    capabilities: tuple[str, ...]
    config_field: str | None = None
    package_specs: tuple[str, ...] = ()
    env_vars: tuple[str, ...] = ()
    notes: str = ""


class ProviderRegistry:
    """Registry for provider posture metadata and contract validation."""

    def __init__(self, entries: Sequence[ProviderRegistryEntry] | None = None) -> None:
        self._entries: dict[str, ProviderRegistryEntry] = {}
        for entry in entries or ():
            self.register(entry)

    def register(self, entry: ProviderRegistryEntry) -> None:
        self._entries[entry.provider_id] = entry

    def entries(self) -> tuple[ProviderRegistryEntry, ...]:
        return tuple(self._entries[key] for key in sorted(self._entries))

    def entry(self, provider_id: str) -> ProviderRegistryEntry:
        return self._entries[provider_id]

    def validate_contract(self, provider: ProviderContract) -> list[str]:
        return list(provider.validate())


FACTORY_EMBEDDING = "embedding"
FACTORY_RERANKER = "reranker"
FACTORY_LLM = "llm"
FACTORY_OCR = "ocr"
FACTORY_PARSER = "parser"
FACTORY_VECTOR_STORE = "vector_store"
FACTORY_LEXICAL_STORE = "lexical_store"
FACTORY_GRAPH_STORE = "graph_store"
FACTORY_MEMORY_STORE = "memory_store"
FACTORY_WEB_SEARCH = "web_search"
FACTORY_OBJECT_STORAGE = "object_storage"
FACTORY_WORKFLOW = "workflow"
FACTORY_OBSERVABILITY = "observability"

DEFAULT_TENANT_ID = "default"
_STRUCTURED_OUTPUT_CONTEXT: ContextVar[tuple[str, tuple[str, ...]]] = ContextVar(
    "structured_output_context", default=(DEFAULT_TENANT_ID, ())
)
DEFAULT_CONTEXT_ID = "provider-factory"
FAKE_PROVIDER_VERSION = "factory-fake-v1"

CONFIG_FIELD_BY_KIND: dict[str, str] = {
    FACTORY_EMBEDDING: "rag_embed_provider",
    FACTORY_RERANKER: "rag_rerank_provider",
    FACTORY_LLM: "rag_llm_provider",
    FACTORY_OCR: "rag_ocr_provider",
    FACTORY_PARSER: "rag_parser_provider",
    FACTORY_VECTOR_STORE: "rag_vector_store_provider",
    FACTORY_LEXICAL_STORE: "rag_lexical_store_provider",
    FACTORY_GRAPH_STORE: "rag_graph_store_provider",
    FACTORY_MEMORY_STORE: "rag_memory_store_provider",
    FACTORY_WEB_SEARCH: "rag_web_search_provider",
    FACTORY_OBJECT_STORAGE: "rag_object_storage_provider",
    FACTORY_WORKFLOW: "rag_workflow_provider",
    FACTORY_OBSERVABILITY: "rag_observability_provider",
}

DEFAULT_PROVIDER_BY_KIND: dict[str, str] = {
    FACTORY_EMBEDDING: "local_vrag",
    FACTORY_RERANKER: "local_vrag",
    FACTORY_VECTOR_STORE: "postgres",
    FACTORY_LEXICAL_STORE: "postgres",
    FACTORY_GRAPH_STORE: "postgres",
    FACTORY_MEMORY_STORE: "postgres",
    FACTORY_WEB_SEARCH: "disabled",
    FACTORY_OBJECT_STORAGE: "local",
    FACTORY_WORKFLOW: "db",
    FACTORY_OBSERVABILITY: "db_otel",
    FACTORY_LLM: "",
    FACTORY_OCR: "local_vrag",
    FACTORY_PARSER: "document_loader",
}

PROVIDER_STATUS_READY = "ready"
PROVIDER_STATUS_AVAILABLE = "available"
PROVIDER_STATUS_NOT_CONFIGURED = "not_configured"
PROVIDER_STATUS_MISSING_DEPENDENCY = "missing_dependency"
PROVIDER_STATUS_SCAFFOLD_ONLY = "scaffold_only"

PROVIDER_POSTURE_ENTRIES: tuple[ProviderRegistryEntry, ...] = (
    ProviderRegistryEntry(
        provider_id="embedding.local",
        provider_kind=FACTORY_EMBEDDING,
        provider_name="local",
        category=ProviderCategory.OPTIONAL_LOCAL,
        capabilities=("text_embeddings", "image_embeddings"),
        config_field="rag_embed_provider",
        notes="OpenAI-compatible local embedding endpoint; configured via rag_embed_api_base.",
    ),
    ProviderRegistryEntry(
        provider_id="embedding.openai",
        provider_kind=FACTORY_EMBEDDING,
        provider_name="openai",
        category=ProviderCategory.OPTIONAL_EXTERNAL,
        capabilities=("text_embeddings",),
        config_field="rag_embed_provider",
        notes="OpenAI-compatible embeddings via rag_embed_api_base and rag_embed_model.",
    ),
    ProviderRegistryEntry(
        provider_id="embedding.local_vrag",
        provider_kind=FACTORY_EMBEDDING,
        provider_name="local_vrag",
        category=ProviderCategory.OPTIONAL_LOCAL,
        capabilities=("text_embeddings", "image_embeddings"),
        config_field="rag_embed_provider",
        notes="Local Visual RAG embedding endpoint; optional local service.",
    ),
    ProviderRegistryEntry(
        provider_id="embedding.jina",
        provider_kind=FACTORY_EMBEDDING,
        provider_name="jina",
        category=ProviderCategory.OPTIONAL_EXTERNAL,
        capabilities=("text_embeddings", "image_embeddings"),
        config_field="rag_embed_provider",
        env_vars=("JINA_API_KEY",),
        notes="External Jina embedding API; requires explicit API key configuration.",
    ),
    ProviderRegistryEntry(
        provider_id="embedding.ollama",
        provider_kind=FACTORY_EMBEDDING,
        provider_name="ollama",
        category=ProviderCategory.OPTIONAL_LOCAL,
        capabilities=("text_embeddings",),
        config_field="rag_embed_provider",
        notes="Local Ollama embedding endpoint; optional local service configured via rag_ollama_base_url.",
    ),
    ProviderRegistryEntry(
        provider_id="reranker.local",
        provider_kind=FACTORY_RERANKER,
        provider_name="local",
        category=ProviderCategory.OPTIONAL_LOCAL,
        capabilities=("rerank",),
        config_field="rag_rerank_provider",
        notes="OpenAI-compatible local rerank endpoint; configured via rag_rerank_api_base.",
    ),
    ProviderRegistryEntry(
        provider_id="reranker.local_vrag",
        provider_kind=FACTORY_RERANKER,
        provider_name="local_vrag",
        category=ProviderCategory.OPTIONAL_LOCAL,
        capabilities=("rerank",),
        config_field="rag_rerank_provider",
        notes="Local Visual RAG reranker endpoint; optional local service.",
    ),
    ProviderRegistryEntry(
        provider_id="reranker.jina",
        provider_kind=FACTORY_RERANKER,
        provider_name="jina",
        category=ProviderCategory.OPTIONAL_EXTERNAL,
        capabilities=("rerank",),
        config_field="rag_rerank_provider",
        env_vars=("JINA_API_KEY",),
        notes="External Jina reranker API; requires explicit API key configuration.",
    ),
    ProviderRegistryEntry(
        provider_id="ocr.local_vrag",
        provider_kind=FACTORY_OCR,
        provider_name="local_vrag",
        category=ProviderCategory.OPTIONAL_LOCAL,
        capabilities=("ocr", "table_extraction"),
        config_field="rag_ocr_provider",
        notes="Local Visual RAG OCR endpoint; optional local service.",
    ),
    ProviderRegistryEntry(
        provider_id="parser.document_loader",
        provider_kind=FACTORY_PARSER,
        provider_name="document_loader",
        category=ProviderCategory.REQUIRED,
        capabilities=("document_parse",),
        config_field="rag_parser_provider",
        notes="Built-in document loader parser baseline.",
    ),
    ProviderRegistryEntry(
        provider_id="vector_store.postgres",
        provider_kind=FACTORY_VECTOR_STORE,
        provider_name="postgres",
        category=ProviderCategory.REQUIRED,
        capabilities=("vector_search", "pgvector"),
        config_field="rag_vector_store_provider",
        env_vars=("DATABASE_URL",),
        notes="Required durable pgvector store for production deployments.",
    ),
    ProviderRegistryEntry(
        provider_id="lexical_store.postgres",
        provider_kind=FACTORY_LEXICAL_STORE,
        provider_name="postgres",
        category=ProviderCategory.REQUIRED,
        capabilities=("lexical_search",),
        config_field="rag_lexical_store_provider",
        env_vars=("DATABASE_URL",),
        notes="Required PostgreSQL full text search baseline.",
    ),
    ProviderRegistryEntry(
        provider_id="lexical_store.bm25",
        provider_kind=FACTORY_LEXICAL_STORE,
        provider_name="bm25",
        category=ProviderCategory.OPTIONAL_LOCAL,
        capabilities=("lexical_search",),
        config_field="rag_lexical_store_provider",
        package_specs=("rank_bm25",),
        notes="Optional local BM25 backend gated by capability lifecycle.",
    ),
    ProviderRegistryEntry(
        provider_id="graph_store.postgres",
        provider_kind=FACTORY_GRAPH_STORE,
        provider_name="postgres",
        category=ProviderCategory.REQUIRED,
        capabilities=("graph_search", "evidence_links"),
        config_field="rag_graph_store_provider",
        env_vars=("DATABASE_URL",),
        notes="Required SQL graph baseline.",
    ),
    ProviderRegistryEntry(
        provider_id="graph_store.neo4j",
        provider_kind=FACTORY_GRAPH_STORE,
        provider_name="neo4j",
        category=ProviderCategory.SCAFFOLD_ONLY,
        capabilities=("graph_search",),
        config_field="rag_graph_store_provider",
        package_specs=("neo4j",),
        env_vars=("NEO4J_URI", "NEO4J_USERNAME", "NEO4J_PASSWORD"),
        notes="Scaffold-only graph adapter; not enabled by default posture detection.",
    ),
    ProviderRegistryEntry(
        provider_id="graph_store.puppygraph",
        provider_kind=FACTORY_GRAPH_STORE,
        provider_name="puppygraph",
        category=ProviderCategory.OPTIONAL_EXTERNAL,
        capabilities=("graph_search", "federated_graph_query"),
        config_field="rag_graph_store_provider",
        package_specs=("neo4j",),
        env_vars=("PUPPYGRAPH_BOLT_URL",),
        notes="Optional PuppyGraph query adapter; mutations remain through canonical PostgreSQL.",
    ),
    ProviderRegistryEntry(
        provider_id="graph_store.tigergraph",
        provider_kind=FACTORY_GRAPH_STORE,
        provider_name="tigergraph",
        category=ProviderCategory.OPTIONAL_EXTERNAL,
        capabilities=("graph_search",),
        config_field="rag_graph_store_provider",
        env_vars=("TIGERGRAPH_BASE_URL", "TIGERGRAPH_GRAPH_NAME"),
        notes="Optional TigerGraph REST++ adapter with explicit tenant-scoped GSQL queries.",
    ),
    ProviderRegistryEntry(
        provider_id="graph_store.networkx",
        provider_kind=FACTORY_GRAPH_STORE,
        provider_name="networkx",
        category=ProviderCategory.OPTIONAL_LOCAL,
        capabilities=("graph_search", "graph_traversal"),
        config_field="rag_graph_store_provider",
        notes="Optional in-process NetworkX traversal adapter for injected tenant-scoped records.",
    ),
    ProviderRegistryEntry(
        provider_id="vector_store.qdrant",
        provider_kind=FACTORY_VECTOR_STORE,
        provider_name="qdrant",
        category=ProviderCategory.SCAFFOLD_ONLY,
        capabilities=("vector_search",),
        config_field="rag_vector_store_provider",
        package_specs=("qdrant_client",),
        env_vars=("QDRANT_URL",),
        notes="Scaffold-only vector adapter; not enabled by default posture detection.",
    ),
    ProviderRegistryEntry(
        provider_id="vector_store.weaviate",
        provider_kind=FACTORY_VECTOR_STORE,
        provider_name="weaviate",
        category=ProviderCategory.SCAFFOLD_ONLY,
        capabilities=("vector_search",),
        config_field="rag_vector_store_provider",
        package_specs=("weaviate",),
        notes="Scaffold-only vector adapter; not enabled by default posture detection.",
    ),
    ProviderRegistryEntry(
        provider_id="llm.local_vrag",
        provider_kind=FACTORY_LLM,
        provider_name="local_vrag",
        category=ProviderCategory.OPTIONAL_LOCAL,
        capabilities=("chat",),
        config_field="rag_llm_provider",
        notes="Local Visual RAG chat endpoint; optional local service.",
    ),
    ProviderRegistryEntry(
        provider_id="llm.openai",
        provider_kind=FACTORY_LLM,
        provider_name="openai",
        category=ProviderCategory.OPTIONAL_EXTERNAL,
        capabilities=("chat",),
        config_field="rag_llm_provider",
        env_vars=("OPENAI_API_KEY",),
        notes="OpenAI-compatible external chat provider; requires explicit API key configuration.",
    ),
    ProviderRegistryEntry(
        provider_id="llm.ollama",
        provider_kind=FACTORY_LLM,
        provider_name="ollama",
        category=ProviderCategory.OPTIONAL_LOCAL,
        capabilities=("chat", "model_listing"),
        config_field="rag_llm_provider",
        notes="Local Ollama chat endpoint; optional local service configured via rag_ollama_base_url.",
    ),
    ProviderRegistryEntry(
        provider_id="observability.db_otel",
        provider_kind=FACTORY_OBSERVABILITY,
        provider_name="db_otel",
        category=ProviderCategory.REQUIRED,
        capabilities=("redacted_query_trace", "otel_signal"),
        config_field="rag_observability_provider",
        env_vars=("DATABASE_URL",),
        notes="Safe local DB/OTel observability baseline for redacted query traces.",
    ),
    ProviderRegistryEntry(
        provider_id="observability.langfuse",
        provider_kind=FACTORY_OBSERVABILITY,
        provider_name="langfuse",
        category=ProviderCategory.OPTIONAL_EXTERNAL,
        capabilities=("redacted_query_trace", "span", "score", "feedback"),
        config_field="rag_observability_provider",
        env_vars=("LANGFUSE_HOST", "LANGFUSE_PUBLIC_KEY", "LANGFUSE_SECRET_KEY"),
        notes="Optional Langfuse exporter; selected only by explicit configuration or injected tests.",
    ),
    ProviderRegistryEntry(
        provider_id="workflow.temporal",
        provider_kind=FACTORY_WORKFLOW,
        provider_name="temporal",
        category=ProviderCategory.OPTIONAL_EXTERNAL,
        capabilities=("durable_workflows", "workflow_jobs"),
        config_field="rag_workflow_provider",
        package_specs=("temporalio",),
        env_vars=("TEMPORAL_ADDRESS",),
        notes="Optional Temporal workflow adapter; DB workflow jobs remain the safe default baseline.",
    ),
)

PROVIDER_KIND_BY_FACTORY: dict[str, ProviderKind] = {
    FACTORY_EMBEDDING: ProviderKind.EMBEDDING,
    FACTORY_RERANKER: ProviderKind.RERANKER,
    FACTORY_LLM: ProviderKind.LLM,
    FACTORY_OCR: ProviderKind.OCR,
    FACTORY_PARSER: ProviderKind.PARSER,
    FACTORY_VECTOR_STORE: ProviderKind.STORE,
    FACTORY_LEXICAL_STORE: ProviderKind.STORE,
    FACTORY_GRAPH_STORE: ProviderKind.STORE,
    FACTORY_MEMORY_STORE: ProviderKind.STORE,
    FACTORY_WEB_SEARCH: ProviderKind.WEB_SEARCH,
    FACTORY_OBJECT_STORAGE: ProviderKind.STORE,
    FACTORY_WORKFLOW: ProviderKind.STORE,
    FACTORY_OBSERVABILITY: ProviderKind.STORE,
}

NO_NETWORK_VALUES = {"1", "true", "yes", "on"}
SECRET_MARKERS = ("api_key", "apikey", "secret", "token", "bearer", "password")
SECRET_PREFIXES = ("sk-", "jina_")


def resolve_profile_uuid(uuid_or_legacy: str, kind: str, config: RAGConfig) -> dict[str, object]:
    """Resolve a provider profile UUID to its config override values.

    Legacy provider strings (``"jina"``, ``"local"``) return an empty dict so
    the caller uses the raw *config* defaults. Profile UUIDs must have been
    resolved by the tenant-aware server path and materialized into the supplied
    config; unresolved UUIDs fail explicitly instead of falling back to defaults.

    Args:
        uuid_or_legacy: Provider string — a UUID, ``"jina"``, ``"local"``, etc.
        kind: ``"embedding"`` or ``"reranker"``.
        config: Current ``RAGConfig`` carrying materialized profile overrides.

    Returns:
        Dict with normalized override values: ``provider_name``, ``api_key``,
        ``api_base``, ``model``, ``dimensions``, ``task_query``,
        ``task_passage`` and ``top_n`` when present.
    """
    from triple_hybrid_rag.config import is_profile_uuid

    if not is_profile_uuid(uuid_or_legacy):
        return {}

    requested_kind = _normalize_key(kind)
    profile = _profile_override_for_uuid(config, uuid_or_legacy, requested_kind)
    if profile is None:
        raise ProviderConfigurationError(
            provider_kind=requested_kind,
            configured_value=uuid_or_legacy,
            allowed_values=[],
            tenant_id=str(getattr(config, "rag_tenant_id", DEFAULT_TENANT_ID)),
            context_id="provider-profile-resolution",
            reason=(
                "provider profile UUID was selected but no tenant-scoped profile "
                "override was materialized into the runtime config"
            ),
        )

    profile_kind = _profile_kind(profile)
    if profile_kind and profile_kind != requested_kind:
        raise ProviderConfigurationError(
            provider_kind=requested_kind,
            configured_value=uuid_or_legacy,
            allowed_values=[profile_kind],
            tenant_id=str(getattr(config, "rag_tenant_id", DEFAULT_TENANT_ID)),
            context_id="provider-profile-resolution",
            reason=f"provider profile belongs to kind '{profile_kind}', not '{requested_kind}'",
        )

    resolved = _normalize_profile_override(uuid_or_legacy, requested_kind, profile)
    if "provider_name" not in resolved:
        raise ProviderConfigurationError(
            provider_kind=requested_kind,
            configured_value=uuid_or_legacy,
            allowed_values=[],
            tenant_id=str(getattr(config, "rag_tenant_id", DEFAULT_TENANT_ID)),
            context_id="provider-profile-resolution",
            reason="provider profile override is missing provider_name/provider_type",
        )
    return resolved


def _profile_override_for_uuid(
    config: RAGConfig, profile_uuid: str, requested_kind: str
) -> Mapping[str, object] | None:
    profile_sources = (
        getattr(config, "provider_profile_overrides", None),
        getattr(config, "rag_provider_profile_overrides", None),
        getattr(config, "resolved_provider_profiles", None),
    )
    for source in profile_sources:
        profile = _lookup_profile_override(source, profile_uuid, requested_kind)
        if profile is not None:
            return profile
    return None


def _lookup_profile_override(
    source: object, profile_uuid: str, requested_kind: str
) -> Mapping[str, object] | None:
    if not isinstance(source, Mapping):
        return None
    uuid_profile = source.get(profile_uuid)
    if isinstance(uuid_profile, Mapping):
        return cast(Mapping[str, object], uuid_profile)
    kind_profiles = source.get(requested_kind)
    if isinstance(kind_profiles, Mapping):
        kind_profile = kind_profiles.get(profile_uuid)
        if isinstance(kind_profile, Mapping):
            return cast(Mapping[str, object], kind_profile)
    profiles = source.get("profiles")
    if isinstance(profiles, Mapping):
        nested = profiles.get(profile_uuid)
        if isinstance(nested, Mapping):
            return cast(Mapping[str, object], nested)
    return None


def _profile_kind(profile: Mapping[str, object]) -> str:
    raw = profile.get("provider_kind") or profile.get("kind")
    if raw is None:
        return ""
    return _normalize_key(str(raw))


def _normalize_profile_override(
    profile_uuid: str, requested_kind: str, profile: Mapping[str, object]
) -> dict[str, object]:
    provider_name = (
        profile.get("provider_name")
        or profile.get("provider_type")
        or profile.get("provider")
        or profile.get("name")
    )
    resolved: dict[str, object] = {
        "profile_id": profile_uuid,
        "provider_kind": requested_kind,
    }
    if provider_name is not None and str(provider_name).strip():
        resolved["provider_name"] = _normalize_key(str(provider_name))
    for output_key, input_keys in {
        "provider_type": ("provider_type", "type"),
        "api_key": ("api_key", "token"),
        "api_base": ("api_base", "base_url", "url", "endpoint"),
        "model": ("model", "model_name"),
        "dimensions": ("dimensions", "dimension", "embedding_dimensions"),
        "task_query": ("task_query", "query_task"),
        "task_passage": ("task_passage", "passage_task"),
        "top_n": ("top_n", "rerank_top_n"),
    }.items():
        value = _first_present(profile, input_keys)
        if value is not None:
            resolved[output_key] = value
    return resolved


def _first_present(profile: Mapping[str, object], keys: Sequence[str]) -> object | None:
    for key in keys:
        value = profile.get(key)
        if value is not None:
            return value
    return None


def config_with_profile_overrides(
    config: RAGConfig, kind: str, resolved_profile: Mapping[str, object]
) -> RAGConfig:
    """Return a config copy where a resolved profile selects its concrete provider.

    Profile lookup is intentionally separate from database access: the
    tenant-authorized server path materializes profile fields first, then this
    helper adapts existing provider constructors without mutating global config.
    """

    provider_name = str(resolved_profile.get("provider_name") or "").strip()
    if not provider_name:
        return config
    provider_name = _normalize_key(provider_name)
    normalized_kind = _normalize_key(kind)
    updates: dict[str, object] = {}
    provider_field = CONFIG_FIELD_BY_KIND.get(normalized_kind)
    if provider_field:
        updates[provider_field] = provider_name

    api_key = resolved_profile.get("api_key")
    api_base = resolved_profile.get("api_base")
    model = resolved_profile.get("model")
    dimensions = resolved_profile.get("dimensions")
    task_query = resolved_profile.get("task_query")
    task_passage = resolved_profile.get("task_passage")
    top_n = resolved_profile.get("top_n")

    if provider_name == "jina":
        if api_key is not None:
            updates["jina_api_key"] = api_key
        if api_base is not None:
            updates["jina_api_base"] = api_base
        if normalized_kind == FACTORY_EMBEDDING:
            if model is not None:
                updates["jina_embed_model"] = model
            if dimensions is not None:
                updates["jina_embed_dimensions"] = dimensions
            if task_query is not None:
                updates["jina_embed_task_query"] = task_query
            if task_passage is not None:
                updates["jina_embed_task_passage"] = task_passage
        elif normalized_kind == FACTORY_RERANKER:
            if model is not None:
                updates["jina_rerank_model"] = model
            if top_n is not None:
                updates["jina_rerank_top_n"] = top_n
    elif provider_name in {"openai", "openai_compatible", "openai-compatible"}:
        if normalized_kind == FACTORY_LLM:
            if api_key is not None:
                updates["openai_api_key"] = api_key
            if api_base is not None:
                updates["openai_base_url"] = api_base
            if model is not None:
                updates["openai_model"] = model
        elif normalized_kind == FACTORY_EMBEDDING:
            if api_key is not None:
                updates["rag_embed_api_key"] = api_key
            if api_base is not None:
                updates["rag_embed_api_base"] = api_base
            if model is not None:
                updates["rag_embed_model"] = model
            if dimensions is not None:
                updates["rag_embed_dim_store"] = dimensions
    elif provider_name == "local_vrag":
        if normalized_kind == FACTORY_EMBEDDING:
            if api_base is not None:
                updates["rag_embed_api_base"] = api_base
            if model is not None:
                updates["rag_embed_model"] = model
            if dimensions is not None:
                updates["rag_embed_dim_store"] = dimensions
        elif normalized_kind == FACTORY_RERANKER:
            if api_base is not None:
                updates["rag_rerank_api_base"] = api_base
            if model is not None:
                updates["rag_rerank_model"] = model
        elif normalized_kind == FACTORY_OCR:
            if api_base is not None:
                updates["rag_ocr_api_base"] = api_base
            if model is not None:
                updates["rag_ocr_model"] = model
        elif normalized_kind == FACTORY_LLM:
            if api_base is not None:
                updates["openai_base_url"] = api_base
            if model is not None:
                updates["local_vrag_llm_model"] = model
    elif provider_name == "local":
        if normalized_kind == FACTORY_EMBEDDING:
            if api_base is not None:
                updates["rag_embed_api_base"] = api_base
            if model is not None:
                updates["rag_embed_model"] = model
            if dimensions is not None:
                updates["rag_embed_dim_store"] = dimensions
        elif normalized_kind == FACTORY_RERANKER:
            if api_base is not None:
                updates["rag_rerank_api_base"] = api_base
            if model is not None:
                updates["rag_rerank_model"] = model
            if top_n is not None:
                updates["rag_rerank_top_n"] = top_n
    elif provider_name == "ollama":
        if api_base is not None:
            updates["rag_ollama_base_url"] = api_base
        if model is not None:
            if normalized_kind == FACTORY_EMBEDDING:
                updates["rag_ollama_embed_model"] = model
            elif normalized_kind == FACTORY_LLM:
                updates["rag_ollama_model"] = model
            else:
                updates["rag_ollama_model"] = model

    return config.model_copy(update=updates) if updates else config


def _profile_llm_factory_name(provider_type: str, provider_name: str) -> str:
    """Map profile metadata to a registered LLM factory name."""

    for candidate in (provider_name, provider_type):
        normalized = _normalize_key(candidate)
        if normalized in {"openai", "local_vrag", "ollama", "anthropic", "fake"}:
            return normalized
        if normalized in {"openai_compatible", "openai-compatible"}:
            return "openai"
    return _normalize_key(provider_name or provider_type)


def _llm_profile_config(
    config: RAGConfig,
    *,
    provider_type: str,
    provider_name: str,
    base_url: str,
    model: str,
    api_key: str | None,
    profile_config: Mapping[str, Any] | None = None,
) -> RAGConfig:
    """Materialize explicit LLM profile fields into a config copy."""

    resolved_profile: dict[str, object] = dict(profile_config or {})
    resolved_profile.update(
        {
            "provider_kind": FACTORY_LLM,
            "provider_name": _profile_llm_factory_name(provider_type, provider_name),
        }
    )
    if base_url:
        resolved_profile["api_base"] = base_url
        resolved_profile["base_url"] = base_url
    if model:
        resolved_profile["model"] = model
    if api_key is not None:
        resolved_profile["api_key"] = api_key

    settings = config_with_profile_overrides(config, FACTORY_LLM, resolved_profile)
    if resolved_profile["provider_name"] == "anthropic":
        updates: dict[str, object] = {}
        if base_url:
            updates["openai_base_url"] = base_url
        if model:
            updates["openai_model"] = model
        if api_key is not None:
            updates["openai_api_key"] = api_key
        if updates:
            settings = settings.model_copy(update=updates)
    return settings


@dataclass(frozen=True)
class ProviderFactoryContext:
    """Context passed to concrete provider constructors."""

    provider_kind: str
    provider_name: str
    config: RAGConfig
    tenant_id: str = DEFAULT_TENANT_ID
    context_id: str = DEFAULT_CONTEXT_ID
    no_network: bool = False
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ProviderFactorySpec:
    """Registered provider constructor and advertised capabilities."""

    provider_kind: str
    provider_name: str
    capabilities: ProviderCapabilities
    factory: FactoryCallback


class ProviderConfigurationError(ValueError):
    """Actionable provider selection failure with safe diagnostic details."""

    def __init__(
        self,
        *,
        provider_kind: str,
        configured_value: str,
        allowed_values: Sequence[str],
        tenant_id: str,
        context_id: str,
        reason: str,
    ) -> None:
        self.provider_kind: str = provider_kind
        self.configured_value: str = configured_value
        self.allowed_values: tuple[str, ...] = tuple(sorted(allowed_values))
        self.tenant_id: str = tenant_id
        self.context_id: str = context_id
        self.reason: str = reason
        safe_value = _redact_config_value(configured_value)
        allowed = ", ".join(self.allowed_values) or "<none>"
        message = (
            f"Unsupported provider configuration for kind '{provider_kind}': "
            f"configured value '{safe_value}' is not available. "
            f"Allowed values: {allowed}. Tenant: '{tenant_id}'. "
            f"Context: '{context_id}'. Reason: {reason}."
        )
        super().__init__(message)


class LegacyEmbeddingProviderAdapter:
    """Contract adapter around existing vector-returning embedders."""

    def __init__(
        self, provider: _LegacyEmbeddingClient, capabilities: ProviderCapabilities
    ) -> None:
        self._provider: _LegacyEmbeddingClient = provider
        self.capabilities: ProviderCapabilities = capabilities

    async def embed(self, texts: Sequence[str], *, tenant_id: str) -> list[EmbeddingArtifact]:
        vectors = await self._provider.embed_texts(list(texts))
        created_at = datetime.utcnow()
        artifacts = []
        for index, vector in enumerate(vectors):
            vector_list: list[float] = []
            for value in vector:
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ValueError("embedding vectors must contain finite numeric values")
                numeric = float(value)
                if not isfinite(numeric):
                    raise ValueError("embedding vectors must contain finite numeric values")
                vector_list.append(numeric)
            content_hash = _hash_text(tenant_id, index, texts[index])
            owner_id = f"chunk-{content_hash[:12]}"
            artifacts.append(
                EmbeddingArtifact(
                    embedding_id=f"embedding-{content_hash[:12]}",
                    owner_type=ArtifactKind.CHUNK,
                    owner_id=owner_id,
                    tenant_id=tenant_id,
                    model_id=str(getattr(self._provider, "model", self.capabilities.provider_name)),
                    dimensions=len(vector_list),
                    normalized=True,
                    provider=self.capabilities.provider_name,
                    version=self.capabilities.version,
                    created_at=created_at,
                    chunk_id=owner_id,
                    vector=vector_list,
                    metadata={"index": index, "content_hash": content_hash},
                )
            )
        return artifacts

    async def close(self) -> None:
        close = getattr(self._provider, "close", None)
        if close is not None:
            await close()


class LegacyRerankProviderAdapter:
    """Capability-bearing adapter around existing reranker clients."""

    def __init__(self, provider: _LegacyRerankClient, capabilities: ProviderCapabilities) -> None:
        self._provider: _LegacyRerankClient = provider
        self.capabilities: ProviderCapabilities = capabilities

    async def rerank(self, query: str, documents: Sequence[str]) -> list[float]:
        return [float(score) for score in await self._provider.rerank(query, list(documents))]

    async def close(self) -> None:
        close = getattr(self._provider, "close", None)
        if close is not None:
            await close()


class OpenAICompatibleLLMProvider:
    """OpenAI-compatible chat provider for configured local or external endpoints."""

    def __init__(
        self,
        config: RAGConfig,
        capabilities: ProviderCapabilities,
        *,
        base_url: str | None = None,
        model: str | None = None,
        api_key: str | None = None,
    ) -> None:
        self.config: RAGConfig = config
        self.capabilities: ProviderCapabilities = capabilities
        self.base_url: str = normalize_local_llm_api_base(base_url or config.openai_base_url)
        self.model: str = model or config.openai_model
        self.api_key: str = api_key if api_key is not None else config.openai_api_key
        self.temperature: float | None = None
        self.send_metadata: bool = True
        self.reasoning_format: str | None = None

    async def generate(self, prompt: str, *, tenant_id: str, context: Sequence[str] = ()) -> str:
        payload = await self._chat_completion_payload(
            prompt,
            tenant_id=tenant_id,
            context=context,
            max_output_tokens=None,
        )
        text = _openai_compatible_content(payload)
        if self.reasoning_format == "qwen3":
            text = _strip_reasoning_envelope(text)
        return text

    async def stream_generate(
        self,
        prompt: str | None = None,
        *,
        query: str | None = None,
        tenant_id: str,
        context: Sequence[str] = (),
        max_output_tokens: int | None = None,
    ) -> AsyncIterator[str]:
        """Return a text-delta stream from an OpenAI-compatible chat endpoint.

        ``prompt`` is the library-first positional name. ``query`` is accepted
        for dashboard SSE callers that already use ``stream_generate(query=...)``.
        The provider keeps the same base URL, model, timeout, TLS and tenant
        metadata behavior as non-streaming chat completions.
        """

        if prompt is None:
            prompt = query
        elif query is not None and query != prompt:
            raise ValueError("prompt and query must match when both are provided")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("prompt or query is required for streaming generation")
        if max_output_tokens is not None and (
            type(max_output_tokens) is not int or max_output_tokens <= 0
        ):
            raise ValueError("max_output_tokens must be a positive integer")
        if not isinstance(tenant_id, str) or not tenant_id.strip():
            raise ValueError("tenant_id is required for streaming generation")

        messages = []
        if context:
            messages.append({"role": "system", "content": "\n\n".join(context)})
        messages.append({"role": "user", "content": prompt})
        headers = {"Accept": "text/event-stream"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        request_json: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "stream": True,
        }
        if self.send_metadata:
            request_json["metadata"] = {"tenant_id": tenant_id}
        if max_output_tokens is not None:
            request_json["max_tokens"] = max_output_tokens
        stream = self._stream_chat_completion(headers=headers, request_json=request_json)
        if self.reasoning_format == "qwen3":
            return self._stream_without_reasoning_envelope(stream)
        return stream

    async def _stream_without_reasoning_envelope(
        self, stream: AsyncIterator[str]
    ) -> AsyncIterator[str]:
        """Yield streamed deltas without a leading ``<think>...</think>`` block.

        Providers that expose an explicit reasoning envelope must not leak that
        reasoning into answer streaming. Deltas are buffered only while the
        opening envelope is undecided; an envelope that never closes is dropped
        so callers fail closed instead of streaming raw reasoning.
        """

        buffered = ""
        deciding = True
        async for delta in stream:
            if not deciding:
                yield delta
                continue
            buffered += delta
            stripped = buffered.lstrip()
            if stripped.startswith("<think>"):
                _, separator, answer = stripped.partition("</think>")
                if not separator:
                    continue
                deciding = False
                buffered = answer.lstrip("\n")
                if buffered:
                    yield buffered
                    buffered = ""
                continue
            deciding = False
            if buffered:
                yield buffered
                buffered = ""
        if deciding and buffered and not buffered.lstrip().startswith("<think>"):
            yield buffered

    async def _stream_chat_completion(
        self, *, headers: Mapping[str, str], request_json: Mapping[str, Any]
    ) -> AsyncIterator[str]:
        import httpx

        saw_terminal_marker = False
        async with httpx.AsyncClient(
            timeout=self.config.rag_runtime_provider_timeout_ms / 1000,
            verify=should_verify_tls_for_url(self.base_url),
        ) as client:
            async with client.stream(
                "POST",
                f"{self.base_url.rstrip('/')}/chat/completions",
                headers=headers,
                json=request_json,
            ) as response:
                response.raise_for_status()
                async for line in response.aiter_lines():
                    chunk = _openai_compatible_stream_delta(line)
                    if chunk is _OPENAI_STREAM_DONE:
                        saw_terminal_marker = True
                        break
                    if isinstance(chunk, str) and chunk:
                        yield chunk
        if not saw_terminal_marker:
            raise ValueError("OpenAI-compatible stream ended before terminal marker")

    async def generate_with_usage(
        self,
        prompt: str,
        *,
        tenant_id: str,
        context: Sequence[str] = (),
        max_output_tokens: int,
        json_schema: Mapping[str, Any] | None = None,
    ) -> LLMGenerationResult:
        payload = await self._chat_completion_payload(
            prompt,
            tenant_id=tenant_id,
            context=context,
            max_output_tokens=max_output_tokens,
            json_schema=json_schema,
        )
        text = _openai_compatible_content(payload)
        usage = _openai_compatible_usage(
            payload, model=self.model, provider=self.capabilities.provider_name
        )
        return LLMGenerationResult(text=text, usage=usage, raw_usage=_raw_usage(payload))

    async def _chat_completion_payload(
        self,
        prompt: str,
        *,
        tenant_id: str,
        context: Sequence[str],
        max_output_tokens: int | None,
        json_schema: Mapping[str, Any] | None = None,
        structured_output_retry: int | None = None,
    ) -> Mapping[str, Any]:
        import httpx

        if max_output_tokens is not None and (
            type(max_output_tokens) is not int or max_output_tokens <= 0
        ):
            raise ValueError("max_output_tokens must be a positive integer")
        messages = []
        if context:
            messages.append({"role": "system", "content": "\n\n".join(context)})
        messages.append({"role": "user", "content": prompt})
        headers = {"Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        metadata: dict[str, Any] = {"tenant_id": tenant_id}
        if structured_output_retry is not None:
            metadata["structured_output_retry"] = structured_output_retry
        request_json: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
        }
        if self.send_metadata:
            request_json["metadata"] = metadata
        if max_output_tokens is not None:
            request_json["max_tokens"] = max_output_tokens
        if json_schema is not None:
            structured_output = _load_structured_output_module()
            request_json["response_format"] = structured_output.openai_json_schema_response_format(
                json_schema
            )
        if self.temperature is not None:
            request_json["temperature"] = self.temperature
        async with httpx.AsyncClient(
            timeout=self.config.rag_runtime_provider_timeout_ms / 1000,
            verify=should_verify_tls_for_url(self.base_url),
        ) as client:
            response = await client.post(
                f"{self.base_url.rstrip('/')}/chat/completions",
                headers=headers,
                json=request_json,
            )
            response.raise_for_status()
        payload = response.json()
        if not isinstance(payload, Mapping):
            raise ValueError("OpenAI-compatible chat response must be an object")
        return payload

    async def generate_structured[ResponseModelT: BaseModel](
        self,
        prompt: str,
        response_model: type[ResponseModelT],
        max_retries: int = 3,
        *,
        tenant_id: str = DEFAULT_TENANT_ID,
        context: Sequence[str] = (),
    ) -> ResponseModelT:
        """Generate a validated Pydantic model through the structured-output mixin.

        Args:
            prompt: User prompt to send to the OpenAI-compatible chat endpoint.
            response_model: Pydantic model class used for response validation.
            max_retries: Maximum structured-output validation attempts.
            tenant_id: Tenant identifier included in provider metadata.
            context: Optional system-context messages preserved from ``generate``.

        Returns:
            A validated Pydantic model instance.
        """

        token = _STRUCTURED_OUTPUT_CONTEXT.set((tenant_id, tuple(context)))
        try:
            structured_output = _load_structured_output_module()
            structured_mixin = structured_output.StructuredOutputMixin
            result = await structured_mixin.generate_structured(
                self,
                prompt,
                response_model,
                max_retries=max_retries,
            )
            return cast(ResponseModelT, result)
        finally:
            _STRUCTURED_OUTPUT_CONTEXT.reset(token)

    async def generate_partial[ResponseModelT: BaseModel](
        self,
        prompt: str,
        response_model: type[ResponseModelT],
        *,
        tenant_id: str = DEFAULT_TENANT_ID,
        context: Sequence[str] = (),
    ) -> AsyncIterator[ResponseModelT]:
        """Stream validated partial structured objects from this provider."""

        token = _STRUCTURED_OUTPUT_CONTEXT.set((tenant_id, tuple(context)))
        try:
            structured_output = _load_structured_output_module()
            structured_mixin = structured_output.StructuredOutputMixin
            async for item in structured_mixin.generate_partial(self, prompt, response_model):
                yield item
        finally:
            _STRUCTURED_OUTPUT_CONTEXT.reset(token)

    async def _try_generate_with_instructor[ResponseModelT: BaseModel](
        self,
        prompt: str,
        response_model: type[ResponseModelT],
    ) -> ResponseModelT | None:
        del prompt, response_model
        return None

    async def _call_structured_output_llm(
        self,
        prompt: str,
        *,
        response_model: type[BaseModel],
        attempt: int,
        previous_error: str | None,
    ) -> str:
        del previous_error
        tenant_id, context = _STRUCTURED_OUTPUT_CONTEXT.get()
        structured_output = _load_structured_output_module()
        response_format = structured_output.openai_json_schema_response_format(
            response_model.model_json_schema(), name=response_model.__name__
        )
        return await self._generate_json_mode(
            prompt, str(tenant_id), tuple(context), attempt, response_format=response_format
        )

    async def _stream_structured_output_llm(
        self,
        prompt: str,
        *,
        response_model: type[BaseModel],
    ) -> AsyncIterator[str]:
        content = await self._call_structured_output_llm(
            prompt,
            response_model=response_model,
            attempt=1,
            previous_error=None,
        )
        yield content

    async def _generate_json_mode(
        self,
        prompt: str,
        tenant_id: str,
        context: Sequence[str],
        attempt: int,
        *,
        response_format: Mapping[str, Any],
    ) -> str:
        payload = await self._chat_completion_payload(
            prompt,
            tenant_id=tenant_id,
            context=context,
            max_output_tokens=None,
            json_schema=response_format["json_schema"]["schema"],
            structured_output_retry=attempt,
        )
        return _openai_compatible_content(payload)

    async def generate_json_schema(
        self,
        prompt: str,
        schema: Mapping[str, Any],
        *,
        tenant_id: str,
        context: Sequence[str] = (),
        max_output_tokens: int | None = None,
    ) -> Mapping[str, Any]:
        structured_output = _load_structured_output_module()
        normalized_schema = structured_output.validate_json_schema(schema)
        if self.reasoning_format == "qwen3":
            prompt = f"{prompt}\n/no_think"
        payload = await self._chat_completion_payload(
            prompt,
            tenant_id=tenant_id,
            context=context,
            max_output_tokens=max_output_tokens,
            json_schema=normalized_schema,
        )
        text = _openai_compatible_content(payload)
        if self.reasoning_format == "qwen3" and text.lstrip().startswith("<think>"):
            reasoning, separator, answer = text.lstrip().partition("</think>")
            if not separator or "<think>" in reasoning.removeprefix("<think>"):
                raise ValueError("Incomplete Qwen reasoning envelope in structured response")
            text = answer.strip()
        return cast(
            Mapping[str, Any],
            structured_output.validate_json_schema_output(text, normalized_schema),
        )

    async def close(self) -> None:
        return None


_OPENAI_STREAM_DONE = object()


def _openai_compatible_stream_delta(line: str) -> str | object | None:
    stripped = line.strip()
    if not stripped or stripped.startswith(":"):
        return None
    if not stripped.startswith("data:"):
        return None
    data = stripped.removeprefix("data:").strip()
    if data == "[DONE]":
        return _OPENAI_STREAM_DONE
    try:
        payload = json.loads(data)
    except json.JSONDecodeError as exc:
        raise ValueError("malformed OpenAI-compatible stream chunk") from exc
    if not isinstance(payload, Mapping):
        raise ValueError("OpenAI-compatible stream chunk must be an object")
    error = payload.get("error")
    if error is not None:
        raise ValueError("OpenAI-compatible stream reported a provider error")
    choices = payload.get("choices")
    if choices == []:
        return None
    if not isinstance(choices, Sequence) or isinstance(choices, (str, bytes)):
        raise ValueError("OpenAI-compatible stream choices must be an array")
    first = choices[0] if choices else None
    if not isinstance(first, Mapping):
        raise ValueError("OpenAI-compatible stream choice must be an object")
    delta = first.get("delta", {})
    if not isinstance(delta, Mapping):
        raise ValueError("OpenAI-compatible stream delta must be an object")
    content = delta.get("content")
    if content is None or content == "":
        return None
    if not isinstance(content, str):
        raise ValueError("OpenAI-compatible stream content must be a string")
    return content


def _strip_reasoning_envelope(text: str) -> str:
    """Drop a leading ``<think>...</think>`` reasoning block from provider text."""

    stripped = text.lstrip()
    if not stripped.startswith("<think>"):
        return text
    _, separator, answer = stripped.partition("</think>")
    if not separator:
        return text
    return answer.strip() or text


def _openai_compatible_content(payload: Mapping[str, Any]) -> str:
    choices = payload.get("choices") or []
    if not choices:
        return ""
    first = choices[0]
    if not isinstance(first, Mapping):
        raise ValueError("OpenAI-compatible choice must be an object")
    message = first.get("message") or {}
    if not isinstance(message, Mapping):
        raise ValueError("OpenAI-compatible message must be an object")
    content = message.get("content") or first.get("text") or ""
    if not isinstance(content, str):
        raise ValueError("OpenAI-compatible response content must be a string")
    return content


def _openai_compatible_usage(
    payload: Mapping[str, Any], *, model: str, provider: str
) -> LLMGenerationUsage:
    usage = payload.get("usage")
    if not isinstance(usage, Mapping):
        raise ValueError("OpenAI-compatible chat response must include usage")
    return LLMGenerationUsage(
        prompt_tokens=_usage_int(usage, "prompt_tokens"),
        completion_tokens=_usage_int(usage, "completion_tokens"),
        total_tokens=_usage_int(usage, "total_tokens"),
        model=str(payload.get("model") or model),
        provider=provider,
    )


def _usage_int(usage: Mapping[str, Any], key: str) -> int:
    value = usage.get(key)
    if type(value) is not int or value < 0:
        raise ValueError(f"provider usage.{key} must be a nonnegative integer")
    return value


def _raw_usage(payload: Mapping[str, Any]) -> Mapping[str, object] | None:
    usage = payload.get("usage")
    return usage if isinstance(usage, Mapping) else None


class AnthropicLLMProvider:
    """Native Anthropic Messages API provider for profile-based LLM synthesis."""

    def __init__(
        self,
        config: RAGConfig,
        capabilities: ProviderCapabilities,
        *,
        base_url: str,
        model: str,
        api_key: str,
    ) -> None:
        self.config: RAGConfig = config
        self.capabilities: ProviderCapabilities = capabilities
        self.base_url: str = base_url
        self.model: str = model
        self.api_key: str = api_key

    async def generate(self, prompt: str, *, tenant_id: str, context: Sequence[str] = ()) -> str:
        import httpx

        system = "\n\n".join(context)
        headers = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "anthropic-version": "2023-06-01",
            "x-api-key": self.api_key,
        }
        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": 1024,
            "messages": [{"role": "user", "content": prompt}],
            "metadata": {"user_id": tenant_id},
        }
        if system:
            payload["system"] = system
        async with httpx.AsyncClient(
            timeout=self.config.rag_runtime_provider_timeout_ms / 1000,
            verify=should_verify_tls_for_url(self.base_url),
        ) as client:
            response = await client.post(
                f"{self.base_url.rstrip('/')}/messages",
                headers=headers,
                json=payload,
            )
            response.raise_for_status()
        response_payload = response.json()
        blocks = response_payload.get("content") or []
        text_parts = [str(block.get("text") or "") for block in blocks if isinstance(block, dict)]
        return "".join(text_parts)

    async def close(self) -> None:
        return None


class LocalVraGOCRProvider:
    """OCR provider backed by the configured Local Visual RAG server."""

    def __init__(self, config: RAGConfig, capabilities: ProviderCapabilities) -> None:
        from triple_hybrid_rag.ingestion.ocr import create_ocr_backend

        self._processor = create_ocr_backend(config.rag_ocr_backend, config=config)
        self.capabilities = capabilities

    async def ocr_image(
        self, image: bytes, *, tenant_id: str, document_id: str = "doc-local-vrag"
    ) -> PageArtifact:
        result = await self._processor.extract(image)
        if result.error:
            raise RuntimeError("local_vrag_ocr_failed")
        image_hash = _hash_text(tenant_id, document_id, image.hex())[:12]
        return PageArtifact(
            artifact_id=f"page-{image_hash}",
            tenant_id=tenant_id,
            document_id=document_id,
            page_number=1,
            parser="document_loader",
            ocr_engine=self.capabilities.provider_name,
            layout_json={"blocks": [{"id": "ocr-text", "text": result.text}]},
            ocr_confidence=float(result.confidence),
            text_ref=f"ocr://local_vrag/{image_hash}",
            created_at=datetime.utcnow(),
            metadata={
                **dict(result.metadata or {}),
                "tables": result.tables,
                "mode_used": result.mode_used,
            },
        )

    async def close(self) -> None:
        return None


class DocumentLoaderParserProvider:
    """Parser provider using the repository's DocumentLoader implementation."""

    def __init__(self, capabilities: ProviderCapabilities) -> None:
        self.capabilities = capabilities

    async def parse_document(
        self,
        content: bytes,
        *,
        tenant_id: str,
        source_uri: str = "memory://document",
    ) -> tuple[DocumentReceipt, list[PageArtifact]]:
        from triple_hybrid_rag.ingestion.loaders import DocumentLoader

        suffix = Path(source_uri).suffix or ".txt"
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as temp_file:
            temp_file.write(content)
            temp_file.flush()
            loaded = DocumentLoader().load(temp_file.name)
        content_hash = loaded.file_hash or _hash_text(content.hex())
        document_id = f"doc-{content_hash[:12]}"
        status = "parse_error" if loaded.error else "parsed"
        receipt = DocumentReceipt(
            document_id=document_id,
            tenant_id=tenant_id,
            source_uri=source_uri,
            checksum=f"sha256:{content_hash}",
            mime_type=str(
                loaded.metadata.get("mime_type")
                or mimetypes.guess_type(source_uri)[0]
                or "application/octet-stream"
            ),
            language=str(loaded.metadata.get("language") or ""),
            version="1",
            status=status,
            access_policy_id="tenant-default",
            created_at=datetime.utcnow(),
            metadata={
                "file_type": loaded.file_type.value,
                "error": loaded.error,
                "parser_status": status,
            },
        )
        pages = []
        for page in loaded.pages:
            has_text = bool(page.text.strip())
            artifact_state = "parsed" if has_text else "image_only"
            pages.append(
                PageArtifact(
                    artifact_id=f"page-{content_hash[:12]}-{page.page_number}",
                    tenant_id=tenant_id,
                    document_id=document_id,
                    page_number=page.page_number,
                    parser=self.capabilities.provider_name,
                    ocr_engine="not_required" if has_text else "unavailable",
                    layout_json={
                        "tables": page.tables,
                        "has_images": page.has_images,
                        "artifact_state": artifact_state,
                        "searchable": has_text,
                    },
                    text_ref=f"document_loader://{document_id}/{page.page_number}"
                    if has_text
                    else None,
                    image_ref=f"document_loader://{document_id}/{page.page_number}/image"
                    if page.image_data
                    else None,
                    created_at=datetime.utcnow(),
                    metadata={
                        "text": page.text if has_text else "",
                        "is_scanned": page.is_scanned,
                        "artifact_state": artifact_state,
                        "searchable": has_text,
                    },
                )
            )
        return receipt, pages

    async def close(self) -> None:
        return None


def _tenant_scoped_observability_pool(pool: Any, tenant_id: str) -> Any:
    from triple_hybrid_rag.tenant import TenantScopedPool

    if isinstance(pool, TenantScopedPool):
        return pool.for_tenant(tenant_id)
    return TenantScopedPool(pool, tenant_id)


async def _existing_query_trace_id(conn: Any, *, tenant_id: str, trace_id: str) -> Any | None:
    if not hasattr(conn, "fetchval"):
        return None
    trace_key = f"{tenant_id}:{trace_id}"
    await conn.fetchval("SELECT pg_advisory_xact_lock(hashtext($1))", trace_key)
    return await conn.fetchval(
        """
        SELECT id
        FROM rag_query_traces
        WHERE tenant_id = $1 AND trace_id = $2
        ORDER BY created_at DESC, id DESC
        LIMIT 1
        """,
        tenant_id,
        trace_id,
    )


class DBOTelObservabilityProvider:
    """Redacted query-trace sink backed by Postgres with OTel-compatible metadata."""

    def __init__(self, pool: Any, capabilities: ProviderCapabilities) -> None:
        self.pool = pool
        self.capabilities = capabilities

    async def record_query_trace(self, trace: QueryTrace) -> None:
        from triple_hybrid_rag.observability import (
            RedactedObservabilityService,
            query_trace_to_dict,
        )

        redacted = RedactedObservabilityService().redact_query_trace(trace)
        payload = query_trace_to_dict(redacted)
        metadata = dict(payload.get("metadata") or {})
        metadata.setdefault("observability_provider", self.capabilities.provider_name)
        results_payload = {
            "steps": payload.get("steps", []),
            "citations": payload.get("citations", []),
            "created_at": payload.get("created_at"),
        }
        trace_pool = _tenant_scoped_observability_pool(self.pool, redacted.tenant_id)
        async with trace_pool.acquire() as conn:
            existing_id = await _existing_query_trace_id(
                conn, tenant_id=redacted.tenant_id, trace_id=redacted.trace_id
            )
            if existing_id is not None:
                await conn.execute(
                    """
                    UPDATE rag_query_traces
                    SET query_text = $2,
                        results_json = $3::jsonb,
                        provider_metadata = $4::jsonb
                    WHERE id = $1
                    """,
                    existing_id,
                    redacted.query,
                    json.dumps(results_payload),
                    json.dumps(metadata),
                )
                return
            await conn.execute(
                """
                INSERT INTO rag_query_traces (
                    trace_id, tenant_id, query_text, results_json, provider_metadata
                )
                VALUES ($1, $2, $3, $4::jsonb, $5::jsonb)
                """,
                redacted.trace_id,
                redacted.tenant_id,
                redacted.query,
                json.dumps(results_payload),
                json.dumps(metadata),
            )

    async def record_metric(
        self, name: str, value: float, *, labels: Mapping[str, str] | None = None
    ) -> None:
        del name, value, labels
        return None

    def span(self, name: str, *, provider: str = "db_otel") -> QueryTraceStep:
        return QueryTraceStep(
            step_id=f"span-{_hash_text(name, provider)[:8]}",
            name=name,
            status=TraceStepStatus.COMPLETED,
            provider=provider,
            duration_ms=0.0,
        )

    async def close(self) -> None:
        return None


class LangfuseObservabilityProvider:
    """Optional Langfuse exporter with local DB/OTel fallback and redaction."""

    def __init__(
        self,
        *,
        host: str,
        public_key: str,
        secret_key: str,
        capabilities: ProviderCapabilities,
        local_sink: DBOTelObservabilityProvider | None = None,
        client: Any | None = None,
        client_factory: Callable[..., Any] | None = None,
        timeout: float = 5.0,
        batch_size: int = 50,
        flush_at: int = 10,
        flush_interval: float = 1.0,
        require_delivery_confirmation: bool = False,
        delivery_verifier: Callable[[], bool] | None = None,
    ) -> None:
        self.host = host.rstrip("/")
        self.public_key = public_key
        self.secret_key = secret_key
        self.capabilities = capabilities
        self.local_sink = local_sink
        self._client = client
        self._client_factory = client_factory
        self.timeout = timeout
        self.batch_size = batch_size
        self.flush_at = flush_at
        self.flush_interval = flush_interval
        self.require_delivery_confirmation = require_delivery_confirmation
        self._delivery_verifier = delivery_verifier
        self.exported_payloads: list[dict[str, Any]] = []
        self.export_errors: list[str] = []

    @property
    def configured(self) -> bool:
        return bool(self.host and self.public_key and self.secret_key)

    async def record_query_trace(self, trace: QueryTrace) -> bool:
        from triple_hybrid_rag.observability import (
            RedactedObservabilityService,
            query_trace_to_dict,
        )

        redacted = RedactedObservabilityService().redact_query_trace(trace)
        if self.local_sink is not None:
            await self.local_sink.record_query_trace(redacted)
        payload = query_trace_to_dict(redacted)
        return await self._export_payload("trace", payload)

    async def record_trace_payload(self, payload: Mapping[str, Any]) -> bool:
        from triple_hybrid_rag.observability import redact_payload

        return await self._export_payload("trace", redact_payload(dict(payload)))

    async def record_span(self, span: Any) -> bool:
        from triple_hybrid_rag.observability import redact_payload

        if hasattr(span, "to_dict"):
            payload = span.to_dict()
        else:
            payload = dict(span)
        return await self._export_payload("span", redact_payload(payload))

    async def record_metric(
        self, name: str, value: float, *, labels: Mapping[str, str] | None = None
    ) -> bool:
        return await self.record_score(
            name=name, value=value, trace_id=None, metadata=dict(labels or {})
        )

    async def record_score(
        self,
        *,
        name: str,
        value: float,
        trace_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> bool:
        from triple_hybrid_rag.observability import redact_payload

        payload = redact_payload(
            {"name": name, "value": value, "trace_id": trace_id, "metadata": dict(metadata or {})}
        )
        return await self._export_payload("score", payload)

    async def record_feedback(
        self,
        *,
        trace_id: str,
        feedback_id: str | None = None,
        rating: int | None = None,
        outcome: str | None = None,
        comment: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> bool:
        from triple_hybrid_rag.observability import redact_payload

        payload = redact_payload(
            {
                "trace_id": trace_id,
                "feedback_id": feedback_id,
                "rating": rating,
                "outcome": outcome,
                "comment": comment,
                "metadata": dict(metadata or {}),
            }
        )
        return await self._export_payload("feedback", payload)

    def span(self, name: str, *, provider: str = "langfuse") -> QueryTraceStep:
        return QueryTraceStep(
            step_id=f"span-{_hash_text(name, provider)[:8]}",
            name=name,
            status=TraceStepStatus.COMPLETED,
            provider=provider,
            duration_ms=0.0,
        )

    async def flush(self) -> None:
        try:
            client = await self._get_client()
        except Exception:
            logger.warning("Langfuse flush skipped after client creation failure")
            return
        if client is None:
            return
        try:
            await _maybe_call_client(client, "flush")
        except Exception:
            logger.warning("Langfuse flush failed nonfatally")

    async def close(self) -> None:
        await self.flush()
        try:
            client = await self._get_client()
        except Exception:
            client = None
        if client is not None:
            try:
                await _maybe_call_client(client, "shutdown")
                await _maybe_call_client(client, "close")
            except Exception:
                logger.warning("Langfuse close failed nonfatally")
        if self.local_sink is not None:
            await self.local_sink.close()

    async def _export_payload(self, payload_type: str, payload: Mapping[str, Any]) -> bool:
        from triple_hybrid_rag.observability import redact_payload

        safe_payload = dict(redact_payload(dict(payload)))
        self.exported_payloads.append({"type": payload_type, "payload": safe_payload})
        if len(self.exported_payloads) > self.batch_size:
            self.exported_payloads = self.exported_payloads[-self.batch_size :]
        try:
            client = await self._get_client()
            if client is None:
                self.export_errors.append(
                    _hash_text("langfuse_export_error", "client_not_configured")
                )
                return False
            if payload_type == "trace":
                await self._send_trace(client, safe_payload)
            elif payload_type == "span":
                await self._send_span(client, safe_payload)
            elif payload_type == "score":
                await self._send_score(client, safe_payload)
            elif payload_type == "feedback":
                await self._send_feedback(client, safe_payload)
            else:
                raise RuntimeError(f"Unsupported Langfuse payload type: {payload_type}")
            if self.require_delivery_confirmation:
                await _maybe_call_client(client, "flush")
                if not await _confirm_langfuse_delivery(self._delivery_verifier):
                    raise RuntimeError("Langfuse delivery was not confirmed after SDK flush")
        except Exception as exc:
            self.export_errors.append(_hash_text("langfuse_export_error", str(exc)))
            logger.warning("Langfuse export failed nonfatally")
            return False
        return True

    async def _send_trace(self, client: Any, payload: Mapping[str, Any]) -> None:
        metadata = dict(payload.get("metadata") or {})
        metadata.setdefault("citations", payload.get("citations", []))
        metadata.setdefault("tenant_hash", _hash_text("tenant", str(payload.get("tenant_id", ""))))
        trace_id = _langfuse_trace_id(client, payload.get("trace_id"))
        span_id = _langfuse_span_id(payload.get("trace_id"), "root")
        with _langfuse_observation(
            client,
            trace_context={"trace_id": trace_id, "parent_span_id": span_id},
            name="triple_hybrid_rag.query",
            as_type="span",
            input=payload.get("query"),
            output={"citation_count": len(payload.get("citations", []) or [])},
            metadata=metadata,
        ) as root:
            for step in payload.get("steps", []) or []:
                if isinstance(step, Mapping):
                    step_metadata = {
                        "status": step.get("status"),
                        "provider": step.get("provider"),
                        "duration_ms": step.get("duration_ms"),
                        "error": step.get("error"),
                        "step_id": step.get("step_id"),
                    }
                    with _langfuse_child_observation(
                        root or client,
                        name=str(step.get("name") or "retrieval_step"),
                        as_type="retriever",
                        input=step.get("inputs"),
                        output=step.get("outputs"),
                        metadata=step_metadata,
                    ):
                        pass

    async def _send_span(self, client: Any, payload: Mapping[str, Any]) -> None:
        with _langfuse_observation(
            client,
            trace_context={
                "trace_id": _langfuse_trace_id(client, payload.get("trace_id")),
                "parent_span_id": _langfuse_span_id(payload.get("parent_span_id"), "parent"),
            },
            name=str(payload.get("name") or "triple_hybrid_rag.span"),
            as_type="span",
            input=payload.get("attributes"),
            metadata={
                "span_id": payload.get("span_id"),
                "request_id": payload.get("request_id"),
                "tenant_hash": _hash_text("tenant", str(payload.get("tenant_id", ""))),
                "span_type": payload.get("span_type"),
                "status": payload.get("status"),
                "duration_ms": payload.get("duration_ms"),
                "started_at": payload.get("started_at"),
                "ended_at": payload.get("ended_at"),
            },
        ):
            pass

    async def _send_score(self, client: Any, payload: Mapping[str, Any]) -> None:
        trace_id = payload.get("trace_id")
        if trace_id:
            await _maybe_call_client(
                client,
                "create_score",
                required=True,
                trace_id=_langfuse_trace_id(client, trace_id),
                name=str(payload.get("name") or "score"),
                value=payload.get("value"),
                metadata=payload.get("metadata"),
            )
            return
        with _langfuse_observation(
            client,
            name=str(payload.get("name") or "metric"),
            as_type="evaluator",
            output={"value": payload.get("value")},
            metadata=payload.get("metadata"),
        ):
            pass

    async def _send_feedback(self, client: Any, payload: Mapping[str, Any]) -> None:
        await _maybe_call_client(
            client,
            "create_score",
            required=True,
            trace_id=_langfuse_trace_id(client, payload.get("trace_id")),
            name="feedback",
            value=payload.get("rating")
            if payload.get("rating") is not None
            else payload.get("outcome"),
            score_id=payload.get("feedback_id"),
            comment=payload.get("comment"),
            metadata=payload,
        )

    async def _get_client(self) -> Any | None:
        if self._client is not None:
            return self._client
        if not self.configured and self._client_factory is None:
            return None
        factory = self._client_factory or _load_langfuse_client_factory()
        self._client = factory(
            public_key=self.public_key,
            secret_key=self.secret_key,
            host=self.host,
            timeout=self.timeout,
            flush_at=self.flush_at,
            flush_interval=self.flush_interval,
        )
        return self._client


def _load_langfuse_client_factory() -> Callable[..., Any]:
    try:
        module = importlib.import_module("langfuse")
    except ImportError as exc:
        raise ProviderConfigurationError(
            provider_kind=FACTORY_OBSERVABILITY,
            configured_value="langfuse",
            allowed_values=["db_otel", "langfuse"],
            tenant_id=DEFAULT_TENANT_ID,
            context_id=DEFAULT_CONTEXT_ID,
            reason="Langfuse SDK is not installed; install langfuse or inject metadata['client']",
        ) from exc
    langfuse_factory = cast(Callable[..., Any], module.__dict__["Langfuse"])
    return langfuse_factory


async def _confirm_langfuse_delivery(verifier: Callable[[], bool] | None) -> bool:
    if verifier is None:
        return False
    for attempt in range(11):
        if verifier():
            return True
        if attempt < 10:
            await asyncio.sleep(0.05)
    return False


def _langfuse_trace_id(client: Any, raw_trace_id: Any) -> str:
    raw = str(raw_trace_id or uuid.uuid4().hex)
    method = getattr(client, "create_trace_id", None)
    if callable(method):
        created = method(seed=raw)
        if isinstance(created, str) and len(created) == 32:
            return created
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def _langfuse_span_id(raw_trace_id: Any, suffix: str) -> str:
    raw = f"{raw_trace_id or ''}:{suffix}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]


@contextmanager
def _langfuse_observation(target: Any, **kwargs: Any):
    method = getattr(target, "start_as_current_observation", None)
    if method is None:
        method = getattr(target, "start_observation", None)
    if method is None:
        raise RuntimeError(
            "Langfuse client does not support observation export; expected "
            "start_as_current_observation or start_observation"
        )
    observation = method(**kwargs)
    manager = observation if hasattr(observation, "__enter__") else nullcontext(observation)
    with manager as active:
        try:
            yield active
        finally:
            if not hasattr(observation, "__enter__"):
                end = getattr(active, "end", None)
                if callable(end):
                    end()


def _langfuse_child_observation(target: Any, **kwargs: Any):
    return _langfuse_observation(target, **kwargs)


async def _maybe_call_client(
    client: Any, method_name: str, *, required: bool = False, **kwargs: Any
) -> Any:
    method = getattr(client, method_name, None)
    if method is None:
        if required:
            raise RuntimeError(f"Langfuse client does not support required method {method_name}")
        return None
    result = method(**kwargs)
    if inspect.isawaitable(result):
        return await result
    return result


class ProviderFactoryRegistry:
    """Registry that resolves configured providers behind neutral names."""

    def __init__(self) -> None:
        self._specs: dict[str, dict[str, ProviderFactorySpec]] = {}

    def register(self, spec: ProviderFactorySpec) -> None:
        provider_kind = _normalize_key(spec.provider_kind)
        provider_name = _normalize_key(spec.provider_name)
        self._specs.setdefault(provider_kind, {})[provider_name] = spec

    def register_factory(
        self,
        *,
        provider_kind: str,
        provider_name: str,
        capabilities: ProviderCapabilities,
        factory: FactoryCallback,
    ) -> None:
        self.register(
            ProviderFactorySpec(
                provider_kind=provider_kind,
                provider_name=provider_name,
                capabilities=capabilities,
                factory=factory,
            )
        )

    def allowed_values(self, provider_kind: str) -> tuple[str, ...]:
        specs = self._specs.get(_normalize_key(provider_kind), {})
        return tuple(sorted(specs))

    def capabilities_for(self, provider_kind: str, provider_name: str) -> ProviderCapabilities:
        spec = self._get_spec(provider_kind, provider_name)
        return spec.capabilities

    def create(
        self,
        provider_kind: str,
        *,
        provider_name: str | None = None,
        config: RAGConfig | None = None,
        tenant_id: str = DEFAULT_TENANT_ID,
        context_id: str = DEFAULT_CONTEXT_ID,
        no_network: bool | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> object:
        settings = config or get_settings()
        normalized_kind = _normalize_key(provider_kind)
        configured_value = provider_name or _configured_provider(settings, normalized_kind)
        selected = _normalize_key(configured_value)
        allowed = self.allowed_values(normalized_kind)
        spec = self._specs.get(normalized_kind, {}).get(selected)
        if spec is None:
            resolved_profile = resolve_profile_uuid(configured_value, normalized_kind, settings)
            if resolved_profile:
                settings = config_with_profile_overrides(
                    settings, normalized_kind, resolved_profile
                )
                selected = _normalize_key(str(resolved_profile["provider_name"]))
                spec = self._specs.get(normalized_kind, {}).get(selected)
        if spec is None:
            raise ProviderConfigurationError(
                provider_kind=normalized_kind,
                configured_value=selected,
                allowed_values=allowed,
                tenant_id=tenant_id,
                context_id=context_id,
                reason="choose one of the registered provider names for this provider kind",
            )

        network_disabled = _network_disabled() if no_network is None else no_network
        if (
            network_disabled
            and spec.capabilities.requires_network
            and not _has_injected_network_transport(metadata)
        ):
            raise ProviderConfigurationError(
                provider_kind=normalized_kind,
                configured_value=selected,
                allowed_values=allowed,
                tenant_id=tenant_id,
                context_id=context_id,
                reason="NO_NETWORK is enabled and the selected provider requires network access",
            )

        context = ProviderFactoryContext(
            provider_kind=normalized_kind,
            provider_name=selected,
            config=settings,
            tenant_id=tenant_id,
            context_id=context_id,
            no_network=network_disabled,
            metadata=dict(metadata or {}),
        )
        return spec.factory(context)

    def _get_spec(self, provider_kind: str, provider_name: str) -> ProviderFactorySpec:
        normalized_kind = _normalize_key(provider_kind)
        normalized_name = _normalize_key(provider_name)
        spec = self._specs.get(normalized_kind, {}).get(normalized_name)
        if spec is None:
            raise ProviderConfigurationError(
                provider_kind=normalized_kind,
                configured_value=normalized_name,
                allowed_values=self.allowed_values(normalized_kind),
                tenant_id=DEFAULT_TENANT_ID,
                context_id=DEFAULT_CONTEXT_ID,
                reason="provider capabilities were requested for an unregistered provider",
            )
        return spec


class FakeEmbeddingProvider:
    """Small deterministic embedding provider for no-network factory tests."""

    def __init__(self, dimensions: int = 6) -> None:
        self.dimensions = dimensions
        self.capabilities = _capabilities(
            "fake-embedding",
            ProviderKind.EMBEDDING,
            input_modalities=["text"],
            output_modalities=["embedding"],
            supported_dimensions=[dimensions],
            supports_batch=True,
        )

    async def embed(self, texts: Sequence[str], *, tenant_id: str) -> list[EmbeddingArtifact]:
        artifacts = []
        for index, text in enumerate(texts):
            content_hash = _hash_text(tenant_id, index, text)
            owner_id = f"chunk-{content_hash[:12]}"
            vector = _deterministic_vector(text, self.dimensions)
            artifacts.append(
                EmbeddingArtifact(
                    embedding_id=f"embedding-{content_hash[:12]}",
                    owner_type=ArtifactKind.CHUNK,
                    owner_id=owner_id,
                    tenant_id=tenant_id,
                    model_id="fake-embedding-model",
                    dimensions=self.dimensions,
                    normalized=True,
                    provider=self.capabilities.provider_name,
                    version=self.capabilities.version,
                    created_at=datetime.utcnow(),
                    chunk_id=owner_id,
                    vector=vector,
                    metadata={"text": text, "index": index, "content_hash": content_hash},
                )
            )
        return artifacts

    async def close(self) -> None:
        return None


class FakeRerankProvider:
    """Deterministic no-network reranker."""

    def __init__(self) -> None:
        self.capabilities = _capabilities(
            "fake-reranker",
            ProviderKind.RERANKER,
            input_modalities=["text"],
            output_modalities=["score"],
            supports_batch=True,
        )

    async def rerank(self, query: str, documents: Sequence[str]) -> list[float]:
        return [
            _unit_interval(_hash_text("rerank", query, index, doc))
            for index, doc in enumerate(documents)
        ]

    async def close(self) -> None:
        return None


class FakeLLMProvider:
    """Deterministic text-generation fake."""

    def __init__(self) -> None:
        self.capabilities = _capabilities(
            "fake-llm",
            ProviderKind.LLM,
            input_modalities=["text"],
            output_modalities=["text"],
        )

    async def generate(self, prompt: str, *, tenant_id: str, context: Sequence[str] = ()) -> str:
        digest = _hash_text(tenant_id, prompt, *context)[:12]
        return f"fake-answer:{digest}:{prompt}"

    async def close(self) -> None:
        return None


class FakeOCRProvider:
    """No-network OCR provider returning page artifacts."""

    def __init__(self) -> None:
        self.capabilities = _capabilities(
            "fake-ocr",
            ProviderKind.OCR,
            input_modalities=["image"],
            output_modalities=["text", "page_artifact"],
        )

    async def ocr_image(
        self, image: bytes, *, tenant_id: str, document_id: str = "doc-fake"
    ) -> PageArtifact:
        image_hash = _hash_text(image.hex())[:12]
        return PageArtifact(
            artifact_id=f"page-{image_hash}",
            tenant_id=tenant_id,
            document_id=document_id,
            page_number=1,
            parser="fake-parser",
            ocr_engine=self.capabilities.provider_name,
            layout_json={"blocks": [{"id": "block-1", "text": f"Fake OCR text {image_hash}"}]},
            ocr_confidence=0.99,
            bbox_map={"block-1": [0, 0, 10, 10]},
            text_ref=f"memory://ocr/{image_hash}",
            created_at=datetime.utcnow(),
            metadata={"image_hash": image_hash},
        )

    async def close(self) -> None:
        return None


class FakeParserProvider:
    """No-network parser returning a receipt plus one page artifact."""

    def __init__(self) -> None:
        self.capabilities = _capabilities(
            "fake-parser",
            ProviderKind.PARSER,
            input_modalities=["bytes", "text"],
            output_modalities=["document_receipt", "page_artifact"],
        )

    async def parse_document(
        self,
        content: bytes,
        *,
        tenant_id: str,
        source_uri: str = "memory://fake-document",
    ) -> tuple[DocumentReceipt, list[PageArtifact]]:
        content_hash = _hash_text(content.hex())[:12]
        document_id = f"doc-{content_hash}"
        receipt = DocumentReceipt(
            document_id=document_id,
            tenant_id=tenant_id,
            source_uri=source_uri,
            checksum=f"sha256:{content_hash}",
            mime_type="text/plain",
            language="en",
            version="1",
            status="parsed",
            access_policy_id="policy-fake",
            created_at=datetime.utcnow(),
            metadata={"provider": self.capabilities.provider_name},
        )
        page = PageArtifact(
            artifact_id=f"page-{content_hash}",
            tenant_id=tenant_id,
            document_id=document_id,
            page_number=1,
            parser=self.capabilities.provider_name,
            ocr_engine="not-required",
            layout_json={"blocks": 1},
            text_ref=f"memory://parsed/{content_hash}",
            created_at=datetime.utcnow(),
            metadata={"text": content.decode("utf-8", errors="replace")},
        )
        return receipt, [page]

    async def close(self) -> None:
        return None


class FakeVectorStore:
    """In-memory vector store implementing the Task-2 protocol shape."""

    def __init__(self) -> None:
        self.embeddings: list[EmbeddingArtifact] = []

    async def upsert_embeddings(self, embeddings: Sequence[EmbeddingArtifact]) -> None:
        self.embeddings.extend(embeddings)

    async def search_vector(
        self,
        query_vector: Sequence[float],
        *,
        tenant_id: str,
        top_k: int,
        filters: Mapping[str, Any] | None = None,
    ) -> list[SearchResult]:
        results = []
        for embedding in self.embeddings:
            if embedding.tenant_id != tenant_id or not _matches_filters(
                embedding.metadata, filters
            ):
                continue
            score = sum(
                left * right
                for left, right in zip(embedding.vector or [], query_vector, strict=False)
            )
            results.append(
                _search_result(
                    text=f"vector:{embedding.owner_id}",
                    tenant_id=tenant_id,
                    channel=SearchChannel.SEMANTIC,
                    score=score,
                    metadata={"embedding_id": embedding.embedding_id},
                )
            )
        return sorted(results, key=lambda result: (-result.final_score, result.text))[:top_k]


class FakeLexicalStore:
    """In-memory lexical search store."""

    def __init__(self) -> None:
        self.documents = ["refund policy receipt", "shipping timeline"]

    async def search_text(
        self,
        query: str,
        *,
        tenant_id: str,
        top_k: int,
        filters: Mapping[str, Any] | None = None,
    ) -> list[SearchResult]:
        del filters
        query_terms = set(query.lower().split())
        results = []
        for document in self.documents:
            score = len(query_terms & set(document.lower().split()))
            results.append(
                _search_result(
                    text=f"lexical:{document}",
                    tenant_id=tenant_id,
                    channel=SearchChannel.LEXICAL,
                    score=score,
                )
            )
        return sorted(results, key=lambda result: (-result.final_score, result.text))[:top_k]


class FakeGraphStore:
    """Small graph store fake with evidence lookup."""

    def __init__(self) -> None:
        self.edges = [
            ("receipt", "required_for", "refund"),
            ("policy", "mentions", "refund"),
        ]

    async def search_graph(
        self,
        query: str,
        *,
        tenant_id: str,
        top_k: int,
        filters: Mapping[str, Any] | None = None,
    ) -> list[SearchResult]:
        _assert_fake_graph_tenant(tenant_id, filters)
        score = 1.0 if "refund" in query.lower() else 0.5
        result = _search_result(
            text="graph:receipt-required_for-refund",
            tenant_id=tenant_id,
            channel=SearchChannel.GRAPH,
            score=score,
        )
        return [result][:top_k]

    async def neighborhood(
        self,
        center_entity_id: str,
        *,
        tenant_id: str,
        radius: int = 1,
        limit: int = 50,
        filters: Mapping[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        _assert_fake_graph_tenant(tenant_id, filters)
        del radius
        return [
            {
                "edge_id": f"edge-{tenant_id}-{index}",
                "tenant_id": tenant_id,
                "source_id": center_entity_id if index == 0 else subject,
                "target_id": object_name,
                "relation_type": predicate,
                "evidence": f"evidence-{tenant_id}-{index}",
            }
            for index, (subject, predicate, object_name) in enumerate(self.edges[:limit])
        ]

    async def find_paths(
        self,
        source_entity_id: str,
        target_entity_id: str,
        *,
        tenant_id: str,
        max_depth: int = 3,
        limit: int = 10,
        filters: Mapping[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        _assert_fake_graph_tenant(tenant_id, filters)
        del max_depth
        return [
            {
                "tenant_id": tenant_id,
                "nodes": [source_entity_id, target_entity_id],
                "edges": [f"edge-{tenant_id}-path"],
                "confidence": 1.0,
            }
        ][:limit]

    async def temporal_slice(
        self,
        *,
        tenant_id: str,
        start_time: datetime,
        end_time: datetime,
        limit: int = 50,
        filters: Mapping[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        _assert_fake_graph_tenant(tenant_id, filters)
        return [
            {
                "edge_id": f"edge-{tenant_id}-temporal",
                "tenant_id": tenant_id,
                "source_id": "receipt",
                "target_id": "refund",
                "relation_type": "required_for",
                "start_time": start_time.isoformat(),
                "end_time": end_time.isoformat(),
                "evidence": f"evidence-{tenant_id}-temporal",
            }
        ][:limit]

    async def evidence_for_owner(
        self,
        *,
        tenant_id: str,
        owner_type: ArtifactKind,
        owner_id: str,
    ) -> list[EvidenceLink]:
        if owner_type != ArtifactKind.RELATION:
            return []
        return [
            EvidenceLink(
                evidence_id=f"evidence-{_hash_text(tenant_id, owner_id)[:12]}",
                tenant_id=tenant_id,
                owner_type=owner_type,
                owner_id=owner_id,
                document_id="doc-refunds",
                chunk_id="chunk-refunds",
                span_offsets=SpanOffsets(page_start=1, page_end=1, char_start=0, char_end=24),
                weight=0.9,
                extractor_id="fake-extractor",
                model_id="fake-fact-model",
                provider="fake-graph",
                provider_version=FAKE_PROVIDER_VERSION,
                citation_label="[F1]",
            )
        ]


class FakeMemoryStore(InMemoryTemporalMemoryStore):
    """Tenant-scoped in-memory temporal memory store."""


class FakeWebSearchProvider:
    """Stable web search fake."""

    def __init__(self, result_cap: int = 5) -> None:
        self.result_cap = max(0, min(int(result_cap), 10))
        self.last_audit: dict[str, Any] | None = None
        self.capabilities = _capabilities(
            "fake",
            ProviderKind.WEB_SEARCH,
            input_modalities=["text"],
            output_modalities=["web_search_result"],
            metadata={"cache_policy": "no-store", "query_logging": "hash_only"},
        )

    async def search(self, query: str, *, tenant_id: str, top_k: int = 3) -> list[WebSearchResult]:
        query_hash = f"sha256:{_hash_text(query)}"
        result_count = min(max(0, int(top_k)), self.result_cap)
        self.last_audit = {
            "provider": self.capabilities.provider_name,
            "query_hash": query_hash,
            "result_count": result_count,
            "cache_hit": False,
        }
        return [
            WebSearchResult(
                result_id=f"web-{_hash_text(tenant_id, query_hash, index)[:8]}",
                title=f"Fake result {index + 1}",
                url=f"https://example.test/{tenant_id}/{index}",
                snippet=f"Deterministic snippet {index + 1}",
                provider=self.capabilities.provider_name,
                score=round(1.0 / (index + 1), 6),
                tenant_id=tenant_id,
                metadata={"query_hash": query_hash, "cache_policy": "no-store"},
            )
            for index in range(result_count)
        ]

    async def close(self) -> None:
        return None


class FakeObjectStorageProvider:
    """In-process object storage fake."""

    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    async def put_object(self, content: bytes, *, tenant_id: str, name: str) -> str:
        ref = f"object://fake/{tenant_id}/{_hash_text(name, content.hex())[:12]}"
        self.objects[ref] = content
        return ref

    async def get_object(self, ref: str) -> bytes:
        return self.objects[ref]

    async def close(self) -> None:
        return None


class FakeWorkflowProvider:
    """In-process workflow fake."""

    def __init__(self) -> None:
        self.runs: list[dict[str, Any]] = []

    async def run_workflow(
        self, name: str, payload: Mapping[str, Any], *, tenant_id: str
    ) -> dict[str, Any]:
        run = {
            "run_id": f"workflow-{_hash_text(tenant_id, name, sorted(payload.items()))[:12]}",
            "tenant_id": tenant_id,
            "name": name,
            "status": "completed",
            "payload": dict(payload),
        }
        self.runs.append(run)
        return run


class FakeObservabilityProvider:
    """Trace sink and metric fake."""

    def __init__(self) -> None:
        self.traces: list[QueryTrace] = []
        self.metrics: list[tuple[str, float, dict[str, str]]] = []

    async def record_query_trace(self, trace: QueryTrace) -> None:
        self.traces.append(trace)

    async def record_metric(
        self,
        name: str,
        value: float,
        *,
        labels: Mapping[str, str] | None = None,
    ) -> None:
        self.metrics.append((name, value, dict(labels or {})))

    def span(self, name: str, *, provider: str = "fake-observability") -> QueryTraceStep:
        return QueryTraceStep(
            step_id=f"span-{_hash_text(name, provider)[:8]}",
            name=name,
            status=TraceStepStatus.COMPLETED,
            provider=provider,
            duration_ms=1.0,
        )


def build_default_provider_registry() -> ProviderFactoryRegistry:
    """Build the runtime SDK-lazy registry used by convenience factories."""

    registry = ProviderFactoryRegistry()
    _register_embedding_factories(registry)
    _register_reranker_factories(registry)
    _register_generation_factories(registry)
    _register_ingestion_factories(registry)
    _register_retrieval_store_factories(registry)
    _register_memory_store_factories(registry)
    _register_web_search_factories(registry)
    _register_object_storage_factories(registry)
    _register_workflow_factories(registry)
    _register_observability_factories(registry)
    return registry


def build_test_provider_registry() -> ProviderFactoryRegistry:
    """Build an explicit test-only registry that includes deterministic fakes."""

    registry = build_default_provider_registry()
    _register_fake_factories(registry)
    return registry


_default_registry: ProviderFactoryRegistry | None = None


def get_default_provider_registry() -> ProviderFactoryRegistry:
    """Return the process-local provider registry."""

    global _default_registry
    if _default_registry is None:
        _default_registry = build_default_provider_registry()
    return _default_registry


def reset_default_provider_registry() -> None:
    """Reset the process-local registry, primarily for tests."""

    global _default_registry
    _default_registry = None


def build_provider_registry() -> ProviderRegistry:
    """Build the static provider posture registry."""

    return ProviderRegistry(PROVIDER_POSTURE_ENTRIES)


def detect_available_providers(
    config: RAGConfig | None = None,
    registry: ProviderRegistry | None = None,
) -> dict[str, ProviderReport]:
    """Detect provider posture without importing optional provider adapters.

    Args:
        config: Optional configuration object. Defaults to process settings.
        registry: Optional posture registry for tests or custom reports.

    Returns:
        Mapping of provider id to JSON-ready status dictionaries.
    """

    active_config = config or get_settings()
    active_registry = registry or build_provider_registry()
    return {
        entry.provider_id: _provider_entry_report(entry, active_config)
        for entry in active_registry.entries()
    }


def get_provider_report(
    config: RAGConfig | None = None,
    registry: ProviderRegistry | None = None,
) -> dict[str, object]:
    """Return a deterministic JSON-ready provider posture report."""

    providers = detect_available_providers(config=config, registry=registry)
    counts: dict[str, int] = {
        ProviderCategory.REQUIRED.value: 0,
        ProviderCategory.OPTIONAL_LOCAL.value: 0,
        ProviderCategory.OPTIONAL_EXTERNAL.value: 0,
        ProviderCategory.SCAFFOLD_ONLY.value: 0,
    }
    statuses: dict[str, int] = {}
    for provider in providers.values():
        category = str(provider["category"])
        status = str(provider["status"])
        counts[category] = counts.get(category, 0) + 1
        statuses[status] = statuses.get(status, 0) + 1

    return {
        "schema_version": 1,
        "generated_by": "triple_hybrid_rag.providers.get_provider_report",
        "network_checked": False,
        "summary": {
            "total": len(providers),
            "by_category": {key: counts[key] for key in sorted(counts)},
            "by_status": {key: statuses[key] for key in sorted(statuses)},
        },
        "providers": {key: providers[key] for key in sorted(providers)},
    }


def create_provider(
    provider_kind: str,
    *,
    provider_name: str | None = None,
    config: RAGConfig | None = None,
    tenant_id: str = DEFAULT_TENANT_ID,
    context_id: str = DEFAULT_CONTEXT_ID,
    no_network: bool | None = None,
    registry: ProviderFactoryRegistry | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> object:
    """Create a configured provider from the default or supplied registry."""

    active_registry = registry or get_default_provider_registry()
    return active_registry.create(
        provider_kind,
        provider_name=provider_name,
        config=config,
        tenant_id=tenant_id,
        context_id=context_id,
        no_network=no_network,
        metadata=metadata,
    )


def create_embedding_provider(**kwargs: Any) -> object:
    """Create an embedding provider behind the contract-friendly adapter."""

    return create_provider(FACTORY_EMBEDDING, **kwargs)


def create_reranker_provider(**kwargs: Any) -> object:
    """Create a reranker provider behind the contract-friendly adapter."""

    return create_provider(FACTORY_RERANKER, **kwargs)


def create_llm_provider(**kwargs: Any) -> object:
    """Create an LLM provider."""

    return create_provider(FACTORY_LLM, **kwargs)


def create_llm_provider_for_profile(
    *,
    provider_type: str,
    provider_name: str,
    model: str,
    base_url: str,
    api_key: str | None,
    config: RAGConfig | None = None,
    tenant_id: str = DEFAULT_TENANT_ID,
    context_id: str = DEFAULT_CONTEXT_ID,
    profile_config: Mapping[str, Any] | None = None,
    provider_kind: str = FACTORY_LLM,
    http_client_factory: Any | None = None,
) -> object:
    """Create an LLM provider from explicit profile fields without mutating settings."""

    active_config = config or get_settings()
    registry = get_default_provider_registry()
    normalized_kind = _normalize_key(provider_kind)
    if normalized_kind != FACTORY_LLM:
        raise ProviderConfigurationError(
            provider_kind=normalized_kind,
            configured_value=_redact_config_value(provider_type),
            allowed_values=registry.allowed_values(FACTORY_LLM),
            tenant_id=tenant_id,
            context_id=context_id,
            reason="profile kind is not compatible with LLM answer generation",
        )

    normalized_provider_type = _normalize_key(provider_type)
    normalized_provider_name = _normalize_key(provider_name)
    supported_names = set(registry.allowed_values(FACTORY_LLM))
    if normalized_provider_name not in supported_names:
        normalized_provider_name = _profile_llm_factory_name(
            normalized_provider_type, normalized_provider_name
        )

    capabilities = registry.capabilities_for(FACTORY_LLM, normalized_provider_name)
    settings = _llm_profile_config(
        active_config,
        provider_type=normalized_provider_type,
        provider_name=normalized_provider_name,
        base_url=base_url,
        model=model,
        api_key=api_key,
        profile_config=profile_config,
    )

    if normalized_provider_type == "anthropic":
        return AnthropicLLMProvider(
            settings,
            capabilities,
            base_url=base_url,
            model=model,
            api_key=api_key or "",
        )

    provider = create_provider(
        FACTORY_LLM,
        provider_name=normalized_provider_name,
        config=settings,
        tenant_id=tenant_id,
        context_id=context_id,
        no_network=False,
    )
    if http_client_factory is not None and hasattr(provider, "_http_client_factory"):
        provider._http_client_factory = http_client_factory  # type: ignore[attr-defined]
    if isinstance(provider, OpenAICompatibleLLMProvider) and profile_config:
        reasoning_format = profile_config.get("reasoning_format")
        if reasoning_format not in {None, "qwen3"}:
            raise ValueError("Unsupported profile reasoning_format")
        provider.reasoning_format = reasoning_format
        if "send_metadata" in profile_config:
            if not isinstance(profile_config["send_metadata"], bool):
                raise ValueError("Profile send_metadata must be boolean")
            provider.send_metadata = profile_config["send_metadata"]
        if "temperature" in profile_config:
            temperature = float(profile_config["temperature"])
            if not 0 <= temperature <= 2:
                raise ValueError("Profile temperature must be between 0 and 2")
            provider.temperature = temperature
    return provider


def create_ocr_provider(**kwargs: Any) -> object:
    """Create an OCR provider."""

    return create_provider(FACTORY_OCR, **kwargs)


def create_parser_provider(**kwargs: Any) -> object:
    """Create a parser provider."""

    return create_provider(FACTORY_PARSER, **kwargs)


def create_vector_store(**kwargs: Any) -> object:
    """Create a vector store."""

    return create_provider(FACTORY_VECTOR_STORE, **kwargs)


def create_lexical_store(**kwargs: Any) -> object:
    """Create a lexical store."""

    return create_provider(FACTORY_LEXICAL_STORE, **kwargs)


def create_graph_store(**kwargs: Any) -> object:
    """Create a graph store."""

    return create_provider(FACTORY_GRAPH_STORE, **kwargs)


def create_memory_store(**kwargs: Any) -> object:
    """Create a memory store."""

    return create_provider(FACTORY_MEMORY_STORE, **kwargs)


def create_web_search_provider(**kwargs: Any) -> object:
    """Create a web search provider."""

    return create_provider(FACTORY_WEB_SEARCH, **kwargs)


def create_object_storage_provider(**kwargs: Any) -> object:
    """Create an object storage provider."""

    return create_provider(FACTORY_OBJECT_STORAGE, **kwargs)


def create_workflow_provider(**kwargs: Any) -> object:
    """Create a workflow provider."""

    return create_provider(FACTORY_WORKFLOW, **kwargs)


def create_observability_provider(**kwargs: Any) -> object:
    """Create an observability exporter or sink."""

    return create_provider(FACTORY_OBSERVABILITY, **kwargs)


def _register_embedding_factories(registry: ProviderFactoryRegistry) -> None:
    for name in ("openai", "openai_compatible"):
        registry.register_factory(
            provider_kind=FACTORY_EMBEDDING,
            provider_name=name,
            capabilities=_capabilities(
                name,
                ProviderKind.EMBEDDING,
                input_modalities=["text"],
                output_modalities=["embedding"],
                supports_batch=True,
                requires_network=True,
            ),
            factory=_create_local_embedding_provider,
        )
    registry.register_factory(
        provider_kind=FACTORY_EMBEDDING,
        provider_name="local",
        capabilities=_capabilities(
            "local",
            ProviderKind.EMBEDDING,
            input_modalities=["text", "image"],
            output_modalities=["embedding"],
            supported_dimensions=[1024, 2048],
            supports_batch=True,
            supports_multimodal=True,
            requires_network=True,
        ),
        factory=_create_local_embedding_provider,
    )
    registry.register_factory(
        provider_kind=FACTORY_EMBEDDING,
        provider_name="local_vrag",
        capabilities=_capabilities(
            "local_vrag",
            ProviderKind.EMBEDDING,
            input_modalities=["text", "image"],
            output_modalities=["embedding"],
            supported_dimensions=[1024, 2048],
            supports_batch=True,
            supports_multimodal=True,
            requires_network=True,
            metadata={"network_scope": "local"},
        ),
        factory=_create_local_vrag_embedding_provider,
    )
    registry.register_factory(
        provider_kind=FACTORY_EMBEDDING,
        provider_name="jina",
        capabilities=_capabilities(
            "jina",
            ProviderKind.EMBEDDING,
            input_modalities=["text", "image"],
            output_modalities=["embedding"],
            supported_dimensions=[1024, 2048],
            supports_batch=True,
            supports_multimodal=True,
            requires_network=True,
            metadata={"network_scope": "external"},
        ),
        factory=_create_jina_embedding_provider,
    )
    registry.register_factory(
        provider_kind=FACTORY_EMBEDDING,
        provider_name="ollama",
        capabilities=_capabilities(
            "ollama",
            ProviderKind.EMBEDDING,
            input_modalities=["text"],
            output_modalities=["embedding"],
            supported_dimensions=[1024, 2048],
            supports_batch=True,
            requires_network=True,
            metadata={"network_scope": "local", "api": "ollama_rest"},
        ),
        factory=_create_ollama_embedding_provider,
    )


def _register_reranker_factories(registry: ProviderFactoryRegistry) -> None:
    registry.register_factory(
        provider_kind=FACTORY_RERANKER,
        provider_name="local",
        capabilities=_capabilities(
            "local",
            ProviderKind.RERANKER,
            input_modalities=["text"],
            output_modalities=["score"],
            supports_batch=True,
            requires_network=True,
        ),
        factory=_create_local_reranker_provider,
    )
    registry.register_factory(
        provider_kind=FACTORY_RERANKER,
        provider_name="local_vrag",
        capabilities=_capabilities(
            "local_vrag",
            ProviderKind.RERANKER,
            input_modalities=["text", "image"],
            output_modalities=["score"],
            supports_batch=True,
            supports_multimodal=True,
            requires_network=True,
            metadata={"network_scope": "local"},
        ),
        factory=_create_local_vrag_reranker_provider,
    )
    registry.register_factory(
        provider_kind=FACTORY_RERANKER,
        provider_name="jina",
        capabilities=_capabilities(
            "jina",
            ProviderKind.RERANKER,
            input_modalities=["text"],
            output_modalities=["score"],
            supports_batch=True,
            requires_network=True,
            metadata={"network_scope": "external"},
        ),
        factory=_create_jina_reranker_provider,
    )


def _register_generation_factories(registry: ProviderFactoryRegistry) -> None:
    registry.register_factory(
        provider_kind=FACTORY_LLM,
        provider_name="openai",
        capabilities=_capabilities(
            "openai",
            ProviderKind.LLM,
            input_modalities=["text"],
            output_modalities=["text"],
            supports_streaming=False,
            requires_network=True,
            requires_configuration=True,
            metadata={"network_scope": "external_or_local", "api": "openai_compatible"},
        ),
        factory=_create_openai_llm_provider,
    )
    registry.register_factory(
        provider_kind=FACTORY_LLM,
        provider_name="local_vrag",
        capabilities=_capabilities(
            "local_vrag",
            ProviderKind.LLM,
            input_modalities=["text"],
            output_modalities=["text"],
            supports_streaming=False,
            requires_network=True,
            requires_configuration=True,
            metadata={"network_scope": "local", "api": "openai_compatible"},
        ),
        factory=_create_local_vrag_llm_provider,
    )
    registry.register_factory(
        provider_kind=FACTORY_LLM,
        provider_name="ollama",
        capabilities=_capabilities(
            "ollama",
            ProviderKind.LLM,
            input_modalities=["text"],
            output_modalities=["text"],
            supports_streaming=False,
            requires_network=True,
            requires_configuration=False,
            metadata={"network_scope": "local", "api": "ollama_rest"},
        ),
        factory=_create_ollama_llm_provider,
    )
    registry.register_factory(
        provider_kind=FACTORY_LLM,
        provider_name="anthropic",
        capabilities=_capabilities(
            "anthropic",
            ProviderKind.LLM,
            input_modalities=["text"],
            output_modalities=["text"],
            supports_streaming=False,
            requires_network=True,
            requires_configuration=True,
            metadata={"network_scope": "external", "api": "anthropic_messages"},
        ),
        factory=_create_anthropic_llm_provider,
    )


def _register_ingestion_factories(registry: ProviderFactoryRegistry) -> None:
    registry.register_factory(
        provider_kind=FACTORY_PARSER,
        provider_name="document_loader",
        capabilities=_capabilities(
            "document_loader",
            ProviderKind.PARSER,
            input_modalities=["bytes", "file"],
            output_modalities=["document_receipt", "page_artifact"],
            metadata={"backend": "DocumentLoader", "baseline": "true"},
        ),
        factory=_create_document_loader_parser_provider,
    )
    registry.register_factory(
        provider_kind=FACTORY_OCR,
        provider_name="local_vrag",
        capabilities=_capabilities(
            "local_vrag",
            ProviderKind.OCR,
            input_modalities=["image"],
            output_modalities=["text", "page_artifact"],
            requires_network=True,
            metadata={"network_scope": "local", "baseline": "true"},
        ),
        factory=_create_local_vrag_ocr_provider,
    )


def _register_retrieval_store_factories(registry: ProviderFactoryRegistry) -> None:
    registry.register_factory(
        provider_kind=FACTORY_VECTOR_STORE,
        provider_name="postgres",
        capabilities=_capabilities(
            "postgres",
            ProviderKind.STORE,
            input_modalities=["embedding"],
            output_modalities=["search_result"],
            supported_dimensions=[1024],
            metadata={"backend": "pgvector", "baseline": "true"},
        ),
        factory=_create_postgres_vector_store,
    )
    for provider_name, factory in {
        "qdrant": _create_qdrant_vector_store,
        "weaviate": _create_weaviate_vector_store,
    }.items():
        registry.register_factory(
            provider_kind=FACTORY_VECTOR_STORE,
            provider_name=provider_name,
            capabilities=_capabilities(
                provider_name,
                ProviderKind.STORE,
                input_modalities=["embedding"],
                output_modalities=["search_result"],
                supported_dimensions=[1024, 2048],
                requires_network=True,
                requires_configuration=True,
                metadata={"backend": provider_name, "network_scope": "external_or_local"},
            ),
            factory=factory,
        )
    registry.register_factory(
        provider_kind=FACTORY_LEXICAL_STORE,
        provider_name="postgres",
        capabilities=_capabilities(
            "postgres",
            ProviderKind.STORE,
            input_modalities=["text"],
            output_modalities=["search_result"],
            metadata={"backend": "postgres_fts", "baseline": "true"},
        ),
        factory=_create_postgres_lexical_store,
    )
    registry.register_factory(
        provider_kind=FACTORY_LEXICAL_STORE,
        provider_name="bm25",
        capabilities=_capabilities(
            "bm25",
            ProviderKind.STORE,
            input_modalities=["text"],
            output_modalities=["search_result"],
            metadata={"backend": "bm25", "experiment_gated": "true"},
        ),
        factory=_create_bm25_lexical_store,
    )
    registry.register_factory(
        provider_kind=FACTORY_GRAPH_STORE,
        provider_name="postgres",
        capabilities=_capabilities(
            "postgres",
            ProviderKind.STORE,
            input_modalities=["text", "entity_id"],
            output_modalities=["search_result", "evidence_link", "graph_edge", "graph_path"],
            metadata={"backend": "postgres_sql_graph", "baseline": "true"},
        ),
        factory=_create_postgres_graph_store,
    )
    registry.register_factory(
        provider_kind=FACTORY_GRAPH_STORE,
        provider_name="neo4j",
        capabilities=_capabilities(
            "neo4j",
            ProviderKind.STORE,
            input_modalities=["text", "entity_id"],
            output_modalities=["search_result", "evidence_link", "graph_edge", "graph_path"],
            requires_network=True,
            requires_configuration=True,
            metadata={"backend": "neo4j", "network_scope": "external_or_local"},
        ),
        factory=_create_neo4j_graph_store,
    )
    for provider_name, factory in {
        "puppygraph": _create_puppygraph_graph_store,
        "tigergraph": _create_tigergraph_graph_store,
    }.items():
        registry.register_factory(
            provider_kind=FACTORY_GRAPH_STORE,
            provider_name=provider_name,
            capabilities=_capabilities(
                provider_name,
                ProviderKind.STORE,
                input_modalities=["text", "entity_id"],
                output_modalities=["search_result", "evidence_link", "graph_edge", "graph_path"],
                requires_network=True,
                requires_configuration=True,
                metadata={"backend": provider_name, "network_scope": "external_or_local"},
            ),
            factory=factory,
        )
    registry.register_factory(
        provider_kind=FACTORY_GRAPH_STORE,
        provider_name="networkx",
        capabilities=_capabilities(
            "networkx",
            ProviderKind.STORE,
            input_modalities=["text", "entity_id"],
            output_modalities=["search_result", "evidence_link", "graph_edge", "graph_path"],
            metadata={"backend": "networkx", "local_only": "true"},
        ),
        factory=_create_networkx_graph_store,
    )


def _register_memory_store_factories(registry: ProviderFactoryRegistry) -> None:
    registry.register_factory(
        provider_kind=FACTORY_MEMORY_STORE,
        provider_name="postgres",
        capabilities=_capabilities(
            "postgres",
            ProviderKind.STORE,
            input_modalities=["text", "memory_record"],
            output_modalities=["memory_record"],
            metadata={"backend": "postgres_temporal_memory", "baseline": "true"},
        ),
        factory=_create_postgres_memory_store,
    )
    for provider_name, factory in {
        "graphiti": _create_graphiti_memory_store,
        "mem0": _create_mem0_memory_store,
        "zep": _create_zep_memory_store,
    }.items():
        registry.register_factory(
            provider_kind=FACTORY_MEMORY_STORE,
            provider_name=provider_name,
            capabilities=_capabilities(
                provider_name,
                ProviderKind.STORE,
                input_modalities=["text", "memory_record"],
                output_modalities=["memory_record"],
                requires_network=True,
                requires_configuration=True,
                metadata={"backend": provider_name, "network_scope": "external_or_local"},
            ),
            factory=factory,
        )


def _register_web_search_factories(registry: ProviderFactoryRegistry) -> None:
    registry.register_factory(
        provider_kind=FACTORY_WEB_SEARCH,
        provider_name="disabled",
        capabilities=_capabilities(
            "disabled",
            ProviderKind.WEB_SEARCH,
            input_modalities=["text"],
            output_modalities=["web_search_result"],
            metadata={"default": "true", "cache_policy": "no-store"},
        ),
        factory=_create_disabled_web_search_provider,
    )
    registry.register_factory(
        provider_kind=FACTORY_WEB_SEARCH,
        provider_name="searxng",
        capabilities=_capabilities(
            "searxng",
            ProviderKind.WEB_SEARCH,
            input_modalities=["text"],
            output_modalities=["web_search_result"],
            requires_network=True,
            requires_configuration=True,
            metadata={"network_scope": "external", "cache_policy": "no-store"},
        ),
        factory=_create_searxng_web_search_provider,
    )
    for provider_name, factory in {
        "brave": _create_brave_web_search_provider,
        "exa": _create_exa_web_search_provider,
    }.items():
        registry.register_factory(
            provider_kind=FACTORY_WEB_SEARCH,
            provider_name=provider_name,
            capabilities=_capabilities(
                provider_name,
                ProviderKind.WEB_SEARCH,
                input_modalities=["text"],
                output_modalities=["web_search_result"],
                requires_network=True,
                requires_configuration=True,
                metadata={
                    "network_scope": "external",
                    "cache_policy": "no-store",
                },
            ),
            factory=factory,
        )


def _register_object_storage_factories(registry: ProviderFactoryRegistry) -> None:
    registry.register_factory(
        provider_kind=FACTORY_OBJECT_STORAGE,
        provider_name="local",
        capabilities=_capabilities(
            "local",
            ProviderKind.STORE,
            input_modalities=["bytes"],
            output_modalities=["object_ref"],
        ),
        factory=_create_local_object_storage_provider,
    )
    registry.register_factory(
        provider_kind=FACTORY_OBJECT_STORAGE,
        provider_name="s3",
        capabilities=_capabilities(
            "s3",
            ProviderKind.STORE,
            input_modalities=["bytes"],
            output_modalities=["object_ref"],
            requires_network=True,
            requires_configuration=True,
            metadata={"network_scope": "external"},
        ),
        factory=_create_s3_object_storage_provider,
    )


def _register_workflow_factories(registry: ProviderFactoryRegistry) -> None:
    registry.register_factory(
        provider_kind=FACTORY_WORKFLOW,
        provider_name="db",
        capabilities=_capabilities(
            "db",
            ProviderKind.STORE,
            input_modalities=["workflow_payload"],
            output_modalities=["workflow_job_state"],
            metadata={"backend": "postgres_workflow_jobs", "baseline": "true"},
        ),
        factory=_create_db_workflow_provider,
    )
    registry.register_factory(
        provider_kind=FACTORY_WORKFLOW,
        provider_name="temporal",
        capabilities=_capabilities(
            "temporal",
            ProviderKind.STORE,
            input_modalities=["workflow_payload"],
            output_modalities=["workflow_job_state"],
            requires_network=True,
            requires_configuration=True,
            metadata={
                "backend": "temporal",
                "network_scope": "external_or_local",
                "baseline": "false",
                "safe_default": "db",
            },
        ),
        factory=_create_temporal_workflow_provider,
    )


def _register_observability_factories(registry: ProviderFactoryRegistry) -> None:
    registry.register_factory(
        provider_kind=FACTORY_OBSERVABILITY,
        provider_name="db_otel",
        capabilities=_capabilities(
            "db_otel",
            ProviderKind.STORE,
            input_modalities=["query_trace", "metric"],
            output_modalities=["redacted_trace", "otel_signal"],
            metadata={"backend": "postgres_query_traces", "baseline": "true"},
        ),
        factory=_create_db_otel_observability_provider,
    )
    registry.register_factory(
        provider_kind=FACTORY_OBSERVABILITY,
        provider_name="langfuse",
        capabilities=_capabilities(
            "langfuse",
            ProviderKind.STORE,
            input_modalities=["query_trace", "span", "score", "feedback"],
            output_modalities=["redacted_trace", "langfuse_signal"],
            requires_network=True,
            requires_configuration=True,
            metadata={"backend": "langfuse", "network_scope": "external_or_local"},
        ),
        factory=_create_langfuse_observability_provider,
    )


def _register_fake_factories(registry: ProviderFactoryRegistry) -> None:
    registry.register_factory(
        provider_kind=FACTORY_EMBEDDING,
        provider_name="fake",
        capabilities=_capabilities(
            "fake", ProviderKind.EMBEDDING, supports_batch=True, test_only=True
        ),
        factory=lambda _context: FakeEmbeddingProvider(),
    )
    registry.register_factory(
        provider_kind=FACTORY_RERANKER,
        provider_name="fake",
        capabilities=_capabilities(
            "fake", ProviderKind.RERANKER, supports_batch=True, test_only=True
        ),
        factory=lambda _context: FakeRerankProvider(),
    )
    registry.register_factory(
        provider_kind=FACTORY_LLM,
        provider_name="fake",
        capabilities=_capabilities("fake", ProviderKind.LLM, test_only=True),
        factory=lambda _context: FakeLLMProvider(),
    )
    registry.register_factory(
        provider_kind=FACTORY_OCR,
        provider_name="fake",
        capabilities=_capabilities("fake", ProviderKind.OCR, test_only=True),
        factory=lambda _context: FakeOCRProvider(),
    )
    registry.register_factory(
        provider_kind=FACTORY_PARSER,
        provider_name="fake",
        capabilities=_capabilities("fake", ProviderKind.PARSER, test_only=True),
        factory=lambda _context: FakeParserProvider(),
    )
    fake_provider_factories: dict[str, type[Any]] = {
        FACTORY_VECTOR_STORE: FakeVectorStore,
        FACTORY_LEXICAL_STORE: FakeLexicalStore,
        FACTORY_GRAPH_STORE: FakeGraphStore,
        FACTORY_MEMORY_STORE: FakeMemoryStore,
        FACTORY_WORKFLOW: FakeWorkflowProvider,
        FACTORY_OBSERVABILITY: FakeObservabilityProvider,
    }

    def make_fake_provider(_context: ProviderFactoryContext, provider_factory: type[Any]) -> object:
        return provider_factory()

    def fake_factory_callback(provider_factory: type[Any]) -> FactoryCallback:
        def create_provider(context: ProviderFactoryContext) -> object:
            return make_fake_provider(context, provider_factory)

        return create_provider

    for provider_kind, factory in fake_provider_factories.items():
        registry.register_factory(
            provider_kind=provider_kind,
            provider_name="fake",
            capabilities=_capabilities(
                "fake", PROVIDER_KIND_BY_FACTORY[provider_kind], test_only=True
            ),
            factory=fake_factory_callback(factory),
        )
    registry.register_factory(
        provider_kind=FACTORY_OBJECT_STORAGE,
        provider_name="fake",
        capabilities=_capabilities(
            "fake",
            ProviderKind.STORE,
            input_modalities=["bytes"],
            output_modalities=["object_ref"],
            test_only=True,
        ),
        factory=lambda _context: FakeObjectStorageProvider(),
    )
    registry.register_factory(
        provider_kind=FACTORY_WEB_SEARCH,
        provider_name="fake",
        capabilities=_capabilities(
            "fake",
            ProviderKind.WEB_SEARCH,
            input_modalities=["text"],
            output_modalities=["web_search_result"],
            test_only=True,
            metadata={"cache_policy": "no-store", "query_logging": "hash_only"},
        ),
        factory=lambda _context: FakeWebSearchProvider(),
    )


def _create_local_embedding_provider(
    context: ProviderFactoryContext,
) -> LegacyEmbeddingProviderAdapter:
    from triple_hybrid_rag.core.embedder import MultimodalEmbedder

    capabilities = context_capabilities(context, ProviderKind.EMBEDDING)
    config = context.config.model_copy(update={"rag_embed_provider": context.provider_name})
    return LegacyEmbeddingProviderAdapter(MultimodalEmbedder(config), capabilities)


def _create_local_vrag_embedding_provider(
    context: ProviderFactoryContext,
) -> LegacyEmbeddingProviderAdapter:
    from triple_hybrid_rag.core.local_vrag_embedder import LocalVisualRAGEmbedder

    capabilities = context_capabilities(context, ProviderKind.EMBEDDING)
    return LegacyEmbeddingProviderAdapter(LocalVisualRAGEmbedder(context.config), capabilities)


def _create_jina_embedding_provider(
    context: ProviderFactoryContext,
) -> LegacyEmbeddingProviderAdapter:
    from triple_hybrid_rag.core.jina_embedder import JinaEmbedder

    capabilities = context_capabilities(context, ProviderKind.EMBEDDING)
    return LegacyEmbeddingProviderAdapter(JinaEmbedder(context.config), capabilities)


def _create_ollama_embedding_provider(
    context: ProviderFactoryContext,
) -> LegacyEmbeddingProviderAdapter:
    capabilities = context_capabilities(context, ProviderKind.EMBEDDING)
    ollama_adapter = _load_ollama_adapter_module()
    return LegacyEmbeddingProviderAdapter(
        ollama_adapter.OllamaAdapter(context.config), capabilities
    )


def _create_local_reranker_provider(context: ProviderFactoryContext) -> LegacyRerankProviderAdapter:
    from triple_hybrid_rag.core.reranker import Reranker

    capabilities = context_capabilities(context, ProviderKind.RERANKER)
    return LegacyRerankProviderAdapter(Reranker(context.config), capabilities)


def _create_local_vrag_reranker_provider(
    context: ProviderFactoryContext,
) -> LegacyRerankProviderAdapter:
    from triple_hybrid_rag.core.local_vrag_reranker import LocalVisualRAGReranker

    capabilities = context_capabilities(context, ProviderKind.RERANKER)
    return LegacyRerankProviderAdapter(LocalVisualRAGReranker(context.config), capabilities)


def _create_jina_reranker_provider(context: ProviderFactoryContext) -> LegacyRerankProviderAdapter:
    from triple_hybrid_rag.core.jina_reranker import JinaReranker

    capabilities = context_capabilities(context, ProviderKind.RERANKER)
    return LegacyRerankProviderAdapter(JinaReranker(context.config), capabilities)


def _create_openai_llm_provider(context: ProviderFactoryContext) -> OpenAICompatibleLLMProvider:
    capabilities = context_capabilities(context, ProviderKind.LLM)
    return OpenAICompatibleLLMProvider(context.config, capabilities)


def _create_local_vrag_llm_provider(context: ProviderFactoryContext) -> OpenAICompatibleLLMProvider:
    capabilities = context_capabilities(context, ProviderKind.LLM)
    return OpenAICompatibleLLMProvider(
        context.config,
        capabilities,
        base_url=context.config.openai_base_url,
        model=context.config.local_vrag_llm_model,
        api_key="",
    )


def _create_ollama_llm_provider(context: ProviderFactoryContext) -> object:
    capabilities = context_capabilities(context, ProviderKind.LLM)
    ollama_adapter = _load_ollama_adapter_module()
    provider = ollama_adapter.OllamaAdapter(context.config)
    provider.capabilities = capabilities
    return provider


def _create_anthropic_llm_provider(context: ProviderFactoryContext) -> AnthropicLLMProvider:
    capabilities = context_capabilities(context, ProviderKind.LLM)
    return AnthropicLLMProvider(
        context.config,
        capabilities,
        base_url="https://api.anthropic.com/v1",
        model=context.config.openai_model,
        api_key=context.config.openai_api_key,
    )


def _create_local_vrag_ocr_provider(context: ProviderFactoryContext) -> LocalVraGOCRProvider:
    capabilities = context_capabilities(context, ProviderKind.OCR)
    return LocalVraGOCRProvider(context.config, capabilities)


def _create_document_loader_parser_provider(
    context: ProviderFactoryContext,
) -> DocumentLoaderParserProvider:
    capabilities = context_capabilities(context, ProviderKind.PARSER)
    return DocumentLoaderParserProvider(capabilities)


def _create_local_object_storage_provider(context: ProviderFactoryContext) -> object:
    from triple_hybrid_rag.object_storage import LocalFileObjectStorage

    root = context.metadata.get("root", ".thr_objects")
    return LocalFileObjectStorage(str(root), tenant_id=context.tenant_id)


def _create_s3_object_storage_provider(context: ProviderFactoryContext) -> object:
    from triple_hybrid_rag.object_storage import S3CompatibleObjectStorage

    bucket = str(context.metadata.get("bucket", ""))
    if not bucket:
        raise ProviderConfigurationError(
            provider_kind=context.provider_kind,
            configured_value=context.provider_name,
            allowed_values=["s3"],
            tenant_id=context.tenant_id,
            context_id=context.context_id,
            reason="S3 object storage requires metadata['bucket'] and an injected client factory",
        )
    return S3CompatibleObjectStorage(
        bucket=bucket,
        prefix=str(context.metadata.get("prefix", "")),
        endpoint_url=context.metadata.get("endpoint_url"),
        client_factory=context.metadata.get("client_factory"),
        tenant_id=context.tenant_id,
    )


def _create_db_workflow_provider(context: ProviderFactoryContext) -> object:
    from triple_hybrid_rag.workflows import AsyncDBWorkflowJobStore, LocalDBWorkflowRunner

    pool = context.metadata.get("pool")
    if pool is None:
        raise ProviderConfigurationError(
            provider_kind=context.provider_kind,
            configured_value=context.provider_name,
            allowed_values=["db"],
            tenant_id=context.tenant_id,
            context_id=context.context_id,
            reason="DB workflow provider requires metadata['pool'] with an asyncpg-compatible pool",
        )
    return LocalDBWorkflowRunner(
        job_store=AsyncDBWorkflowJobStore(_tenant_scoped_pool(pool, context.tenant_id))
    )


def _create_temporal_workflow_provider(context: ProviderFactoryContext) -> object:
    from triple_hybrid_rag.workflows import AsyncDBWorkflowJobStore, TemporalWorkflowAdapter

    pool = context.metadata.get("pool")
    if pool is None:
        raise ProviderConfigurationError(
            provider_kind=context.provider_kind,
            configured_value=context.provider_name,
            allowed_values=["temporal"],
            tenant_id=context.tenant_id,
            context_id=context.context_id,
            reason="Temporal workflow provider requires metadata['pool'] for durable rag_workflow_jobs state",
        )
    address = str(context.metadata.get("address") or context.config.temporal_address)
    if (
        not address
        and context.metadata.get("client") is None
        and context.metadata.get("client_factory") is None
    ):
        raise ProviderConfigurationError(
            provider_kind=context.provider_kind,
            configured_value=context.provider_name,
            allowed_values=["temporal"],
            tenant_id=context.tenant_id,
            context_id=context.context_id,
            reason="Temporal workflow provider requires temporal_address or an injected client/client_factory",
        )
    return TemporalWorkflowAdapter(
        job_store=AsyncDBWorkflowJobStore(_tenant_scoped_pool(pool, context.tenant_id)),
        client=context.metadata.get("client"),
        client_factory=context.metadata.get("client_factory"),
        address=address,
        namespace=str(context.metadata.get("namespace") or context.config.temporal_namespace),
        task_queue=str(context.metadata.get("task_queue") or context.config.temporal_task_queue),
        api_key=str(context.metadata.get("api_key") or context.config.temporal_api_key),
        tls=bool(context.metadata.get("tls", context.config.temporal_tls)),
        connect_timeout=float(
            context.metadata.get("connect_timeout", context.config.temporal_connect_timeout)
        ),
        start_timeout=float(
            context.metadata.get("start_timeout", context.config.temporal_start_timeout)
        ),
        workflow_run_timeout=float(
            context.metadata.get(
                "workflow_run_timeout", context.config.temporal_workflow_run_timeout
            )
        ),
        workflow_execution_timeout=float(
            context.metadata.get(
                "workflow_execution_timeout",
                context.config.temporal_workflow_execution_timeout,
            )
        ),
    )


def _tenant_scoped_pool(pool: Any, tenant_id: str) -> Any:
    from triple_hybrid_rag.tenant import TenantScopedPool

    if isinstance(pool, TenantScopedPool):
        return pool.for_tenant(tenant_id)
    return TenantScopedPool(pool, tenant_id)


def _metadata_bool(metadata: Mapping[str, Any], key: str, default: bool) -> bool:
    raw = metadata.get(key, default)
    if isinstance(raw, str):
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    return bool(raw)


def _metadata_mapping(
    context: ProviderFactoryContext,
    key: str,
    default: Mapping[str, Any],
) -> dict[str, Any]:
    raw = context.metadata.get(key, default)
    if raw is None:
        return {}
    if not isinstance(raw, Mapping):
        raise ProviderConfigurationError(
            provider_kind=context.provider_kind,
            configured_value=context.provider_name,
            allowed_values=["mapping"],
            tenant_id=context.tenant_id,
            context_id=context.context_id,
            reason=f"metadata['{key}'] must be a mapping",
        )
    return dict(raw)


def _create_db_otel_observability_provider(context: ProviderFactoryContext) -> object:
    pool = context.metadata.get("pool")
    if pool is None:
        raise ProviderConfigurationError(
            provider_kind=context.provider_kind,
            configured_value=context.provider_name,
            allowed_values=["db_otel"],
            tenant_id=context.tenant_id,
            context_id=context.context_id,
            reason="DB/OTel observability requires metadata['pool'] with an asyncpg-compatible pool",
        )
    capabilities = context_capabilities(context, ProviderKind.STORE)
    return DBOTelObservabilityProvider(pool, capabilities)


def _create_langfuse_observability_provider(context: ProviderFactoryContext) -> object:
    host = str(context.metadata.get("host") or context.config.langfuse_host).strip()
    public_key = str(
        context.metadata.get("public_key") or context.config.langfuse_public_key
    ).strip()
    secret_key = str(
        context.metadata.get("secret_key") or context.config.langfuse_secret_key
    ).strip()
    injected_client = context.metadata.get("client") is not None
    injected_client_factory = context.metadata.get("client_factory") is not None
    if (not host or not public_key or not secret_key) and not (
        injected_client or injected_client_factory
    ):
        raise ProviderConfigurationError(
            provider_kind=context.provider_kind,
            configured_value=context.provider_name,
            allowed_values=["db_otel", "langfuse"],
            tenant_id=context.tenant_id,
            context_id=context.context_id,
            reason="Langfuse observability requires langfuse_host, langfuse_public_key, and langfuse_secret_key",
        )
    if not host:
        host = "http://langfuse.local.test"
    pool = context.metadata.get("pool")
    local_sink = (
        DBOTelObservabilityProvider(
            pool,
            _capabilities(
                "db_otel",
                ProviderKind.STORE,
                input_modalities=["query_trace", "metric"],
                output_modalities=["redacted_trace", "otel_signal"],
                metadata={"backend": "postgres_query_traces", "baseline": "true"},
            ),
        )
        if pool is not None
        else None
    )
    return LangfuseObservabilityProvider(
        host=host,
        public_key=public_key,
        secret_key=secret_key,
        capabilities=context_capabilities(context, ProviderKind.STORE),
        local_sink=local_sink,
        client=context.metadata.get("client"),
        client_factory=context.metadata.get("client_factory"),
        timeout=float(context.metadata.get("timeout", context.config.langfuse_timeout)),
        batch_size=int(context.metadata.get("batch_size", context.config.langfuse_batch_size)),
        flush_at=int(context.metadata.get("flush_at", context.config.langfuse_flush_at)),
        flush_interval=float(
            context.metadata.get("flush_interval", context.config.langfuse_flush_interval)
        ),
        require_delivery_confirmation=bool(
            context.metadata.get("require_delivery_confirmation", False)
        ),
        delivery_verifier=cast(
            Callable[[], bool] | None, context.metadata.get("delivery_verifier")
        ),
    )


def _create_postgres_vector_store(context: ProviderFactoryContext) -> object:
    from triple_hybrid_rag.retrieval.stores import PostgresVectorStore

    pool = context.metadata.get("pool")
    if pool is None:
        raise ProviderConfigurationError(
            provider_kind=context.provider_kind,
            configured_value=context.provider_name,
            allowed_values=["postgres"],
            tenant_id=context.tenant_id,
            context_id=context.context_id,
            reason="Postgres vector store requires metadata['pool'] with an asyncpg-compatible pool",
        )
    return PostgresVectorStore(pool, config=context.config)


def _create_postgres_lexical_store(context: ProviderFactoryContext) -> object:
    from triple_hybrid_rag.retrieval.stores import PostgresLexicalStore

    pool = context.metadata.get("pool")
    if pool is None:
        raise ProviderConfigurationError(
            provider_kind=context.provider_kind,
            configured_value=context.provider_name,
            allowed_values=["postgres"],
            tenant_id=context.tenant_id,
            context_id=context.context_id,
            reason="Postgres lexical store requires metadata['pool'] with an asyncpg-compatible pool",
        )
    return PostgresLexicalStore(pool)


def _create_bm25_lexical_store(context: ProviderFactoryContext) -> object:
    from triple_hybrid_rag.retrieval.stores import BM25LexicalStore

    return BM25LexicalStore(config=context.config)


def _create_postgres_graph_store(context: ProviderFactoryContext) -> object:
    from triple_hybrid_rag.graph.backends import SQLGraphStoreAdapter

    pool = context.metadata.get("pool")
    if pool is None:
        raise ProviderConfigurationError(
            provider_kind=context.provider_kind,
            configured_value=context.provider_name,
            allowed_values=["postgres"],
            tenant_id=context.tenant_id,
            context_id=context.context_id,
            reason="Postgres graph store requires metadata['pool'] with an asyncpg-compatible pool",
        )
    return SQLGraphStoreAdapter(
        pool,
        temporal_decay_policy=context.metadata.get("temporal_decay_policy"),
        config=context.config,
    )


def _create_neo4j_graph_store(context: ProviderFactoryContext) -> object:
    from triple_hybrid_rag.graph.backends import Neo4jGraphStore

    return Neo4jGraphStore(
        client=context.metadata.get("client"),
        uri=str(context.metadata.get("uri") or context.config.neo4j_uri),
        username=str(context.metadata.get("username") or context.config.neo4j_username),
        password=str(context.metadata.get("password") or context.config.neo4j_password),
        database=str(context.metadata.get("database") or context.config.neo4j_database),
        timeout=float(context.metadata.get("timeout", context.config.neo4j_timeout)),
    )


def _create_puppygraph_graph_store(context: ProviderFactoryContext) -> object:
    from triple_hybrid_rag.graph.backends import PuppyGraphStoreAdapter, SQLGraphStoreAdapter
    from triple_hybrid_rag.graph.puppygraph import PuppyGraphClient
    from triple_hybrid_rag.graph.queued_writer import create_canonical_graph_writer
    from triple_hybrid_rag.tenant import TenantScopedPool

    pool = context.metadata.get("pool")
    writer_pool = pool
    if pool is not None and context.tenant_id and not isinstance(pool, TenantScopedPool):
        writer_pool = TenantScopedPool(pool, context.tenant_id)
    writer = (
        create_canonical_graph_writer(writer_pool, context.config)
        if writer_pool is not None
        else None
    )
    fallback_store = SQLGraphStoreAdapter(writer_pool) if writer_pool is not None else None
    client = context.metadata.get("client") or PuppyGraphClient(
        context.config,
        session_factory=context.metadata.get("session_factory"),
        canonical_writer=writer,
    )
    return PuppyGraphStoreAdapter(client, fallback_store=fallback_store)


def _create_tigergraph_graph_store(context: ProviderFactoryContext) -> object:
    from triple_hybrid_rag.graph.backends import SQLGraphStoreAdapter, TigerGraphStoreAdapter
    from triple_hybrid_rag.graph.tigergraph import TigerGraphClient

    client = context.metadata.get("client") or TigerGraphClient(
        context.config,
        http_client=context.metadata.get("http_client"),
        client_factory=context.metadata.get("client_factory"),
    )
    query_name = str(context.metadata.get("query_name") or "search_chunks_by_text")
    pool = context.metadata.get("pool")
    fallback_store = SQLGraphStoreAdapter(pool) if pool is not None else None
    return TigerGraphStoreAdapter(
        client, search_query_name=query_name, fallback_store=fallback_store
    )


def _create_networkx_graph_store(context: ProviderFactoryContext) -> object:
    from triple_hybrid_rag.graph.backends import NetworkXGraphStoreAdapter
    from triple_hybrid_rag.graph.networkx_traversal import NetworkXGraphTraversal

    traversal = context.metadata.get("traversal") or NetworkXGraphTraversal(
        entities=context.metadata.get("entities"),
        relations=context.metadata.get("relations"),
    )
    return NetworkXGraphStoreAdapter(traversal)


def _create_postgres_memory_store(context: ProviderFactoryContext) -> object:
    from triple_hybrid_rag.memory import PostgresMemoryStore

    pool = context.metadata.get("pool")
    if pool is None:
        raise ProviderConfigurationError(
            provider_kind=context.provider_kind,
            configured_value=context.provider_name,
            allowed_values=["postgres"],
            tenant_id=context.tenant_id,
            context_id=context.context_id,
            reason="Postgres memory store requires metadata['pool'] with an asyncpg-compatible pool",
        )
    return PostgresMemoryStore(pool)


def _create_graphiti_memory_store(context: ProviderFactoryContext) -> object:
    memory_graphiti = importlib.import_module("triple_hybrid_rag.memory_graphiti")

    return memory_graphiti.GraphitiMemoryStore(
        client=context.metadata.get("client"),
        client_factory=context.metadata.get("client_factory"),
        base_url=str(context.metadata.get("base_url") or context.config.graphiti_base_url),
        api_key=str(context.metadata.get("api_key") or context.config.graphiti_api_key),
        timeout=float(context.metadata.get("timeout", context.config.graphiti_timeout)),
        use_sdk=_metadata_bool(context.metadata, "use_sdk", context.config.graphiti_use_sdk),
        sdk_config=_metadata_mapping(context, "sdk_config", context.config.graphiti_sdk_config),
        allow_cloud_sdk=_metadata_bool(
            context.metadata, "allow_cloud_sdk", context.config.graphiti_allow_cloud_sdk
        ),
    )


def _create_mem0_memory_store(context: ProviderFactoryContext) -> object:
    memory_mem0 = importlib.import_module("triple_hybrid_rag.memory_mem0")

    return memory_mem0.Mem0MemoryStore(
        client=context.metadata.get("client"),
        client_factory=context.metadata.get("client_factory"),
        base_url=str(context.metadata.get("base_url") or context.config.mem0_base_url),
        api_key=str(context.metadata.get("api_key") or context.config.mem0_api_key),
        timeout=float(context.metadata.get("timeout", context.config.mem0_timeout)),
        use_sdk=_metadata_bool(context.metadata, "use_sdk", context.config.mem0_use_sdk),
        sdk_config=_metadata_mapping(context, "sdk_config", context.config.mem0_sdk_config),
        allow_cloud_sdk=_metadata_bool(
            context.metadata, "allow_cloud_sdk", context.config.mem0_allow_cloud_sdk
        ),
    )


def _create_zep_memory_store(context: ProviderFactoryContext) -> object:
    zep_adapter = importlib.import_module("triple_hybrid_rag.memory.zep_adapter")

    return zep_adapter.ZepMemoryStore(
        config=context.config,
        client=context.metadata.get("client"),
        client_factory=context.metadata.get("client_factory"),
        tenant_id=str(context.metadata.get("tenant_id") or context.tenant_id),
        subject_id=context.metadata.get("subject_id"),
    )


def _create_disabled_web_search_provider(context: ProviderFactoryContext) -> object:
    from triple_hybrid_rag.web_search import DisabledWebSearchProvider

    del context
    return DisabledWebSearchProvider()


def _create_searxng_web_search_provider(context: ProviderFactoryContext) -> object:
    from triple_hybrid_rag.web_search import SafeSearXNGWebSearchProvider, build_web_search_policy

    _assert_web_search_enabled(context)
    base_url = str(
        context.metadata.get("base_url") or context.config.rag_web_search_searxng_base_url
    )
    if not base_url:
        raise ProviderConfigurationError(
            provider_kind=context.provider_kind,
            configured_value=context.provider_name,
            allowed_values=["searxng"],
            tenant_id=context.tenant_id,
            context_id=context.context_id,
            reason="SearXNG web search requires rag_web_search_searxng_base_url or metadata['base_url']",
        )
    return SafeSearXNGWebSearchProvider(
        base_url=base_url,
        timeout_seconds=float(
            context.metadata.get("timeout", context.config.rag_web_search_timeout)
        ),
        result_cap=int(
            context.metadata.get("result_cap", context.config.rag_web_search_result_cap)
        ),
        policy=build_web_search_policy(
            allowed_hosts=_csv_config(context.config.rag_web_search_allowed_hosts),
            blocked_hosts=_csv_config(context.config.rag_web_search_blocked_hosts),
            allow_http=bool(
                context.metadata.get("allow_http", context.config.rag_web_search_allow_http)
            ),
        ),
        http_client=context.metadata.get("http_client"),
        allowed_tenant_ids=(context.tenant_id,),
    )


def _create_brave_web_search_provider(context: ProviderFactoryContext) -> object:
    from triple_hybrid_rag.web_search import BraveWebSearchProvider, build_web_search_policy

    _assert_web_search_enabled(context)
    return BraveWebSearchProvider(
        api_key=str(context.metadata.get("api_key") or context.config.brave_api_key),
        base_url=str(context.metadata.get("base_url") or context.config.brave_search_base_url),
        timeout_seconds=float(
            context.metadata.get("timeout", context.config.rag_web_search_timeout)
        ),
        result_cap=int(
            context.metadata.get("result_cap", context.config.rag_web_search_result_cap)
        ),
        policy=build_web_search_policy(
            allowed_hosts=_csv_config(context.config.rag_web_search_allowed_hosts),
            blocked_hosts=_csv_config(context.config.rag_web_search_blocked_hosts),
            allow_http=bool(
                context.metadata.get("allow_http", context.config.rag_web_search_allow_http)
            ),
        ),
        http_client=context.metadata.get("http_client"),
        allowed_tenant_ids=(context.tenant_id,),
    )


def _create_exa_web_search_provider(context: ProviderFactoryContext) -> object:
    from triple_hybrid_rag.web_search import ExaWebSearchProvider, build_web_search_policy

    _assert_web_search_enabled(context)
    return ExaWebSearchProvider(
        api_key=str(context.metadata.get("api_key") or context.config.exa_api_key),
        base_url=str(context.metadata.get("base_url") or context.config.exa_search_base_url),
        timeout_seconds=float(
            context.metadata.get("timeout", context.config.rag_web_search_timeout)
        ),
        result_cap=int(
            context.metadata.get("result_cap", context.config.rag_web_search_result_cap)
        ),
        policy=build_web_search_policy(
            allowed_hosts=_csv_config(context.config.rag_web_search_allowed_hosts),
            blocked_hosts=_csv_config(context.config.rag_web_search_blocked_hosts),
            allow_http=bool(
                context.metadata.get("allow_http", context.config.rag_web_search_allow_http)
            ),
        ),
        http_client=context.metadata.get("http_client"),
        allowed_tenant_ids=(context.tenant_id,),
    )


def _create_qdrant_vector_store(context: ProviderFactoryContext) -> object:
    from triple_hybrid_rag.retrieval.stores import QdrantVectorStore

    return QdrantVectorStore(
        client=context.metadata.get("client"),
        url=str(context.metadata.get("url") or getattr(context.config, "qdrant_url", "")),
        api_key=str(
            context.metadata.get("api_key") or getattr(context.config, "qdrant_api_key", "")
        ),
        collection=str(
            context.metadata.get("collection") or getattr(context.config, "qdrant_collection", "")
        ),
        expected_dimensions=context.config.rag_embed_dim_store,
        expected_model_id=str(context.metadata.get("model_id") or "") or None,
        timeout=float(
            context.metadata.get(
                "timeout", getattr(context.config, "rag_runtime_provider_timeout_ms", 30000) / 1000
            )
        ),
    )


def _create_weaviate_vector_store(context: ProviderFactoryContext) -> object:
    from triple_hybrid_rag.retrieval.stores import WeaviateVectorStore

    return WeaviateVectorStore(
        client=context.metadata.get("client"),
        url=str(context.metadata.get("url") or getattr(context.config, "weaviate_url", "")),
        api_key=str(
            context.metadata.get("api_key") or getattr(context.config, "weaviate_api_key", "")
        ),
        collection=str(
            context.metadata.get("collection") or getattr(context.config, "weaviate_collection", "")
        ),
        expected_dimensions=context.config.rag_embed_dim_store,
        expected_model_id=str(context.metadata.get("model_id") or "") or None,
        timeout=float(
            context.metadata.get(
                "timeout", getattr(context.config, "rag_runtime_provider_timeout_ms", 30000) / 1000
            )
        ),
    )


def context_capabilities(
    context: ProviderFactoryContext, provider_kind: ProviderKind
) -> ProviderCapabilities:
    """Return minimal capabilities for a concrete legacy adapter instance."""

    output_by_kind = {
        ProviderKind.EMBEDDING: ["embedding"],
        ProviderKind.RERANKER: ["score"],
        ProviderKind.LLM: ["text"],
        ProviderKind.OCR: ["text", "page_artifact"],
        ProviderKind.PARSER: ["document_receipt", "page_artifact"],
        ProviderKind.STORE: [],
    }
    network_scoped_providers = {"local", "local_vrag", "jina", "openai", "langfuse"}
    return _capabilities(
        context.provider_name,
        provider_kind,
        input_modalities=["text"],
        output_modalities=output_by_kind.get(provider_kind, []),
        supported_dimensions=[context.config.rag_embed_dim_store]
        if provider_kind == ProviderKind.EMBEDDING
        else [],
        supports_batch=provider_kind in {ProviderKind.EMBEDDING, ProviderKind.RERANKER},
        requires_network=context.provider_name in network_scoped_providers,
    )


def _configured_provider(config: RAGConfig, provider_kind: str) -> str:
    field_name = CONFIG_FIELD_BY_KIND.get(provider_kind)
    if field_name and hasattr(config, field_name):
        configured = str(getattr(config, field_name)).strip().lower()
        if (
            provider_kind == FACTORY_WEB_SEARCH
            and configured == "auto"
            and not config.rag_web_search_enabled
        ):
            return "disabled"
        if configured and configured != "fake":
            return configured
    return DEFAULT_PROVIDER_BY_KIND.get(provider_kind, "")


def _provider_entry_report(entry: ProviderRegistryEntry, config: RAGConfig) -> ProviderReport:
    configured_value = _configured_provider_value(entry, config)
    selected = configured_value == entry.provider_name
    env = {env_var: _env_present(env_var, config) for env_var in entry.env_vars}
    packages = {package: _package_available(package) for package in entry.package_specs}
    missing_packages = [package for package, available in packages.items() if not available]
    missing_env = [env_var for env_var, present in env.items() if not present]
    status = _provider_status(entry, selected, missing_packages, missing_env)

    return {
        "provider_id": entry.provider_id,
        "provider_kind": entry.provider_kind,
        "provider_name": entry.provider_name,
        "category": entry.category.value,
        "status": status,
        "configured": selected,
        "configured_value": configured_value,
        "capabilities": list(entry.capabilities),
        "package_checks": packages,
        "env_checks": env,
        "notes": entry.notes,
    }


def _provider_status(
    entry: ProviderRegistryEntry,
    selected: bool,
    missing_packages: Sequence[str],
    missing_env: Sequence[str],
) -> str:
    if entry.category is ProviderCategory.SCAFFOLD_ONLY:
        return PROVIDER_STATUS_SCAFFOLD_ONLY
    if missing_packages:
        return PROVIDER_STATUS_MISSING_DEPENDENCY
    if entry.category is ProviderCategory.REQUIRED:
        return PROVIDER_STATUS_READY
    if entry.env_vars and missing_env:
        return PROVIDER_STATUS_NOT_CONFIGURED
    if selected:
        return PROVIDER_STATUS_READY
    return PROVIDER_STATUS_AVAILABLE


def _configured_provider_value(entry: ProviderRegistryEntry, config: RAGConfig) -> str:
    if entry.config_field and hasattr(config, entry.config_field):
        value = str(getattr(config, entry.config_field)).strip().lower()
        if (
            entry.provider_kind == FACTORY_WEB_SEARCH
            and value == "auto"
            and not config.rag_web_search_enabled
        ):
            return "disabled"
        if value:
            return value
    return DEFAULT_PROVIDER_BY_KIND.get(entry.provider_kind, "")


def _env_present(env_var: str, config: RAGConfig) -> bool:
    config_field = CONFIG_ENV_FIELD_MAP.get(env_var)
    if config_field and hasattr(config, config_field):
        value = getattr(config, config_field)
        if isinstance(value, str):
            return bool(value.strip())
        return bool(value)
    return bool(os.getenv(env_var, "").strip())


def _package_available(package_name: str) -> bool:
    return importlib.util.find_spec(package_name) is not None


def _assert_web_search_enabled(context: ProviderFactoryContext) -> None:
    if context.config.rag_web_search_enabled:
        return
    raise ProviderConfigurationError(
        provider_kind=context.provider_kind,
        configured_value=context.provider_name,
        allowed_values=["disabled", "searxng", "brave", "exa"],
        tenant_id=context.tenant_id,
        context_id=context.context_id,
        reason="web search is disabled by default; set rag_web_search_enabled=True before creating network providers",
    )


def _csv_config(value: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in value.split(",") if item.strip())


def _capabilities(
    provider_name: str,
    provider_kind: ProviderKind,
    *,
    input_modalities: Sequence[str] = (),
    output_modalities: Sequence[str] = (),
    supported_dimensions: Sequence[int] = (),
    max_batch_size: int | None = None,
    supports_batch: bool = False,
    supports_streaming: bool = False,
    supports_multimodal: bool = False,
    requires_network: bool = False,
    test_only: bool = False,
    scaffold: bool | None = None,
    production_ready: bool | None = None,
    requires_configuration: bool = False,
    metadata: Mapping[str, Any] | None = None,
) -> ProviderCapabilities:
    capability_metadata = dict(metadata or {})
    is_scaffold = (
        scaffold
        if scaffold is not None
        else str(capability_metadata.get("scaffold", "")).lower() == "true"
    )
    is_production_ready = (
        production_ready if production_ready is not None else not test_only and not is_scaffold
    )
    return ProviderCapabilities(
        provider_name=provider_name,
        provider_kind=provider_kind,
        version=FAKE_PROVIDER_VERSION if provider_name == "fake" else "legacy-adapter-v1",
        input_modalities=list(input_modalities),
        output_modalities=list(output_modalities),
        supported_dimensions=list(supported_dimensions),
        max_batch_size=max_batch_size,
        supports_batch=supports_batch,
        supports_streaming=supports_streaming,
        supports_multimodal=supports_multimodal,
        requires_network=requires_network,
        test_only=test_only,
        scaffold=is_scaffold,
        production_ready=is_production_ready,
        requires_configuration=requires_configuration,
        metadata=capability_metadata,
    )


def _normalize_key(value: str) -> str:
    return value.strip().lower().replace("-", "_")


def _network_disabled() -> bool:
    return os.getenv("NO_NETWORK", "").strip().lower() in NO_NETWORK_VALUES


def _local_vrag_service_base(value: str) -> str:
    base = str(normalize_local_vrag_api_base(value)).rstrip("/")
    while base.endswith("/v1"):
        base = base.removesuffix("/v1").rstrip("/")
    return base


def _has_injected_network_transport(metadata: Mapping[str, Any] | None) -> bool:
    if not metadata:
        return False
    return any(metadata.get(key) is not None for key in ("client", "client_factory", "http_client"))


def _redact_config_value(value: str) -> str:
    normalized = value.strip()
    lowered = normalized.lower()
    if lowered.startswith(SECRET_PREFIXES) or any(marker in lowered for marker in SECRET_MARKERS):
        return "<redacted>"
    if len(normalized) > 64:
        return f"{normalized[:8]}...<redacted>"
    return normalized


def _hash_text(*parts: object) -> str:
    return hashlib.sha256("|".join(str(part) for part in parts).encode("utf-8")).hexdigest()


def _unit_interval(seed: str) -> float:
    return round(int(seed[:8], 16) / 0xFFFFFFFF, 6)


def _deterministic_vector(text: str, dimensions: int) -> list[float]:
    seed = _hash_text("embedding", text)
    values = [_unit_interval(_hash_text(seed, index)) for index in range(dimensions)]
    total = sum(value * value for value in values) ** 0.5
    if total == 0:
        return [0.0 for _ in values]
    return [round(value / total, 6) for value in values]


def _matches_filters(metadata: Mapping[str, Any], filters: Mapping[str, Any] | None) -> bool:
    if not filters:
        return True
    return all(metadata.get(key) == value for key, value in filters.items())


def _assert_fake_graph_tenant(tenant_id: str, filters: Mapping[str, Any] | None) -> None:
    requested_tenant = (
        str(filters.get("tenant_id")) if filters and filters.get("tenant_id") else None
    )
    if requested_tenant is not None and requested_tenant != tenant_id:
        raise ProviderConfigurationError(
            provider_kind=FACTORY_GRAPH_STORE,
            configured_value="fake",
            allowed_values=["fake"],
            tenant_id=tenant_id,
            context_id=DEFAULT_CONTEXT_ID,
            reason=f"tenant namespace mismatch: filter tenant {requested_tenant}",
        )


def _search_result(
    *,
    text: str,
    tenant_id: str,
    channel: SearchChannel,
    score: float,
    metadata: Mapping[str, Any] | None = None,
) -> SearchResult:
    metadata_dict = dict(metadata or {})
    metadata_dict.setdefault("tenant_id", tenant_id)
    result = SearchResult(
        chunk_id=uuid.uuid5(uuid.NAMESPACE_URL, f"chunk:{tenant_id}:{channel.value}:{text}"),
        parent_id=uuid.uuid5(uuid.NAMESPACE_URL, f"parent:{tenant_id}:{channel.value}:{text}"),
        document_id=uuid.uuid5(uuid.NAMESPACE_URL, f"document:{tenant_id}:{channel.value}:{text}"),
        text=text,
        final_score=round(score, 6),
        rrf_score=round(score, 6),
        source_channel=channel,
        metadata=metadata_dict,
    )
    if channel == SearchChannel.LEXICAL:
        result.lexical_score = round(score, 6)
    elif channel == SearchChannel.GRAPH:
        result.graph_score = round(score, 6)
    else:
        result.semantic_score = round(score, 6)
    return result


__all__ = [
    "FACTORY_EMBEDDING",
    "FACTORY_GRAPH_STORE",
    "FACTORY_LEXICAL_STORE",
    "FACTORY_LLM",
    "FACTORY_MEMORY_STORE",
    "FACTORY_OBJECT_STORAGE",
    "FACTORY_OBSERVABILITY",
    "FACTORY_OCR",
    "FACTORY_PARSER",
    "FACTORY_RERANKER",
    "FACTORY_VECTOR_STORE",
    "FACTORY_WEB_SEARCH",
    "FACTORY_WORKFLOW",
    "FakeEmbeddingProvider",
    "FakeGraphStore",
    "FakeLLMProvider",
    "FakeLexicalStore",
    "FakeMemoryStore",
    "FakeOCRProvider",
    "FakeObjectStorageProvider",
    "FakeObservabilityProvider",
    "FakeParserProvider",
    "FakeRerankProvider",
    "FakeVectorStore",
    "FakeWebSearchProvider",
    "FakeWorkflowProvider",
    "LangfuseObservabilityProvider",
    "LegacyEmbeddingProviderAdapter",
    "LegacyRerankProviderAdapter",
    "ProviderConfigurationError",
    "ProviderFactoryContext",
    "ProviderFactoryRegistry",
    "ProviderFactorySpec",
    "build_default_provider_registry",
    "build_test_provider_registry",
    "create_embedding_provider",
    "create_graph_store",
    "create_lexical_store",
    "create_llm_provider",
    "create_memory_store",
    "create_object_storage_provider",
    "create_observability_provider",
    "create_ocr_provider",
    "create_parser_provider",
    "create_provider",
    "create_reranker_provider",
    "create_vector_store",
    "create_web_search_provider",
    "create_workflow_provider",
    "get_default_provider_registry",
    "reset_default_provider_registry",
]
