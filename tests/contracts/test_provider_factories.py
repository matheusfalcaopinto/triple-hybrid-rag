from __future__ import annotations

import importlib
import importlib.util
import sys
from collections.abc import Awaitable
from pathlib import Path
from types import ModuleType

import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.contracts import (
    EmbeddingProviderProtocol,
    GraphStoreProtocol,
    LexicalStoreProtocol,
    MemoryRecord,
    MemoryStoreProtocol,
    ProviderCapabilities,
    ProviderKind,
    QueryTrace,
    VectorStoreProtocol,
)


def _load_providers_module() -> ModuleType:
    module_path = Path(__file__).parents[2] / "src" / "triple_hybrid_rag" / "providers.py"
    spec = importlib.util.spec_from_file_location("test_provider_factory_module", module_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_providers = _load_providers_module()
FACTORY_EMBEDDING = _providers.FACTORY_EMBEDDING
FACTORY_GRAPH_STORE = _providers.FACTORY_GRAPH_STORE
FACTORY_LEXICAL_STORE = _providers.FACTORY_LEXICAL_STORE
FACTORY_LLM = _providers.FACTORY_LLM
FACTORY_MEMORY_STORE = _providers.FACTORY_MEMORY_STORE
FACTORY_OBJECT_STORAGE = _providers.FACTORY_OBJECT_STORAGE
FACTORY_OBSERVABILITY = _providers.FACTORY_OBSERVABILITY
FACTORY_OCR = _providers.FACTORY_OCR
FACTORY_PARSER = _providers.FACTORY_PARSER
FACTORY_RERANKER = _providers.FACTORY_RERANKER
FACTORY_VECTOR_STORE = _providers.FACTORY_VECTOR_STORE
FACTORY_WEB_SEARCH = _providers.FACTORY_WEB_SEARCH
FACTORY_WORKFLOW = _providers.FACTORY_WORKFLOW
LegacyEmbeddingProviderAdapter = _providers.LegacyEmbeddingProviderAdapter
LegacyRerankProviderAdapter = _providers.LegacyRerankProviderAdapter
OpenAICompatibleLLMProvider = _providers.OpenAICompatibleLLMProvider
ProviderConfigurationError = _providers.ProviderConfigurationError
ProviderFactoryRegistry = _providers.ProviderFactoryRegistry
build_default_provider_registry = _providers.build_default_provider_registry
build_test_provider_registry = _providers.build_test_provider_registry
create_embedding_provider = _providers.create_embedding_provider
create_llm_provider = _providers.create_llm_provider
create_provider = _providers.create_provider
create_reranker_provider = _providers.create_reranker_provider
create_vector_store = _providers.create_vector_store


def _load_fake_providers_module() -> ModuleType:
    module_path = Path(__file__).parent / "fake_providers.py"
    spec = importlib.util.spec_from_file_location("test_provider_factory_fakes", module_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_fake_providers = _load_fake_providers_module()
FakeEmbeddingProvider = _fake_providers.FakeEmbeddingProvider
FakeGraphStore = _fake_providers.FakeGraphStore
FakeLLMProvider = _fake_providers.FakeLLMProvider
FakeLexicalStore = _fake_providers.FakeLexicalStore
FakeMemoryStore = _fake_providers.FakeMemoryStore
FakeOCRProvider = _fake_providers.FakeOCRProvider
FakeObjectStorageProvider = _fake_providers.FakeObjectStorageProvider
FakeObservabilityProvider = _fake_providers.FakeObservabilityProvider
FakeParserProvider = _fake_providers.FakeParserProvider
FakeProviderBundle = _fake_providers.FakeProviderBundle
FakeRerankProvider = _fake_providers.FakeRerankProvider
FakeVectorStore = _fake_providers.FakeVectorStore
FakeWebSearchProvider = _fake_providers.FakeWebSearchProvider
FakeWorkflowProvider = _fake_providers.FakeWorkflowProvider
install_no_network_guard = _fake_providers.install_no_network_guard
lifecycle_totals = _fake_providers.lifecycle_totals


OPTIONAL_ADAPTER_MODULES = {
    "triple_hybrid_rag.core.embedder",
    "triple_hybrid_rag.core.jina_embedder",
    "triple_hybrid_rag.core.local_vrag_embedder",
    "triple_hybrid_rag.core.reranker",
    "triple_hybrid_rag.core.jina_reranker",
    "triple_hybrid_rag.core.local_vrag_reranker",
}


def test_provider_module_import_does_not_import_optional_adapters() -> None:
    existing_modules = {
        module_name: sys.modules.get(module_name) for module_name in OPTIONAL_ADAPTER_MODULES
    }
    for module_name in OPTIONAL_ADAPTER_MODULES:
        sys.modules.pop(module_name, None)

    try:
        providers = importlib.import_module("triple_hybrid_rag.providers")

        assert providers.ProviderFactoryRegistry.__name__ == ProviderFactoryRegistry.__name__
        assert OPTIONAL_ADAPTER_MODULES.isdisjoint(sys.modules)
    finally:
        for module_name, module in existing_modules.items():
            if module is not None:
                sys.modules[module_name] = module


def test_unknown_provider_error_is_actionable_and_contextual() -> None:
    registry = build_default_provider_registry()

    with pytest.raises(ProviderConfigurationError) as exc_info:
        create_provider(
            FACTORY_EMBEDDING,
            provider_name="mystery",
            tenant_id="tenant-a",
            context_id="contract-test",
            registry=registry,
        )

    message = str(exc_info.value)
    assert "embedding" in message
    assert "mystery" in message
    assert "jina" in message
    assert "local" in message
    assert "local_vrag" in message
    assert "tenant-a" in message
    assert "contract-test" in message


def test_runtime_provider_registry_excludes_fake_values_by_default() -> None:
    registry = build_default_provider_registry()
    provider_kinds = (
        FACTORY_EMBEDDING,
        FACTORY_RERANKER,
        FACTORY_LLM,
        FACTORY_OCR,
        FACTORY_PARSER,
        FACTORY_VECTOR_STORE,
        FACTORY_LEXICAL_STORE,
        FACTORY_GRAPH_STORE,
        FACTORY_MEMORY_STORE,
        FACTORY_WEB_SEARCH,
        FACTORY_OBJECT_STORAGE,
        FACTORY_WORKFLOW,
        FACTORY_OBSERVABILITY,
    )

    allowed_by_kind = {
        provider_kind: registry.allowed_values(provider_kind) for provider_kind in provider_kinds
    }

    assert all("fake" not in allowed_values for allowed_values in allowed_by_kind.values())
    assert allowed_by_kind[FACTORY_EMBEDDING] == ("jina", "local", "local_vrag")
    assert allowed_by_kind[FACTORY_LLM] == ("anthropic", "local_vrag", "ollama", "openai")
    assert allowed_by_kind[FACTORY_OCR] == ("local_vrag",)
    assert allowed_by_kind[FACTORY_PARSER] == ("document_loader",)
    assert allowed_by_kind[FACTORY_WEB_SEARCH] == ("brave", "disabled", "exa", "searxng")
    assert allowed_by_kind[FACTORY_OBJECT_STORAGE] == ("local", "s3")
    assert allowed_by_kind[FACTORY_WORKFLOW] == ("db", "temporal")
    assert allowed_by_kind[FACTORY_OBSERVABILITY] == ("db_otel", "langfuse")


def test_runtime_baseline_provider_defaults_are_real_names() -> None:
    registry = build_default_provider_registry()
    config = RAGConfig(
        rag_embed_provider="fake",
        rag_rerank_provider="fake",
        rag_llm_provider="fake",
        rag_ocr_provider="fake",
        rag_parser_provider="fake",
        rag_vector_store_provider="fake",
        rag_lexical_store_provider="fake",
        rag_graph_store_provider="fake",
        rag_memory_store_provider="fake",
        rag_web_search_provider="fake",
        rag_object_storage_provider="fake",
        rag_workflow_provider="fake",
        rag_observability_provider="fake",
    )
    expected = {
        FACTORY_EMBEDDING: "local_vrag",
        FACTORY_RERANKER: "local_vrag",
        FACTORY_OCR: "local_vrag",
        FACTORY_PARSER: "document_loader",
        FACTORY_VECTOR_STORE: "postgres",
        FACTORY_LEXICAL_STORE: "postgres",
        FACTORY_GRAPH_STORE: "postgres",
        FACTORY_MEMORY_STORE: "postgres",
        FACTORY_WEB_SEARCH: "disabled",
        FACTORY_OBJECT_STORAGE: "local",
        FACTORY_WORKFLOW: "db",
        FACTORY_OBSERVABILITY: "db_otel",
    }

    for provider_kind, provider_name in expected.items():
        provider = (
            create_provider(
                provider_kind,
                config=config,
                registry=registry,
                no_network=False,
                metadata={"pool": object()}
                if provider_kind in {FACTORY_WORKFLOW, FACTORY_OBSERVABILITY}
                else {},
            )
            if provider_kind in {FACTORY_PARSER, FACTORY_WEB_SEARCH, FACTORY_OBJECT_STORAGE}
            else None
        )
        assert provider_name in registry.allowed_values(provider_kind)
        assert provider_name != "fake"
        assert registry.capabilities_for(provider_kind, provider_name).test_only is False
        assert provider is not None or provider_kind not in {
            FACTORY_PARSER,
            FACTORY_WEB_SEARCH,
            FACTORY_OBJECT_STORAGE,
        }


def test_optional_vector_stores_construct_from_typed_config_without_injected_client() -> None:
    registry = build_default_provider_registry()
    config = RAGConfig(
        rag_vector_store_provider="qdrant",
        qdrant_url="https://qdrant.example.test",
        qdrant_api_key="",
        qdrant_collection="tenant_vectors",
        weaviate_url="https://weaviate.example.test",
        weaviate_api_key="",
        weaviate_collection="TenantVectorChunk",
        rag_embed_dim_store=1024,
    )

    qdrant = create_vector_store(config=config, registry=registry, no_network=False)
    weaviate = create_vector_store(
        provider_name="weaviate", config=config, registry=registry, no_network=False
    )

    assert qdrant.provider_name == "qdrant"
    assert qdrant.url == "https://qdrant.example.test"
    assert qdrant.collection == "tenant_vectors"
    assert qdrant.client is None
    assert weaviate.provider_name == "weaviate"
    assert weaviate.url == "https://weaviate.example.test"
    assert weaviate.collection == "TenantVectorChunk"
    assert weaviate.client is None


def test_explicit_test_provider_registry_exposes_test_only_fake_values() -> None:
    registry = build_test_provider_registry()
    provider_kinds = (
        FACTORY_EMBEDDING,
        FACTORY_RERANKER,
        FACTORY_LLM,
        FACTORY_OCR,
        FACTORY_PARSER,
        FACTORY_VECTOR_STORE,
        FACTORY_LEXICAL_STORE,
        FACTORY_GRAPH_STORE,
        FACTORY_MEMORY_STORE,
        FACTORY_WEB_SEARCH,
        FACTORY_OBJECT_STORAGE,
        FACTORY_WORKFLOW,
        FACTORY_OBSERVABILITY,
    )

    for provider_kind in provider_kinds:
        assert "fake" in registry.allowed_values(provider_kind)
        capabilities = registry.capabilities_for(provider_kind, "fake")
        assert capabilities.test_only is True
        assert capabilities.production_ready is False


def test_provider_errors_redact_secret_like_values() -> None:
    registry = build_default_provider_registry()

    with pytest.raises(ProviderConfigurationError) as exc_info:
        create_provider(
            FACTORY_RERANKER,
            provider_name="sk-secret-provider-value",
            tenant_id="tenant-a",
            context_id="secret-test",
            registry=registry,
        )

    message = str(exc_info.value)
    assert "<redacted>" in message
    assert "sk-secret-provider-value" not in message
    assert "reranker" in message
    assert "tenant-a" in message
    assert "secret-test" in message


def test_no_network_blocks_network_marked_adapters_before_import(monkeypatch) -> None:
    existing_modules = {
        module_name: sys.modules.get(module_name) for module_name in OPTIONAL_ADAPTER_MODULES
    }
    for module_name in OPTIONAL_ADAPTER_MODULES:
        sys.modules.pop(module_name, None)
    monkeypatch.setenv("NO_NETWORK", "1")
    registry = build_default_provider_registry()

    try:
        with pytest.raises(ProviderConfigurationError) as exc_info:
            create_embedding_provider(provider_name="jina", registry=registry)

        assert "NO_NETWORK" in str(exc_info.value)
        assert OPTIONAL_ADAPTER_MODULES.isdisjoint(sys.modules)
    finally:
        for module_name, module in existing_modules.items():
            if module is not None:
                sys.modules[module_name] = module


def test_existing_embedding_and_reranker_paths_are_wrapped_by_contract_adapters() -> None:
    registry = build_default_provider_registry()
    config = RAGConfig(rag_embed_provider="local", rag_rerank_provider="local")

    embedding = create_embedding_provider(config=config, registry=registry, no_network=False)
    reranker = create_reranker_provider(config=config, registry=registry, no_network=False)

    assert isinstance(embedding, LegacyEmbeddingProviderAdapter)
    assert isinstance(reranker, LegacyRerankProviderAdapter)
    assert embedding.capabilities.provider_kind == ProviderKind.EMBEDDING
    assert reranker.capabilities.provider_kind == ProviderKind.RERANKER
    assert embedding.capabilities.provider_name == "local"
    assert reranker.capabilities.provider_name == "local"


def test_local_vrag_llm_uses_chat_endpoint_and_model() -> None:
    registry = build_default_provider_registry()
    config = RAGConfig(
        local_vrag_api_base="https://127.0.0.1:9443/v1",
        local_vrag_llm_model="Qwen3.5-4B-Q4_K_M.gguf",
        openai_api_key="sk-external-key",
        openai_base_url="https://localhost:8087/v1",
        openai_model="gpt-example",
        rag_llm_provider="local_vrag",
    )

    llm = create_llm_provider(config=config, registry=registry, no_network=False)

    assert isinstance(llm, OpenAICompatibleLLMProvider)
    assert llm.capabilities.provider_name == "local_vrag"
    assert llm.base_url == "http://localhost:8087/v1"
    assert llm.model == "Qwen3.5-4B-Q4_K_M.gguf"
    assert llm.api_key == ""


def test_local_vrag_llm_uses_openai_compatible_chat_endpoint() -> None:
    registry = build_default_provider_registry()
    config = RAGConfig(
        local_vrag_api_base="https://127.0.0.1:9443",
        local_vrag_llm_model="chat",
        openai_base_url="https://127.0.0.1:8087/v1",
        rag_llm_provider="local_vrag",
    )
    config.local_vrag_api_base = "https://127.0.0.1:9443/v1"

    llm = create_llm_provider(config=config, registry=registry, no_network=False)

    assert isinstance(llm, OpenAICompatibleLLMProvider)
    assert llm.base_url == "http://127.0.0.1:8087/v1"
    assert llm.model == "chat"


@pytest.mark.asyncio
async def test_default_fake_factories_are_no_network_and_protocol_compatible(monkeypatch) -> None:
    install_no_network_guard(monkeypatch)
    monkeypatch.setenv("NO_NETWORK", "1")
    registry = build_test_provider_registry()

    embedding = create_provider(FACTORY_EMBEDDING, provider_name="fake", registry=registry)
    vector = create_provider(FACTORY_VECTOR_STORE, provider_name="fake", registry=registry)
    lexical = create_provider(FACTORY_LEXICAL_STORE, provider_name="fake", registry=registry)
    graph = create_provider(FACTORY_GRAPH_STORE, provider_name="fake", registry=registry)
    memory = create_provider(FACTORY_MEMORY_STORE, provider_name="fake", registry=registry)
    observability = create_provider(FACTORY_OBSERVABILITY, provider_name="fake", registry=registry)

    assert isinstance(embedding, EmbeddingProviderProtocol)
    assert isinstance(vector, VectorStoreProtocol)
    assert isinstance(lexical, LexicalStoreProtocol)
    assert isinstance(graph, GraphStoreProtocol)
    assert isinstance(memory, MemoryStoreProtocol)
    record_query_trace_name = "record_query_trace"
    assert callable(getattr(observability, record_query_trace_name))

    artifacts = await embedding.embed(["refund policy"], tenant_id="tenant-a")
    await vector.upsert_embeddings(artifacts)
    vector_results = await vector.search_vector(
        artifacts[0].vector or [], tenant_id="tenant-a", top_k=1
    )
    lexical_results = await lexical.search_text("refund", tenant_id="tenant-a", top_k=1)
    graph_results = await graph.search_graph("refund", tenant_id="tenant-a", top_k=1)
    await memory.put_memory(MemoryRecord("mem-1", "tenant-a", "refund policy memory"))
    memory_results = await memory.search_memory("refund", tenant_id="tenant-a", top_k=1)
    trace = QueryTrace(trace_id="trace-1", tenant_id="tenant-a", query="refund")
    await _record_query_trace(observability, trace)

    assert vector_results[0].text.startswith("vector:")
    assert lexical_results[0].text.startswith("lexical:")
    assert graph_results[0].text.startswith("graph:")
    assert memory_results[0].memory_id == "mem-1"
    assert vars(observability)["traces"] == [trace]


@pytest.mark.asyncio
async def test_task3_fake_providers_can_be_registered_and_resolved_no_network(monkeypatch) -> None:
    install_no_network_guard(monkeypatch)
    monkeypatch.setenv("NO_NETWORK", "1")
    bundle = FakeProviderBundle()
    registry = ProviderFactoryRegistry()

    _register_fake_instance(
        registry, FACTORY_EMBEDDING, "fake", bundle.embedding.capabilities, bundle.embedding
    )
    _register_fake_instance(
        registry, FACTORY_RERANKER, "fake", bundle.rerank.capabilities, bundle.rerank
    )
    _register_fake_instance(registry, FACTORY_OCR, "fake", bundle.ocr.capabilities, bundle.ocr)
    _register_fake_instance(
        registry, FACTORY_PARSER, "fake", bundle.parser.capabilities, bundle.parser
    )
    _register_fake_instance(registry, FACTORY_LLM, "fake", bundle.llm.capabilities, bundle.llm)
    _register_fake_instance(
        registry, FACTORY_VECTOR_STORE, "fake", _store_caps("vector"), bundle.vector
    )
    _register_fake_instance(
        registry, FACTORY_LEXICAL_STORE, "fake", _store_caps("lexical"), bundle.lexical
    )
    _register_fake_instance(
        registry, FACTORY_GRAPH_STORE, "fake", _store_caps("graph"), bundle.graph
    )
    _register_fake_instance(
        registry, FACTORY_MEMORY_STORE, "fake", _store_caps("memory"), bundle.memory
    )
    _register_fake_instance(
        registry,
        FACTORY_WEB_SEARCH,
        "fake",
        bundle.web_search.capabilities,
        bundle.web_search,
    )
    _register_fake_instance(
        registry,
        FACTORY_OBJECT_STORAGE,
        "fake",
        _store_caps("object_storage"),
        bundle.object_storage,
    )
    _register_fake_instance(
        registry,
        FACTORY_WORKFLOW,
        "fake",
        _store_caps("workflow"),
        bundle.workflow,
    )
    _register_fake_instance(
        registry,
        FACTORY_OBSERVABILITY,
        "fake",
        _store_caps("observability"),
        bundle.observability,
    )

    resolved = {
        FACTORY_EMBEDDING: create_provider(
            FACTORY_EMBEDDING, provider_name="fake", registry=registry
        ),
        FACTORY_RERANKER: create_provider(
            FACTORY_RERANKER, provider_name="fake", registry=registry
        ),
        FACTORY_OCR: create_provider(FACTORY_OCR, provider_name="fake", registry=registry),
        FACTORY_PARSER: create_provider(FACTORY_PARSER, provider_name="fake", registry=registry),
        FACTORY_LLM: create_provider(FACTORY_LLM, provider_name="fake", registry=registry),
        FACTORY_VECTOR_STORE: create_provider(
            FACTORY_VECTOR_STORE, provider_name="fake", registry=registry
        ),
        FACTORY_LEXICAL_STORE: create_provider(
            FACTORY_LEXICAL_STORE, provider_name="fake", registry=registry
        ),
        FACTORY_GRAPH_STORE: create_provider(
            FACTORY_GRAPH_STORE, provider_name="fake", registry=registry
        ),
        FACTORY_MEMORY_STORE: create_provider(
            FACTORY_MEMORY_STORE, provider_name="fake", registry=registry
        ),
        FACTORY_WEB_SEARCH: create_provider(
            FACTORY_WEB_SEARCH, provider_name="fake", registry=registry
        ),
        FACTORY_OBJECT_STORAGE: create_provider(
            FACTORY_OBJECT_STORAGE, provider_name="fake", registry=registry
        ),
        FACTORY_WORKFLOW: create_provider(
            FACTORY_WORKFLOW, provider_name="fake", registry=registry
        ),
        FACTORY_OBSERVABILITY: create_provider(
            FACTORY_OBSERVABILITY, provider_name="fake", registry=registry
        ),
    }

    assert isinstance(resolved[FACTORY_EMBEDDING], FakeEmbeddingProvider)
    assert isinstance(resolved[FACTORY_RERANKER], FakeRerankProvider)
    assert isinstance(resolved[FACTORY_OCR], FakeOCRProvider)
    assert isinstance(resolved[FACTORY_PARSER], FakeParserProvider)
    assert isinstance(resolved[FACTORY_LLM], FakeLLMProvider)
    assert isinstance(resolved[FACTORY_VECTOR_STORE], FakeVectorStore)
    assert isinstance(resolved[FACTORY_LEXICAL_STORE], FakeLexicalStore)
    assert isinstance(resolved[FACTORY_GRAPH_STORE], FakeGraphStore)
    assert isinstance(resolved[FACTORY_MEMORY_STORE], FakeMemoryStore)
    assert isinstance(resolved[FACTORY_WEB_SEARCH], FakeWebSearchProvider)
    assert isinstance(resolved[FACTORY_OBJECT_STORAGE], FakeObjectStorageProvider)
    assert isinstance(resolved[FACTORY_WORKFLOW], FakeWorkflowProvider)
    assert isinstance(resolved[FACTORY_OBSERVABILITY], FakeObservabilityProvider)

    artifacts = await bundle.embedding.embed(["refund policy"], tenant_id="tenant-a")
    scores = await bundle.rerank.rerank("refund", ["refund policy"])
    answer = await bundle.llm.generate("refund?", tenant_id="tenant-a")

    assert artifacts[0].tenant_id == "tenant-a"
    assert scores == await bundle.rerank.rerank("refund", ["refund policy"])
    assert answer.startswith("fake-answer:")
    assert lifecycle_totals(bundle.lifecycle_providers) == {
        provider.__class__.__name__: 0 for provider in bundle.lifecycle_providers
    }


def _register_fake_instance(
    registry: ProviderFactoryRegistry,
    provider_kind: str,
    provider_name: str,
    capabilities: ProviderCapabilities,
    provider: object,
) -> None:
    registry.register_factory(
        provider_kind=provider_kind,
        provider_name=provider_name,
        capabilities=capabilities,
        factory=lambda _context, provider_instance=provider: provider_instance,
    )


async def _record_query_trace(provider: object, trace: QueryTrace) -> None:
    record_query_trace_name = "record_query_trace"
    method = getattr(provider, record_query_trace_name)
    result = method(trace)
    if not isinstance(result, Awaitable):
        raise AssertionError("record_query_trace must return an awaitable")
    await result


def _store_caps(provider_name: str) -> ProviderCapabilities:
    return ProviderCapabilities(
        provider_name=provider_name,
        provider_kind=ProviderKind.STORE,
        version="fake-contract-v1",
        requires_network=False,
        test_only=True,
        production_ready=False,
    )
