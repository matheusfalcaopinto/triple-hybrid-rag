from __future__ import annotations

import importlib.util
import os
import socket
import sys
from pathlib import Path
from types import ModuleType

import pytest

from triple_hybrid_rag.contracts import (
    ArtifactKind,
    EmbeddingProviderProtocol,
    GraphStoreProtocol,
    MemoryRecord,
    MemoryStoreProtocol,
    PolicyCheck,
    PolicyCheckerProtocol,
    PolicyDecision,
    ProviderProtocol,
    QueryTrace,
    QueryTraceSinkProtocol,
    VectorStoreProtocol,
)
from triple_hybrid_rag.types import SearchResult


def _load_fake_providers() -> ModuleType:
    module_path = Path(__file__).with_name("fake_providers.py")
    spec = importlib.util.spec_from_file_location("contract_fake_providers", module_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_fake_providers = _load_fake_providers()
_fake_provider_items = vars(_fake_providers)
FIXED_CREATED_AT = _fake_provider_items["FIXED_CREATED_AT"]
FakeCheckpointStore = _fake_provider_items["FakeCheckpointStore"]
FakeEmbedder = _fake_provider_items["FakeEmbedder"]
FakeLLMProvider = _fake_provider_items["FakeLLMProvider"]
FakeOCRProvider = _fake_provider_items["FakeOCRProvider"]
FakeProviderBundle = _fake_provider_items["FakeProviderBundle"]
FakeRedisCache = _fake_provider_items["FakeRedisCache"]
FakeReranker = _fake_provider_items["FakeReranker"]
FakeSearchProvider = _fake_provider_items["FakeSearchProvider"]
FakeWebFetcher = _fake_provider_items["FakeWebFetcher"]
NetworkCallBlockedError = _fake_provider_items["NetworkCallBlockedError"]
install_no_network_guard = _fake_provider_items["install_no_network_guard"]
lifecycle_totals = _fake_provider_items["lifecycle_totals"]


EXTERNAL_SERVICE_ENV_NAMES = (
    "JINA_API_KEY",
    "OPENAI_API_KEY",
    "BRAVE_API_KEY",
    "EXA_API_KEY",
    "SEARXNG_URL",
    "NEO4J_URI",
    "QDRANT_URL",
    "TEMPORAL_ADDRESS",
)


@pytest.fixture(autouse=True)
def _guard_no_network(monkeypatch: pytest.MonkeyPatch) -> None:
    if os.environ.get("NO_NETWORK") == "1":
        install_no_network_guard(monkeypatch)


def test_no_network_guard_blocks_real_socket_attempts(monkeypatch: pytest.MonkeyPatch) -> None:
    install_no_network_guard(monkeypatch)

    with pytest.raises(NetworkCallBlockedError):
        socket.create_connection(("127.0.0.1", 9), timeout=0.01)


def test_fake_provider_capabilities_are_sdk_free_and_keyless(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for env_name in EXTERNAL_SERVICE_ENV_NAMES:
        monkeypatch.delenv(env_name, raising=False)

    bundle = FakeProviderBundle()
    providers = [
        bundle.embedder,
        bundle.reranker,
        bundle.embedding,
        bundle.rerank,
        bundle.ocr,
        bundle.parser,
        bundle.llm,
        bundle.redis_cache,
        bundle.web_fetcher,
        bundle.checkpoint_store,
        bundle.search,
        bundle.web_search,
    ]

    assert all(isinstance(provider, ProviderProtocol) for provider in providers)
    assert all(provider.capabilities.requires_network is False for provider in providers)
    assert all(provider.capabilities.test_only is True for provider in providers)
    assert all(provider.capabilities.production_ready is False for provider in providers)
    assert all(provider.capabilities.version == "fake-contract-v1" for provider in providers)
    assert all(os.environ.get(env_name) is None for env_name in EXTERNAL_SERVICE_ENV_NAMES)
    assert lifecycle_totals(bundle.lifecycle_providers) == {
        provider.__class__.__name__: 0 for provider in bundle.lifecycle_providers
    }


async def test_embedding_rerank_ocr_parser_and_llm_outputs_are_deterministic() -> None:
    bundle = FakeProviderBundle()

    first_embeddings = await bundle.embedding.embed(["alpha", "beta"], tenant_id="tenant-a")
    second_embeddings = await bundle.embedding.embed(["alpha", "beta"], tenant_id="tenant-a")
    first_scores = await bundle.rerank.rerank("refund", ["receipt required", "unrelated"])
    second_scores = await bundle.rerank.rerank("refund", ["receipt required", "unrelated"])
    first_page = await bundle.ocr.ocr_image(b"fake-image", tenant_id="tenant-a")
    second_page = await bundle.ocr.ocr_image(b"fake-image", tenant_id="tenant-a")
    first_receipt, first_pages = await bundle.parser.parse_document(
        b"refund policy", tenant_id="tenant-a"
    )
    second_receipt, second_pages = await bundle.parser.parse_document(
        b"refund policy", tenant_id="tenant-a"
    )
    first_answer = await bundle.llm.generate(
        "What is required?", tenant_id="tenant-a", context=["receipt"]
    )
    second_answer = await bundle.llm.generate(
        "What is required?", tenant_id="tenant-a", context=["receipt"]
    )

    assert first_embeddings == second_embeddings
    assert first_embeddings[0].dimensions == 6
    assert first_embeddings[0].created_at == FIXED_CREATED_AT
    assert first_scores == second_scores
    assert first_scores[0] != first_scores[1]
    assert first_page == second_page
    assert first_page.metadata["text"].startswith("Fake OCR text")
    assert first_receipt == second_receipt
    assert first_pages == second_pages
    assert first_answer == second_answer
    assert first_answer.startswith("fake-answer:")
    assert set(lifecycle_totals(bundle.lifecycle_providers).values()) == {0}


async def test_required_shared_fake_provider_suite_is_controlled_and_logged() -> None:
    embedder = FakeEmbedder(dimensions=3)
    reranker = FakeReranker()
    ocr = FakeOCRProvider()
    llm = FakeLLMProvider()
    cache = FakeRedisCache()
    fetcher = FakeWebFetcher()
    checkpoint_store = FakeCheckpointStore()
    search = FakeSearchProvider(provider_name="brave")

    llm.set_response("Summarize", "controlled answer", model="fake-model")
    embedder.set_response("controlled text", [0.1, 0.2, 0.3])
    reranker.set_response("refund", ["doc-a", "doc-b"], [0.9, 0.1])
    ocr.set_response(b"page-image", "controlled OCR text")
    fetcher.set_response("https://example.test/page", "<html>fixture</html>")
    search.set_response(
        "refund policy",
        [
            {
                "provider": "brave",
                "title": "Controlled result",
                "url": "https://example.test/result",
                "snippet": "fixture snippet",
            }
        ],
    )

    embeddings = await embedder.embed(["controlled text"], tenant_id="tenant-a")
    scores = await reranker.rerank("refund", ["doc-a", "doc-b"])
    page = await ocr.ocr_image(b"page-image", tenant_id="tenant-a")
    answer = await llm.generate("Summarize", tenant_id="tenant-a", model="fake-model")
    await cache.set("answer", {"text": answer}, ttl_seconds=30)
    cached = await cache.get("answer")
    html = await fetcher.fetch("https://example.test/page")
    await checkpoint_store.save("checkpoint-1", {"step": 2, "done": False})
    checkpoint = await checkpoint_store.load("checkpoint-1")
    search_results = await search.search("refund policy", tenant_id="tenant-a", top_k=3)

    assert embeddings[0].vector == [0.1, 0.2, 0.3]
    assert scores == [0.9, 0.1]
    assert page.metadata["text"] == "controlled OCR text"
    assert answer == "controlled answer"
    assert cached == {"text": "controlled answer"}
    assert html == "<html>fixture</html>"
    assert checkpoint == {"step": 2, "done": False}
    assert search_results == [
        {
            "provider": "brave",
            "title": "Controlled result",
            "url": "https://example.test/result",
            "snippet": "fixture snippet",
        }
    ]
    assert embedder.get_call_log()[0]["operation"] == "embed"
    assert llm.get_call_log()[0] == {
        "operation": "generate",
        "prompt": "Summarize",
        "tenant_id": "tenant-a",
        "model": "fake-model",
    }


async def test_fake_provider_injected_failure_is_raised_once() -> None:
    embedder = FakeEmbedder()
    embedder.inject_failure(RuntimeError("boom"))

    with pytest.raises(RuntimeError, match="boom"):
        await embedder.embed(["alpha"], tenant_id="tenant-a")

    embeddings = await embedder.embed(["alpha"], tenant_id="tenant-a")

    assert len(embeddings) == 1
    assert [call["operation"] for call in embedder.get_call_log()] == ["embed", "embed"]


async def test_fake_redis_cache_ttl_expires_without_redis() -> None:
    cache = FakeRedisCache()

    await cache.set("short", "value", ttl_seconds=-1)
    await cache.set("long", "value", ttl_seconds=30)

    assert await cache.get("short") is None
    assert await cache.get("long") == "value"


async def test_all_fake_providers_pass_contracts() -> None:
    bundle = FakeProviderBundle()
    observability = bundle.observability
    trace_sink: object = observability

    assert isinstance(bundle.embedding, EmbeddingProviderProtocol)
    assert isinstance(bundle.vector, VectorStoreProtocol)
    assert isinstance(bundle.graph, GraphStoreProtocol)
    assert isinstance(bundle.memory, MemoryStoreProtocol)
    assert isinstance(bundle.policy, PolicyCheckerProtocol)
    assert isinstance(trace_sink, QueryTraceSinkProtocol)

    embeddings = await bundle.embedding.embed(["refund receipt"], tenant_id="tenant-a")
    await bundle.vector.upsert_embeddings(embeddings)
    vector_results = await bundle.vector.search_vector(
        embeddings[0].vector or [],
        tenant_id="tenant-a",
        top_k=1,
    )
    lexical_results = await bundle.lexical.search_text(
        "refund receipt", tenant_id="tenant-a", top_k=1
    )
    graph_results = await bundle.graph.search_graph("refund", tenant_id="tenant-a", top_k=1)
    evidence = await bundle.graph.evidence_for_owner(
        tenant_id="tenant-a",
        owner_type=ArtifactKind.RELATION,
        owner_id="relation-refunds",
    )
    await bundle.memory.put_memory(
        MemoryRecord(memory_id="memory-1", tenant_id="tenant-a", text="refund receipt")
    )
    memories = await bundle.memory.search_memory("refund", tenant_id="tenant-a", top_k=1)
    evaluated = await bundle.policy.evaluate(
        PolicyCheck(
            check_id="check-1",
            tenant_id="tenant-a",
            resource_type=ArtifactKind.CHUNK,
            resource_id="chunk-1",
            subject="user:reader",
            action="read",
            decision=PolicyDecision.ALLOW,
        )
    )

    assert isinstance(vector_results[0], SearchResult)
    assert isinstance(lexical_results[0], SearchResult)
    assert isinstance(graph_results[0], SearchResult)
    assert vector_results == await bundle.vector.search_vector(
        embeddings[0].vector or [], tenant_id="tenant-a", top_k=1
    )
    assert evidence[0].citation_label == "[F1]"
    assert memories[0].memory_id == "memory-1"
    assert evaluated.decision == PolicyDecision.ALLOW

    web_results = await bundle.web_search.search("refund policy", tenant_id="tenant-a", top_k=2)
    object_ref = await bundle.object_storage.put_object(
        b"blob", tenant_id="tenant-a", name="blob.txt"
    )
    workflow_run = await bundle.workflow.run_workflow(
        "ingest",
        {"document_id": "doc-refunds"},
        tenant_id="tenant-a",
    )
    trace = QueryTrace(
        trace_id="trace-1",
        tenant_id="tenant-a",
        query="refund policy",
        steps=[observability.span("retrieve")],
        created_at=FIXED_CREATED_AT,
    )
    await observability.record_query_trace(trace)
    await observability.record_metric("fake_latency_ms", 1.0, labels={"provider": "fake"})

    assert web_results == await bundle.web_search.search(
        "refund policy", tenant_id="tenant-a", top_k=2
    )
    assert await bundle.object_storage.get_object(object_ref) == b"blob"
    assert workflow_run == bundle.workflow.runs[0]
    assert observability.traces == [trace]
    assert observability.metrics == [("fake_latency_ms", 1.0, {"provider": "fake"})]
    assert set(lifecycle_totals(bundle.lifecycle_providers).values()) == {0}


async def test_no_lifecycle_calls_during_normal_operations() -> None:
    bundle = FakeProviderBundle()

    await bundle.embedding.embed(["alpha"], tenant_id="tenant-a")
    await bundle.rerank.rerank("alpha", ["document"])
    await bundle.ocr.ocr_image(b"image", tenant_id="tenant-a")
    await bundle.parser.parse_document(b"document", tenant_id="tenant-a")
    await bundle.llm.generate("prompt", tenant_id="tenant-a")
    await bundle.web_search.search("query", tenant_id="tenant-a")
    await bundle.object_storage.put_object(b"object", tenant_id="tenant-a", name="object.bin")
    await bundle.workflow.run_workflow("workflow", {}, tenant_id="tenant-a")
    await bundle.observability.record_query_trace(
        QueryTrace(trace_id="trace-1", tenant_id="tenant-a", query="query")
    )

    assert set(lifecycle_totals(bundle.lifecycle_providers).values()) == {0}

    await bundle.embedding.load()
    await bundle.embedding.start()
    await bundle.embedding.stop()
    await bundle.embedding.unload()

    assert bundle.embedding.lifecycle.load == 1
    assert bundle.embedding.lifecycle.start == 1
    assert bundle.embedding.lifecycle.stop == 1
    assert bundle.embedding.lifecycle.unload == 1
