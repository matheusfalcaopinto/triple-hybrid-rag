from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any

import pytest

from triple_hybrid_rag.contracts import (
    ArtifactKind,
    ChunkArtifact,
    ChunkFamily,
    Citation,
    DocumentReceipt,
    EmbeddingArtifact,
    EmbeddingProviderProtocol,
    EvidenceLink,
    GraphStoreProtocol,
    LexicalStoreProtocol,
    MemoryRecord,
    MemoryStoreProtocol,
    PageArtifact,
    PageRange,
    PolicyCheck,
    PolicyCheckerProtocol,
    PolicyDecision,
    ProviderCapabilities,
    ProviderKind,
    QueryTrace,
    QueryTraceSinkProtocol,
    QueryTraceStep,
    SpanOffsets,
    TraceStepStatus,
    VectorStoreProtocol,
)
from triple_hybrid_rag.types import SearchResult


def _created_at() -> datetime:
    return datetime(2026, 4, 28, 12, 0, 0)


def _evidence_link() -> EvidenceLink:
    return EvidenceLink(
        evidence_id="evidence-1",
        tenant_id="tenant-a",
        owner_type=ArtifactKind.RELATION,
        owner_id="relation-7",
        document_id="doc-1",
        chunk_id="chunk-1",
        span_offsets=SpanOffsets(page_start=3, page_end=4, char_start=128, char_end=256),
        weight=0.87,
        extractor_id="extractor-layout-v1",
        model_id="fact-model-v2",
        provider="local",
        provider_version="2026.04",
        citation_label="[A]",
        created_at=_created_at(),
        metadata={"confidence": 0.91},
    )


def test_evidence_and_citation_contract_round_trip() -> None:
    evidence = _evidence_link()
    citation = Citation(
        citation_id="citation-1",
        tenant_id="tenant-a",
        label="[A]",
        evidence_links=[evidence],
        document_id="doc-1",
        chunk_id="chunk-1",
        page_range=PageRange(page_start=3, page_end=4),
        quoted_text="A cited passage with exact offsets.",
        title="Policy Manual",
        source_uri="file:///policies/manual.pdf",
        created_at=_created_at(),
    )

    decoded = Citation.from_json(citation.to_json())
    decoded_evidence = decoded.evidence_links[0]

    assert decoded.tenant_id == "tenant-a"
    assert decoded.document_id == "doc-1"
    assert decoded.chunk_id == "chunk-1"
    assert decoded.page_range.page_start == 3
    assert decoded.page_range.page_end == 4
    assert decoded.label == "[A]"
    assert decoded_evidence.tenant_id == "tenant-a"
    assert decoded_evidence.document_id == "doc-1"
    assert decoded_evidence.chunk_id == "chunk-1"
    assert decoded_evidence.span_offsets.page_start == 3
    assert decoded_evidence.span_offsets.page_end == 4
    assert decoded_evidence.span_offsets.char_start == 128
    assert decoded_evidence.span_offsets.char_end == 256
    assert decoded_evidence.owner_type == ArtifactKind.RELATION
    assert decoded_evidence.model_id == "fact-model-v2"
    assert decoded_evidence.provider == "local"
    assert decoded_evidence.provider_version == "2026.04"
    assert decoded_evidence.citation_label == "[A]"
    assert Citation.from_json(decoded.to_json()) == decoded


def test_embedding_contract_requires_model_dimensions() -> None:
    artifact = EmbeddingArtifact(
        embedding_id="embedding-1",
        owner_type=ArtifactKind.CHUNK,
        owner_id="chunk-1",
        tenant_id="tenant-a",
        document_id="doc-1",
        chunk_id="chunk-1",
        model_id="model-with-declared-dimensions",
        dimensions=3,
        normalized=True,
        provider="local",
        version="v1",
        created_at=_created_at(),
        vector=[0.1, 0.2, 0.3],
    )

    assert artifact.model_id == "model-with-declared-dimensions"
    assert artifact.dimensions == len(artifact.vector or [])
    assert artifact.normalized is True
    assert artifact.provider == "local"
    assert artifact.version == "v1"
    assert artifact.created_at == _created_at()

    with pytest.raises(ValueError, match="dimensions"):
        EmbeddingArtifact(
            embedding_id="embedding-bad-dimensions",
            owner_type=ArtifactKind.CHUNK,
            owner_id="chunk-1",
            tenant_id="tenant-a",
            model_id="model-without-dimensions",
            dimensions=0,
            normalized=False,
            provider="local",
            version="v1",
            created_at=_created_at(),
            vector=[0.1],
        )

    with pytest.raises(ValueError, match="vector length"):
        EmbeddingArtifact(
            embedding_id="embedding-mismatch",
            owner_type=ArtifactKind.CHUNK,
            owner_id="chunk-1",
            tenant_id="tenant-a",
            model_id="model-dynamic",
            dimensions=4,
            normalized=False,
            provider="local",
            version="v1",
            created_at=_created_at(),
            vector=[0.1, 0.2, 0.3],
        )


def test_artifact_trace_and_policy_contracts_cover_required_domains() -> None:
    receipt = DocumentReceipt(
        document_id="doc-1",
        tenant_id="tenant-a",
        source_uri="file:///policies/manual.pdf",
        checksum="sha256:abc",
        mime_type="application/pdf",
        language="en",
        version="1",
        status="completed",
        access_policy_id="policy-1",
        created_at=_created_at(),
    )
    page = PageArtifact(
        artifact_id="page-1",
        tenant_id=receipt.tenant_id,
        document_id=receipt.document_id,
        page_number=3,
        parser="docling",
        ocr_engine="local-ocr",
        layout_json={"blocks": 2},
        ocr_confidence=0.95,
        bbox_map={"span-1": [0, 0, 10, 10]},
        created_at=_created_at(),
    )
    chunk = ChunkArtifact(
        chunk_id="chunk-1",
        document_id=receipt.document_id,
        tenant_id=receipt.tenant_id,
        page_range=PageRange(page_start=page.page_number, page_end=page.page_number),
        heading_path=["Policies", "Refunds"],
        family=ChunkFamily.CHILD,
        text="Refunds require a receipt.",
        span_offsets=SpanOffsets(page_start=3, page_end=3, char_start=10, char_end=36),
        token_count=5,
        content_hash="hash-1",
    )
    trace = QueryTrace(
        trace_id="trace-1",
        tenant_id=receipt.tenant_id,
        query="What do refunds require?",
        steps=[
            QueryTraceStep(
                step_id="step-1",
                name="hybrid-retrieve",
                status=TraceStepStatus.COMPLETED,
                provider="fake-hybrid",
                duration_ms=1.5,
            )
        ],
        citations=[
            Citation(
                citation_id="citation-1",
                tenant_id=receipt.tenant_id,
                label="[A]",
                evidence_links=[_evidence_link()],
                document_id=receipt.document_id,
                chunk_id=chunk.chunk_id,
                page_range=chunk.page_range,
                quoted_text=chunk.text,
                created_at=_created_at(),
            )
        ],
        created_at=_created_at(),
    )
    check = PolicyCheck(
        check_id="check-1",
        tenant_id=receipt.tenant_id,
        resource_type=ArtifactKind.DOCUMENT,
        resource_id=receipt.document_id,
        subject="user:reader",
        action="read",
        decision=PolicyDecision.ALLOW,
        evaluated_at=_created_at(),
    )

    assert page.document_id == receipt.document_id
    assert chunk.family == ChunkFamily.CHILD
    assert trace.citations[0].evidence_links[0].citation_label == "[A]"
    assert check.decision == PolicyDecision.ALLOW


async def test_provider_and_store_protocols_accept_sdk_free_fakes() -> None:
    class FakeEmbeddingProvider:
        def __init__(self) -> None:
            self.capabilities = ProviderCapabilities(
                provider_name="fake-local",
                provider_kind=ProviderKind.EMBEDDING,
                version="test",
                input_modalities=["text"],
                output_modalities=["embedding"],
                supported_dimensions=[3, 5],
                supports_batch=True,
                requires_network=False,
            )
            self.closed = False

        async def embed(self, texts: Sequence[str], *, tenant_id: str) -> list[EmbeddingArtifact]:
            return [
                EmbeddingArtifact(
                    embedding_id=f"embedding-{index}",
                    owner_type=ArtifactKind.CHUNK,
                    owner_id=f"chunk-{index}",
                    tenant_id=tenant_id,
                    model_id="fake-model",
                    dimensions=3,
                    normalized=True,
                    provider=self.capabilities.provider_name,
                    version=self.capabilities.version,
                    created_at=_created_at(),
                    chunk_id=f"chunk-{index}",
                    vector=[float(index), 0.0, 1.0],
                )
                for index, _text in enumerate(texts)
            ]

        async def close(self) -> None:
            self.closed = True

    class FakeVectorStore:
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
            return [SearchResult(text=f"vector:{tenant_id}:{top_k}:{len(query_vector)}")]

    class FakeLexicalStore:
        async def search_text(
            self,
            query: str,
            *,
            tenant_id: str,
            top_k: int,
            filters: Mapping[str, Any] | None = None,
        ) -> list[SearchResult]:
            return [SearchResult(text=f"lexical:{tenant_id}:{query}:{top_k}")]

    class FakeGraphStore:
        async def search_graph(
            self,
            query: str,
            *,
            tenant_id: str,
            top_k: int,
            filters: Mapping[str, Any] | None = None,
        ) -> list[SearchResult]:
            return [SearchResult(text=f"graph:{tenant_id}:{query}:{top_k}")]

        async def evidence_for_owner(
            self,
            *,
            tenant_id: str,
            owner_type: ArtifactKind,
            owner_id: str,
        ) -> list[EvidenceLink]:
            evidence = _evidence_link()
            assert tenant_id == evidence.tenant_id
            assert owner_type == evidence.owner_type
            assert owner_id == evidence.owner_id
            return [evidence]

        async def neighborhood(
            self,
            center_entity_id: str,
            *,
            tenant_id: str,
            radius: int = 1,
            limit: int = 50,
            filters: Mapping[str, Any] | None = None,
        ) -> list[dict[str, Any]]:
            del center_entity_id, radius, filters
            return [{"tenant_id": tenant_id}][:limit]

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
            del source_entity_id, target_entity_id, max_depth, filters
            return [{"tenant_id": tenant_id}][:limit]

        async def temporal_slice(
            self,
            *,
            tenant_id: str,
            start_time: datetime,
            end_time: datetime,
            limit: int = 50,
            filters: Mapping[str, Any] | None = None,
        ) -> list[dict[str, Any]]:
            del start_time, end_time, filters
            return [{"tenant_id": tenant_id}][:limit]

    class FakeMemoryStore:
        def __init__(self) -> None:
            self.records: list[MemoryRecord] = []

        async def put_memory(self, memory: MemoryRecord) -> MemoryRecord:
            self.records.append(memory)
            return memory

        async def search_memory(
            self,
            query: str,
            *,
            tenant_id: str,
            top_k: int,
            subject_id: str | None = None,
            scopes: Sequence[str] | None = None,
            include_pending: bool = False,
            include_expired: bool = False,
            filters: Mapping[str, Any] | None = None,
        ) -> list[MemoryRecord]:
            del query, subject_id, scopes, include_pending, include_expired, filters
            return [record for record in self.records if record.tenant_id == tenant_id][:top_k]

        async def export_memory(
            self,
            *,
            tenant_id: str,
            subject_id: str,
            include_deleted: bool = False,
        ) -> list[MemoryRecord]:
            del include_deleted
            return [
                record
                for record in self.records
                if record.tenant_id == tenant_id and record.subject_id == subject_id
            ]

        async def delete_memory(
            self,
            *,
            tenant_id: str,
            subject_id: str,
            memory_ids: Sequence[str] | None = None,
            scopes: Sequence[str] | None = None,
            before: datetime | None = None,
        ) -> int:
            del tenant_id, subject_id, memory_ids, scopes, before
            return 0

        async def apply_retention(
            self,
            *,
            tenant_id: str,
            subject_id: str,
            now: datetime | None = None,
        ) -> int:
            del tenant_id, subject_id, now
            return 0

    class FakePolicyChecker:
        async def evaluate(self, check: PolicyCheck) -> PolicyCheck:
            return check

    class FakeTraceSink:
        def __init__(self) -> None:
            self.traces: list[QueryTrace] = []

        async def record_query_trace(self, trace: QueryTrace) -> None:
            self.traces.append(trace)

    provider = FakeEmbeddingProvider()
    vector_store = FakeVectorStore()
    lexical_store = FakeLexicalStore()
    graph_store = FakeGraphStore()
    memory_store = FakeMemoryStore()
    policy_checker = FakePolicyChecker()
    trace_sink = FakeTraceSink()

    assert isinstance(provider, EmbeddingProviderProtocol)
    assert isinstance(vector_store, VectorStoreProtocol)
    assert isinstance(lexical_store, LexicalStoreProtocol)
    assert isinstance(graph_store, GraphStoreProtocol)
    assert isinstance(memory_store, MemoryStoreProtocol)
    assert isinstance(policy_checker, PolicyCheckerProtocol)
    assert isinstance(trace_sink, QueryTraceSinkProtocol)

    embeddings = await provider.embed(["alpha"], tenant_id="tenant-a")
    await vector_store.upsert_embeddings(embeddings)
    await memory_store.put_memory(
        MemoryRecord(memory_id="memory-1", tenant_id="tenant-a", text="remember this")
    )
    evaluated = await policy_checker.evaluate(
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
    await trace_sink.record_query_trace(
        QueryTrace(trace_id="trace-1", tenant_id="tenant-a", query="q")
    )

    vector_results = await vector_store.search_vector(
        [0.1, 0.2, 0.3], tenant_id="tenant-a", top_k=1
    )
    lexical_results = await lexical_store.search_text("refund", tenant_id="tenant-a", top_k=1)
    graph_results = await graph_store.search_graph("refund", tenant_id="tenant-a", top_k=1)
    graph_evidence = await graph_store.evidence_for_owner(
        tenant_id="tenant-a", owner_type=ArtifactKind.RELATION, owner_id="relation-7"
    )
    memories = await memory_store.search_memory("remember", tenant_id="tenant-a", top_k=1)

    assert provider.capabilities.requires_network is False
    assert vector_store.embeddings == embeddings
    assert isinstance(vector_results[0], SearchResult)
    assert isinstance(lexical_results[0], SearchResult)
    assert isinstance(graph_results[0], SearchResult)
    assert graph_evidence[0].citation_label == "[A]"
    assert memories[0].memory_id == "memory-1"
    assert evaluated.decision == PolicyDecision.ALLOW
    assert trace_sink.traces[0].tenant_id == "tenant-a"
