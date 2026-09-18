from __future__ import annotations

import asyncio
from typing import Any
from uuid import UUID, uuid4

import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.core.embedding_cache import EmbeddingCache, InMemoryEmbeddingCache
from triple_hybrid_rag.ingestion.pipeline import PipelinedIngestor
from triple_hybrid_rag.types import ChildChunk, ParentChunk


class FakeChunker:
    def __init__(self, texts: list[str]) -> None:
        self.texts = texts

    def split_document(
        self,
        *,
        text: str,
        document_id: UUID,
        tenant_id: str,
    ) -> tuple[list[ParentChunk], list[ChildChunk]]:
        parent = ParentChunk(id=uuid4(), document_id=document_id, tenant_id=tenant_id, text=text)
        children = [
            ChildChunk(
                id=uuid4(),
                parent_id=parent.id,
                document_id=document_id,
                tenant_id=tenant_id,
                index_in_parent=index,
                text=chunk_text,
                content_hash=f"hash-{index}",
            )
            for index, chunk_text in enumerate(self.texts)
        ]
        return [parent], children


class FakeEmbedder:
    provider = "fake-provider"
    model = "fake-model"
    model_revision = "rev-1"
    storage_dimensions = 2

    def __init__(self, *, fail: bool = False, vectors: list[list[float]] | None = None) -> None:
        self.fail = fail
        self.vectors = vectors
        self.calls: list[list[str]] = []

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        if self.fail:
            raise RuntimeError("embedding failed")
        if self.vectors is not None:
            return [list(vector) for vector in self.vectors[: len(texts)]]
        return [[float(len(text)), float(index + 1)] for index, text in enumerate(texts)]

    async def close(self) -> None:
        return None


class RevisionlessEmbedder(FakeEmbedder):
    model_revision = ""
    revision = ""
    version = ""


class CollectorErrorPipeline(PipelinedIngestor):
    async def _result_collector(self, *args: Any, **kwargs: Any) -> None:
        raise RuntimeError("collector failed")


class SlowEmbedder(FakeEmbedder):
    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        await asyncio.sleep(10)
        return [[1.0, 1.0] for _ in texts]


def _config() -> RAGConfig:
    return RAGConfig(_env_file=None, rag_embed_model_revision="config-rev")


def _pipeline(
    *,
    texts: list[str] | None = None,
    embedder: FakeEmbedder | None = None,
    cache: EmbeddingCache | None = None,
    pipeline_cls: type[PipelinedIngestor] = PipelinedIngestor,
    queue_max_size: int = 1,
) -> PipelinedIngestor:
    return pipeline_cls(
        config=_config(),
        chunker=FakeChunker(texts or ["alpha", "beta"]),  # type: ignore[arg-type]
        embedder=embedder or FakeEmbedder(),  # type: ignore[arg-type]
        embedding_cache=cache,
        embed_batch_size=1,
        queue_max_size=queue_max_size,
    )


@pytest.mark.asyncio
async def test_pipeline_cache_reuses_only_same_tenant_model_revision_and_dimension() -> None:
    cache = EmbeddingCache(backend=InMemoryEmbeddingCache(), namespace="embedding")
    embedder_a = FakeEmbedder()
    pipeline_a = _pipeline(embedder=embedder_a, cache=cache)

    _, first_children, first_stats = await pipeline_a.process_text_pipelined(
        "doc", tenant_id="tenant-a"
    )
    _, second_children, second_stats = await pipeline_a.process_text_pipelined(
        "doc", tenant_id="tenant-a"
    )

    embedder_b = FakeEmbedder()
    pipeline_b = _pipeline(embedder=embedder_b, cache=cache)
    _, tenant_b_children, tenant_b_stats = await pipeline_b.process_text_pipelined(
        "doc", tenant_id="tenant-b"
    )

    embedder_new_revision = FakeEmbedder()
    embedder_new_revision.model_revision = "rev-2"
    pipeline_new_revision = _pipeline(embedder=embedder_new_revision, cache=cache)
    _, rev_children, rev_stats = await pipeline_new_revision.process_text_pipelined(
        "doc", tenant_id="tenant-a"
    )

    embedder_new_dimension = FakeEmbedder()
    embedder_new_dimension.storage_dimensions = 3
    pipeline_new_dimension = _pipeline(embedder=embedder_new_dimension, cache=cache)
    _, dim_children, dim_stats = await pipeline_new_dimension.process_text_pipelined(
        "doc", tenant_id="tenant-a"
    )

    assert embedder_a.calls == [["alpha"], ["beta"]]
    assert first_stats.cache_misses == 2
    assert second_stats.cache_hits == 2
    assert [child.embedding for child in second_children] == [
        child.embedding for child in first_children
    ]
    assert embedder_b.calls == [["alpha"], ["beta"]]
    assert tenant_b_stats.cache_misses == 2
    assert [child.embedding for child in tenant_b_children] == [
        child.embedding for child in first_children
    ]
    assert embedder_new_revision.calls == [["alpha"], ["beta"]]
    assert rev_stats.cache_misses == 2
    assert [child.embedding for child in rev_children] == [
        child.embedding for child in first_children
    ]
    assert embedder_new_dimension.calls == [["alpha"], ["beta"]]
    assert dim_stats.cache_misses == 2
    assert [child.embedding for child in dim_children] == [
        child.embedding for child in first_children
    ]


@pytest.mark.asyncio
async def test_pipeline_concurrent_tenants_share_backend_without_scope_mutation() -> None:
    cache = EmbeddingCache(backend=InMemoryEmbeddingCache(), namespace="embedding")
    tenant_a_embedder = FakeEmbedder()
    tenant_b_embedder = FakeEmbedder()
    tenant_a_pipeline = _pipeline(embedder=tenant_a_embedder, cache=cache)
    tenant_b_pipeline = _pipeline(embedder=tenant_b_embedder, cache=cache)

    await asyncio.gather(
        tenant_a_pipeline.process_text_pipelined("doc", tenant_id="tenant-a"),
        tenant_b_pipeline.process_text_pipelined("doc", tenant_id="tenant-b"),
    )
    _, _, tenant_a_stats = await tenant_a_pipeline.process_text_pipelined(
        "doc", tenant_id="tenant-a"
    )
    _, _, tenant_b_stats = await tenant_b_pipeline.process_text_pipelined(
        "doc", tenant_id="tenant-b"
    )

    assert tenant_a_stats.cache_hits == 2
    assert tenant_b_stats.cache_hits == 2
    assert cache.namespace == "embedding"
    assert cache.tenant == "default"


@pytest.mark.asyncio
async def test_pipeline_bypasses_cache_when_model_revision_missing() -> None:
    cache = EmbeddingCache(backend=InMemoryEmbeddingCache(), namespace="embedding")
    embedder = RevisionlessEmbedder()
    pipeline = PipelinedIngestor(
        config=RAGConfig(_env_file=None, rag_embed_model_revision=""),
        chunker=FakeChunker(["alpha"]),  # type: ignore[arg-type]
        embedder=embedder,  # type: ignore[arg-type]
        embedding_cache=cache,
        embed_batch_size=1,
        queue_max_size=1,
    )

    await pipeline.process_text_pipelined("doc", tenant_id="tenant-a")
    _, _, stats = await pipeline.process_text_pipelined("doc", tenant_id="tenant-a")

    assert embedder.calls == [["alpha"], ["alpha"]]
    assert stats.cache_hits == 0
    assert stats.cache_misses == 1


@pytest.mark.asyncio
async def test_pipeline_rejects_invalid_embedding_vector_count_before_assignment() -> None:
    pipeline = _pipeline(embedder=FakeEmbedder(vectors=[]), cache=None)

    with pytest.raises(ValueError, match="Embedding response must contain"):
        await pipeline.process_text_pipelined("doc", tenant_id="tenant-a")


@pytest.mark.asyncio
async def test_pipeline_cancels_sibling_tasks_on_embed_failure_without_leaking_tasks() -> None:
    pipeline = _pipeline(
        texts=["alpha", "beta", "gamma", "delta"],
        embedder=FakeEmbedder(fail=True),
        cache=None,
        queue_max_size=1,
    )

    before = set(asyncio.all_tasks())
    with pytest.raises(RuntimeError, match="embedding failed"):
        await pipeline.process_text_pipelined("doc", tenant_id="tenant-a")
    await asyncio.sleep(0)
    leaked = [task for task in asyncio.all_tasks() - before if not task.done()]

    assert leaked == []


@pytest.mark.asyncio
async def test_pipeline_cancels_sibling_tasks_on_collector_failure_with_full_queues() -> None:
    pipeline = _pipeline(
        texts=["alpha", "beta", "gamma", "delta"],
        cache=None,
        pipeline_cls=CollectorErrorPipeline,
        queue_max_size=1,
    )

    before = set(asyncio.all_tasks())
    with pytest.raises(RuntimeError, match="collector failed"):
        await pipeline.process_text_pipelined("doc", tenant_id="tenant-a")
    await asyncio.sleep(0)
    leaked = [task for task in asyncio.all_tasks() - before if not task.done()]

    assert leaked == []


@pytest.mark.asyncio
async def test_pipeline_external_cancellation_cleans_up_full_queues() -> None:
    pipeline = _pipeline(
        texts=["alpha", "beta", "gamma", "delta"],
        embedder=SlowEmbedder(),
        cache=None,
        queue_max_size=1,
    )
    task = asyncio.create_task(pipeline.process_text_pipelined("doc", tenant_id="tenant-a"))
    await asyncio.sleep(0.05)

    before_cancel = set(asyncio.all_tasks())
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await asyncio.sleep(0)
    leaked = [
        candidate for candidate in asyncio.all_tasks() - before_cancel if not candidate.done()
    ]

    assert leaked == []


def test_pipeline_rejects_non_positive_batch_and_queue_sizes() -> None:
    with pytest.raises(ValueError, match="embed_batch_size must be positive"):
        PipelinedIngestor(
            config=_config(),
            chunker=FakeChunker(["alpha"]),  # type: ignore[arg-type]
            embedder=FakeEmbedder(),  # type: ignore[arg-type]
            embed_batch_size=0,
        )
    with pytest.raises(ValueError, match="queue_max_size must be positive"):
        PipelinedIngestor(
            config=_config(),
            chunker=FakeChunker(["alpha"]),  # type: ignore[arg-type]
            embedder=FakeEmbedder(),  # type: ignore[arg-type]
            queue_max_size=0,
        )
