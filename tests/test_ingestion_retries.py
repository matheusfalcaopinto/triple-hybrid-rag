"""Tests for ingestion retry helpers."""

from __future__ import annotations

from typing import Any, cast

import pytest

import triple_hybrid_rag.ingestion.ingest as ingest_module
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.ingestion.ingest import IngestionEmbeddingError, Ingestor, IngestStats

pytestmark = pytest.mark.usefixtures("local_tiktoken_encoding")


class FlakyEmbedder:
    """Embedder that fails once before succeeding."""

    storage_dimensions = 3

    def __init__(self) -> None:
        self.calls = 0

    async def embed_texts(self, texts: list[str], raise_on_error: bool = False):
        self.calls += 1
        if self.calls == 1:
            raise RuntimeError("transient error")
        return [[0.1, 0.2, 0.3] for _ in texts]


@pytest.mark.asyncio
async def test_embed_retry_tracks_stats() -> None:
    config = RAGConfig(
        _env_file=None,
        rag_config_toml_path="",
        rag_ingest_embed_retry_attempts=2,
        rag_ingest_retry_backoff_min=0.01,
        rag_ingest_retry_backoff_max=0.01,
    )
    ingestor = Ingestor(embedder=cast(Any, FlakyEmbedder()), config=config)
    stats = IngestStats()

    embeddings = await ingestor._embed_texts_with_retry(["hello"], stats)

    assert embeddings == [[0.1, 0.2, 0.3]]
    assert stats.embed_retries == 1


class AlwaysFailingEmbedder:
    storage_dimensions = 3

    async def embed_texts(self, texts: list[str], raise_on_error: bool = False):
        assert raise_on_error is True
        raise RuntimeError("synthetic backend unavailable with private request data")


class EmptyEmbedder:
    storage_dimensions = 3

    async def embed_texts(self, texts: list[str], raise_on_error: bool = False):
        assert raise_on_error is True
        return []


class PartialEmbedder:
    storage_dimensions = 3

    async def embed_texts(self, texts: list[str], raise_on_error: bool = False):
        assert raise_on_error is True
        return [[0.1, 0.2, 0.3]]


class InvalidDimensionEmbedder:
    storage_dimensions = 3

    async def embed_texts(self, texts: list[str], raise_on_error: bool = False):
        assert raise_on_error is True
        return [[0.1, 0.2] for _ in texts]


@pytest.mark.asyncio
async def test_embed_retry_exhaustion_raises_sanitized_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    config = RAGConfig(_env_file=None, rag_config_toml_path="", rag_ingest_embed_retry_attempts=1)
    ingestor = Ingestor(embedder=cast(Any, AlwaysFailingEmbedder()), config=config)
    stats = IngestStats()

    with pytest.raises(IngestionEmbeddingError) as exc_info:
        await ingestor._embed_texts_with_retry(["private-token-value"], stats)

    assert "Embedding failed after retries (RuntimeError)" in str(exc_info.value)
    assert "private-token-value" not in str(exc_info.value)
    assert "private request data" not in str(exc_info.value)
    assert "private-token-value" not in caplog.text
    assert "private request data" not in caplog.text
    assert stats.errors == [str(exc_info.value)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "embedder", [EmptyEmbedder(), PartialEmbedder(), InvalidDimensionEmbedder()]
)
async def test_embed_retry_rejects_empty_partial_or_wrong_dimension_batches(
    embedder: object,
) -> None:
    config = RAGConfig(_env_file=None, rag_config_toml_path="", rag_ingest_embed_retry_attempts=1)
    ingestor = Ingestor(embedder=cast(Any, embedder), config=config)
    stats = IngestStats()

    with pytest.raises(IngestionEmbeddingError):
        await ingestor._embed_texts_with_retry(["a", "b"], stats)

    assert len(stats.errors) == 1
    assert stats.errors[0].startswith("Embedding failed after retries")


class ClosableEmbedder:
    storage_dimensions = 3
    provider = "fixture"
    model = "fixture-model"

    def __init__(self) -> None:
        self.close_calls = 0
        self.embed_calls = 0

    async def embed_texts(self, texts: list[str], raise_on_error: bool = False):
        assert raise_on_error is True
        self.embed_calls += 1
        return [[0.1, 0.2, 0.3] for _ in texts]

    async def close(self) -> None:
        self.close_calls += 1


@pytest.mark.asyncio
async def test_ingestor_defers_default_embedder_for_non_embedding_paths(
    monkeypatch: pytest.MonkeyPatch, tmp_path
) -> None:
    def fail_get_embedder(_config: RAGConfig) -> object:
        raise AssertionError("get_embedder should not run for missing-file ingestion or close")

    config = RAGConfig(_env_file=None, rag_config_toml_path="")
    monkeypatch.setattr(ingest_module, "get_embedder", fail_get_embedder)
    ingestor = Ingestor(config=config, tenant_id="tenant-a")

    result = await ingestor.ingest_file(tmp_path / "missing.txt")
    await ingestor.close()

    assert result.success is False
    assert "No such file" in (result.error or "") or "not found" in (result.error or "")


@pytest.mark.asyncio
async def test_ingestor_closes_owned_lazy_embedder_once(monkeypatch: pytest.MonkeyPatch) -> None:
    owned = ClosableEmbedder()
    config = RAGConfig(
        _env_file=None,
        rag_config_toml_path="",
        rag_ingest_embed_retry_attempts=1,
    )
    monkeypatch.setattr(ingest_module, "get_embedder", lambda _config: owned)
    ingestor = Ingestor(config=config, tenant_id="tenant-a")
    stats = IngestStats()

    embeddings = await ingestor._embed_texts_with_retry(["hello"], stats)
    await ingestor.close()
    await ingestor.close()

    assert embeddings == [[0.1, 0.2, 0.3]]
    assert owned.embed_calls == 1
    assert owned.close_calls == 1


@pytest.mark.asyncio
async def test_ingestor_does_not_close_injected_embedder() -> None:
    shared = ClosableEmbedder()
    config = RAGConfig(_env_file=None, rag_config_toml_path="")
    ingestor = Ingestor(embedder=cast(Any, shared), config=config, tenant_id="tenant-a")

    await ingestor.close()
    await ingestor.close()

    assert shared.close_calls == 0
