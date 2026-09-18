"""Local Visual RAG readiness probes require real provider operations."""

from __future__ import annotations

import struct
from typing import Any

import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.core.local_vrag_embedder import LocalVisualRAGEmbedder
from triple_hybrid_rag.core.local_vrag_ocr import LocalVisualRAGOCR, OCRResult
from triple_hybrid_rag.core.local_vrag_reranker import (
    LocalVisualRAGReranker,
    LocalVisualRAGRerankerError,
)


class _AsyncResponse:
    status = 200

    async def __aenter__(self) -> _AsyncResponse:
        return self

    async def __aexit__(self, *_args: Any) -> None:
        return None

    async def json(self) -> dict[str, Any]:
        return {"status": "healthy"}


class _HealthSession:
    def get(self, _url: str) -> _AsyncResponse:
        return _AsyncResponse()


@pytest.mark.asyncio
async def test_local_vrag_embedder_health_requires_query_embedding_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = RAGConfig(_env_file=None, local_vrag_api_base="http://127.0.0.1:8000")
    embedder = LocalVisualRAGEmbedder(config)
    calls: dict[str, Any] = {}

    async def fake_get_session() -> _HealthSession:
        return _HealthSession()

    async def fake_embed_texts(
        texts: list[str], *, is_query: bool, normalize: bool, raise_on_error: bool
    ) -> list[list[float]]:
        calls.update(
            {
                "texts": texts,
                "is_query": is_query,
                "normalize": normalize,
                "raise_on_error": raise_on_error,
            }
        )
        return [[0.1, 0.2, 0.3]]

    monkeypatch.setattr(embedder, "_get_session", fake_get_session)
    monkeypatch.setattr(embedder, "embed_texts", fake_embed_texts)

    readiness = await embedder.health_check()

    assert readiness["ready"] is True
    assert readiness["inference"] == {
        "ok": True,
        "operation": "embed_query",
        "dimensions": 3,
    }
    assert calls["is_query"] is True
    assert calls["raise_on_error"] is True


@pytest.mark.asyncio
async def test_local_vrag_embedder_health_rejects_zero_vector_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = RAGConfig(_env_file=None, local_vrag_api_base="http://127.0.0.1:8000")
    embedder = LocalVisualRAGEmbedder(config)

    async def fake_get_session() -> _HealthSession:
        return _HealthSession()

    async def fake_embed_texts(
        texts: list[str], *, is_query: bool, normalize: bool, raise_on_error: bool
    ) -> list[list[float]]:
        del texts, is_query, normalize, raise_on_error
        return [[0.0, 0.0, 0.0]]

    monkeypatch.setattr(embedder, "_get_session", fake_get_session)
    monkeypatch.setattr(embedder, "embed_texts", fake_embed_texts)

    readiness = await embedder.health_check()

    assert readiness["ready"] is False
    assert readiness["inference"] == {"ok": False, "operation": "embed_query"}
    assert "zero vector" in readiness["error"]


class _MalformedRerankResponse:
    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, Any]:
        return {"status": "healthy"}


class _MalformedRerankClient:
    is_closed = False

    async def post(self, _url: str, **_kwargs: Any) -> _MalformedRerankResponse:
        return _MalformedRerankResponse()


@pytest.mark.asyncio
async def test_local_vrag_reranker_fails_clearly_on_malformed_scores() -> None:
    config = RAGConfig(_env_file=None, local_vrag_api_base="http://127.0.0.1:8000")
    reranker = LocalVisualRAGReranker(config)
    reranker._client = _MalformedRerankClient()  # type: ignore[assignment]

    with pytest.raises(LocalVisualRAGRerankerError, match="missing results list"):
        await reranker.rerank("query", ["document"])


@pytest.mark.asyncio
async def test_local_vrag_reranker_health_requires_rerank_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = RAGConfig(_env_file=None, local_vrag_api_base="http://127.0.0.1:8000")
    reranker = LocalVisualRAGReranker(config)
    calls: list[tuple[str, list[str]]] = []

    async def fake_rerank(query: str, documents: list[str]) -> list[float]:
        calls.append((query, documents))
        return [0.42]

    monkeypatch.setattr(reranker, "rerank", fake_rerank)

    readiness = await reranker.health_check()

    assert readiness["ready"] is True
    assert readiness["inference"] == {"ok": True, "operation": "rerank", "documents": 1}
    assert calls == [("triple hybrid rag rerank readiness probe", ["readiness probe document"])]


@pytest.mark.asyncio
async def test_local_vrag_ocr_health_requires_ocr_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    config = RAGConfig(_env_file=None, local_vrag_api_base="http://127.0.0.1:8000")
    ocr = LocalVisualRAGOCR(config)
    calls: list[int] = []

    async def fake_call_ocr(image_data: bytes, max_tokens: int = 2048) -> OCRResult:
        calls.append(max_tokens)
        assert image_data.startswith(b"\x89PNG")
        width, height = struct.unpack_from("!II", image_data, 16)
        assert min(width, height) >= 32, "OCR readiness needs a usable text image"
        return OCRResult(
            text="readiness",
            confidence=1.0,
            has_tables=False,
            tables=[],
            mode_used="local_vrag",
        )

    monkeypatch.setattr(ocr, "_call_ocr", fake_call_ocr)

    readiness = await ocr.health_check()

    assert readiness["ready"] is True
    assert readiness["inference"] == {"ok": True, "operation": "ocr", "text_length": 9}
    assert calls == [32]


@pytest.mark.asyncio
async def test_local_vrag_ocr_health_rejects_blank_probe_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ocr = LocalVisualRAGOCR(RAGConfig(_env_file=None))

    async def blank_probe(image_data: bytes, max_tokens: int = 2048) -> OCRResult:
        return OCRResult(
            text=" \n", confidence=1.0, has_tables=False, tables=[], mode_used="local_vrag"
        )

    monkeypatch.setattr(ocr, "_call_ocr", blank_probe)
    readiness = await ocr.health_check()

    assert readiness["ready"] is False
    assert readiness["inference"]["ok"] is False
    assert readiness["error"] == "ocr_readiness_empty_text"


@pytest.mark.asyncio
async def test_local_vrag_ocr_health_reports_probe_error(monkeypatch: pytest.MonkeyPatch) -> None:
    config = RAGConfig(_env_file=None, local_vrag_api_base="http://127.0.0.1:8000")
    ocr = LocalVisualRAGOCR(config)

    async def fake_call_ocr(image_data: bytes, max_tokens: int = 2048) -> OCRResult:
        del image_data, max_tokens
        return OCRResult(
            text="",
            confidence=0.0,
            has_tables=False,
            tables=[],
            mode_used="local_vrag",
            error="model unavailable",
        )

    monkeypatch.setattr(ocr, "_call_ocr", fake_call_ocr)

    readiness = await ocr.health_check()

    assert readiness["ready"] is False
    assert readiness["inference"] == {"ok": False, "operation": "ocr"}
    assert readiness["error"] == "model unavailable"
