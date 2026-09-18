"""Local Visual RAG reranker transport regressions."""

from __future__ import annotations

from typing import Any

import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.core.local_vrag_reranker import LocalVisualRAGReranker


class _FakeResponse:
    def __init__(self, documents: list[str]) -> None:
        self.documents = documents

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict[str, Any]:
        return {
            "results": [
                {
                    "index": index,
                    "relevance_score": float(document.removeprefix("doc-")),
                }
                for index, document in reversed(list(enumerate(self.documents)))
            ]
        }


class _FakeClient:
    is_closed = False

    def __init__(self) -> None:
        self.batch_sizes: list[int] = []

    async def post(self, _url: str, **kwargs: Any) -> _FakeResponse:
        documents = list(kwargs["json"]["documents"])
        self.batch_sizes.append(len(documents))
        return _FakeResponse([str(document) for document in documents])


@pytest.mark.asyncio
async def test_local_vrag_reranker_batches_candidates_and_preserves_score_order() -> None:
    config = RAGConfig(
        _env_file=None,
        local_vrag_api_base="http://127.0.0.1:8000",
        local_vrag_rerank_batch_size=2,
    )
    reranker = LocalVisualRAGReranker(config)
    client = _FakeClient()
    reranker._client = client  # type: ignore[assignment]

    scores = await reranker.rerank("query", [f"doc-{index}" for index in range(5)])

    assert client.batch_sizes == [2, 2, 1]
    assert scores == [0.0, 1.0, 2.0, 3.0, 4.0]
