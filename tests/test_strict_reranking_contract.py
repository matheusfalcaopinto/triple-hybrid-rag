"""Provider failures must not become partial or nonfinite retrieval scores."""

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.core.reranker import Reranker, _parse_rerank_scores
from triple_hybrid_rag.retrieval.service import _rerank_parents
from triple_hybrid_rag.types import SearchResult


@pytest.mark.parametrize(
    "scores",
    [[0.9], [0.9, 0.1, 0.2], [0.9, float("nan")], [0.9, float("inf")], [0.9, True], [0.9, "0.1"]],
)
async def test_invalid_rerank_batch_never_mutates_fused_scores(scores):
    results = [
        SearchResult(
            chunk_id=str(i),
            parent_id=str(i),
            document_id=str(i),
            text=str(i),
            final_score=0.2 + i * 0.1,
        )
        for i in range(2)
    ]
    original = deepcopy(results)
    reranker = SimpleNamespace(rerank=AsyncMock(return_value=scores))
    with pytest.raises(ValueError):
        await _rerank_parents(reranker, "query", results)
    assert results == original


async def test_canonical_reranking_propagates_http_failure_with_native_client():
    client = Reranker(RAGConfig(_env_file=None, rag_config_toml_path="", rag_rerank_enabled=True))
    response = httpx.Response(503, request=httpx.Request("POST", "https://rerank.invalid"))
    client._client = httpx.AsyncClient(transport=httpx.MockTransport(lambda request: response))
    try:
        results = [SearchResult(text="document")]
        with pytest.raises(httpx.HTTPStatusError):
            await _rerank_parents(client, "query", results)
        assert await client.rerank("query", ["document"]) == [0.0]
    finally:
        await client.close()


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"results": []},
        {"results": [{"index": 0, "score": 0.3}, {"index": 0, "score": 0.5}]},
        {"results": [{"index": 0, "score": 0.3}, {"index": 2, "score": 0.5}]},
        {"results": [{"index": 0, "score": 0.3}, {"index": 1, "score": float("nan")}]},
        {"results": [{"index": 0, "score": 0.3}, {"index": 1}]},
    ],
)
def test_strict_wire_parser_rejects_incomplete_or_ambiguous_alignment(payload):
    with pytest.raises(ValueError):
        _parse_rerank_scores(payload, 2, strict=True)


def test_strict_wire_parser_restores_index_order():
    assert _parse_rerank_scores(
        {"data": [{"index": 1, "score": 0.2}, {"index": 0, "score": 0.8}]}, 2, strict=True
    ) == [0.8, 0.2]
