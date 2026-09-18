"""Opt-in live proof for the Jina embedding and rerank integrations."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import httpx
import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.core.jina_embedder import JinaEmbedder
from triple_hybrid_rag.core.jina_reranker import JinaReranker
from triple_hybrid_rag.providers import create_embedding_provider, create_reranker_provider

pytestmark = [pytest.mark.requires_api_key, pytest.mark.integration]

_SYNTHETIC_TENANT = "jina-live-tenant-id88"
_SYNTHETIC_QUERY = "synthetic renewable energy battery storage validation query"
_SYNTHETIC_RELEVANT_DOC = (
    "Battery storage helps renewable energy systems balance supply and demand."
)
_SYNTHETIC_IRRELEVANT_DOC = "Banana bread recipes often include ripe bananas and cinnamon."


def _live_jina_config() -> RAGConfig:
    if os.environ.get("THR_RUN_LIVE_JINA") != "1":
        pytest.skip("set THR_RUN_LIVE_JINA=1 for the opt-in live Jina integration proof")
    base_config = RAGConfig()
    if not base_config.jina_api_key:
        pytest.skip("Jina API key unavailable in local RAGConfig")
    return base_config.model_copy(
        update={
            "jina_api_key": base_config.jina_api_key,
            "jina_api_base": "https://api.jina.ai/v1",
            "jina_embed_model": base_config.jina_embed_model,
            "jina_embed_dimensions": 1024,
            "jina_embed_task_query": base_config.jina_embed_task_query,
            "jina_embed_task_passage": base_config.jina_embed_task_passage,
            "jina_embed_batch_size": 2,
            "jina_embed_timeout": 20.0,
            "jina_rerank_model": base_config.jina_rerank_model,
            "jina_rerank_top_n": 2,
            "jina_rerank_timeout": 20.0,
            "rag_embed_provider": "jina",
            "rag_rerank_provider": "jina",
            "rag_rerank_enabled": True,
            "rag_embed_batch_size": 2,
        }
    )


def _safe_pending(exc: Exception) -> None:
    if isinstance(exc, httpx.HTTPStatusError):
        status_code = exc.response.status_code
        pytest.skip(f"Jina live integration pending: HTTP {status_code}")
    if isinstance(exc, httpx.TimeoutException | httpx.TransportError):
        pytest.skip(f"Jina live integration pending: {type(exc).__name__}")
    raise exc


def _norm(vector: list[float]) -> float:
    return math.sqrt(sum(value * value for value in vector))


@pytest.mark.asyncio
async def test_jina_embedding_and_rerank_live_with_synthetic_inputs(
    record_property: Callable[[str, object], None],
) -> None:
    """Exercise the real Jina HTTPS adapters once each with non-user synthetic text."""

    config = _live_jina_config()
    embedding_provider = create_embedding_provider(
        provider_name="jina",
        config=config,
        tenant_id=_SYNTHETIC_TENANT,
        context_id="id88-live-jina-embedding-policy",
        no_network=False,
    )
    reranker_provider = create_reranker_provider(
        provider_name="jina",
        config=config,
        tenant_id=_SYNTHETIC_TENANT,
        context_id="id88-live-jina-rerank-policy",
        no_network=False,
    )
    assert cast(Any, embedding_provider).capabilities.provider_name == "jina"
    assert cast(Any, reranker_provider).capabilities.provider_name == "jina"

    embedder = JinaEmbedder(config)
    reranker = JinaReranker(config)
    safe_evidence: dict[str, Any] = {
        "tenant_id": _SYNTHETIC_TENANT,
        "embedding_model": config.jina_embed_model,
        "rerank_model": config.jina_rerank_model,
        "api_base_host": "api.jina.ai",
    }
    try:
        embeddings = await embedder.embed_texts(
            [_SYNTHETIC_QUERY, _SYNTHETIC_RELEVANT_DOC],
            task=config.jina_embed_task_query,
            normalize=True,
            raise_on_error=True,
        )
        scores = await reranker.rerank(
            _SYNTHETIC_QUERY,
            [_SYNTHETIC_RELEVANT_DOC, _SYNTHETIC_IRRELEVANT_DOC],
            top_n=2,
            raise_on_error=True,
        )
    except Exception as exc:  # pragma: no cover - only exercised by live service failures.
        _safe_pending(exc)
    finally:
        await embedder.close()
        await reranker.close()
        close_embedding = getattr(embedding_provider, "close", None)
        if close_embedding is not None:
            await close_embedding()
        close_reranker = getattr(reranker_provider, "close", None)
        if close_reranker is not None:
            await close_reranker()

    assert len(embeddings) == 2
    assert len(embeddings[0]) == config.jina_embed_dimensions
    assert len(embeddings[1]) == config.jina_embed_dimensions
    assert _norm(embeddings[0]) == pytest.approx(1.0, rel=1e-3)
    assert _norm(embeddings[1]) == pytest.approx(1.0, rel=1e-3)
    assert len(scores) == 2
    assert all(isinstance(score, float) for score in scores)
    assert scores[0] > scores[1]

    safe_evidence.update(
        {
            "embedding_dimensions": len(embeddings[0]),
            "embedding_norms": [round(_norm(vector), 6) for vector in embeddings],
            "rerank_scores": [round(score, 6) for score in scores],
            "rerank_relevant_score_gt_irrelevant": scores[0] > scores[1],
        }
    )
    for key, value in safe_evidence.items():
        record_property(
            key, json.dumps(value, sort_keys=True) if isinstance(value, list | dict) else value
        )
    evidence_path = os.environ.get("THR_JINA_LIVE_EVIDENCE_PATH")
    if evidence_path:
        path = Path(evidence_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(safe_evidence, indent=2, sort_keys=True), encoding="utf-8")
    assert safe_evidence["rerank_relevant_score_gt_irrelevant"] is True
