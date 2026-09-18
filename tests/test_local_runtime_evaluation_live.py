"""Real local embedding evaluation with controlled degradation and durable evidence."""

from __future__ import annotations

import inspect
import json
import os
from dataclasses import replace
from pathlib import Path
from typing import Any, cast
from urllib.parse import urlparse
from uuid import uuid4

import asyncpg
import httpx
import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.evaluation.gate_binding import build_eval_gate_binding
from triple_hybrid_rag.evaluation.harness import persist_eval_gate_record, publish_eval_gate
from triple_hybrid_rag.evaluation.runtime_runner import (
    RuntimeEvalCase,
    RuntimeFeatureEvalContext,
    RuntimeMetricThresholds,
    RuntimeServiceFactoryContext,
    run_runtime_feature_eval,
)
from triple_hybrid_rag.ingestion.service import CanonicalIngestionService, IngestionServiceRequest
from triple_hybrid_rag.retrieval.service import CanonicalRetrievalService
from triple_hybrid_rag.tenant import TenantScopedPool

pytestmark = [pytest.mark.integration, pytest.mark.slow, pytest.mark.requires_docker]


class _CountingEmbedder:
    def __init__(self, wrapped: Any, provider_calls: dict[bool, int], degraded: bool) -> None:
        self._wrapped = wrapped
        self._provider_calls = provider_calls
        self._degraded = degraded

    async def embed_query(self, query: str) -> list[float]:
        self._provider_calls[self._degraded] += 1
        value = self._wrapped.embed_query(query)
        if inspect.isawaitable(value):
            return cast(list[float], await value)
        return cast(list[float], value)

    async def embed_text(self, query: str) -> list[float]:
        self._provider_calls[self._degraded] += 1
        value = self._wrapped.embed_text(query)
        if inspect.isawaitable(value):
            return cast(list[float], await value)
        return cast(list[float], value)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._wrapped, name)


async def test_real_local_runtime_evaluation_detects_degradation_and_persists_evidence(
    tmp_path: Path,
) -> None:
    if os.getenv("THR_RUN_LOCAL_RUNTIME_EVALUATION") != "1":
        pytest.skip("Explicit local runtime evaluation opt-in is required")
    dsn = os.environ["THR_COMPLETION_DATABASE_URL"]
    endpoint = os.environ["THR_LOCAL_OLLAMA_URL"]
    expected_database = os.environ.get("THR_LOCAL_EVALUATION_EXPECTED_DATABASE")
    parsed_dsn = urlparse(dsn)
    if (
        not expected_database
        or parsed_dsn.hostname not in {"localhost", "127.0.0.1", "::1"}
        or parsed_dsn.path.lstrip("/") != expected_database
    ):
        pytest.fail("Local runtime evaluation requires an explicit loopback scratch database")
    if urlparse(endpoint).hostname not in {"localhost", "127.0.0.1", "::1"}:
        pytest.fail("Local runtime evaluation requires a loopback Ollama endpoint")
    model = os.environ["THR_LOCAL_EMBEDDING_MODEL"]
    async with httpx.AsyncClient(timeout=30) as client:
        response = await client.get(endpoint.rstrip("/") + "/api/tags")
        response.raise_for_status()
        installed = next(item for item in response.json()["models"] if item["name"] == model)
    digest = installed["digest"]
    assert len(digest.removeprefix("sha256:")) == 64
    tenant = f"eval-cpu-{uuid4().hex}"
    config = RAGConfig(  # type: ignore[call-arg]
        _env_file=None,
        rag_config_toml_path=str(tmp_path / "absent.toml"),
        database_url=dsn,
        rag_embed_provider="ollama",
        rag_ollama_embed_model=model,
        rag_embed_model_revision=digest,
        rag_ollama_base_url=endpoint,
        rag_embed_dim_store=1024,
        rag_semantic_enabled=True,
        rag_lexical_enabled=False,
        rag_graph_enabled=False,
        rag_rerank_enabled=False,
        rag_query_planner_enabled=False,
        rag_entity_extraction_enabled=False,
        rag_denoise_enabled=False,
        rag_safety_threshold=0.0,
        rag_object_storage_root=str(tmp_path / "objects"),
    )
    pool = await asyncpg.create_pool(dsn, min_size=1, max_size=2)
    ingestion = CanonicalIngestionService(config=config, tenant_id=tenant, pool=pool)
    try:
        corpus = tmp_path / "corpus"
        corpus.mkdir()
        cases = []
        for name, content, query in (
            (
                "france",
                "Paris is the capital of France. The Eiffel Tower is in Paris.",
                "Which city is the French capital?",
            ),
            (
                "mars",
                "Mars is a rocky planet. Its red surface contains iron oxide.",
                "What planet has a red iron oxide surface?",
            ),
        ):
            path = corpus / f"{name}.txt"
            path.write_text(content)
            result = await ingestion.ingest_file(
                IngestionServiceRequest(file_path=path, tenant_id=tenant, collection="evaluation")
            )
            assert result.success, result.error
            assert result.receipt is not None
            cases.append(RuntimeEvalCase(query, {result.receipt.document_id: 1.0}))
        await ingestion.close()
        async with TenantScopedPool(pool, tenant).acquire() as connection:
            revision = await connection.fetchval("SELECT revision FROM rag_corpus_revisions")
        binding = build_eval_gate_binding(
            config=config,
            tenant_id=tenant,
            corpus_id="evaluation",
            corpus_revision=revision,
            corpus_dir=corpus,
        )

        provider_calls = {False: 0, True: 0}
        provider_calls_consumed = {False: 0, True: 0}

        def provider_call_counter(
            branch: RuntimeServiceFactoryContext, _request: Any, _response: Any
        ) -> int:
            current = provider_calls[branch.degraded]
            previous = provider_calls_consumed[branch.degraded]
            provider_calls_consumed[branch.degraded] = current
            return current - previous

        def factory(context: RuntimeServiceFactoryContext) -> CanonicalRetrievalService:
            effective = context.config
            if context.degraded:
                effective = effective.model_copy(update={"rag_semantic_enabled": False})
            service = CanonicalRetrievalService(config=effective, pool=pool)
            original_get_embedder = service._get_embedder

            async def counted_get_embedder() -> Any:
                embedder = await original_get_embedder()
                if isinstance(embedder, _CountingEmbedder):
                    return embedder
                counted = _CountingEmbedder(embedder, provider_calls, context.degraded)
                service.embedder = counted
                return counted

            service._get_embedder = counted_get_embedder  # type: ignore[method-assign]
            return service

        context = RuntimeFeatureEvalContext(
            capability_id="semantic_retrieval_pgvector_hnsw",
            config=config,
            tenant_id=tenant,
            collection="evaluation",
            cases=cases,
            service_factory=factory,
            thresholds=RuntimeMetricThresholds(
                max_p95_latency_ms=config.rag_runtime_max_latency_ms
            ),
            feature_trace_validator=lambda _feature, responses: all(
                result.semantic_results
                and not result.lexical_results
                and all(item.occurrence_id for item in result.results)
                for result in responses
            ),
            provider_call_counter=provider_call_counter,
            eval_gate_binding=binding,
            real_provider_validation=True,
            promotion_eligible=False,
            corpus_id="evaluation",
            corpus_revision=revision,
            corpus_dir=corpus,
        )
        metrics = await run_runtime_feature_eval(context)
        artifact = os.getenv("THR_LOCAL_EVALUATION_ARTIFACT")
        if artifact:
            Path(artifact).write_text(
                json.dumps(
                    {"model_digest": digest, "binding": binding.to_dict(), "metrics": metrics},
                    indent=2,
                )
            )
        assert metrics["pass"] is True, metrics
        assert metrics["controlled_degradation_detected"] is True
        assert metrics["ndcg@5"] == metrics["mrr"] == metrics["recall@10"] == 1.0
        assert metrics["validation_tier"] == "candidate_runtime_real_provider"
        assert metrics["provider_calls_counted"] is True
        assert metrics["provider_calls"] == 1
        assert metrics["promotion_eligible"] is False
        other_binding = build_eval_gate_binding(
            config=config,
            tenant_id=tenant + "-other",
            corpus_id="evaluation",
            corpus_revision=revision,
            corpus_dir=corpus,
        )
        other = await run_runtime_feature_eval(
            replace(context, tenant_id=tenant + "-other", eval_gate_binding=other_binding)
        )
        assert other["pass"] is False and other["recall@10"] == 0.0
        record = publish_eval_gate(
            context.capability_id, metrics, tenant_id=tenant, eval_gate_binding=binding
        )
        async with TenantScopedPool(pool, tenant).acquire() as connection:
            run_id = await persist_eval_gate_record(connection, record, tenant_id=tenant)
        await pool.close()
        pool = await asyncpg.create_pool(dsn, min_size=1, max_size=2)
        async with TenantScopedPool(pool, tenant).acquire() as connection:
            stored = await connection.fetchrow(
                "SELECT status, metadata FROM rag_eval_runs WHERE run_id=$1", run_id
            )
            assert stored is not None and stored["status"] == "passing"
            metadata = json.loads(stored["metadata"])
            assert all(metadata[key] == value for key, value in binding.to_dict().items())
        async with TenantScopedPool(pool, tenant + "-other").acquire() as connection:
            assert (
                await connection.fetchval(
                    "SELECT count(*) FROM rag_eval_runs WHERE run_id=$1", run_id
                )
                == 0
            )
        artifact = os.getenv("THR_LOCAL_EVALUATION_ARTIFACT")
        if artifact:
            Path(artifact).write_text(
                json.dumps(
                    {
                        "run_id": run_id,
                        "model_digest": digest,
                        "binding": binding.to_dict(),
                        "metrics": metrics,
                    },
                    indent=2,
                )
            )
    finally:
        await ingestion.close()
        await pool.close()
