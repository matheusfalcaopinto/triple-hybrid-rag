"""Opt-in CPU model inference through ingestion, PostgreSQL and the public library."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any
from uuid import uuid4

import asyncpg
import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.ingestion.service import CanonicalIngestionService, IngestionServiceRequest
from triple_hybrid_rag.rag import RAG
from triple_hybrid_rag.tenant import TenantScopedPool

pytestmark = [pytest.mark.integration, pytest.mark.slow, pytest.mark.requires_docker]


@pytest.mark.asyncio
async def test_local_model_ingestion_semantic_query_and_tenant_isolation(tmp_path: Path) -> None:
    if os.getenv("THR_RUN_LOCAL_SEMANTIC_INFERENCE") != "1":
        pytest.skip("Explicit local inference opt-in is required")
    dsn = os.environ["THR_COMPLETION_DATABASE_URL"]
    model = os.environ["THR_LOCAL_EMBEDDING_MODEL"]
    endpoint = os.environ["THR_LOCAL_OLLAMA_URL"]
    tenant_id = f"inference-{uuid4().hex}"
    values: dict[str, Any] = {
        "_env_file": None,
        "rag_config_toml_path": str(tmp_path / "absent.toml"),
        "database_url": dsn,
        "rag_embed_provider": "ollama",
        "rag_ollama_embed_model": model,
        "rag_ollama_base_url": endpoint,
        "rag_embed_dim_store": 1024,
        "rag_semantic_enabled": True,
        "rag_lexical_enabled": False,
        "rag_graph_enabled": False,
        "rag_rerank_enabled": False,
        "rag_query_planner_enabled": False,
        "rag_entity_extraction_enabled": False,
        "rag_denoise_enabled": False,
        "rag_safety_threshold": 0.0,
        "rag_ollama_timeout": 60.0,
        "rag_object_storage_root": str(tmp_path / "objects"),
    }
    config = RAGConfig(**values)
    pool = await asyncpg.create_pool(dsn, min_size=1, max_size=2)
    ingestion = CanonicalIngestionService(config=config, tenant_id=tenant_id, pool=pool)
    try:
        documents = {
            "france.md": "Paris is the capital and largest city of France. The Eiffel Tower is in Paris.",
            "mars.md": "Mars is a rocky planet in the Solar System. Its surface contains iron oxide.",
        }
        ids: dict[str, str] = {}
        for name, content in documents.items():
            path = tmp_path / name
            path.write_text(content)
            result = await ingestion.ingest_file(
                IngestionServiceRequest(file_path=path, tenant_id=tenant_id, collection="inference")
            )
            assert result.success, result.error
            assert result.receipt is not None and result.chunk_ids
            ids[name] = result.receipt.document_id
        await ingestion.close()
        async with TenantScopedPool(pool, tenant_id).acquire() as connection:
            rows = await connection.fetch(
                "SELECT vector_dims(embedding_1024) AS dimensions, vector_norm(embedding_1024) AS norm "
                "FROM rag_child_chunks WHERE tenant_id=$1",
                tenant_id,
            )
        assert len(rows) >= 2
        assert all(row["dimensions"] == 1024 and row["norm"] > 0.9 for row in rows)
        library = RAG(config=config, pool=pool)
        try:
            query = "Which city is the French capital?"
            found = await library.retrieve(
                query, tenant_id=tenant_id, collection="inference", top_k=2
            )
            assert found.results
            assert str(found.results[0].document_id) == ids["france.md"]
            assert found.results[0].occurrence_id is not None
            assert found.results[0].metadata["source_uri"].endswith("france.md")
            assert found.semantic_results and found.lexical_results == []
            other = await library.retrieve(
                query, tenant_id=tenant_id + "-other", collection="inference"
            )
            assert other.results == []
        finally:
            await library.close()
    finally:
        await ingestion.close()
        await pool.close()
