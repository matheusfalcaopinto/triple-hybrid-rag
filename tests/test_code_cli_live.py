"""Explicit local CLI ingestion with real PostgreSQL and an existing local model."""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
from uuid import uuid4

import asyncpg
import pytest

from triple_hybrid_rag.tenant import TenantScopedPool

pytestmark = [pytest.mark.integration, pytest.mark.slow, pytest.mark.requires_docker]


async def test_code_cli_persists_searchable_source_and_graph_after_restart(tmp_path):
    if os.getenv("THR_RUN_CODE_CLI_LIVE") != "1":
        pytest.skip("Explicit code CLI local integration opt-in required")
    dsn = os.environ["THR_COMPLETION_DATABASE_URL"]
    tenant = f"code-cli-{uuid4().hex}"
    repo = tmp_path / "source"
    repo.mkdir()
    (repo / "math_utils.py").write_text("def moon_beacon(number):\n    return number + 42\n")
    env = dict(os.environ)
    env.update(
        DATABASE_URL=dsn,
        RAG_CONFIG_TOML_PATH="",
        RAG_CODE_INGESTION_ENABLED="true",
        RAG_CODE_INGESTION_MODE="code",
        RAG_CODE_ALLOWED_ROOTS=str(tmp_path),
        RAG_EMBED_PROVIDER="ollama",
        RAG_OLLAMA_BASE_URL=os.environ["THR_LOCAL_OLLAMA_URL"],
        RAG_OLLAMA_EMBED_MODEL=os.environ["THR_LOCAL_EMBEDDING_MODEL"],
        RAG_EMBED_DIM_STORE="1024",
        RAG_ENTITY_EXTRACTION_ENABLED="false",
        RAG_DENOISE_ENABLED="false",
        RAG_OCR_MODE="off",
        RAG_SAFETY_THRESHOLD="0",
        RAG_GRAPH_BACKEND="postgres",
        RAG_OBJECT_STORAGE_ROOT=str(tmp_path / "objects"),
    )
    command = [
        "uv",
        "run",
        "--no-sync",
        "thr",
        "ingest",
        str(repo),
        "--code-aware",
        "--tenant",
        tenant,
        "--collection",
        "code-cli",
    ]
    for _ in range(2):
        completed = await asyncio.to_thread(
            subprocess.run, command, env=env, capture_output=True, text=True, timeout=120
        )
        assert completed.returncode == 0, completed.stdout + completed.stderr[-1000:]
        result = json.loads(completed.stdout.split("source_root_id=code-cli ", 1)[1])
        assert result["persistence"]["documents_processed"] == 1
        assert result["persistence"]["documents"][0]["document_id"]
    pool = await asyncpg.create_pool(dsn, min_size=1, max_size=2)
    try:
        async with TenantScopedPool(pool, tenant).acquire() as connection:
            assert await connection.fetchval("SELECT count(*) FROM rag_documents") == 1
            assert await connection.fetchval("SELECT count(*) FROM rag_document_sources") == 1
            assert await connection.fetchval("SELECT count(*) FROM rag_code_files") == 1
            assert await connection.fetchval("SELECT count(*) FROM rag_code_symbols") == 1
            assert (
                await connection.fetchval(
                    "SELECT count(*) FROM rag_child_chunks WHERE embedding_1024 IS NOT NULL"
                )
                >= 1
            )
            assert await connection.fetchval("SELECT count(*) FROM rag_chunk_occurrences") >= 1
        async with TenantScopedPool(pool, tenant + "-other").acquire() as connection:
            assert await connection.fetchval("SELECT count(*) FROM rag_documents") == 0
            assert await connection.fetchval("SELECT count(*) FROM rag_code_files") == 0
    finally:
        await pool.close()
