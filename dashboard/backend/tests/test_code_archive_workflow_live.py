"""Live PostgreSQL proof for resumable code archive ingestion jobs."""

from __future__ import annotations

import io
import json
import os
import uuid
import zipfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import asyncpg
import pytest

from dashboard.backend import main
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.object_storage import LocalFileObjectStorage
from triple_hybrid_rag.tenant import TenantScopedPool

pytestmark = [pytest.mark.integration, pytest.mark.requires_docker]


class _GraphStore:
    calls = 0

    async def persist(self, _records: Any) -> None:
        type(self).calls += 1


class _FlakyCanonicalService:
    calls = 0

    async def ingest_text(self, _text: str, **_kwargs: Any) -> Any:
        type(self).calls += 1
        if type(self).calls == 1:
            raise RuntimeError("canonical interruption after graph")
        return SimpleNamespace(
            success=True,
            metadata={"document_id": "00000000-0000-0000-0000-00000000f00d"},
            stats=SimpleNamespace(
                documents_processed=1,
                parent_chunks=1,
                child_chunks=1,
                chunks_stored=1,
            ),
        )

    async def close(self) -> None:
        return None


class _Request:
    def __init__(self, tenant_id: str) -> None:
        self.headers = {
            "X-Tenant-ID": tenant_id,
            "X-Subject-ID": "code-live-subject",
            "X-Subject-Tenants": tenant_id,
            "X-Subject-Roles": "owner",
        }
        self.query_params: dict[str, str] = {}
        self.state = SimpleNamespace(auth_user=None)


def _archive_upload() -> Any:
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        bundle.writestr("pkg/app.py", "def answer():\n    return 42\n")
    archive.seek(0)
    return main.UploadFile(file=archive, filename="repo.zip")


@pytest.mark.asyncio
async def test_live_code_archive_workflow_resumes_after_partial_failure(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    if os.getenv("THR_RUN_LIVE_CODE_ARCHIVE") != "1":
        pytest.skip("set THR_RUN_LIVE_CODE_ARCHIVE=1 to run live code archive checks")
    dsn = os.getenv(
        "THR_CODE_ARCHIVE_LIVE_DSN",
        "postgresql://thr_completion_login:thr_synthetic_runtime_only@127.0.0.1:55439/thr_completion",
    )
    if ":55439/" not in dsn:
        pytest.skip("code archive live test only runs against the synthetic 55439 database")

    tenant_id = f"code-archive-live-{uuid.uuid4().hex[:10]}"
    job_id = f"code-aware-live-{uuid.uuid4().hex[:10]}"
    config = RAGConfig(
        default_tenant_id="default",
        rag_code_ingestion_enabled=True,
        rag_code_ingestion_mode="code",
        rag_code_max_archive_uncompressed_bytes=1_000_000,
        rag_object_storage_provider="local",
        rag_object_storage_root=str(tmp_path / "objects"),
    )

    async def effective_config(_pool: object, _tenant: str) -> RAGConfig:
        return config

    monkeypatch.setattr(main, "get_settings", lambda: config)
    monkeypatch.setattr(main, "_effective_tenant_config", effective_config)
    main.app.state.allow_header_auth_fallback = True
    main.app.state.code_graph_store_factory = lambda _pool: _GraphStore()
    main.app.state.code_canonical_ingestion_service_factory = (
        lambda **_kwargs: _FlakyCanonicalService()
    )
    main.app.state.code_archive_object_storage_factory = lambda **_kwargs: LocalFileObjectStorage(
        tmp_path / "objects"
    )
    _GraphStore.calls = 0
    _FlakyCanonicalService.calls = 0

    first_pool = await asyncpg.create_pool(dsn, min_size=1, max_size=2)
    try:
        scoped = TenantScopedPool(first_pool, tenant_id)
        await scoped.execute("DELETE FROM rag_workflow_jobs WHERE tenant_id = $1", tenant_id)
        with pytest.raises(main.HTTPException) as first_exc:
            await main._run_code_archive_ingestion(
                file=_archive_upload(),
                request=cast(Any, _Request(tenant_id)),
                db_pool=scoped,
                source_root_id="repo-live",
                collection="code",
                persist_graph=True,
                job_id=job_id,
            )
        assert first_exc.value.status_code == 503
        first_detail = cast(dict[str, Any], first_exc.value.detail)
        assert cast(dict[str, Any], first_detail["job"])["status"] == "failed"
        first_state = cast(dict[str, Any], first_detail["state"])
        assert first_state["persisted_graph"] is True
        assert first_state["persisted_searchable_content"] is False
        async with scoped.acquire() as connection:
            row = await connection.fetchrow(
                """
                SELECT status, completed_steps, payload, metadata
                FROM rag_workflow_jobs
                WHERE tenant_id = $1 AND job_id = $2
                """,
                tenant_id,
                job_id,
            )
        assert row is not None
        row_payload = (
            json.loads(row["payload"]) if isinstance(row["payload"], str) else row["payload"]
        )
        row_completed_steps = (
            json.loads(row["completed_steps"])
            if isinstance(row["completed_steps"], str)
            else row["completed_steps"]
        )
        assert row["status"] == "failed"
        assert "code_graph_persist" in row_completed_steps
        assert row_payload["object_ref"].startswith("object://local/")
    finally:
        await first_pool.close()

    second_pool = await asyncpg.create_pool(dsn, min_size=1, max_size=2)
    try:
        scoped = TenantScopedPool(second_pool, tenant_id)
        resumed = await main._run_code_archive_ingestion(
            file=None,
            request=cast(Any, _Request(tenant_id)),
            db_pool=scoped,
            source_root_id=None,
            collection="code",
            persist_graph=True,
            job_id=job_id,
        )
        assert resumed["job"]["status"] == "completed"
        assert resumed["job"]["completed_steps"] == [
            "archive_validate",
            "code_graph_persist",
            "canonical_text_ingest",
        ]
        assert resumed["state"]["persisted_graph"] is True
        assert resumed["state"]["persisted_searchable_content"] is True
        assert resumed["searchable_content"]["documents_processed"] == 1
        assert _GraphStore.calls == 1
        assert _FlakyCanonicalService.calls == 2
        async with scoped.acquire() as connection:
            count = await connection.fetchval(
                """
                SELECT count(*)
                FROM rag_workflow_jobs
                WHERE tenant_id = $1
                  AND job_id = $2
                  AND status = 'completed'
                """,
                tenant_id,
                job_id,
            )
        assert count == 1
    finally:
        await second_pool.close()
        if hasattr(main.app.state, "code_archive_object_storage_factory"):
            delattr(main.app.state, "code_archive_object_storage_factory")
        if hasattr(main.app.state, "code_graph_store_factory"):
            delattr(main.app.state, "code_graph_store_factory")
        if hasattr(main.app.state, "code_canonical_ingestion_service_factory"):
            delattr(main.app.state, "code_canonical_ingestion_service_factory")
        main.app.state.allow_header_auth_fallback = False
