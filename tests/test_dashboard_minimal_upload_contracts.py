from __future__ import annotations

import importlib.util
import io
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID

import pytest
from fastapi import BackgroundTasks, HTTPException
from starlette.datastructures import UploadFile

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))


def load_dashboard_main():
    module_path = Path(
        os.environ.get("THR_DASHBOARD_MAIN_PATH", REPO_ROOT / "dashboard/backend/main.py")
    )
    spec = importlib.util.spec_from_file_location("dashboard_backend_main_under_test", module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.asyncio
async def test_legacy_office_uploads_are_rejected_with_conversion_guidance(monkeypatch, tmp_path):
    main = load_dashboard_main()
    persisted_jobs: list[object] = []

    async def resolve_pool():
        return object()

    async def authorized_tenant(request, *, pool):
        return "tenant-a"

    monkeypatch.setattr(main, "_resolve_db_pool", resolve_pool)
    monkeypatch.setattr(main, "_authorized_route_tenant", authorized_tenant)
    monkeypatch.setattr(main, "_content_pool_for_tenant", lambda pool, tenant_id: object())
    monkeypatch.setattr(
        main,
        "_effective_tenant_config",
        lambda pool, tenant_id: SimpleNamespace(rag_ingest_max_file_bytes=1024),
    )
    monkeypatch.setattr(main, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(main, "DOCUMENT_STORAGE_DIR", tmp_path / "docs")
    main.UPLOAD_DIR.mkdir()
    main.DOCUMENT_STORAGE_DIR.mkdir()
    monkeypatch.setattr(
        main,
        "_persist_dashboard_ingestion_job",
        lambda pool, *, tenant_id, job: persisted_jobs.append(job),
    )

    upload = UploadFile(filename="legacy.doc", file=io.BytesIO(b"legacy"), size=None)
    with pytest.raises(HTTPException) as exc:
        await main.upload_file(BackgroundTasks(), SimpleNamespace(), upload)

    assert exc.value.status_code == 400
    assert isinstance(exc.value.detail, dict)
    assert exc.value.detail["reason"] == "unsupported_legacy_office_format"
    assert "Convert .doc to .docx" in exc.value.detail["message"]
    assert ".doc" not in exc.value.detail["supported"]
    assert not persisted_jobs
    assert list(main.UPLOAD_DIR.iterdir()) == []
    assert list(main.DOCUMENT_STORAGE_DIR.iterdir()) == []


def test_supported_upload_formats_exclude_legacy_binary_office():
    main = load_dashboard_main()
    supported = set(main.SUPPORTED_UPLOAD_FORMATS)
    assert "doc" not in supported
    assert "xls" not in supported
    assert {"pdf", "docx", "xlsx", "csv", "txt", "md", "png", "jpg"} <= supported


@pytest.mark.asyncio
async def test_upload_enforces_effective_tenant_limit_when_declared_size_absent(
    monkeypatch, tmp_path
):
    main = load_dashboard_main()
    persisted_jobs: list[object] = []

    async def resolve_pool():
        return object()

    async def authorized_tenant(request, *, pool):
        return "tenant-a"

    async def effective_config(pool, tenant_id, *, provider_kinds=()):
        assert tenant_id == "tenant-a"
        assert provider_kinds in ((), ("embedding",))
        return SimpleNamespace(rag_ingest_max_file_bytes=5)

    monkeypatch.setattr(main, "_resolve_db_pool", resolve_pool)
    monkeypatch.setattr(main, "_authorized_route_tenant", authorized_tenant)
    monkeypatch.setattr(main, "_content_pool_for_tenant", lambda pool, tenant_id: object())
    monkeypatch.setattr(main, "_effective_tenant_config", effective_config)
    monkeypatch.setattr(main, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(main, "DOCUMENT_STORAGE_DIR", tmp_path / "docs")
    main.UPLOAD_DIR.mkdir()
    main.DOCUMENT_STORAGE_DIR.mkdir()
    monkeypatch.setattr(
        main,
        "_persist_dashboard_ingestion_job",
        lambda pool, *, tenant_id, job: persisted_jobs.append(job),
    )

    upload = UploadFile(filename="large.txt", file=io.BytesIO(b"0123456789"), size=None)
    with pytest.raises(HTTPException) as exc:
        await main.upload_file(BackgroundTasks(), SimpleNamespace(), upload)

    assert exc.value.status_code == 413
    assert exc.value.detail["reason"] == "upload_too_large"
    assert exc.value.detail["max_bytes"] == 5
    assert not persisted_jobs
    assert list(main.UPLOAD_DIR.iterdir()) == []
    assert list(main.DOCUMENT_STORAGE_DIR.iterdir()) == []


@pytest.mark.asyncio
async def test_upload_uses_original_basename_without_path_escape(monkeypatch, tmp_path):
    main = load_dashboard_main()
    persisted_jobs: list[object] = []
    scheduled: list[tuple[object, Path, str]] = []

    async def resolve_pool():
        return object()

    async def authorized_tenant(request, *, pool):
        return "tenant-a"

    async def effective_config(pool, tenant_id, *, provider_kinds=()):
        assert tenant_id == "tenant-a"
        assert provider_kinds in ((), ("embedding",))
        return SimpleNamespace(rag_ingest_max_file_bytes=1024)

    async def persist_job(pool, *, tenant_id, job):
        persisted_jobs.append(job)

    async def schedule_job(pool, job, persistent_path, *, source_uri):
        scheduled.append((job, persistent_path, source_uri))
        return True

    monkeypatch.setattr(main, "_resolve_db_pool", resolve_pool)
    monkeypatch.setattr(main, "_authorized_route_tenant", authorized_tenant)
    monkeypatch.setattr(main, "_content_pool_for_tenant", lambda pool, tenant_id: object())
    monkeypatch.setattr(main, "_effective_tenant_config", effective_config)
    monkeypatch.setattr(main, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(main, "DOCUMENT_STORAGE_DIR", tmp_path / "docs")
    main.UPLOAD_DIR.mkdir()
    main.DOCUMENT_STORAGE_DIR.mkdir()
    monkeypatch.setattr(main, "_persist_dashboard_ingestion_job", persist_job)
    monkeypatch.setattr(main, "_schedule_dashboard_ingestion_job", schedule_job)
    monkeypatch.setattr(main, "ingestion_jobs", {})

    upload = UploadFile(filename="../../nested/report.txt", file=io.BytesIO(b"hello"), size=None)
    result = await main.upload_file(BackgroundTasks(), SimpleNamespace(), upload)

    assert result["file_name"] == "report.txt"
    assert len(persisted_jobs) == 1
    job = persisted_jobs[0]
    assert job.file_name.endswith("_report.txt")
    UUID(job.file_name.split("_", 1)[0])
    assert "/" not in job.file_name
    assert ".." not in job.file_name
    assert (main.UPLOAD_DIR / job.file_name).read_bytes() == b"hello"
    assert (main.DOCUMENT_STORAGE_DIR / job.file_name).read_bytes() == b"hello"
    assert scheduled == [
        (
            job,
            main.DOCUMENT_STORAGE_DIR / job.file_name,
            str(main.DOCUMENT_STORAGE_DIR / job.file_name),
        )
    ]


def test_provider_model_local_vrag_exposes_kind_specific_models_without_llm_fallback():
    main = load_dashboard_main()
    config = SimpleNamespace(
        rag_embed_model="embed-1024d",
        rag_rerank_model="rerank-cross-encoder",
        rag_ocr_model="lighton-ocr",
        local_vrag_llm_model="qwen-local",
        openai_model="cloud-default",
    )

    assert main._provider_model("embedding", "local_vrag", config) == "embed-1024d"
    assert main._provider_model("reranker", "local_vrag", config) == "rerank-cross-encoder"
    assert main._provider_model("ocr", "local_vrag", config) == "lighton-ocr"
    assert main._provider_model("llm", "local_vrag", config) == "qwen-local"

    no_embed_config = SimpleNamespace(
        rag_embed_model="",
        rag_rerank_model="",
        rag_ocr_model="",
        local_vrag_llm_model="qwen-local",
        openai_model="cloud-default",
    )
    assert main._provider_model("embedding", "local_vrag", no_embed_config) == ""


@pytest.mark.asyncio
async def test_mcp_factory_uses_durable_tenant_policy_and_effective_config(monkeypatch):
    from datetime import UTC, datetime

    from triple_hybrid_rag import mcp_server
    from triple_hybrid_rag.config import RAGConfig
    from triple_hybrid_rag.mcp_adapter import MCPSessionClaims

    main = load_dashboard_main()
    config = RAGConfig(_env_file=None, rag_config_toml_path="", rag_graph_enabled=False)
    calls = []

    class Pool:
        async def fetchrow(self, sql, tenant):
            calls.append((sql, tenant))
            return {
                "id": tenant,
                "display_name": tenant,
                "config": {},
                "is_active": True,
                "created_at": datetime.now(UTC),
                "updated_at": datetime.now(UTC),
            }

    pool = Pool()

    async def effective(raw_pool, tenant, *, provider_kinds):
        assert raw_pool is pool and tenant == "member-tenant"
        assert provider_kinds is None
        return config

    monkeypatch.setattr(main, "_db_pool", pool)
    monkeypatch.setattr(main, "_policy_service", None)
    monkeypatch.setattr(main, "_effective_tenant_config", effective)
    monkeypatch.setattr(main, "_content_pool_for_tenant", lambda raw_pool, tenant: raw_pool)
    claims = MCPSessionClaims(subject_id="member", allowed_tenant_ids=("member-tenant",))
    token = mcp_server._CLAIMS.set(claims)
    try:
        adapter = await main._mcp_adapter_factory()
        context = await adapter._tenant_context(
            {"tenant_id": "member-tenant"}, claims, collection="general"
        )
        assert context.tenant_id == "member-tenant"
        assert adapter.config is config
        assert calls and calls[0][1] == "member-tenant"
        rejected = await adapter.thr_get_chunk(
            {"tenant_id": "another-tenant", "chunk_id": "fake"}, claims
        )
        assert rejected["error"]["status"] == 403
    finally:
        mcp_server._CLAIMS.reset(token)
