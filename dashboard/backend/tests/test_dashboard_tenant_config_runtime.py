from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import sys
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, cast

import pytest


class _Request:
    headers: dict[str, str] = {}
    query_params: dict[str, str] = {}


def _load_main() -> ModuleType:
    module_path = Path(
        os.environ.get("MODULE_PATH_FOR_REVIEW", Path(__file__).parents[1] / "main.py")
    )
    module_name = f"dashboard_backend_tenant_config_runtime_{uuid.uuid4().hex}"
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load dashboard backend main module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


class _TenantConfigConn:
    def __init__(
        self,
        *,
        overrides: dict[str, dict[str, Any]] | None = None,
        profiles: list[dict[str, Any]] | None = None,
    ) -> None:
        self.overrides = overrides or {}
        self.profiles = profiles or []
        self.fetch_calls: list[tuple[str, tuple[Any, ...]]] = []
        self.fetchval_calls: list[tuple[str, tuple[Any, ...]]] = []
        self.execute_calls: list[tuple[str, tuple[Any, ...]]] = []

    async def execute(self, query: str, *args: Any) -> str:
        self.execute_calls.append((query, args))
        return "OK"

    async def fetchval(self, query: str, *args: Any) -> bool | int | None:
        self.fetchval_calls.append((query, args))
        if "pg_roles" in query or "has_table_privilege" in query:
            return False
        return None

    async def fetchrow(self, query: str, *args: Any) -> None:
        self.fetch_calls.append((query, args))
        return None

    async def fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
        self.fetch_calls.append((query, args))
        normalized = " ".join(query.lower().split())
        tenant_id = str(args[0]) if args else ""
        if "from rag_runtime_config_overrides" in normalized:
            return [
                {
                    "tenant_id": tenant_id,
                    "config_key": key,
                    "value_json": json.dumps(value),
                    "metadata": {},
                }
                for key, value in self.overrides.get(tenant_id, {}).items()
            ]
        if "from rag_llm_provider_profiles" in normalized:
            kinds = {str(kind) for kind in args[1]}
            rows = [
                dict(row)
                for row in self.profiles
                if row.get("tenant_id") == tenant_id
                and row.get("provider_kind") in kinds
                and row.get("is_active") is True
                and row.get("deleted_at") is None
            ]
            rows.sort(key=lambda row: (row.get("updated_at"), row.get("created_at")), reverse=True)
            return rows
        return []


class _TenantConfigPool:
    def __init__(self, conn: _TenantConfigConn) -> None:
        self.conn = conn

    @asynccontextmanager
    async def acquire(self, **_kwargs: Any) -> AsyncIterator[_TenantConfigConn]:
        yield self.conn


class _CanonicalResult:
    success = True
    error = None
    metadata = {"document_id": str(uuid.uuid4())}
    stats = SimpleNamespace(
        pages_processed=1,
        ocr_pages_processed=0,
        parent_chunks=0,
        child_chunks=0,
        chunks_stored=0,
    )


@pytest.mark.asyncio
async def test_runtime_config_persistence_failure_does_not_log_connection_secrets(
    caplog: pytest.LogCaptureFixture,
) -> None:
    main = _load_main()

    class FailingPool:
        @asynccontextmanager
        async def acquire(self) -> AsyncIterator[Any]:
            raise RuntimeError("connection failed for password=super-secret-token")
            yield  # pragma: no cover

    with caplog.at_level("WARNING", logger=main.logger.name):
        result = await main._persist_runtime_config_overrides(
            FailingPool(),
            tenant_id="tenant-a",
            overrides={"rag_graph_write_queue_enabled": True},
            actor="auditor",
        )

    assert result["reason"] == "persistence_unavailable"
    assert result["error"] == "RuntimeError"
    assert "super-secret-token" not in repr(result)
    assert "password=" not in caplog.text
    assert "super-secret-token" not in caplog.text
    assert "RuntimeError" in caplog.text


@pytest.mark.asyncio
async def test_runtime_config_audit_failure_does_not_log_storage_secrets(
    caplog: pytest.LogCaptureFixture,
) -> None:
    main = _load_main()

    class FailingConnection(_TenantConfigConn):
        async def fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
            raise RuntimeError("audit read failed with api_key=super-secret-token")

    with caplog.at_level("WARNING", logger=main.logger.name):
        rows = await main._get_runtime_config_audit_history(
            _TenantConfigPool(FailingConnection()), tenant_id="tenant-a"
        )

    assert rows == []
    assert "api_key=" not in caplog.text
    assert "super-secret-token" not in caplog.text
    assert "RuntimeError" in caplog.text


class _CanonicalRequest:
    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs


def _profile(
    *,
    tenant_id: str,
    provider_kind: str,
    provider_name: str,
    model: str,
    freshness_minutes: int = 0,
    dimensions: int | None = None,
) -> dict[str, Any]:
    now = datetime.now(UTC)
    return {
        "id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"{tenant_id}:{provider_kind}:{provider_name}")),
        "tenant_id": tenant_id,
        "provider_kind": provider_kind,
        "provider_type": provider_name,
        "provider_name": provider_name,
        "base_url": f"http://127.0.0.1/{tenant_id}/{provider_kind}",
        "model": model,
        "dimensions": dimensions,
        "config": {},
        "has_api_key": False,
        "is_active": True,
        "readiness_status": "ready",
        "readiness_checked_at": now - timedelta(minutes=freshness_minutes),
        "created_at": now,
        "updated_at": now,
        "deleted_at": None,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("parent_lease_owner", [None, "test-ingestion-owner"])
async def test_run_ingestion_uses_persisted_overrides_and_active_profiles_per_tenant(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, parent_lease_owner: str | None
) -> None:
    main = _load_main()
    base_config = cast(
        Any,
        main.RAGConfig(
            _env_file=None,
            rag_graph_enabled=True,
            rag_entity_extraction_enabled=False,
            rag_ocr_enabled=False,
            rag_multimodal_embedding_enabled=False,
            rag_embed_provider="jina",
            jina_api_key="",
        ),
    )
    profiles = [
        _profile(
            tenant_id="tenant-a",
            provider_kind="embedding",
            provider_name="ollama",
            model="tenant-a-embed",
            dimensions=768,
        ),
        _profile(
            tenant_id="tenant-b",
            provider_kind="embedding",
            provider_name="local",
            model="tenant-b-embed",
            dimensions=512,
        ),
        _profile(
            tenant_id="tenant-a",
            provider_kind="ocr",
            provider_name="local_vrag",
            model="tenant-a-ocr",
        ),
    ]
    conn = _TenantConfigConn(
        overrides={
            "tenant-a": {
                "rag_graph_enabled": False,
                "rag_ocr_enabled": True,
            },
            "tenant-b": {
                "rag_graph_enabled": True,
                "rag_ocr_enabled": False,
            },
        },
        profiles=profiles,
    )
    pool = _TenantConfigPool(conn)
    service_configs: list[Any] = []
    persisted_statuses: list[str] = []

    async def resolve_db_pool() -> _TenantConfigPool:
        return pool

    async def persistence_ok(*_args: Any, **_kwargs: Any) -> None:
        return None

    async def persist_update(
        _tenant_id: str, _job: Any, *, expected_lease_owner: str | None = None
    ) -> None:
        assert expected_lease_owner == parent_lease_owner
        persisted_statuses.append(_job.status)
        return None

    class CanonicalService:
        def __init__(self, **kwargs: Any) -> None:
            service_configs.append(kwargs["config"])

        async def ingest_file(
            self, request: Any, progress_callback: Any = None
        ) -> _CanonicalResult:
            assert persisted_statuses == ["pending", "running"]
            return _CanonicalResult()

        async def close(self) -> None:
            return None

    monkeypatch.setattr(main, "get_settings", lambda: base_config)
    monkeypatch.setattr(main, "_resolve_db_pool", resolve_db_pool)
    monkeypatch.setattr(main, "_canonical_ingestion_persistence_failure", persistence_ok)
    monkeypatch.setattr(main, "_persist_dashboard_ingestion_job_update", persist_update)
    monkeypatch.setattr(
        main,
        "ingestion_service",
        SimpleNamespace(
            CanonicalIngestionService=CanonicalService, IngestionServiceRequest=_CanonicalRequest
        ),
    )
    main.ingestion_jobs.clear()
    main.ingestion_jobs["job-a"] = main.IngestionJob(
        job_id="job-a",
        tenant_id="tenant-a",
        status="pending",
        file_name="doc.pdf",
        file_type="pdf",
        progress=0.0,
        stages=[],
        created_at="now",
        updated_at="now",
    )

    await main.run_ingestion(
        "job-a",
        tmp_path / "doc.pdf",
        tenant_id="tenant-a",
        parent_lease_owner=parent_lease_owner,
    )

    assert main.ingestion_jobs["job-a"].status == "completed"
    assert persisted_statuses == ["pending", "running", "completed"]
    accepted = main.ingestion_jobs["job-a"].accepted_metadata
    assert accepted["config_snapshot_origin"] == "legacy_resume"
    assert accepted["config_snapshot_audit"]["reason"] == "legacy_parent_missing_config_snapshot"
    assert accepted["config_snapshot_frozen_at"]
    assert accepted["config_snapshot"]["values"]["rag_embed_provider"] == "ollama"
    assert len(service_configs) == 1
    effective = service_configs[0]
    assert effective.rag_graph_enabled is False
    assert effective.rag_ocr_enabled is True
    assert effective.rag_embed_provider == "ollama"
    assert effective.rag_embed_model == "tenant-a-embed"
    assert effective.rag_ollama_embed_model == "tenant-a-embed"
    assert effective.rag_embed_dim_store == 768
    assert effective.rag_ocr_provider == "local_vrag"
    assert effective.rag_ocr_api_base == "http://127.0.0.1/tenant-a/ocr"
    assert effective.local_vrag_api_base == base_config.local_vrag_api_base
    profile_fetch_kinds = [
        tuple(call[1][1]) for call in conn.fetch_calls if "rag_llm_provider_profiles" in call[0]
    ]
    assert ("embedding", "ocr") in profile_fetch_kinds
    assert all("llm" not in kinds for kinds in profile_fetch_kinds)


@pytest.mark.asyncio
async def test_run_ingestion_reuses_frozen_legacy_resume_snapshot_on_retry(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    main = _load_main()
    current_config = cast(
        Any,
        main.RAGConfig(
            _env_file=None,
            rag_config_toml_path="",
            rag_entity_extraction_enabled=False,
            rag_ocr_enabled=False,
            rag_multimodal_embedding_enabled=False,
            rag_embed_provider="jina",
            rag_embed_model="current-embed",
            jina_api_key="",
        ),
    )
    frozen_config = cast(
        Any,
        main.RAGConfig(
            _env_file=None,
            rag_config_toml_path="",
            rag_entity_extraction_enabled=False,
            rag_ocr_enabled=False,
            rag_multimodal_embedding_enabled=False,
            rag_embed_provider="ollama",
            rag_embed_model="frozen-embed",
            rag_ollama_embed_model="frozen-embed",
            rag_embed_dim_store=768,
        ),
    )
    from triple_hybrid_rag.ingestion.config_snapshot import ingestion_config_snapshot

    snapshot = ingestion_config_snapshot(frozen_config)
    pool = _TenantConfigPool(_TenantConfigConn())
    service_configs: list[Any] = []
    persisted: list[str] = []

    async def resolve_db_pool() -> _TenantConfigPool:
        return pool

    async def forbidden_capture(*_args: Any, **_kwargs: Any) -> tuple[Any, dict[str, Any]]:
        raise AssertionError("existing frozen snapshot must not be recaptured")

    async def persistence_ok(*_args: Any, **_kwargs: Any) -> None:
        return None

    async def persist_update(
        _tenant_id: str, job: Any, *, expected_lease_owner: str | None = None
    ) -> None:
        assert expected_lease_owner is None
        persisted.append(job.status)

    class CanonicalService:
        def __init__(self, **kwargs: Any) -> None:
            service_configs.append(kwargs["config"])

        async def ingest_file(
            self, _request: Any, progress_callback: Any = None
        ) -> _CanonicalResult:
            return _CanonicalResult()

        async def close(self) -> None:
            return None

    monkeypatch.setattr(main, "get_settings", lambda: current_config)
    monkeypatch.setattr(main, "_resolve_db_pool", resolve_db_pool)
    monkeypatch.setattr(main, "_capture_ingestion_config", forbidden_capture)
    monkeypatch.setattr(main, "_canonical_ingestion_persistence_failure", persistence_ok)
    monkeypatch.setattr(main, "_persist_dashboard_ingestion_job_update", persist_update)
    monkeypatch.setattr(
        main,
        "ingestion_service",
        SimpleNamespace(
            CanonicalIngestionService=CanonicalService,
            IngestionServiceRequest=_CanonicalRequest,
        ),
    )
    main.ingestion_jobs.clear()
    main.ingestion_jobs["job-frozen"] = main.IngestionJob(
        job_id="job-frozen",
        tenant_id="tenant-a",
        status="pending",
        file_name="doc.pdf",
        file_type="pdf",
        progress=0.0,
        stages=[],
        accepted_metadata={
            "config_snapshot": snapshot,
            "config_snapshot_origin": "legacy_resume",
            "config_snapshot_frozen_at": "2026-09-15T00:00:00+00:00",
        },
        created_at="now",
        updated_at="now",
    )

    await main.run_ingestion("job-frozen", tmp_path / "doc.pdf", tenant_id="tenant-a")

    assert persisted == ["running", "completed"]
    assert len(service_configs) == 1
    assert service_configs[0].rag_embed_provider == "ollama"
    assert service_configs[0].rag_embed_model == "frozen-embed"
    assert main.ingestion_jobs["job-frozen"].accepted_metadata["config_snapshot"] == snapshot


@pytest.mark.asyncio
async def test_get_metrics_reports_persisted_effective_config_without_other_tenant_bleed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    main = _load_main()
    base_config = cast(
        Any,
        main.RAGConfig(
            _env_file=None,
            rag_graph_enabled=True,
            rag_ocr_enabled=False,
            rag_semantic_enabled=True,
        ),
    )
    conn = _TenantConfigConn(
        overrides={
            "tenant-a": {
                "rag_graph_enabled": False,
                "rag_ocr_enabled": True,
                "rag_semantic_enabled": False,
            },
            "tenant-b": {
                "rag_graph_enabled": True,
                "rag_ocr_enabled": False,
                "rag_semantic_enabled": True,
            },
        }
    )
    raw_pool = _TenantConfigPool(conn)

    async def resolve_db_pool() -> _TenantConfigPool:
        return raw_pool

    async def authorize(_request: Any, *, pool: Any | None = None, **_kwargs: Any) -> str:
        assert pool is raw_pool
        return "tenant-a"

    async def stats(_request: Any) -> dict[str, int]:
        return {"documents": 7}

    async def job_counts(*, tenant_id: str, pool: Any | None = None) -> dict[str, int]:
        assert tenant_id == "tenant-a"
        return {"total": 0, "pending": 0, "processing": 0, "completed": 0, "failed": 0}

    monkeypatch.setattr(main, "get_settings", lambda: base_config)
    monkeypatch.setattr(main, "_resolve_db_pool", resolve_db_pool)
    monkeypatch.setattr(main, "_authorized_route_tenant", authorize)
    monkeypatch.setattr(main, "get_database_stats", stats)
    monkeypatch.setattr(main, "_tenant_ingestion_job_counts", job_counts)

    response = await main.get_metrics(_Request())

    assert response["config"]["graph_enabled"] is False
    assert response["config"]["ocr_enabled"] is True
    assert response["config"]["semantic_enabled"] is False


@pytest.mark.asyncio
async def test_run_ingestion_tenant_mismatch_does_not_mutate_foreign_job_or_touch_pool(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    main = _load_main()
    calls: list[str] = []

    async def forbidden_pool() -> None:
        calls.append("pool")
        raise AssertionError("pool should not be resolved")

    monkeypatch.setattr(main, "_resolve_db_pool", forbidden_pool)
    main.ingestion_jobs.clear()
    original = main.IngestionJob(
        job_id="job-b",
        tenant_id="tenant-b",
        status="pending",
        file_name="doc.pdf",
        file_type="pdf",
        progress=0.0,
        stages=[],
        created_at="created",
        updated_at="updated",
    )
    main.ingestion_jobs["job-b"] = original

    await main.run_ingestion("job-b", tmp_path / "doc.pdf", tenant_id="tenant-a")

    assert calls == []
    assert main.ingestion_jobs["job-b"] is original
    assert main.ingestion_jobs["job-b"].status == "pending"
    assert main.ingestion_jobs["job-b"].error is None
    assert main.ingestion_jobs["job-b"].updated_at == "updated"


@pytest.mark.asyncio
async def test_run_ingestion_provider_readiness_failure_marks_job_failed_before_service_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    main = _load_main()
    base_config = cast(
        Any,
        main.RAGConfig(
            _env_file=None,
            rag_ocr_enabled=False,
            rag_multimodal_embedding_enabled=False,
            rag_entity_extraction_enabled=False,
            rag_embed_provider="jina",
            jina_api_key="",
        ),
    )
    conn = _TenantConfigConn(
        profiles=[
            _profile(
                tenant_id="tenant-a",
                provider_kind="embedding",
                provider_name="ollama",
                model="stale-embed",
                freshness_minutes=16,
            )
        ]
    )
    pool = _TenantConfigPool(conn)
    persisted: list[tuple[str, str, str | None]] = []

    async def resolve_db_pool() -> _TenantConfigPool:
        return pool

    async def persist_update(
        tenant_id: str, job: Any, *, expected_lease_owner: str | None = None
    ) -> None:
        assert expected_lease_owner is None
        persisted.append((tenant_id, job.status, job.error))

    class ForbiddenCanonicalService:
        def __init__(self, **_kwargs: Any) -> None:
            raise AssertionError("service must not be constructed after provider readiness failure")

    monkeypatch.setattr(main, "get_settings", lambda: base_config)
    monkeypatch.setattr(main, "_resolve_db_pool", resolve_db_pool)
    monkeypatch.setattr(main, "_persist_dashboard_ingestion_job_update", persist_update)
    monkeypatch.setattr(
        main,
        "ingestion_service",
        SimpleNamespace(
            CanonicalIngestionService=ForbiddenCanonicalService,
            IngestionServiceRequest=_CanonicalRequest,
        ),
    )
    main.ingestion_jobs.clear()
    main.ingestion_jobs["job-c"] = main.IngestionJob(
        job_id="job-c",
        tenant_id="tenant-a",
        status="pending",
        file_name="doc.pdf",
        file_type="pdf",
        progress=0.0,
        stages=[],
        created_at="now",
        updated_at="now",
    )

    await main.run_ingestion("job-c", tmp_path / "doc.pdf", tenant_id="tenant-a")

    job = main.ingestion_jobs["job-c"]
    assert job.status == "failed"
    assert "profile_readiness_not_fresh" in str(job.error)
    assert persisted == [("tenant-a", "failed", job.error)]


@pytest.mark.asyncio
async def test_run_ingestion_cancellation_keeps_parent_status_recoverable(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    main = _load_main()
    base_config = cast(
        Any,
        main.RAGConfig(
            _env_file=None,
            rag_config_toml_path="",
            rag_entity_extraction_enabled=False,
            rag_ocr_enabled=False,
            rag_multimodal_embedding_enabled=False,
        ),
    )
    pool = _TenantConfigPool(_TenantConfigConn())
    parent_lease_owner = "dashboard-recovery-owner"
    persisted: list[tuple[str, str | None, str | None]] = []

    async def resolve_db_pool() -> _TenantConfigPool:
        return pool

    async def persist_update(
        tenant_id: str, job: Any, *, expected_lease_owner: str | None = None
    ) -> None:
        assert tenant_id == "tenant-a"
        assert expected_lease_owner == parent_lease_owner
        persisted.append((job.status, job.error, expected_lease_owner))

    class CancellingService:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        async def ingest_file(self, _request: Any, progress_callback: Any = None) -> None:
            if progress_callback is not None:
                progress_callback(SimpleNamespace(status="processing"))
            raise asyncio.CancelledError

        async def close(self) -> None:
            return None

    monkeypatch.setattr(main, "get_settings", lambda: base_config)
    monkeypatch.setattr(main, "_resolve_db_pool", resolve_db_pool)
    monkeypatch.setattr(main, "_persist_dashboard_ingestion_job_update", persist_update)
    monkeypatch.setattr(
        main,
        "ingestion_service",
        SimpleNamespace(
            CanonicalIngestionService=CancellingService,
            IngestionServiceRequest=_CanonicalRequest,
        ),
    )
    main.ingestion_jobs.clear()
    main.ingestion_jobs["job-cancel"] = main.IngestionJob(
        job_id="job-cancel",
        tenant_id="tenant-a",
        status="pending",
        file_name="doc.pdf",
        file_type="pdf",
        progress=0.0,
        stages=[],
        created_at="now",
        updated_at="now",
    )

    with pytest.raises(asyncio.CancelledError):
        await main.run_ingestion(
            "job-cancel",
            tmp_path / "doc.pdf",
            tenant_id="tenant-a",
            parent_lease_owner=parent_lease_owner,
        )

    assert persisted == [
        ("pending", None, parent_lease_owner),
        ("running", None, parent_lease_owner),
        ("running", None, parent_lease_owner),
    ]
    assert main.ingestion_jobs["job-cancel"].status == "running"
    assert main._public_dashboard_ingestion_status("running") == "processing"


@pytest.mark.asyncio
async def test_run_ingestion_success_clears_stale_recovered_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    main = _load_main()
    base_config = cast(
        Any,
        main.RAGConfig(
            _env_file=None,
            rag_config_toml_path="",
            rag_entity_extraction_enabled=False,
            rag_ocr_enabled=False,
            rag_multimodal_embedding_enabled=False,
        ),
    )
    pool = _TenantConfigPool(_TenantConfigConn())
    persisted: list[tuple[str, str | None]] = []

    async def resolve_db_pool() -> _TenantConfigPool:
        return pool

    async def persistence_ok(*_args: Any, **_kwargs: Any) -> None:
        return None

    async def persist_update(
        _tenant_id: str, job: Any, *, expected_lease_owner: str | None = None
    ) -> None:
        assert expected_lease_owner is None
        persisted.append((job.status, job.error))

    class SuccessfulService:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        async def ingest_file(
            self, _request: Any, progress_callback: Any = None
        ) -> _CanonicalResult:
            if progress_callback is not None:
                progress_callback(SimpleNamespace(status="processing"))
            return _CanonicalResult()

        async def close(self) -> None:
            return None

    monkeypatch.setattr(main, "get_settings", lambda: base_config)
    monkeypatch.setattr(main, "_resolve_db_pool", resolve_db_pool)
    monkeypatch.setattr(main, "_canonical_ingestion_persistence_failure", persistence_ok)
    monkeypatch.setattr(main, "_persist_dashboard_ingestion_job_update", persist_update)
    monkeypatch.setattr(
        main,
        "ingestion_service",
        SimpleNamespace(
            CanonicalIngestionService=SuccessfulService,
            IngestionServiceRequest=_CanonicalRequest,
        ),
    )
    main.ingestion_jobs.clear()
    main.ingestion_jobs["job-recovered"] = main.IngestionJob(
        job_id="job-recovered",
        tenant_id="tenant-a",
        status="running",
        file_name="doc.pdf",
        file_type="pdf",
        progress=0.0,
        stages=[],
        error="stale previous error",
        created_at="now",
        updated_at="now",
    )

    await main.run_ingestion("job-recovered", tmp_path / "doc.pdf", tenant_id="tenant-a")

    assert persisted == [("running", None), ("running", None), ("completed", None)]
    job = main.ingestion_jobs["job-recovered"]
    assert job.status == "completed"
    assert job.error is None


@pytest.mark.asyncio
@pytest.mark.parametrize("lease_owner", [None, "current-worker"])
async def test_persist_dashboard_ingestion_normalizes_processing_to_running(
    lease_owner: str | None,
) -> None:
    main = _load_main()

    class PersistConn(_TenantConfigConn):
        async def execute(self, query: str, *args: Any) -> str:
            await super().execute(query, *args)
            return "UPDATE 1" if lease_owner is not None else "INSERT 0 1"

    conn = PersistConn()
    pool = _TenantConfigPool(conn)
    job = main.IngestionJob(
        job_id="job-processing",
        tenant_id="tenant-a",
        status="processing",
        file_name="doc.pdf",
        file_type="pdf",
        progress=0.25,
        stages=[],
        created_at="now",
        updated_at="now",
    )

    await main._persist_dashboard_ingestion_job(
        pool, tenant_id="tenant-a", job=job, expected_lease_owner=lease_owner
    )

    assert conn.execute_calls[0][1][3] == "running"
    if lease_owner is not None:
        query, args = conn.execute_calls[0]
        assert "lease_owner = $8" in query
        assert "lease_expires_at >" in query
        assert args[7] == lease_owner
