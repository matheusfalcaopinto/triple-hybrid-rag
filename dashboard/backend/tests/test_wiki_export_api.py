"""Canonical wiki export API contract tests."""

from __future__ import annotations

import importlib.util
import io
import json
import sys
import zipfile
from contextlib import AbstractAsyncContextManager
from pathlib import Path
from types import ModuleType
from typing import Any, cast

from fastapi.testclient import TestClient

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.export import (
    BUNDLE_SCHEMA_VERSION,
    WikiChunkSnapshot,
    WikiDocumentSnapshot,
    WikiExportBundle,
    WikiExportSnapshot,
    build_wiki_export_bundle,
)
from triple_hybrid_rag.policy import TenantPolicyService

TENANT_A_HEADERS = {
    "X-Tenant-ID": "tenant-a",
    "X-Subject-ID": "alice",
    "X-Subject-Tenants": "tenant-a",
}
TENANT_B_HEADERS = {
    "X-Tenant-ID": "tenant-b",
    "X-Subject-ID": "bob",
    "X-Subject-Tenants": "tenant-b",
}


class _FakeEncoding:
    def encode(self, text: str) -> list[str]:
        return text.split()


def _install_optional_dependency_stubs() -> None:
    if "tiktoken" not in sys.modules:
        fake_tiktoken = ModuleType("tiktoken")
        fake_tiktoken_any = cast(Any, fake_tiktoken)
        fake_tiktoken_any.encoding_for_model = lambda _model: _FakeEncoding()
        fake_tiktoken_any.get_encoding = lambda _encoding: _FakeEncoding()
        sys.modules["tiktoken"] = fake_tiktoken
    if "python_multipart" not in sys.modules:
        fake_python_multipart = ModuleType("python_multipart")
        cast(Any, fake_python_multipart).__version__ = "0.0.13"
        sys.modules["python_multipart"] = fake_python_multipart


def _load_dashboard_main() -> ModuleType:
    _install_optional_dependency_stubs()
    module_path = Path(__file__).resolve().parents[1] / "main.py"
    spec = importlib.util.spec_from_file_location(
        "dashboard_backend_wiki_export_under_test", module_path
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load dashboard backend main module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class FakeWorkflowConnection:
    def __init__(self) -> None:
        self.rows: dict[tuple[str, str], dict[str, Any]] = {}
        self.execute_calls: list[tuple[Any, ...]] = []
        self.fetchrow_calls: list[tuple[Any, ...]] = []

    async def execute(self, *args: Any) -> str:
        self.execute_calls.append(args)
        (
            _sql,
            job_id,
            tenant_id,
            workflow_name,
            status,
            _active_step,
            completed_steps,
            payload,
            metadata,
            error,
        ) = args
        assert json.loads(completed_steps) == ["bundle"]
        self.rows[(str(tenant_id), str(job_id))] = {
            "job_id": job_id,
            "tenant_id": tenant_id,
            "workflow_name": workflow_name,
            "status": status,
            "payload": json.loads(payload) if isinstance(payload, str) else payload,
            "metadata": json.loads(metadata) if isinstance(metadata, str) else metadata,
            "error": error,
            "created_at": None,
            "updated_at": None,
        }
        return "INSERT 0 1"

    async def fetchrow(self, *args: Any) -> dict[str, Any] | None:
        self.fetchrow_calls.append(args)
        _sql, tenant_id, job_id, workflow_name = args
        row = self.rows.get((str(tenant_id), str(job_id)))
        if row is None or row["workflow_name"] != workflow_name:
            return None
        return row


class FakeWorkflowAcquire(AbstractAsyncContextManager[FakeWorkflowConnection]):
    def __init__(self, connection: FakeWorkflowConnection) -> None:
        self.connection = connection

    async def __aenter__(self) -> FakeWorkflowConnection:
        return self.connection

    async def __aexit__(self, exc_type: object, exc: object, traceback: object) -> None:
        return None


class FakeWorkflowPool:
    def __init__(self) -> None:
        self.connection = FakeWorkflowConnection()

    def acquire(self) -> FakeWorkflowAcquire:
        return FakeWorkflowAcquire(self.connection)


class FakeWikiExportService:
    def __init__(
        self, bundle: WikiExportBundle | None = None, error: Exception | None = None
    ) -> None:
        self.bundle = bundle
        self.error = error
        self.requests: list[dict[str, Any]] = []
        self.close_calls = 0

    async def export(self, *, tenant_id: str, collection: str | None = None) -> WikiExportBundle:
        self.requests.append({"tenant_id": tenant_id, "collection": collection})
        if self.error is not None:
            raise self.error
        if self.bundle is None:
            raise AssertionError("Fake wiki export bundle was not configured")
        return self.bundle

    async def close(self) -> None:
        self.close_calls += 1


def _configure_app(monkeypatch: Any, main_module: Any, service: FakeWikiExportService) -> None:
    config = RAGConfig(default_tenant_id="default")
    monkeypatch.setattr(main_module, "get_settings", lambda: config)
    main_module._policy_service = TenantPolicyService(
        config=config, tenant_configs={"default": {}, "tenant-a": {}, "tenant-b": {}}
    )
    main_module.wiki_export_jobs.clear()
    main_module.app.state.allow_header_auth_fallback = True
    monkeypatch.setattr(main_module, "create_wiki_export_service", lambda: service)


def _clear_app(main_module: Any) -> None:
    main_module.app.dependency_overrides.clear()
    main_module.wiki_export_jobs.clear()
    cast(Any, main_module)._policy_service = None
    main_module.app.state.allow_header_auth_fallback = False


def _fixture_bundle() -> WikiExportBundle:
    snapshot = WikiExportSnapshot(
        tenant_id="tenant-a",
        collection="general",
        documents=(
            WikiDocumentSnapshot(
                document_id="document-1",
                tenant_id="tenant-a",
                title="Source Document",
                source_checksum="sha256:source",
                collection="general",
                chunk_ids=("chunk-1",),
            ),
        ),
        chunks=(
            WikiChunkSnapshot(
                chunk_id="chunk-1",
                tenant_id="tenant-a",
                document_id="document-1",
                text="API and CLI share this logical wiki content.",
                index_in_document=0,
            ),
        ),
    )
    return build_wiki_export_bundle(snapshot, generated_at="2026-05-06T00:00:00+00:00")


def _zip_entries(response_content: bytes) -> dict[str, bytes]:
    with zipfile.ZipFile(io.BytesIO(response_content)) as archive:
        return {name: archive.read(name) for name in archive.namelist()}


def test_wiki_export_create_status_and_download_use_canonical_bundle(
    monkeypatch: Any, tmp_path: Path
) -> None:
    main = _load_dashboard_main()
    bundle = _fixture_bundle()
    service = FakeWikiExportService(bundle=bundle)
    _configure_app(monkeypatch, main, service)
    client = TestClient(main.app)

    try:
        created = client.post(
            "/v1/exports/wiki", json={"collection": "general"}, headers=TENANT_A_HEADERS
        )
        job_id = created.json()["export"]["job_id"]
        status = client.get(f"/v1/exports/wiki/{job_id}", headers=TENANT_A_HEADERS)
        download = client.get(f"/v1/exports/wiki/{job_id}/download", headers=TENANT_A_HEADERS)
    finally:
        _clear_app(main)

    assert created.status_code == 201
    created_body = created.json()
    assert created_body["api_version"] == "v1"
    assert created_body["export"]["status"] == "completed"
    assert created_body["export"]["tenant_id"] == "tenant-a"
    assert created_body["export"]["collection"] == "general"
    assert created_body["export"]["checksum"] == bundle.content_hash
    assert created_body["export"]["file_count"] == len(bundle.files)
    assert created_body["export"]["byte_size"] == len(download.content)
    assert created_body["export"]["schema_version"] == BUNDLE_SCHEMA_VERSION
    assert created_body["export"]["download_url"] == f"/v1/exports/wiki/{job_id}/download"
    assert status.status_code == 200
    assert status.json()["export"] == created_body["export"]
    assert download.status_code == 200
    assert download.headers["content-type"] == "application/zip"
    assert download.headers["x-wiki-export-checksum"] == bundle.content_hash
    assert service.requests == [{"tenant_id": "tenant-a", "collection": "general"}]
    assert service.close_calls == 1

    zip_entries = _zip_entries(download.content)
    assert zip_entries == bundle.logical_files

    cli_equivalent_zip = bundle.write_zip(tmp_path / "cli-equivalent.zip")
    assert _zip_entries(cli_equivalent_zip.read_bytes()) == zip_entries


def test_wiki_export_cross_tenant_status_and_download_are_denied(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    service = FakeWikiExportService(bundle=_fixture_bundle())
    _configure_app(monkeypatch, main, service)
    client = TestClient(main.app)

    try:
        created = client.post(
            "/v1/exports/wiki", json={"collection": "general"}, headers=TENANT_A_HEADERS
        )
        job_id = created.json()["export"]["job_id"]
        status = client.get(f"/v1/exports/wiki/{job_id}", headers=TENANT_B_HEADERS)
        download = client.get(f"/v1/exports/wiki/{job_id}/download", headers=TENANT_B_HEADERS)
    finally:
        _clear_app(main)

    assert created.status_code == 201
    assert status.status_code == 403
    assert status.json()["detail"]["reason"] == "export_job_tenant_mismatch"
    assert download.status_code == 403
    assert download.content != created.content
    assert not download.content.startswith(b"PK")


def test_wiki_export_status_and_download_do_not_expose_backend_paths(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    service = FakeWikiExportService(bundle=_fixture_bundle())
    _configure_app(monkeypatch, main, service)
    client = TestClient(main.app)

    try:
        created = client.post("/v1/exports/wiki", json={}, headers=TENANT_A_HEADERS)
        job_id = created.json()["export"]["job_id"]
        status = client.get(f"/v1/exports/wiki/{job_id}", headers=TENANT_A_HEADERS)
        download = client.get(f"/v1/exports/wiki/{job_id}/download", headers=TENANT_A_HEADERS)
    finally:
        _clear_app(main)

    forbidden = (str(main.PROJECT_ROOT), str(main.DOCUMENT_STORAGE_DIR), "/mnt/", "file://")
    exposed_text = f"{created.text}\n{status.text}\n{dict(download.headers)}"
    assert status.status_code == 200
    assert download.status_code == 200
    for value in forbidden:
        assert value not in exposed_text


def test_wiki_export_status_and_download_survive_memory_cache_loss(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    service = FakeWikiExportService(bundle=_fixture_bundle())
    pool = FakeWorkflowPool()
    _configure_app(monkeypatch, main, service)
    main.app.dependency_overrides[main.get_optional_db_pool] = lambda: pool
    client = TestClient(main.app)

    try:
        created = client.post(
            "/v1/exports/wiki", json={"collection": "general"}, headers=TENANT_A_HEADERS
        )
        job_id = created.json()["export"]["job_id"]
        main.wiki_export_jobs.clear()
        status = client.get(f"/v1/exports/wiki/{job_id}", headers=TENANT_A_HEADERS)
        download = client.get(f"/v1/exports/wiki/{job_id}/download", headers=TENANT_A_HEADERS)
    finally:
        _clear_app(main)

    assert created.status_code == 201
    assert len(pool.connection.execute_calls) == 1
    assert status.status_code == 200
    assert status.json()["export"] == created.json()["export"]
    assert download.status_code == 200
    assert _zip_entries(download.content) == _fixture_bundle().logical_files


def test_wiki_export_failure_status_uses_redacted_error(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    raw_path = "/mnt/nvme1tb/repos/triple-hybrid-rag/storage/private.zip"
    service = FakeWikiExportService(error=RuntimeError(f"failed reading {raw_path}"))
    _configure_app(monkeypatch, main, service)
    client = TestClient(main.app)

    try:
        created = client.post("/v1/exports/wiki", json={}, headers=TENANT_A_HEADERS)
        job_id = created.json()["export"]["job_id"]
        status = client.get(f"/v1/exports/wiki/{job_id}", headers=TENANT_A_HEADERS)
        download = client.get(f"/v1/exports/wiki/{job_id}/download", headers=TENANT_A_HEADERS)
    finally:
        _clear_app(main)

    assert created.status_code == 201
    assert created.json()["export"]["status"] == "failed"
    assert status.status_code == 200
    error = status.json()["export"]["error"]
    assert error == {
        "type": "RuntimeError",
        "message": "Wiki export failed; server logs contain diagnostic details.",
    }
    assert raw_path not in status.text
    assert download.status_code == 409
    assert service.close_calls == 1


def test_wiki_export_openapi_paths_are_registered() -> None:
    main = _load_dashboard_main()
    schema = main.app.openapi()

    assert "/v1/exports/wiki" in schema["paths"]
    assert "/v1/exports/wiki/{job_id}" in schema["paths"]
    assert "/v1/exports/wiki/{job_id}/download" in schema["paths"]
