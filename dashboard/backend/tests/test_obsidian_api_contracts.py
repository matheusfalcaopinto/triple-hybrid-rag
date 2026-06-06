# pyright: reportMissingTypeStubs=false, reportExplicitAny=false, reportAny=false, reportUnknownLambdaType=false, reportUnknownVariableType=false, reportUnknownMemberType=false, reportUnknownParameterType=false, reportUnknownArgumentType=false, reportUnannotatedClassAttribute=false, reportImplicitOverride=false, reportUnnecessaryCast=false, reportUnusedCallResult=false, reportAttributeAccessIssue=false
"""Canonical Obsidian dashboard API contract tests."""

from __future__ import annotations

import importlib.util
import sys
import uuid
from contextlib import AbstractAsyncContextManager
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import Any, cast

from fastapi.testclient import TestClient

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.ingestion.obsidian import ObsidianSnapshotFile, ObsidianVaultSnapshotManifest
from triple_hybrid_rag.policy import TenantPolicyService

TENANT_HEADERS = {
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
    if "python_multipart" not in sys.modules and importlib.util.find_spec("multipart") is None:
        fake_python_multipart = ModuleType("python_multipart")
        cast(Any, fake_python_multipart).__version__ = "0.0.13"
        sys.modules["python_multipart"] = fake_python_multipart
    if (
        "python_multipart.multipart" not in sys.modules
        and importlib.util.find_spec("multipart") is None
    ):
        fake_multipart = ModuleType("python_multipart.multipart")
        cast(Any, fake_multipart).parse_options_header = lambda value: (value, {})
        sys.modules["python_multipart.multipart"] = fake_multipart


def _load_dashboard_main() -> ModuleType:
    _install_optional_dependency_stubs()
    module_path = Path(__file__).resolve().parents[1] / "main.py"
    spec = importlib.util.spec_from_file_location(
        "dashboard_backend_obsidian_contracts_under_test", module_path
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load dashboard backend main module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _manifest() -> ObsidianVaultSnapshotManifest:
    return ObsidianVaultSnapshotManifest(
        schema_version="obsidian-vault-snapshot/v1",
        vault_id="vault-1",
        vault_name="Research Vault",
        source_kind="backend_local_path",
        snapshot_id="snapshot-1",
        files=[ObsidianSnapshotFile(path="Projects/Alpha.md", size_bytes=12, sha256="abc")],
        total_files=1,
        total_size_bytes=12,
    )


def _obsidian_metadata() -> dict[str, Any]:
    return {
        "obsidian": {
            "vault_id": "vault-1",
            "vault_name": "Research Vault",
            "note_path": "Projects/Alpha.md",
            "note_title": "Alpha",
            "frontmatter": {"status": "active"},
            "tags": ["project", "alpha"],
            "aliases": ["A"],
            "wikilinks": [{"target": "Beta", "alias": None, "heading": None, "block_id": None}],
            "embeds": [
                {"target": "Images/Diagram.png", "alias": None, "heading": None, "block_id": None}
            ],
            "unresolved_links": [{"target": "Missing", "normalized_target": "missing"}],
            "backlinks": 2,
            "source_kind": "backend_local_path",
            "sync_schema_version": "obsidian-sync/v1",
            "snapshot_id": "snapshot-1",
            "source_fingerprint": "/home/alice/private-vault",
        }
    }


class FakeConnection:
    def __init__(self) -> None:
        self.fetch_calls: list[tuple[Any, ...]] = []
        self.fetchrow_calls: list[tuple[Any, ...]] = []
        self.execute_calls: list[tuple[Any, ...]] = []
        self.visible_note_tenants = {"tenant-a"}
        self.visible_job_tenants = {"tenant-a"}

    async def fetch(self, *args: Any) -> list[dict[str, Any]]:
        self.fetch_calls.append(args)
        sql = str(args[0]).lower()
        if "from rag_documents d" in sql and "obsidian" in sql:
            if args[1] not in self.visible_note_tenants:
                return []
            return [self._note_row(args[1])]
        if "from rag_entities e" in sql and "mention_count" in sql:
            assert args[3] == "obsidian_note"
            assert args[4] == "vault-1"
            return [
                {
                    "id": uuid.UUID("00000000-0000-0000-0000-000000000101"),
                    "name": "obsidian:vault-1:Projects/Alpha.md",
                    "entity_type": "obsidian_note",
                    "mention_count": 1,
                    "metadata": _obsidian_metadata(),
                }
            ]
        if "from rag_relations r" in sql:
            assert args[3] == "obsidian_links_to"
            assert args[4] == "vault-1"
            return [
                {
                    "id": uuid.UUID("00000000-0000-0000-0000-000000000102"),
                    "subject_entity_id": uuid.UUID("00000000-0000-0000-0000-000000000101"),
                    "object_entity_id": uuid.UUID("00000000-0000-0000-0000-000000000101"),
                    "relation_type": "obsidian_links_to",
                    "confidence": 1.0,
                    "metadata": _obsidian_metadata(),
                }
            ]
        return []

    async def fetchrow(self, *args: Any) -> dict[str, Any] | None:
        self.fetchrow_calls.append(args)
        sql = str(args[0]).lower()
        if "from rag_workflow_jobs" in sql:
            if args[1] not in self.visible_job_tenants:
                return None
            return {
                "job_id": args[2],
                "tenant_id": args[1],
                "workflow_name": "obsidian_sync",
                "status": "completed",
                "payload": {
                    "source_kind": "backend_local_path",
                    "vault_id": "vault-1",
                    "vault_name": "Research Vault",
                },
                "metadata": {
                    "manifest": _manifest().to_public_dict(),
                    "result": {"vault_id": "vault-1", "notes": 1, "chunks": 2},
                    "graph_result": {"entities": 1, "relations": 1},
                },
                "error": None,
                "created_at": datetime(2026, 5, 5, 12, 0, tzinfo=UTC),
                "updated_at": datetime(2026, 5, 5, 12, 1, tzinfo=UTC),
            }
        if "from rag_documents d" in sql and "obsidian" in sql:
            if args[1] not in self.visible_note_tenants:
                return None
            return self._note_row(args[1])
        return None

    async def execute(self, *args: Any) -> str:
        self.execute_calls.append(args)
        return "INSERT 0 1"

    def _note_row(self, tenant_id: str) -> dict[str, Any]:
        return {
            "id": uuid.UUID("00000000-0000-0000-0000-000000000100"),
            "tenant_id": tenant_id,
            "collection": "obsidian",
            "title": "Alpha",
            "metadata": _obsidian_metadata(),
            "chunk_count": 3,
            "graph_edge_count": 2,
            "created_at": datetime(2026, 5, 5, 12, 0, tzinfo=UTC),
            "updated_at": datetime(2026, 5, 5, 12, 1, tzinfo=UTC),
        }


class FakeAcquire(AbstractAsyncContextManager[FakeConnection]):
    def __init__(self, connection: FakeConnection) -> None:
        self.connection = connection

    async def __aenter__(self) -> FakeConnection:
        return self.connection

    async def __aexit__(self, exc_type: object, exc: object, traceback: object) -> None:
        return None


class FakePool:
    def __init__(self) -> None:
        self.connection = FakeConnection()

    def acquire(self) -> FakeAcquire:
        return FakeAcquire(self.connection)


def _configure_app(monkeypatch: Any, main_module: Any, pool: FakePool) -> list[dict[str, Any]]:
    sync_calls: list[dict[str, Any]] = []
    config = RAGConfig(default_tenant_id="default", rag_obsidian_allowed_roots="/tmp")
    monkeypatch.setattr(main_module, "get_settings", lambda: config)
    main_module._policy_service = TenantPolicyService(
        config=config, tenant_configs={"default": {}, "tenant-a": {}, "tenant-b": {}}
    )
    main_module.app.dependency_overrides[main_module.get_db_pool] = lambda: pool
    monkeypatch.setattr(
        main_module, "acquire_local_obsidian_vault_snapshot", lambda *args, **kwargs: _manifest()
    )
    monkeypatch.setattr(
        main_module, "acquire_uploaded_obsidian_snapshot", lambda *args, **kwargs: _manifest()
    )
    monkeypatch.setattr(
        main_module,
        "_read_local_obsidian_note_files",
        lambda *_args: {"Projects/Alpha.md": "# Alpha"},
    )
    monkeypatch.setattr(
        main_module,
        "_read_uploaded_obsidian_note_files",
        lambda *_args: {"Projects/Alpha.md": "# Alpha"},
    )

    async def fake_run_obsidian_sync(**kwargs: Any) -> dict[str, Any]:
        sync_calls.append(kwargs)
        return {
            "job_id": "obsidian-job-1",
            "status": "completed",
            "result": {"vault_id": "vault-1", "notes": 1, "chunks": 2},
            "graph_result": {"entities": 1, "relations": 1},
            "manifest": _manifest().to_public_dict(),
        }

    monkeypatch.setattr(main_module, "_run_obsidian_sync", fake_run_obsidian_sync)
    return sync_calls


def _clear_app(main_module: Any) -> None:
    main_module.app.dependency_overrides.clear()
    cast(Any, main_module)._policy_service = None


def test_local_path_sync_contract_is_tenant_scoped_and_redacts_absolute_paths(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    sync_calls = _configure_app(monkeypatch, main, pool)

    try:
        response = TestClient(main.app).post(
            "/v1/obsidian/sync/local",
            json={
                "vault_path": "/tmp/private-vault",
                "vault_id": "vault-1",
                "vault_name": "Research Vault",
            },
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert response.status_code == 201, response.text
    body = response.json()
    assert body["api_version"] == "v1"
    assert body["result"]["notes"] == 1
    assert body["manifest"]["files"][0]["path"] == "Projects/Alpha.md"
    assert "/tmp/private-vault" not in response.text
    assert sync_calls[0]["tenant_id"] == "tenant-a"


def test_upload_snapshot_sync_contract_uses_multipart_without_writeback(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    sync_calls = _configure_app(monkeypatch, main, pool)

    try:
        response = TestClient(main.app).post(
            "/v1/obsidian/sync/upload",
            json={
                "vault_id": "vault-1",
                "vault_name": "Research Vault",
                "files": [{"path": "Projects/Alpha.md", "text": "# Alpha"}],
            },
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert response.status_code == 201, response.text
    assert response.json()["status"] == "completed"
    assert sync_calls[0]["upload_id"].startswith("obsidian-upload-")
    assert "write" not in response.text.lower()


def test_sync_status_result_is_tenant_scoped(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    _configure_app(monkeypatch, main, pool)

    try:
        response = TestClient(main.app).get(
            "/v1/obsidian/sync/obsidian-job-1", headers=TENANT_HEADERS
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200
    body = response.json()
    assert body["job"]["tenant_id"] == "tenant-a"
    assert body["job"]["result"]["notes"] == 1
    assert pool.connection.fetchrow_calls[0][1:4] == ("tenant-a", "obsidian-job-1", "obsidian_sync")


def test_notes_list_and_detail_expose_obsidian_metadata_without_absolute_paths(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    _configure_app(monkeypatch, main, pool)

    try:
        client = TestClient(main.app)
        list_response = client.get("/v1/obsidian/notes?vault_id=vault-1", headers=TENANT_HEADERS)
        detail_response = client.get(
            "/v1/obsidian/notes/vault-1/Projects/Alpha.md", headers=TENANT_HEADERS
        )
    finally:
        _clear_app(main)

    assert list_response.status_code == 200
    note = list_response.json()["notes"][0]
    assert note["note_path"] == "Projects/Alpha.md"
    assert note["frontmatter"] == {"status": "active"}
    assert note["tags"] == ["project", "alpha"]
    assert note["aliases"] == ["A"]
    assert note["outlinks"][0]["target"] == "Beta"
    assert note["backlinks"] == 2
    assert note["unresolved_links"][0]["target"] == "Missing"
    assert note["embeds"][0]["target"] == "Images/Diagram.png"
    assert note["chunk_count"] == 3
    assert note["graph_edge_count"] == 2
    assert "/home/alice/private-vault" not in list_response.text
    assert detail_response.status_code == 200
    assert detail_response.json()["note"]["obsidian"]["note_path"] == "Projects/Alpha.md"


def test_graph_filters_include_obsidian_entity_and_relation_types(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    _configure_app(monkeypatch, main, pool)

    try:
        response = TestClient(main.app).get(
            "/v1/graphs?entity_type=obsidian_note&relation_type=obsidian_links_to&vault_id=vault-1",
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert response.status_code == 200
    body = response.json()
    assert body["nodes"][0]["type"] == "obsidian_note"
    assert body["edges"][0]["type"] == "obsidian_links_to"
    assert body["stats"]["entity_types"] == ["obsidian_note"]


def test_obsidian_routes_enforce_tenant_policy_before_data_access(monkeypatch: Any) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    _configure_app(monkeypatch, main, pool)

    try:
        response = TestClient(main.app).get(
            "/v1/obsidian/notes",
            headers={
                "X-Tenant-ID": "tenant-b",
                "X-Subject-ID": "alice",
                "X-Subject-Tenants": "tenant-a",
            },
        )
    finally:
        _clear_app(main)

    assert response.status_code == 403
    assert pool.connection.fetch_calls == []


def test_authorized_tenant_cannot_read_another_tenants_obsidian_notes_or_jobs(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    _configure_app(monkeypatch, main, pool)

    try:
        client = TestClient(main.app)
        notes_response = client.get("/v1/obsidian/notes?vault_id=vault-1", headers=TENANT_B_HEADERS)
        detail_response = client.get(
            "/v1/obsidian/notes/vault-1/Projects/Alpha.md", headers=TENANT_B_HEADERS
        )
        job_response = client.get("/v1/obsidian/sync/obsidian-job-1", headers=TENANT_B_HEADERS)
    finally:
        _clear_app(main)

    assert notes_response.status_code == 200
    assert notes_response.json()["notes"] == []
    assert detail_response.status_code == 404
    assert job_response.status_code == 404
    assert all(call[1] == "tenant-b" for call in pool.connection.fetch_calls)
    assert all(call[1] == "tenant-b" for call in pool.connection.fetchrow_calls)


def test_rejected_local_obsidian_source_ingests_zero_documents_chunks_or_edges(
    monkeypatch: Any,
    tmp_path: Path,
) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    allowed = tmp_path / "allowed"
    outside = tmp_path / "outside"
    allowed.mkdir()
    outside.mkdir()
    config = RAGConfig(default_tenant_id="default", rag_obsidian_allowed_roots=str(allowed))
    monkeypatch.setattr(main, "get_settings", lambda: config)
    cast(Any, main)._policy_service = TenantPolicyService(
        config=config, tenant_configs={"tenant-a": {}}
    )
    main.app.dependency_overrides[main.get_db_pool] = lambda: pool

    try:
        response = TestClient(main.app).post(
            "/v1/obsidian/sync/local",
            json={
                "vault_path": str(outside),
                "vault_id": "vault-1",
                "vault_name": "Research Vault",
            },
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert response.status_code == 400
    assert "outside configured allowed roots" in response.text
    assert pool.connection.execute_calls == []
    assert pool.connection.fetch_calls == []
    assert pool.connection.fetchrow_calls == []


def test_rejected_uploaded_obsidian_json_path_ingests_zero_documents_chunks_or_edges(
    monkeypatch: Any,
) -> None:
    main = _load_dashboard_main()
    pool = FakePool()
    config = RAGConfig(default_tenant_id="default", rag_obsidian_allowed_roots="/tmp")
    monkeypatch.setattr(main, "get_settings", lambda: config)
    cast(Any, main)._policy_service = TenantPolicyService(
        config=config, tenant_configs={"tenant-a": {}}
    )
    main.app.dependency_overrides[main.get_db_pool] = lambda: pool

    try:
        response = TestClient(main.app).post(
            "/v1/obsidian/sync/upload",
            json={
                "vault_id": "vault-1",
                "vault_name": "Research Vault",
                "files": [{"path": "../escape.md", "text": "secret"}],
            },
            headers=TENANT_HEADERS,
        )
    finally:
        _clear_app(main)

    assert response.status_code == 400
    assert "vault-relative" in response.text
    assert pool.connection.execute_calls == []
    assert pool.connection.fetch_calls == []
    assert pool.connection.fetchrow_calls == []
