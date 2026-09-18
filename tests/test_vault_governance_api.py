from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from triple_hybrid_rag.api.vault_governance import (
    AuthorizedVaultGovernanceContext,
    build_vault_governance_router,
)
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.export.wiki import (
    WikiChunkSnapshot,
    WikiDocumentSnapshot,
    WikiExportSnapshot,
)


class FakeVaultGovernancePool:
    def __init__(self) -> None:
        self.events: dict[str, dict[str, Any]] = {}
        self.queries: list[str] = []

    @asynccontextmanager
    async def acquire(self) -> AsyncIterator[FakeVaultGovernancePool]:
        yield self

    async def execute(self, query: str, *args: Any) -> str:
        self.queries.append(query)
        assert "rag_audit_events" in query
        tenant_id, event_id, action, resource_id, actor, outcome, metadata_json = args
        metadata = json.loads(metadata_json)
        self.events[event_id] = {
            "tenant_id": tenant_id,
            "event_id": event_id,
            "action": action,
            "resource_id": resource_id,
            "actor": actor,
            "outcome": outcome,
            "metadata": metadata,
            "created_at": datetime.now(UTC),
        }
        return "INSERT 0 1"

    async def fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
        self.queries.append(query)
        tenant_id, contract, report_id, limit = args
        rows = [
            event
            for event in self.events.values()
            if event["tenant_id"] == tenant_id
            and event["metadata"].get("contract") == contract
            and (report_id is None or event["event_id"] == report_id)
        ]
        return rows[:limit]


class SnapshotRepository:
    def __init__(self, tenant_id: str = "tenant-a", *, empty: bool = False) -> None:
        self.tenant_id = tenant_id
        self.empty = empty

    async def load_snapshot(self, tenant_id: str, collection: str | None) -> WikiExportSnapshot:
        assert tenant_id == "tenant-a"
        assert collection == "general"
        if self.empty:
            return WikiExportSnapshot(
                tenant_id=self.tenant_id,
                collection=collection,
                documents=(),
                chunks=(),
            )
        return WikiExportSnapshot(
            tenant_id=self.tenant_id,
            collection=collection,
            documents=(
                WikiDocumentSnapshot(
                    document_id="public-document-id",
                    tenant_id=self.tenant_id,
                    title="Governed Doc",
                    source_checksum="sha256",
                    occurrence_ids=("occ-1",),
                    source_uris=("obsidian://governed",),
                ),
            ),
            chunks=(
                WikiChunkSnapshot(
                    chunk_id="chunk-1",
                    tenant_id=self.tenant_id,
                    document_id="public-document-id",
                    text="Governed body",
                    occurrence_id="occ-1",
                ),
            ),
        )


def _client(
    config: RAGConfig,
    *,
    roles: tuple[str, ...] = ("governance",),
    repository: SnapshotRepository | None = None,
    pool: FakeVaultGovernancePool | None = None,
    tenant_id: str = "tenant-a",
    durable_store: bool = True,
) -> TestClient:
    app = FastAPI()
    pool = pool or FakeVaultGovernancePool()

    def authorize(_request: object) -> AuthorizedVaultGovernanceContext:
        return AuthorizedVaultGovernanceContext(
            config=config,
            tenant_id=tenant_id,
            subject_id="subject-a",
            pool=pool if durable_store else None,
            roles=roles,
            collection="general",
            repository=repository,
        )

    app.include_router(build_vault_governance_router(authorize))
    return TestClient(app)


def test_missing_audit_store_prevents_materialization(tmp_path: Path) -> None:
    config = RAGConfig.model_validate(
        {"rag_vault_governance_enabled": True, "rag_vault_export_dir": str(tmp_path / "vault")}
    )
    response = _client(config, durable_store=False).post(
        "/v1/vault-governance/reports", json={"materialize": True}
    )
    assert response.status_code == 503
    assert not (tmp_path / "vault").exists()


@pytest.mark.parametrize("operation", ["create", "history", "read"])
def test_audit_store_failure_is_explicit_and_sanitized(tmp_path: Path, operation: str) -> None:
    class FailedPool(FakeVaultGovernancePool):
        async def execute(self, query: str, *args: Any) -> str:
            raise RuntimeError("password=private-database-secret")

        async def fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
            raise RuntimeError("password=private-database-secret")

    config = RAGConfig.model_validate(
        {"rag_vault_governance_enabled": True, "rag_vault_export_dir": str(tmp_path / "vault")}
    )
    client = _client(config, pool=FailedPool())
    if operation == "create":
        response = client.post("/v1/vault-governance/reports", json={})
    else:
        suffix = "/report-id" if operation == "read" else ""
        response = client.get(f"/v1/vault-governance/reports{suffix}")
    assert response.status_code == 503
    assert response.json()["detail"] == "Vault governance audit store unavailable"
    assert "private-database-secret" not in response.text


def test_policy_endpoint_returns_packaged_contract(tmp_path: Path) -> None:
    config = cast(Any, RAGConfig)(
        _env_file=None,
        rag_vault_governance_enabled=True,
        rag_vault_export_dir=str(tmp_path / "vault"),
    )
    response = _client(config).get("/v1/vault-governance/policy")

    assert response.status_code == 200
    payload = response.json()
    assert payload["tenant_id"] == "tenant-a"
    assert "Do not auto-resolve contradictory claims" in payload["policy"]


def test_report_materializes_configured_tenant_vault_without_client_path(tmp_path: Path) -> None:
    config = cast(Any, RAGConfig)(
        _env_file=None,
        rag_vault_governance_enabled=True,
        rag_vault_export_dir=str(tmp_path / "vault"),
    )
    response = _client(config).post(
        "/v1/vault-governance/reports",
        json={"materialize": True, "rules": {"check_links": False, "check_frontmatter": False}},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["tenant_id"] == "tenant-a"
    assert payload["persisted"] is True
    assert payload["report_id"].startswith("vault-governance-report:")
    assert payload["materialized"]["written"] is True
    assert "path" not in payload["materialized"]
    assert payload["vault"] == {"tenant_id": "tenant-a"}
    assert "vault_path" not in payload
    assert (tmp_path / "vault" / "tenant-a" / "AGENT_SCHEMA.md").exists()


def test_report_rejects_path_like_collection(tmp_path: Path) -> None:
    config = cast(Any, RAGConfig)(
        _env_file=None,
        rag_vault_governance_enabled=True,
        rag_vault_export_dir=str(tmp_path / "vault"),
    )
    response = _client(config).post(
        "/v1/vault-governance/reports",
        json={"collection": "../outside"},
    )

    assert response.status_code == 422


def test_materialize_requires_governance_role(tmp_path: Path) -> None:
    config = cast(Any, RAGConfig)(
        _env_file=None,
        rag_vault_governance_enabled=True,
        rag_vault_export_dir=str(tmp_path / "vault"),
    )
    response = _client(config, roles=("reviewer",)).post(
        "/v1/vault-governance/reports",
        json={"materialize": True},
    )

    assert response.status_code == 403


def test_disabled_report_is_explicit_not_passed(tmp_path: Path) -> None:
    config = cast(Any, RAGConfig)(
        _env_file=None,
        rag_vault_governance_enabled=False,
        rag_vault_export_dir=str(tmp_path / "vault"),
    )
    response = _client(config).post("/v1/vault-governance/reports", json={})

    assert response.status_code == 200
    report = response.json()["report"]
    assert report["passed"] is None
    assert report["status"] == "disabled"


def test_reports_are_persisted_listed_and_reloaded_by_tenant(tmp_path: Path) -> None:
    pool = FakeVaultGovernancePool()
    config = cast(Any, RAGConfig)(
        _env_file=None,
        rag_vault_governance_enabled=True,
        rag_vault_export_dir=str(tmp_path / "vault"),
    )
    client = _client(config, pool=pool)
    created = client.post(
        "/v1/vault-governance/reports",
        json={"materialize": True, "rules": {"check_frontmatter": False}},
    )
    assert created.status_code == 200, created.text
    report_id = created.json()["report_id"]
    stored = pool.events[report_id]["metadata"]
    assert stored["contract"] == "vault-governance.api.report.v1"
    assert stored["capability_id"] == "vault_governance_agent_schema_md"
    assert stored["feature_id"] == 150
    assert stored["report"]["identities"]["tenant_id"] == "tenant-a"
    assert stored["report"]["identities"]["schema_revision"]
    assert stored["report"]["identities"]["code_revision"]
    assert stored["report"]["identities"]["config_fingerprint"]
    assert stored["report"]["identities"]["corpus_fingerprint"]
    assert "vault_path" not in stored["report"]

    history = client.get("/v1/vault-governance/reports")
    assert history.status_code == 200
    assert [item["report_id"] for item in history.json()["reports"]] == [report_id]

    reloaded = client.get(f"/v1/vault-governance/reports/{report_id}")
    assert reloaded.status_code == 200
    assert reloaded.json()["report"]["report_id"] == report_id

    other = _client(config, pool=pool, tenant_id="tenant-b")
    hidden = other.get(f"/v1/vault-governance/reports/{report_id}")
    assert hidden.status_code == 404
    other_history = other.get("/v1/vault-governance/reports")
    assert other_history.status_code == 200
    assert other_history.json()["reports"] == []


def test_report_rejects_unsupported_rule_keys_and_regex(tmp_path: Path) -> None:
    config = cast(Any, RAGConfig)(
        _env_file=None,
        rag_vault_governance_enabled=True,
        rag_vault_export_dir=str(tmp_path / "vault"),
    )
    response = _client(config).post(
        "/v1/vault-governance/reports",
        json={"rules": {"check_agent_schema": False}},
    )
    assert response.status_code == 422

    response = _client(config).post(
        "/v1/vault-governance/reports",
        json={"rules": {"forbidden_tag_patterns": ["^(a+)+$"]}},
    )
    assert response.status_code == 422


def test_snapshot_export_materializes_and_reloads_tenant_vault(tmp_path: Path) -> None:
    config = cast(Any, RAGConfig)(
        _env_file=None,
        rag_vault_export_enabled=True,
        rag_vault_governance_enabled=True,
        rag_vault_export_dir=str(tmp_path / "vault"),
    )
    response = _client(config, repository=SnapshotRepository()).post(
        "/v1/vault-governance/reports",
        json={"source": "snapshot_export", "rules": {"check_frontmatter": False}},
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["report"]["passed"] is True
    note = tmp_path / "vault" / "tenant-a" / "governed-doc.md"
    assert "Governed body" in note.read_text(encoding="utf-8")
    assert (tmp_path / "vault" / "tenant-a" / "AGENT_SCHEMA.md").exists()

    response = _client(config, roles=("reviewer",), repository=SnapshotRepository()).post(
        "/v1/vault-governance/reports",
        json={"rules": {"check_frontmatter": False}},
    )
    assert response.status_code == 200
    assert response.json()["report"]["passed"] is True


@pytest.mark.parametrize("empty_snapshot", [False, True])
def test_snapshot_export_honors_explicit_materialize_after_export(
    tmp_path: Path, empty_snapshot: bool
) -> None:
    config = cast(Any, RAGConfig)(
        _env_file=None,
        rag_vault_export_enabled=True,
        rag_vault_governance_enabled=True,
        rag_vault_export_dir=str(tmp_path / "vault"),
    )
    response = _client(config, repository=SnapshotRepository(empty=empty_snapshot)).post(
        "/v1/vault-governance/reports",
        json={
            "source": "snapshot_export",
            "materialize": True,
            "rules": {"check_frontmatter": False},
        },
    )

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["report"]["passed"] is True
    assert payload["materialized"]["enabled"] is True
    assert "path" not in payload["materialized"]
    schema_path = tmp_path / "vault" / "tenant-a" / "AGENT_SCHEMA.md"
    schema_text = schema_path.read_text(encoding="utf-8")
    assert "contract_version: thr-vault-agent-schema-v1" in schema_text
    assert "<!-- thr:agent-schema:start -->" in schema_text
    assert "<!-- thr:agent-schema:end -->" in schema_text
    if empty_snapshot:
        assert payload["materialized"]["created"] is True
        assert not (tmp_path / "vault" / "tenant-a" / "governed-doc.md").exists()
    else:
        assert "Governed body" in (tmp_path / "vault" / "tenant-a" / "governed-doc.md").read_text(
            encoding="utf-8"
        )


def test_snapshot_export_rejects_cross_tenant_snapshot(tmp_path: Path) -> None:
    config = cast(Any, RAGConfig)(
        _env_file=None,
        rag_vault_export_enabled=True,
        rag_vault_governance_enabled=True,
        rag_vault_export_dir=str(tmp_path / "vault"),
    )
    response = _client(config, repository=SnapshotRepository("tenant-b")).post(
        "/v1/vault-governance/reports",
        json={"source": "snapshot_export"},
    )

    assert response.status_code == 400
