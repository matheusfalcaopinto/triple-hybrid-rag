from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import Any

import pytest
from fastapi import HTTPException

from dashboard.backend import main
from triple_hybrid_rag.config import RAGConfig


class Row(dict):
    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


class FakeTransaction:
    async def __aenter__(self) -> FakeTransaction:
        return self

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None


class FakeConn:
    def __init__(self, *, membership_roles: dict[tuple[str, str], str] | None = None) -> None:
        self.membership_roles = membership_roles or {}
        self.fetchrow_results: list[Any] = []
        self.fetch_results: list[list[Any]] = []
        self.executed: list[tuple[str, tuple[Any, ...]]] = []
        self.fetchrow_calls: list[tuple[str, tuple[Any, ...]]] = []
        self.fetch_calls: list[tuple[str, tuple[Any, ...]]] = []

    def transaction(self) -> FakeTransaction:
        return FakeTransaction()

    async def fetchrow(self, sql: str, *args: Any) -> Any:
        self.fetchrow_calls.append((sql, args))
        if "rag_user_tenant_memberships" in sql:
            user_id = str(args[0])
            tenant_id = str(args[1])
            role = self.membership_roles.get((user_id, tenant_id))
            return Row(role=role) if role is not None else None
        if self.fetchrow_results:
            return self.fetchrow_results.pop(0)
        return None

    async def fetch(self, sql: str, *args: Any) -> list[Any]:
        self.fetch_calls.append((sql, args))
        if self.fetch_results:
            return self.fetch_results.pop(0)
        return []

    async def execute(self, sql: str, *args: Any) -> str:
        self.executed.append((sql, args))
        return "UPDATE 1"


class FakePool:
    def __init__(self, conn: FakeConn) -> None:
        self.conn = conn

    @asynccontextmanager
    async def acquire(self):
        yield self.conn


FakeConn.__module__ = "backend_api_fakes"
FakePool.__module__ = "backend_api_fakes"


def _request(
    *,
    tenant_id: str = "tenant-a",
    user_id: str | None = None,
    roles: list[str] | None = None,
    headers: dict[str, str] | None = None,
) -> SimpleNamespace:
    merged_headers = {"X-Tenant-ID": tenant_id, **(headers or {})}
    auth_user = SimpleNamespace(
        user_id=user_id or str(uuid.uuid4()),
        tenant_id=tenant_id,
        roles=roles or ["owner"],
        is_admin=False,
        email="owner@example.test",
    )
    return SimpleNamespace(
        headers=merged_headers, query_params={}, state=SimpleNamespace(auth_user=auth_user)
    )


def test_dashboard_ingestion_pending_result_is_not_terminal_and_preserves_status_metadata() -> None:
    row = Row(
        job_id="job-1",
        tenant_id="tenant-a",
        status="pending",
        active_step="ocr",
        payload={"file_name": "scan.pdf", "file_type": "application/pdf"},
        metadata={
            "result": {"durable_file_path": "/tmp/upload.pdf", "collection": "docs"},
            "current_stage": "ocr",
            "counters": {"pages": 2},
            "content_status": "received",
            "extraction_status": "pending",
            "graph_status": "pending",
            "entity_extraction_status": "pending",
        },
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
        updated_at=datetime(2026, 1, 1, tzinfo=UTC),
    )

    job = main._dashboard_ingestion_job_row_to_model(row)
    payload = main._dashboard_ingestion_job_payload(job)

    assert payload["status"] == "pending"
    assert payload["result"] == {"durable_file_path": "/tmp/upload.pdf", "collection": "docs"}
    assert payload["terminal_result"] is None
    assert payload["accepted_metadata"] == {
        "durable_file_path": "/tmp/upload.pdf",
        "collection": "docs",
    }
    assert payload["current_stage"] == "ocr"
    assert payload["counters"] == {"pages": 2}
    assert payload["content_status"] == "received"
    assert payload["entity_extraction_status"] == "pending"


def test_v1_workflow_job_keeps_nested_metadata_status_without_terminal_projection() -> None:
    row = Row(
        job_id="wf-1",
        tenant_id="tenant-a",
        workflow_name="dashboard_ingestion",
        status="pending",
        active_step="ocr",
        completed_steps=[],
        payload={"file_name": "scan.pdf", "file_type": "application/pdf"},
        metadata={
            "result": {"accepted": True},
            "status_metadata": {"content": "received", "graph": "pending"},
            "entity_extraction_status": "pending",
        },
        error=None,
        created_at=datetime(2026, 1, 1, tzinfo=UTC),
        updated_at=datetime(2026, 1, 1, tzinfo=UTC),
    )

    job = main._workflow_job(row)

    assert job["status"] == "pending"
    assert job["metadata"]["result"] == {"accepted": True}
    assert job["metadata"]["status_metadata"] == {"content": "received", "graph": "pending"}
    assert "terminal_result" not in job
    assert job["entity_extraction_status"] == "pending"


@pytest.mark.asyncio
async def test_membership_is_resolved_for_selected_tenant_before_owner_role_check() -> None:
    user_id = str(uuid.uuid4())
    conn = FakeConn(
        membership_roles={(user_id, "tenant-a"): "owner", (user_id, "tenant-b"): "member"}
    )
    pool = FakePool(conn)
    request = _request(tenant_id="tenant-b", user_id=user_id, roles=["owner"])

    tenant_id = await main._authorized_route_tenant(request, pool=pool)

    assert tenant_id == "tenant-b"
    assert request.state.auth_user.roles == ["member"]
    with pytest.raises(HTTPException) as exc:
        await main._require_admin_or_owner_role(request, pool=pool)
    assert exc.value.status_code == 403
    assert exc.value.detail == {"reason": "admin_or_owner_role_required"}


@pytest.mark.asyncio
async def test_owner_config_update_persists_only_mutable_non_secret_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _request(tenant_id="tenant-a", roles=["owner"])
    pool = FakePool(FakeConn())
    persisted: dict[str, Any] = {}

    async def authorized(req: Any, *, pool: Any | None = None, fallback: str = "default") -> str:
        req.state.auth_user.roles = ["owner"]
        return "tenant-a"

    async def metadata(
        req: Any = None, db_pool: Any = None, mutable_only: bool = False
    ) -> dict[str, Any]:
        return {
            "rag_ingest_max_pages": {
                "type": "integer",
                "mutable": True,
                "category": "Upload",
            }
        }

    async def persist(
        pool: Any, *, tenant_id: str, overrides: dict[str, Any], actor: str
    ) -> dict[str, Any]:
        persisted.update(tenant_id=tenant_id, overrides=overrides, actor=actor)
        return {"persisted": True, "applied": True}

    monkeypatch.setattr(main, "_authorized_route_tenant", authorized)
    monkeypatch.setattr(main, "get_config_metadata", metadata)

    async def effective_config(pool: Any, tenant_id: str) -> RAGConfig:
        return RAGConfig()

    monkeypatch.setattr(main, "_effective_tenant_config", effective_config)
    monkeypatch.setattr(main, "_content_pool_for_tenant", lambda pool, tenant_id: pool)
    monkeypatch.setattr(main, "_persist_runtime_config_overrides", persist)
    monkeypatch.setattr(main, "reset_embedder", lambda: None)

    response = await main.update_config(
        main.ConfigUpdate(
            updates={"rag_ingest_max_pages": 42, "openai_api_key": "should-not-persist"}
        ),
        request=request,
        pool=pool,
    )

    assert response["updated_keys"] == ["rag_ingest_max_pages"]
    assert response["rejected_keys"] == ["openai_api_key"]
    assert persisted == {
        "tenant_id": "tenant-a",
        "overrides": {"rag_ingest_max_pages": 42},
        "actor": "owner@example.test",
    }


@pytest.mark.asyncio
async def test_graph_promotion_policy_update_does_not_require_extraction_readiness(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _request(tenant_id="tenant-a", roles=["owner"])
    pool = FakePool(FakeConn())
    persisted: dict[str, Any] = {}
    profile_id = uuid.uuid4()

    async def authorized(req: Any, *, pool: Any | None = None, fallback: str = "default") -> str:
        req.state.auth_user.roles = ["owner"]
        return "tenant-a"

    async def metadata(
        req: Any = None, db_pool: Any = None, mutable_only: bool = False
    ) -> dict[str, Any]:
        return {
            "rag_graph_promotion_policy": {
                "type": "select",
                "mutable": True,
                "strict_options": True,
                "options": [
                    {"value": "corroborated_v1", "label": "Corroborated evidence"},
                    {
                        "value": "manual_single_source_v1",
                        "label": "Single source with human review",
                    },
                ],
                "category": "Graph",
            }
        }

    async def effective_config(pool: Any, tenant_id: str) -> RAGConfig:
        return RAGConfig(
            rag_entity_extraction_enabled=True,
            rag_entity_extraction_profile_id=profile_id,
            rag_graph_promotion_policy="corroborated_v1",
        )

    async def persist(
        pool: Any, *, tenant_id: str, overrides: dict[str, Any], actor: str
    ) -> dict[str, Any]:
        persisted.update(tenant_id=tenant_id, overrides=overrides, actor=actor)
        return {"persisted": True, "applied": True}

    import triple_hybrid_rag.extraction_profiles as extraction_profiles

    async def unexpected_profile_load(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise AssertionError("graph policy updates must not require extraction readiness")

    monkeypatch.setattr(main, "_authorized_route_tenant", authorized)
    monkeypatch.setattr(main, "get_config_metadata", metadata)
    monkeypatch.setattr(main, "_effective_tenant_config", effective_config)
    monkeypatch.setattr(main, "_content_pool_for_tenant", lambda pool, tenant_id: pool)
    monkeypatch.setattr(main, "_persist_runtime_config_overrides", persist)
    monkeypatch.setattr(main, "reset_embedder", lambda: None)
    monkeypatch.setattr(extraction_profiles, "load_extraction_profile", unexpected_profile_load)

    response = await main.update_config(
        main.ConfigUpdate(updates={"rag_graph_promotion_policy": "manual_single_source_v1"}),
        request=request,
        pool=pool,
    )

    assert response["updated_keys"] == ["rag_graph_promotion_policy"]
    assert persisted == {
        "tenant_id": "tenant-a",
        "overrides": {"rag_graph_promotion_policy": "manual_single_source_v1"},
        "actor": "owner@example.test",
    }


@pytest.mark.asyncio
async def test_owner_config_reset_records_audit_for_accepted_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    request = _request(tenant_id="tenant-a", roles=["owner"])
    pool = FakePool(FakeConn())
    cleared: dict[str, Any] = {}

    async def authorized(req: Any, *, pool: Any | None = None, fallback: str = "default") -> str:
        req.state.auth_user.roles = ["owner"]
        return "tenant-a"

    async def metadata(
        req: Any = None, db_pool: Any = None, mutable_only: bool = False
    ) -> dict[str, Any]:
        return {
            "rag_ingest_max_pages": {
                "type": "integer",
                "mutable": True,
                "category": "Upload",
            }
        }

    async def clear(
        pool: Any, *, tenant_id: str, config_keys: list[str], actor: str
    ) -> dict[str, Any]:
        cleared.update(tenant_id=tenant_id, config_keys=config_keys, actor=actor)
        return {"persisted": True, "applied": True, "cleared_keys": config_keys}

    monkeypatch.setattr(main, "_authorized_route_tenant", authorized)
    monkeypatch.setattr(main, "get_config_metadata", metadata)

    async def legacy_overrides(pool: Any, tenant_id: str) -> dict[str, Any]:
        return {"rag_entity_extraction_enabled": False}

    monkeypatch.setattr(main, "_legacy_config_overrides_for_read", legacy_overrides)
    monkeypatch.setattr(main, "_content_pool_for_tenant", lambda pool, tenant_id: pool)
    monkeypatch.setattr(main, "_clear_runtime_config_overrides", clear)
    monkeypatch.setattr(main, "reset_embedder", lambda: None)

    response = await main.reset_config_overrides(
        main.ConfigResetRequest(keys=["rag_ingest_max_pages"]), request=request, pool=pool
    )

    assert response["reset_keys"] == ["rag_ingest_max_pages"]
    assert cleared == {
        "tenant_id": "tenant-a",
        "config_keys": ["rag_ingest_max_pages"],
        "actor": "owner@example.test",
    }


@pytest.mark.asyncio
async def test_extraction_readiness_binds_profile_without_activating_global_llm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile_id = str(uuid.uuid4())
    request = _request(tenant_id="tenant-a", roles=["owner"])
    conn = FakeConn()
    pool = FakePool(conn)
    observed: dict[str, Any] = {}

    async def authorized(req: Any, *, pool: Any | None = None, fallback: str = "default") -> str:
        return "tenant-a"

    async def readiness(config: RAGConfig, scoped_pool: Any, tenant_id: str) -> dict[str, Any]:
        observed["profile_id"] = str(config.rag_entity_extraction_profile_id)
        observed["tenant_id"] = tenant_id
        return {"status": "ready", "fingerprint": "fp-1", "model": "chat_gguf_qwen3"}

    async def persist_snapshot(
        pool: Any, *, tenant_id: str, readiness: dict[str, Any]
    ) -> dict[str, Any]:
        observed["snapshot"] = readiness
        return {"snapshot_id": "snap-1"}

    async def resolve_pool() -> FakePool:
        return pool

    async def effective_config(pool: Any, tenant_id: str) -> RAGConfig:
        return RAGConfig()

    import triple_hybrid_rag.extraction_profiles as extraction_profiles

    monkeypatch.setattr(main, "_resolve_db_pool", resolve_pool)
    monkeypatch.setattr(main, "_authorized_route_tenant", authorized)
    monkeypatch.setattr(main, "_content_pool_for_tenant", lambda pool, tenant_id: pool)
    monkeypatch.setattr(main, "_effective_tenant_config", effective_config)
    monkeypatch.setattr(extraction_profiles, "check_extraction_readiness", readiness)
    monkeypatch.setattr(main, "_persist_provider_readiness_snapshot", persist_snapshot)

    response = await main.check_entity_extraction_profile_readiness(profile_id, request)

    assert response["readiness"]["status"] == "ready"
    assert observed["profile_id"] == profile_id
    assert observed["snapshot"]["provider_name"] == "entity_extraction"
    assert not any("is_active = TRUE" in sql for sql, _ in conn.executed)


@pytest.mark.asyncio
async def test_llm_profile_activation_deactivates_only_same_tenant_and_same_provider_kind(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile_id = str(uuid.uuid4())
    request = _request(tenant_id="tenant-a", roles=["owner"])
    conn = FakeConn()
    ready_profile = Row(
        id=uuid.UUID(profile_id),
        tenant_id="tenant-a",
        provider_kind="llm",
        readiness_status="ready",
        readiness_checked_at=datetime.now(UTC),
        readiness_payload={},
    )
    conn.fetchrow_results.extend([ready_profile, ready_profile])
    pool = FakePool(conn)

    async def authorized(req: Any, *, pool: Any | None = None, fallback: str = "default") -> str:
        return "tenant-a"

    monkeypatch.setattr(main, "_authorized_route_tenant", authorized)
    monkeypatch.setattr(main, "_content_pool_for_tenant", lambda pool, tenant_id: pool)
    monkeypatch.setattr(main, "_profile_is_fresh", lambda profile: True)

    await main.activate_llm_profile(profile_id, request=request, db_pool=pool)

    deactivate_sql, deactivate_args = next(
        (sql, args) for sql, args in conn.executed if "id != $2::uuid" in sql
    )
    assert "tenant_id = $1" in deactivate_sql
    assert "provider_kind = $4" in deactivate_sql
    assert deactivate_args[0] == "tenant-a"
    assert deactivate_args[3] == "llm"


@pytest.mark.asyncio
async def test_graph_entity_details_include_occurrence_and_extractor_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tenant_id = "tenant-a"
    entity_id = uuid.uuid4()
    document_id = uuid.uuid4()
    parent_id = uuid.uuid4()
    chunk_id = uuid.uuid4()
    occurrence_id = uuid.uuid4()
    conn = FakeConn()
    conn.fetchrow_results.append(
        Row(id=entity_id, name="Orion Labs", entity_type="ORGANIZATION", tenant_id=tenant_id)
    )
    conn.fetch_results.extend(
        [
            [
                Row(
                    child_chunk_id=chunk_id,
                    occurrence_id=occurrence_id,
                    parent_chunk_id=parent_id,
                    document_id=document_id,
                    char_start=0,
                    char_end=10,
                    confidence=0.91,
                    page=3,
                    extractor_id="entity-relation-extractor",
                    extractor_version="entity-relation-occurrence-v2",
                    model_id="chat_gguf_qwen3",
                    model_revision="rev-a",
                    chunk_text="Orion Labs is headquartered in Recife.",
                    file_name="orion.pdf",
                )
            ],
            [],
            [],
        ]
    )
    pool = FakePool(conn)

    async def resolve_pool() -> FakePool:
        return pool

    async def authorized(request: Any, pool: Any | None = None) -> str:
        return tenant_id

    monkeypatch.setattr(main, "_resolve_db_pool", resolve_pool)
    monkeypatch.setattr(main, "_authorized_route_tenant", authorized)
    monkeypatch.setattr(main, "_content_pool_for_tenant", lambda pool, tenant_id: pool)

    response = await main.get_entity_details(str(entity_id), _request(tenant_id=tenant_id))

    mention = response["mentions"][0]
    assert mention["occurrence_id"] == str(occurrence_id)
    assert mention["parent_id"] == str(parent_id)
    assert mention["document_id"] == str(document_id)
    assert mention["extractor_version"] == "entity-relation-occurrence-v2"
    assert mention["page"] == 3


@pytest.mark.asyncio
async def test_document_details_include_occurrence_data_for_entity_mentions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tenant_id = "tenant-a"
    document_id = uuid.uuid4()
    parent_id = uuid.uuid4()
    chunk_id = uuid.uuid4()
    entity_id = uuid.uuid4()
    occurrence_id = uuid.uuid4()
    now = datetime.now(UTC)
    conn = FakeConn()
    conn.fetchrow_results.append(
        Row(
            id=document_id,
            tenant_id=tenant_id,
            file_name="orion.pdf",
            collection="docs",
            title="Orion",
            ingestion_status="completed",
            created_at=now,
            updated_at=now,
        )
    )
    conn.fetch_results.extend(
        [
            [
                Row(
                    id=parent_id,
                    index_in_document=0,
                    text="parent",
                    token_count=10,
                    page_start=1,
                    section_heading=None,
                )
            ],
            [
                Row(
                    id=chunk_id,
                    parent_id=parent_id,
                    index_in_parent=0,
                    text="Orion Labs is headquartered in Recife.",
                    token_count=7,
                    page=1,
                    modality="text",
                    content_hash="hash-a",
                    has_image=False,
                )
            ],
            [
                Row(
                    id=entity_id,
                    name="Orion Labs",
                    entity_type="ORGANIZATION",
                    child_chunk_id=chunk_id,
                    occurrence_id=occurrence_id,
                    char_start=0,
                    char_end=10,
                    confidence=0.91,
                )
            ],
            [],
        ]
    )
    pool = FakePool(conn)

    async def resolve_pool() -> FakePool:
        return pool

    async def authorized(request: Any, pool: Any | None = None) -> str:
        return tenant_id

    monkeypatch.setattr(main, "_resolve_db_pool", resolve_pool)
    monkeypatch.setattr(main, "_authorized_route_tenant", authorized)
    monkeypatch.setattr(main, "_content_pool_for_tenant", lambda pool, tenant_id: pool)

    response = await main.get_document_details(str(document_id), _request(tenant_id=tenant_id))

    assert response["entities"][0]["mentions"][0]["occurrence_id"] == str(occurrence_id)


@pytest.mark.asyncio
async def test_review_approve_and_promote_forward_expected_fingerprint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[dict[str, Any]] = []

    async def authorized(
        request: Any, *, pool: Any | None = None, fallback: str = "default"
    ) -> str:
        return "tenant-a"

    async def require_role(request: Any, pool: Any | None = None) -> None:
        return None

    async def transition(**kwargs: Any) -> dict[str, Any]:
        calls.append(kwargs)
        return {"ok": True, "new_status": kwargs["new_status"]}

    monkeypatch.setattr(main, "_authorized_route_tenant", authorized)
    monkeypatch.setattr(main, "_require_admin_or_owner_role", require_role)
    monkeypatch.setattr(main, "_review_transition", transition)

    request = _request(tenant_id="tenant-a")
    await main.approve_candidate_fact(
        "fact-1",
        main.ReviewApproveRequest(
            expected_status="review_required", expected_fingerprint="fp-approve"
        ),
        request,
    )
    await main.promote_candidate_fact(
        "fact-1",
        main.ReviewPromoteRequest(expected_fingerprint="fp-promote"),
        request,
    )

    assert calls[0]["new_status"] == "approved"
    assert calls[0]["expected_fingerprint"] == "fp-approve"
    assert calls[1]["new_status"] == "promoted"
    assert calls[1]["expected_status"] == "approved"
    assert calls[1]["expected_fingerprint"] == "fp-promote"
