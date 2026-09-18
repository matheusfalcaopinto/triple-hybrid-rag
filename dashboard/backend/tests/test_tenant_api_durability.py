from __future__ import annotations

import importlib.util
import json
import sys
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

MAIN_PATH = Path(__file__).resolve().parents[1] / "main.py"
USER_ID = uuid.UUID("11111111-1111-4111-8111-111111111111")
SESSION_ID = "session-a"


class _Tx:
    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None


class FakeConnection:
    def __init__(self, pool: FakePool) -> None:
        self.pool = pool

    def transaction(self) -> _Tx:
        return _Tx()

    async def execute(self, query: str, *args: Any, **_kwargs: Any) -> str:
        self.pool.executed.append((query, args))
        lowered = " ".join(query.lower().split())
        if "insert into rag_workflow_jobs" in lowered:
            job_id, tenant_id, workflow_name, status = (
                str(args[0]),
                str(args[1]),
                str(args[2]),
                str(args[3]),
            )
            row = {
                "job_id": job_id,
                "tenant_id": tenant_id,
                "workflow_name": workflow_name,
                "status": status,
                "payload": json.loads(args[6]) if isinstance(args[6], str) else args[6],
                "metadata": json.loads(args[7]) if isinstance(args[7], str) else args[7],
                "error": args[8],
                "attempts": {},
                "active_step": None,
                "completed_steps": [],
                "max_attempts": 3,
                "idempotency_key": None,
                "lease_owner": None,
                "lease_expires_at": None,
                "last_heartbeat_at": None,
                "checkpoint_version": 0,
                "created_at": self.pool.now,
                "updated_at": self.pool.now,
            }
            self.pool.workflow_jobs = [
                existing
                for existing in self.pool.workflow_jobs
                if not (existing["tenant_id"] == tenant_id and existing["job_id"] == job_id)
            ]
            self.pool.workflow_jobs.append(row)
        return "OK"

    async def fetchrow(self, query: str, *args: Any, **_kwargs: Any) -> dict[str, Any] | None:
        lowered = " ".join(query.lower().split())
        self.pool.fetchrow_calls.append((query, args))
        if "rag_user_tenant_memberships" in lowered:
            user_id, tenant_id = args[0], str(args[1])
            role = self.pool.memberships.get((str(user_id), tenant_id))
            return {"role": role} if role else None
        if "from rag_rate_limit_buckets" in lowered:
            return {"used": 0}
        if "from rag_workflow_jobs" in lowered and "job_id =" in lowered:
            tenant_id, job_id = str(args[0]), str(args[1])
            workflow_name = str(args[2]) if len(args) >= 3 else None
            for row in self.pool.workflow_jobs:
                if (
                    row["tenant_id"] == tenant_id
                    and row["job_id"] == job_id
                    and (workflow_name is None or row["workflow_name"] == workflow_name)
                ):
                    return dict(row)
            return None
        if lowered.startswith("update rag_workflow_jobs") and "returning job_id" in lowered:
            tenant_id, job_id, lease_owner = str(args[0]), str(args[1]), str(args[2])
            for row in self.pool.workflow_jobs:
                if row["tenant_id"] != tenant_id or row["job_id"] != job_id:
                    continue
                if row["status"] not in {"pending", "running", "failed"}:
                    return None
                current_owner = row.get("lease_owner")
                if current_owner not in {None, lease_owner}:
                    return None
                row["lease_owner"] = lease_owner
                row["lease_expires_at"] = self.pool.now
                row["last_heartbeat_at"] = self.pool.now
                row["checkpoint_version"] = int(row.get("checkpoint_version") or 0) + 1
                row["updated_at"] = self.pool.now
                return dict(row)
            return None
        raise AssertionError(f"unexpected fetchrow: {query!r} args={args!r}")

    async def fetch(self, query: str, *args: Any, **_kwargs: Any) -> list[dict[str, Any]]:
        lowered = " ".join(query.lower().split())
        self.pool.fetch_calls.append((query, args))
        if "from rag_runtime_config_overrides" in lowered:
            return []
        if "from rag_claims" in lowered:
            tenant_id = str(args[0])
            return [dict(row) for row in self.pool.claims if row["tenant_id"] == tenant_id]
        if "from rag_workflow_jobs" in lowered and "group by status" in lowered:
            tenant_id, workflow_name = str(args[0]), str(args[1])
            counts: dict[str, int] = {}
            for row in self.pool.workflow_jobs:
                if row["tenant_id"] == tenant_id and row["workflow_name"] == workflow_name:
                    status = str(row["status"])
                    counts[status] = counts.get(status, 0) + 1
            return [{"status": status, "count": count} for status, count in counts.items()]
        if "from rag_workflow_jobs" in lowered:
            tenant_id, workflow_name = str(args[0]), str(args[1])
            return [
                dict(row)
                for row in self.pool.workflow_jobs
                if row["tenant_id"] == tenant_id and row["workflow_name"] == workflow_name
            ]
        raise AssertionError(f"unexpected fetch: {query!r} args={args!r}")

    async def fetchval(self, query: str, *args: Any, **_kwargs: Any) -> Any:
        lowered = " ".join(query.lower().split())
        self.pool.fetchval_calls.append((query, args))
        if "select r.rolsuper" in lowered:
            return False
        if "select count(*) from rag_documents" in lowered:
            return self.pool.database_counts.get("documents", 0)
        if "select count(*) from rag_parent_chunks" in lowered:
            return self.pool.database_counts.get("parent_chunks", 0)
        if "select count(*) from rag_child_chunks" in lowered:
            return self.pool.database_counts.get("child_chunks", 0)
        if "select count(*) from rag_entities" in lowered:
            return self.pool.database_counts.get("entities", 0)
        if "from rag_relations" in lowered:
            return self.pool.database_counts.get("relations", 0)
        if "select count(*) from rag_candidate_facts" in lowered:
            return self.pool.database_counts.get("candidate_facts", 0)
        return 0


class FakePool:
    def __init__(self) -> None:
        self.memberships: dict[tuple[str, str], str] = {}
        self.workflow_jobs: list[dict[str, Any]] = []
        self.claims: list[dict[str, Any]] = []
        self.database_counts: dict[str, int] = {}
        self.fetchrow_calls: list[tuple[str, tuple[Any, ...]]] = []
        self.fetch_calls: list[tuple[str, tuple[Any, ...]]] = []
        self.fetchval_calls: list[tuple[str, tuple[Any, ...]]] = []
        self.executed: list[tuple[str, tuple[Any, ...]]] = []
        self.now: Any | None = None

    @asynccontextmanager
    async def acquire(self) -> Any:
        yield FakeConnection(self)


FakePool.__module__ = "candidate_real_pool"
FakeConnection.__module__ = "candidate_real_pool"


@pytest.fixture()
def candidate() -> Any:
    module_name = f"tenant_api_candidate_main_{uuid.uuid4().hex}"
    spec = importlib.util.spec_from_file_location(module_name, MAIN_PATH)
    assert spec and spec.loader
    module: Any = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    module.app.state.allow_header_auth_fallback = False
    module._db_pool = None
    module._policy_service = None
    module.ingestion_jobs.clear()
    if hasattr(module.app.state, "rate_limiter"):
        delattr(module.app.state, "rate_limiter")

    async def fake_current_user(request: Any) -> Any:
        if not request.cookies.get(module.SESSION_COOKIE):
            raise HTTPException(status_code=401, detail="Not authenticated")
        return module.AuthSession(
            session_id=request.cookies[module.SESSION_COOKIE],
            user_id=str(USER_ID),
            tenant_id="tenant-a",
            roles=[],
        )

    module.get_current_user = fake_current_user
    return module


@pytest.fixture()
def pool() -> FakePool:
    pool = FakePool()
    pool.memberships[(str(USER_ID), "tenant-a")] = "owner"
    return pool


def _client(module: Any, pool: FakePool) -> TestClient:
    pool.now = module.datetime.now(module.UTC)
    module._db_pool = pool
    return TestClient(module.app)


def _workflow_job(module: Any, *, job_id: str, tenant_id: str, status: str) -> dict[str, Any]:
    now = module.datetime.now(module.UTC)
    return {
        "job_id": job_id,
        "tenant_id": tenant_id,
        "workflow_name": "dashboard_ingestion",
        "status": status,
        "payload": {"file_name": f"{job_id}.txt", "file_type": "txt", "stages": []},
        "metadata": {"progress": 1.0, "result": {"document_id": f"doc-{job_id}"}},
        "error": None,
        "attempts": {},
        "active_step": None,
        "completed_steps": [],
        "max_attempts": 3,
        "idempotency_key": None,
        "lease_owner": None,
        "lease_expires_at": None,
        "last_heartbeat_at": None,
        "checkpoint_version": 0,
        "created_at": now,
        "updated_at": now,
    }


def test_status_rejects_missing_session_before_durable_read(candidate: Any, pool: FakePool) -> None:
    pool.workflow_jobs.append(
        _workflow_job(candidate, job_id="job-a", tenant_id="tenant-a", status="completed")
    )

    client = _client(candidate, pool)
    response = client.get(
        "/api/ingest/status/job-a",
        headers={"X-Tenant-ID": "tenant-a", "X-Subject-Tenants": "*"},
    )

    assert response.status_code == 401
    assert not any(
        "from rag_workflow_jobs" in query.lower() and "job_id =" in query.lower()
        for query, _args in pool.fetchrow_calls
    )


def test_status_scopes_durable_and_memory_jobs_to_authorized_tenant(
    candidate: Any, pool: FakePool
) -> None:
    pool.workflow_jobs.extend(
        [
            _workflow_job(candidate, job_id="job-a", tenant_id="tenant-a", status="completed"),
            _workflow_job(candidate, job_id="job-b", tenant_id="tenant-b", status="failed"),
        ]
    )
    candidate.ingestion_jobs["mem-b"] = candidate.IngestionJob(
        job_id="mem-b",
        tenant_id="tenant-b",
        status="completed",
        file_name="private.txt",
        file_type="txt",
        progress=1.0,
        stages=[],
        result={"document_id": "doc-private"},
        created_at=candidate.datetime.now(candidate.UTC).isoformat(),
        updated_at=candidate.datetime.now(candidate.UTC).isoformat(),
    )

    client = _client(candidate, pool)
    cookies = {candidate.SESSION_COOKIE: SESSION_ID}

    owned = client.get(
        "/api/ingest/status/job-a", headers={"X-Tenant-ID": "tenant-a"}, cookies=cookies
    )
    other_durable = client.get(
        "/api/ingest/status/job-b", headers={"X-Tenant-ID": "tenant-a"}, cookies=cookies
    )
    other_memory = client.get(
        "/api/ingest/status/mem-b", headers={"X-Tenant-ID": "tenant-a"}, cookies=cookies
    )
    forbidden_tenant = client.get(
        "/api/ingest/status/job-b", headers={"X-Tenant-ID": "tenant-b"}, cookies=cookies
    )

    assert owned.status_code == 200
    assert owned.json()["tenant_id"] == "tenant-a"
    assert owned.json()["result"] == {"document_id": "doc-job-a"}
    assert other_durable.status_code == 404
    assert other_memory.status_code == 404
    assert forbidden_tenant.status_code == 403


def test_status_unknown_job_returns_404_for_known_tenant(candidate: Any, pool: FakePool) -> None:
    client = _client(candidate, pool)

    response = client.get(
        "/api/ingest/status/missing",
        headers={"X-Tenant-ID": "tenant-a"},
        cookies={candidate.SESSION_COOKIE: SESSION_ID},
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Job not found"


@pytest.mark.parametrize(
    ("stored_status", "public_status"),
    [("pending", "pending"), ("running", "processing"), ("completed", "completed")],
)
def test_durable_workflow_status_preserves_public_ingestion_status(
    candidate: Any, pool: FakePool, stored_status: str, public_status: str
) -> None:
    pool.workflow_jobs.append(
        _workflow_job(candidate, job_id="job-a", tenant_id="tenant-a", status=stored_status)
    )
    pool.workflow_jobs.append(
        _workflow_job(candidate, job_id="job-b", tenant_id="tenant-b", status=stored_status)
    )
    client = _client(candidate, pool)
    response = client.get(
        "/api/ingest/status/job-a",
        headers={"X-Tenant-ID": "tenant-a"},
        cookies={candidate.SESSION_COOKIE: SESSION_ID},
    )
    assert response.status_code == 200
    assert response.json()["status"] == public_status
    listing = client.get(
        "/api/ingest/jobs",
        headers={"X-Tenant-ID": "tenant-a"},
        cookies={candidate.SESSION_COOKIE: SESSION_ID},
    )
    assert listing.status_code == 200
    assert [(job["job_id"], job["status"]) for job in listing.json()["jobs"]] == [
        ("job-a", public_status)
    ]
    metrics = client.get(
        "/api/metrics",
        headers={"X-Tenant-ID": "tenant-a"},
        cookies={candidate.SESSION_COOKIE: SESSION_ID},
    )
    assert metrics.status_code == 200
    assert metrics.json()["ingestion_jobs"][public_status] == 1


def test_v1_claims_authorizes_query_tenant_and_rejects_unowned_query(
    candidate: Any, pool: FakePool
) -> None:
    pool.claims.extend(
        [
            {"claim_id": "claim-a", "tenant_id": "tenant-a", "claim_text": "A"},
            {"claim_id": "claim-b", "tenant_id": "tenant-b", "claim_text": "B"},
        ]
    )
    client = _client(candidate, pool)
    cookies = {candidate.SESSION_COOKIE: SESSION_ID}

    authorized = client.get("/v1/provenance/claims?tenant_id=tenant-a", cookies=cookies)
    unauthorized = client.get("/v1/provenance/claims?tenant_id=tenant-b", cookies=cookies)

    assert authorized.status_code == 200
    body = authorized.json()
    assert [claim["claim_id"] for claim in body["claims"]] == ["claim-a"]
    assert all(claim["tenant_id"] == "tenant-a" for claim in body["claims"])
    assert unauthorized.status_code == 403


async def test_memory_ingestion_listing_uses_authorized_tenant(
    candidate: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def no_pool() -> None:
        return None

    async def authorized_tenant(_request: Any, *, pool: Any) -> str:
        assert pool is None
        return "tenant-a"

    monkeypatch.setattr(candidate, "_resolve_db_pool", no_pool)
    monkeypatch.setattr(candidate, "_authorized_route_tenant", authorized_tenant)
    for tenant in ("tenant-a", "tenant-b"):
        job = candidate._dashboard_ingestion_job_row_to_model(
            _workflow_job(candidate, job_id=f"job-{tenant}", tenant_id=tenant, status="pending")
        )
        job.status = "running"
        candidate.ingestion_jobs[job.job_id] = job

    payload = await candidate.list_ingestion_jobs(None)

    assert [(job["job_id"], job["status"]) for job in payload["jobs"]] == [
        ("job-tenant-a", "processing")
    ]


def test_metrics_counts_only_durable_jobs_for_authorized_tenant_after_memory_restart(
    candidate: Any, pool: FakePool
) -> None:
    pool.workflow_jobs.extend(
        [
            _workflow_job(candidate, job_id="job-a", tenant_id="tenant-a", status="completed"),
            _workflow_job(candidate, job_id="job-b", tenant_id="tenant-b", status="failed"),
        ]
    )
    candidate.ingestion_jobs["memory-b"] = candidate.IngestionJob(
        job_id="memory-b",
        tenant_id="tenant-b",
        status="failed",
        file_name="other.txt",
        file_type="txt",
        progress=1.0,
        stages=[],
        created_at=candidate.datetime.now(candidate.UTC).isoformat(),
        updated_at=candidate.datetime.now(candidate.UTC).isoformat(),
    )
    candidate.ingestion_jobs.clear()

    client = _client(candidate, pool)
    response = client.get(
        "/api/metrics",
        headers={"X-Tenant-ID": "tenant-a"},
        cookies={candidate.SESSION_COOKIE: SESSION_ID},
    )

    assert response.status_code == 200
    assert response.json()["ingestion_jobs"] == {
        "total": 1,
        "pending": 0,
        "processing": 0,
        "completed": 1,
        "failed": 0,
    }


@pytest.mark.asyncio
async def test_direct_status_helper_keeps_explicit_tenant_pool_compatibility(
    candidate: Any, pool: FakePool
) -> None:
    pool.workflow_jobs.append(
        _workflow_job(candidate, job_id="job-a", tenant_id="tenant-a", status="completed")
    )

    payload = await candidate.get_ingestion_status_payload("job-a", tenant_id="tenant-a", pool=pool)

    assert payload["tenant_id"] == "tenant-a"
    assert payload["job_id"] == "job-a"


@pytest.mark.asyncio
async def test_direct_status_helper_requires_server_tenant_or_explicit_legacy_tenant(
    candidate: Any, pool: FakePool
) -> None:
    with pytest.raises(HTTPException) as excinfo:
        await candidate.get_ingestion_status_payload("job-a", pool=pool)

    assert excinfo.value.status_code == 401

    with pytest.raises(HTTPException) as blank_tenant:
        await candidate.get_ingestion_status_payload("job-a", pool=pool, tenant_id="  ")
    assert blank_tenant.value.status_code == 400


def test_status_missing_membership_database_returns_503_before_memory_read(candidate: Any) -> None:
    candidate.ingestion_jobs["job-a"] = candidate.IngestionJob(
        job_id="job-a",
        tenant_id="tenant-a",
        status="completed",
        file_name="owned.txt",
        file_type="txt",
        progress=1.0,
        stages=[],
        result={"document_id": "doc-a"},
        created_at=candidate.datetime.now(candidate.UTC).isoformat(),
        updated_at=candidate.datetime.now(candidate.UTC).isoformat(),
    )

    async def unavailable_membership_db(*_args: Any, **_kwargs: Any) -> Any:
        raise HTTPException(status_code=503, detail="Database unavailable")

    candidate.verify_tenant_access = unavailable_membership_db
    client = TestClient(candidate.app)

    response = client.get(
        "/api/ingest/status/job-a",
        headers={"X-Tenant-ID": "tenant-a"},
        cookies={candidate.SESSION_COOKIE: SESSION_ID},
    )

    assert response.status_code == 503
    assert response.json()["detail"] == "Database unavailable"


def test_status_route_requires_durable_store_even_when_memory_contains_owned_job(
    candidate: Any,
) -> None:
    candidate.ingestion_jobs["job-a"] = candidate.IngestionJob(
        job_id="job-a",
        tenant_id="tenant-a",
        status="completed",
        file_name="owned.txt",
        file_type="txt",
        progress=1.0,
        stages=[],
        result={"document_id": "doc-a"},
        created_at=candidate.datetime.now(candidate.UTC).isoformat(),
        updated_at=candidate.datetime.now(candidate.UTC).isoformat(),
    )

    async def allow_membership(tenant_id: str, user: Any) -> Any:
        user.tenant_id = tenant_id
        user.roles = ["owner"]
        return user

    candidate.verify_tenant_access = allow_membership
    client = TestClient(candidate.app)

    response = client.get(
        "/api/ingest/status/job-a",
        headers={"X-Tenant-ID": "tenant-a"},
        cookies={candidate.SESSION_COOKIE: SESSION_ID},
    )

    assert response.status_code == 503
    assert response.json()["detail"] == "Database unavailable"


def test_metrics_requires_durable_store(candidate: Any) -> None:
    async def allow_membership(tenant_id: str, user: Any) -> Any:
        user.tenant_id = tenant_id
        user.roles = ["owner"]
        return user

    candidate.verify_tenant_access = allow_membership
    client = TestClient(candidate.app)

    response = client.get(
        "/api/metrics",
        headers={"X-Tenant-ID": "tenant-a"},
        cookies={candidate.SESSION_COOKIE: SESSION_ID},
    )

    assert response.status_code == 503
    assert response.json()["detail"] == "Database unavailable"


@pytest.mark.parametrize(
    ("batch_id", "client_file_id"),
    [
        (None, None),
        (None, "root/note.txt:1:1"),
        ("batch-a", "root/note.txt:1:1"),
    ],
)
def test_upload_batch_pair_accepts_supported_combinations(
    candidate: Any, batch_id: str | None, client_file_id: str | None
) -> None:
    """Direct uploads send client_file_id alone; batches send both."""

    candidate._require_batch_client_file_pair(batch_id, client_file_id)


def test_upload_batch_pair_rejects_batch_id_without_client_file_id(candidate: Any) -> None:
    with pytest.raises(candidate.HTTPException) as error:
        candidate._require_batch_client_file_pair("batch-a", None)

    assert error.value.status_code == 422
    assert error.value.detail == {"reason": "batch_id_requires_client_file_id"}


def test_upload_persists_pending_job_before_acceptance_and_survives_memory_clear(
    candidate: Any, pool: FakePool, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def noop_run_ingestion(*_args: Any, **_kwargs: Any) -> None:
        return None

    monkeypatch.setattr(candidate, "run_ingestion", noop_run_ingestion)
    client = _client(candidate, pool)

    response = client.post(
        "/api/ingest/upload",
        headers={"X-Tenant-ID": "tenant-a"},
        cookies={candidate.SESSION_COOKIE: SESSION_ID},
        files={"file": ("note.txt", b"hello", "text/plain")},
    )

    assert response.status_code == 200
    job_id = response.json()["job_id"]
    assert pool.workflow_jobs[0]["job_id"] == job_id
    assert pool.workflow_jobs[0]["tenant_id"] == "tenant-a"
    assert pool.workflow_jobs[0]["status"] == "pending"

    metrics = client.get(
        "/api/metrics",
        headers={"X-Tenant-ID": "tenant-a"},
        cookies={candidate.SESSION_COOKIE: SESSION_ID},
    )
    assert metrics.status_code == 200
    assert metrics.json()["ingestion_jobs"] == {
        "total": 1,
        "pending": 1,
        "processing": 0,
        "completed": 0,
        "failed": 0,
    }

    candidate.ingestion_jobs.clear()
    status = client.get(
        f"/api/ingest/status/{job_id}",
        headers={"X-Tenant-ID": "tenant-a"},
        cookies={candidate.SESSION_COOKIE: SESSION_ID},
    )
    assert status.status_code == 200
    assert status.json()["tenant_id"] == "tenant-a"
    assert status.json()["status"] == "pending"
