from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from triple_hybrid_rag.api.workflows import AuthorizedWorkflowControlContext, build_workflows_router
from triple_hybrid_rag.cli_workflows import register_workflow_commands, run_workflow_command
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.workflow_controls import resolve_workflow_database, workflow_backend_status


class WorkflowConn:
    def __init__(self) -> None:
        self.rows: dict[tuple[str, str], dict[str, Any]] = {}

    async def fetchrow(self, query: str, *args: Any) -> dict[str, Any] | None:
        normalized = " ".join(query.lower().split())
        if normalized.startswith("insert into rag_workflow_jobs"):
            return self._insert(args)
        if normalized.startswith("select") and "from rag_workflow_jobs" in normalized:
            tenant_id, job_id = str(args[0]), str(args[1])
            row = self.rows.get((tenant_id, job_id))
            return dict(row) if row is not None else None
        if normalized.startswith("update rag_workflow_jobs"):
            return self._update(normalized, args)
        raise AssertionError(f"unexpected fetchrow query: {query}")

    async def fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
        normalized = " ".join(query.lower().split())
        if "from rag_workflow_jobs" not in normalized:
            raise AssertionError(f"unexpected fetch query: {query}")
        tenant_id = str(args[0])
        limit = int(args[1])
        return [dict(row) for (row_tenant, _), row in self.rows.items() if row_tenant == tenant_id][
            :limit
        ]

    async def fetchval(self, query: str, *args: Any) -> Any:
        normalized = " ".join(query.lower().split())
        if normalized == "select count(*) from rag_workflow_jobs":
            return len(self.rows)
        if "count(*) from rag_workflow_jobs where tenant_id" in normalized:
            tenant_id = str(args[0])
            return sum(1 for row_tenant, _ in self.rows if row_tenant == tenant_id)
        raise AssertionError(f"unexpected fetchval query: {query}")

    def _insert(self, args: tuple[Any, ...]) -> dict[str, Any]:
        row = self._row(
            job_id=str(args[0]),
            tenant_id=str(args[1]),
            workflow_name=str(args[2]),
            status=str(args[3]),
            active_step=args[4],
            completed_steps=json.loads(args[5]),
            payload=json.loads(args[6]),
            metadata=json.loads(args[7]),
            attempts=json.loads(args[8]),
            error=args[9],
            max_attempts=int(args[10]),
            idempotency_key=args[11],
            lease_owner=args[12] if len(args) > 12 else None,
            lease_expires_at=args[13] if len(args) > 13 else None,
            last_heartbeat_at=args[14] if len(args) > 14 else None,
            checkpoint_version=int(args[15]) if len(args) > 15 else 0,
        )
        self.rows[(row["tenant_id"], row["job_id"])] = row
        return dict(row)

    def _update(self, normalized: str, args: tuple[Any, ...]) -> dict[str, Any] | None:
        tenant_id, job_id = str(args[0]), str(args[1])
        row = self.rows.get((tenant_id, job_id))
        if row is None:
            return None
        if "set status = 'cancelled'" in normalized:
            row["status"] = "cancelled"
            row["active_step"] = None
            row["error"] = args[2]
        elif "set status = 'pending'" in normalized:
            row["status"] = "pending"
            row["active_step"] = None
            row["error"] = None
        else:
            return None
        row["checkpoint_version"] += 1
        return dict(row)

    @staticmethod
    def _row(**overrides: Any) -> dict[str, Any]:
        base: dict[str, Any] = {
            "job_id": "job",
            "tenant_id": "tenant-a",
            "workflow_name": "cold_path",
            "status": "pending",
            "active_step": None,
            "completed_steps": [],
            "payload": {},
            "metadata": {},
            "attempts": {},
            "error": None,
            "max_attempts": 3,
            "idempotency_key": None,
            "lease_owner": None,
            "lease_expires_at": None,
            "last_heartbeat_at": None,
            "checkpoint_version": 0,
            "updated_at": datetime.now(UTC),
        }
        base.update(overrides)
        return base


class _AcquireContext:
    def __init__(self, conn: WorkflowConn) -> None:
        self.conn = conn

    async def __aenter__(self) -> WorkflowConn:
        return self.conn

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None


class WorkflowPool:
    def __init__(self, conn: WorkflowConn | None = None) -> None:
        self.conn = conn or WorkflowConn()
        self.closed = False

    def acquire(self) -> _AcquireContext:
        return _AcquireContext(self.conn)

    async def close(self) -> None:
        self.closed = True


@pytest.mark.asyncio
async def test_workflow_status_reports_configured_not_verified_without_probe() -> None:
    config = RAGConfig.model_validate(
        {
            "database_url": "postgresql://user:secret@db.internal/rag",
            "rag_workflow_provider": "temporal",
            "temporal_address": "temporal.internal:7233",
        }
    )

    status = await workflow_backend_status(config, environ={})

    payload = status.public_dict()
    assert payload["provider"] == "temporal"
    assert payload["workflow_database"]["redacted_url"] == "postgresql://***@db.internal/rag"
    assert payload["workflow_database"]["separate_database_configured"] is False
    assert payload["verified_connection"] is False
    assert payload["verified_isolation"] is False
    assert "secret" not in json.dumps(payload)


@pytest.mark.asyncio
async def test_workflow_status_verify_without_pool_fails_closed() -> None:
    config = RAGConfig.model_validate({"database_url": "postgresql://user:secret@db.internal/rag"})

    status = await workflow_backend_status(
        config,
        pool=None,
        tenant_id="tenant-a",
        verify=True,
        environ={},
    )

    payload = status.public_dict()
    assert payload["durable_store_configured"] is True
    assert payload["verified_connection"] is False
    assert payload["verification_error_type"] == "MissingWorkflowPool"
    assert payload["job_count"] is None
    assert "secret" not in json.dumps(payload)


@pytest.mark.asyncio
async def test_workflow_status_verify_counts_real_pool_without_claiming_isolation() -> None:
    conn = WorkflowConn()
    conn.rows[("tenant-a", "job-a")] = WorkflowConn._row(job_id="job-a", tenant_id="tenant-a")
    conn.rows[("tenant-b", "job-b")] = WorkflowConn._row(job_id="job-b", tenant_id="tenant-b")

    status = await workflow_backend_status(
        RAGConfig.model_validate({}), pool=WorkflowPool(conn), tenant_id="tenant-a", verify=True
    )

    assert status.verified_connection is True
    assert status.verified_isolation is False
    assert status.job_count == 1


@pytest.mark.asyncio
async def test_workflow_status_verify_counts_zero_from_supplied_pool() -> None:
    status = await workflow_backend_status(
        RAGConfig.model_validate({}), pool=WorkflowPool(), tenant_id="tenant-empty", verify=True
    )

    assert status.verified_connection is True
    assert status.verified_isolation is False
    assert status.job_count == 0
    assert status.verification_error_type is None


def test_resolve_workflow_database_prefers_explicit_agent_database_env() -> None:
    config = RAGConfig.model_validate(
        {"database_url": "postgresql://user:secret@primary.internal/rag"}
    )

    resolution = resolve_workflow_database(
        config,
        environ={"THR_AGENT_DATABASE_URL": "postgresql://agent:pw@agent.internal/rag_agents"},
    )

    assert resolution.source == "THR_AGENT_DATABASE_URL"
    assert resolution.separate_database_configured is True
    assert resolution.redacted_url == "postgresql://***@agent.internal/rag_agents"
    assert "pw" not in resolution.public_dict()["redacted_url"]


def _client(context: AuthorizedWorkflowControlContext) -> TestClient:
    app = FastAPI()
    app.include_router(build_workflows_router(lambda _request: context))
    return TestClient(app)


def test_workflows_api_status_list_submit_cancel_retry_are_tenant_scoped() -> None:
    pool = WorkflowPool()
    context = AuthorizedWorkflowControlContext(
        config=RAGConfig.model_validate({}),
        tenant_id="tenant-a",
        subject_id="subject-a",
        pool=pool,
        roles=("operator",),
    )
    client = _client(context)

    status_payload = client.get("/v1/workflows/status?verify=true").json()
    assert status_payload["status"]["verified_connection"] is True
    assert status_payload["status"]["job_count"] == 0

    created = client.post(
        "/v1/workflows/jobs",
        json={
            "workflow_name": "agent_plan",
            "job_id": "job-a",
            "payload": {"prompt": "hello", "api_key": "secret"},
            "metadata": {"token": "secret"},
            "steps": ["plan"],
        },
    )
    assert created.status_code == 201
    body = created.json()
    assert body["job"]["workflow_name"] == "agent_plan"
    assert body["job"]["payload"]["api_key"] == "<redacted>"
    assert body["job"]["metadata"]["token"] == "<redacted>"

    pool.conn.rows[("tenant-b", "job-b")] = WorkflowConn._row(job_id="job-b", tenant_id="tenant-b")
    listed = client.get("/v1/workflows/jobs").json()
    assert [job["job_id"] for job in listed["jobs"]] == ["job-a"]
    assert client.get("/v1/workflows/jobs/job-b").status_code == 404

    cancelled = client.post("/v1/workflows/jobs/job-a/cancel", json={"reason": "stop"}).json()
    assert cancelled["job"]["status"] == "cancelled"
    assert cancelled["job"]["error"] == "stop"

    retried = client.post("/v1/workflows/jobs/job-a/retry").json()
    assert retried["job"]["status"] == "pending"
    assert retried["job"]["error"] is None


def test_workflows_api_submit_rejects_foreign_workflow_job_id() -> None:
    pool = WorkflowPool()
    pool.conn.rows[("tenant-a", "job-conflict")] = WorkflowConn._row(
        job_id="job-conflict",
        tenant_id="tenant-a",
        workflow_name="other_workflow",
        payload={"foreign": True},
    )
    context = AuthorizedWorkflowControlContext(
        config=RAGConfig.model_validate({}),
        tenant_id="tenant-a",
        subject_id="subject-a",
        pool=pool,
        roles=("operator",),
    )

    response = _client(context).post(
        "/v1/workflows/jobs",
        json={
            "workflow_name": "agent_plan",
            "job_id": "job-conflict",
            "payload": {"prompt": "hello"},
            "steps": ["plan"],
        },
    )

    assert response.status_code == 409
    assert response.json()["detail"] == {
        "reason": "job_id_conflict",
        "job_id": "job-conflict",
        "workflow_name": "other_workflow",
    }
    assert pool.conn.rows[("tenant-a", "job-conflict")]["workflow_name"] == "other_workflow"


def test_workflows_api_write_controls_require_operator_role() -> None:
    context = AuthorizedWorkflowControlContext(
        config=RAGConfig.model_validate({}),
        tenant_id="tenant-a",
        subject_id="subject-a",
        pool=WorkflowPool(),
    )
    response = _client(context).post(
        "/v1/workflows/jobs",
        json={"workflow_name": "cold_path", "payload": {}, "steps": ["execute"]},
    )
    assert response.status_code == 403


def test_cli_workflows_status_and_submit_use_redacted_separate_database(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pool = WorkflowPool()

    async def fake_create_pool(_database_url: str, *, tenant_id: str) -> Any:
        assert tenant_id == "tenant-a"
        return pool

    monkeypatch.setattr(
        "triple_hybrid_rag.cli_workflows.get_settings",
        lambda: RAGConfig.model_validate(
            {"database_url": "postgresql://primary:secret@primary.internal/rag"}
        ),
    )
    monkeypatch.setenv("THR_AGENT_DATABASE_URL", "postgresql://agent:pw@agent.internal/rag_agents")
    monkeypatch.setattr("triple_hybrid_rag.cli_workflows._create_pool", fake_create_pool)

    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    register_workflow_commands(subparsers)

    status_args = parser.parse_args(["workflows", "status", "--tenant", "tenant-a", "--json"])
    assert run_workflow_command(status_args) == 0
    status_payload = json.loads(capsys.readouterr().out)
    assert status_payload["workflow_database"]["separate_database_configured"] is True
    assert "pw" not in json.dumps(status_payload)

    submit_args = parser.parse_args(
        [
            "workflows",
            "submit",
            "--tenant",
            "tenant-a",
            "--workflow-name",
            "agent_plan",
            "--job-id",
            "job-cli",
            "--payload-json",
            '{"token":"secret"}',
            "--step",
            "plan",
            "--json",
        ]
    )
    assert run_workflow_command(submit_args) == 0
    submit_payload = json.loads(capsys.readouterr().out)
    assert submit_payload["job"]["job_id"] == "job-cli"
    assert submit_payload["job"]["payload"]["token"] == "<redacted>"
    assert pool.closed is True


def test_workflows_openapi_exposes_contract_paths() -> None:
    context = AuthorizedWorkflowControlContext(
        config=RAGConfig.model_validate({}),
        tenant_id="tenant-a",
        subject_id="subject-a",
        pool=WorkflowPool(),
        roles=("operator",),
    )
    schema = _client(context).get("/openapi.json").json()

    for path in (
        "/v1/workflows/status",
        "/v1/workflows/jobs",
        "/v1/workflows/jobs/{job_id}",
        "/v1/workflows/jobs/{job_id}/cancel",
        "/v1/workflows/jobs/{job_id}/retry",
    ):
        assert path in schema["paths"]
