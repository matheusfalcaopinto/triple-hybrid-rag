from __future__ import annotations

import importlib
import json
import sys
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from triple_hybrid_rag.api.governance import (
    AuthorizedGovernanceContext,
    GovernanceReportRequest,
    build_governance_router,
)
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.governance.schema import GovernanceFinding, GovernanceReport


def _load_dashboard_main() -> ModuleType:
    module_path = Path(__file__).resolve().parents[1] / "dashboard" / "backend" / "main.py"
    spec = importlib.util.spec_from_file_location(
        "dashboard_backend_governance_under_test", module_path
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("Could not load dashboard backend main module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.app.state.allow_header_auth_fallback = True
    return module


class FakeGovernancePool:
    def __init__(self) -> None:
        self.events: dict[str, dict[str, Any]] = {}
        self.queries: list[str] = []

    @asynccontextmanager
    async def acquire(self) -> AsyncIterator[FakeGovernancePool]:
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
        if "rag_audit_events" in query:
            tenant_id, contract, report_id, command, limit = args
            rows = [
                event
                for event in self.events.values()
                if event["tenant_id"] == tenant_id
                and event["metadata"].get("contract") == contract
                and (report_id is None or event["event_id"] == report_id)
                and (
                    command is None or event["metadata"].get("report", {}).get("command") == command
                )
            ]
            return rows[:limit]
        if "governance:graph_required_tables" in query:
            return []
        return []

    async def fetchrow(self, query: str, *args: Any) -> dict[str, Any]:
        self.queries.append(query)
        if "rag_entities" in query:
            return {"entity_count": 0, "relation_count": 0, "mention_count": 0}
        if "rag_code_files" in query:
            return {
                "code_file_count": 0,
                "code_module_count": 0,
                "code_symbol_count": 0,
                "code_edge_count": 0,
            }
        if "rag_evidence_links" in query:
            return {
                "evidence_count": 0,
                "citation_count": 0,
                "claim_count": 0,
                "claim_link_count": 0,
            }
        return {}


def _client(context: AuthorizedGovernanceContext) -> tuple[TestClient, FakeGovernancePool]:
    app = FastAPI()
    app.include_router(build_governance_router(lambda _request: context))
    return TestClient(app), context.pool


def _context(**overrides: Any) -> AuthorizedGovernanceContext:
    pool = overrides.pop("pool", FakeGovernancePool())
    base = AuthorizedGovernanceContext(
        config=RAGConfig(_env_file=None, rag_config_toml_path=""),
        tenant_id="tenant-a",
        subject_id="subject-a",
        pool=pool,
        roles=("owner",),
        is_admin=False,
        allowed_tenant_ids=("tenant-a",),
    )
    return replace(base, **overrides)


def test_governance_api_lists_only_whitelisted_commands_for_authorized_reader() -> None:
    client, _pool = _client(_context(roles=("auditor",)))

    response = client.get("/v1/governance/commands")

    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["commands"] == ["doctor", "graph-check", "lint", "provenance-check"]
    assert "export-wiki" in payload["framework_commands"]
    assert payload["shell_subprocess_invoked"] is False


def test_governance_api_rejects_unknown_commands_paths_and_unauthorized_roles() -> None:
    client, _pool = _client(_context(roles=("member",)))
    assert client.get("/v1/governance/commands").status_code == 403

    owner_client, _ = _client(_context())
    unknown = owner_client.post("/v1/governance/reports", json={"command": "export-wiki"})
    assert unknown.status_code == 422
    path_like = owner_client.post(
        "/v1/governance/reports",
        json={"command": "lint", "collection": "../tenant-b"},
    )
    assert path_like.status_code == 422


def test_governance_api_uses_policy_context_not_tenant_header_claims() -> None:
    client, _pool = _client(_context(tenant_id="tenant-b", allowed_tenant_ids=("tenant-a",)))

    response = client.get("/v1/governance/commands")

    assert response.status_code == 403
    assert response.json()["detail"] == {
        "reason": "subject_tenant_not_allowed",
        "tenant_id": "tenant-b",
    }


def test_governance_api_runs_graph_check_on_pooled_tenant_store_and_persists_history() -> None:
    client, pool = _client(_context())

    created = client.post("/v1/governance/reports", json={"command": "graph-check"})

    assert created.status_code == 201, created.text
    payload = created.json()
    assert payload["persisted"] is True
    assert payload["report"]["status"] == "pass"
    assert payload["report"]["metadata"]["tenant_scoped_pool"] is True
    assert payload["report"]["dependencies"][0]["tenant_scoped_pool"] is True
    assert payload["report"]["summary"]["passed"] is True
    assert pool.events[payload["report_id"]]["metadata"]["contract"] == "governance.api.report.v1"
    assert pool.events[payload["report_id"]]["metadata"]["action_version"] == "governance-api.v1"
    assert all(
        "DELETE" not in query.upper() and "DROP" not in query.upper() for query in pool.queries
    )

    history = client.get("/v1/governance/reports?command=graph-check")
    assert history.status_code == 200
    assert [item["report_id"] for item in history.json()["reports"]] == [payload["report_id"]]
    reloaded = client.get(f"/v1/governance/reports/{payload['report_id']}")
    assert reloaded.status_code == 200
    assert reloaded.json()["report"]["report"]["command"] == "graph-check"


def test_governance_api_preserves_failed_check_status_instead_of_passing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fail_report(*_: Any, **__: Any) -> GovernanceReport:
        return GovernanceReport(
            command="graph-check",
            status="fail",
            tenant="tenant-a",
            collection="general",
            summary={"passed": False, "finding_count": 1, "message": "synthetic failure"},
            findings=[
                GovernanceFinding(
                    id="graph.synthetic.failure",
                    severity="error",
                    code="GRAPH_SYNTHETIC_FAILURE",
                    message="check failed",
                    resource_type="graph",
                    resource_id="synthetic",
                )
            ],
            metadata={"read_only": True},
        )

    monkeypatch.setattr(
        "triple_hybrid_rag.api.governance._run_pooled_governance_report", fail_report
    )
    client, _pool = _client(_context())

    response = client.post("/v1/governance/reports", json={"command": "graph-check"})

    assert response.status_code == 201, response.text
    payload = response.json()
    assert payload["report"]["status"] == "fail"
    assert payload["report"]["summary"]["passed"] is False
    assert payload["report"]["findings"][0]["code"] == "GRAPH_SYNTHETIC_FAILURE"


def test_governance_api_requires_admin_for_doctor_and_redacts_persisted_operational_report(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_doctor(**_: Any) -> GovernanceReport:
        return GovernanceReport(
            command="doctor",
            status="unavailable",
            tenant="tenant-a",
            collection="general",
            summary={
                "passed": False,
                "message": "dependency missing password=secret-token path=/tmp/private/raw.txt",
            },
            findings=[],
            dependencies=[
                {"name": "postgres", "available": False, "error": "password=secret-token"}
            ],
            metadata={"provider_calls_invoked": False, "model_calls_invoked": False},
        )

    monkeypatch.setattr("triple_hybrid_rag.api.governance.run_doctor", fake_doctor)
    owner_client, _ = _client(_context(roles=("owner",), is_admin=False))
    assert (
        owner_client.post("/v1/governance/reports", json={"command": "doctor"}).status_code == 403
    )

    admin_client, pool = _client(_context(roles=("admin",), is_admin=True))
    response = admin_client.post(
        "/v1/governance/reports", json={"command": "doctor", "probe": False}
    )

    assert response.status_code == 201, response.text
    rendered = json.dumps(response.json()) + json.dumps(
        next(iter(pool.events.values())), default=str
    )
    assert "secret-token" not in rendered
    assert "/tmp/private" not in rendered
    assert response.json()["report"]["status"] == "unavailable"


def test_governance_api_missing_store_and_missing_auth_are_explicit() -> None:
    app = FastAPI()
    app.include_router(build_governance_router())
    assert TestClient(app).get("/v1/governance/commands").status_code == 503

    no_pool_client, _ = _client(_context(pool=None))
    assert no_pool_client.get("/v1/governance/commands").status_code == 503


def test_governance_report_request_does_not_accept_output_paths_or_sql() -> None:
    with pytest.raises(ValidationError):
        GovernanceReportRequest.model_validate(
            {"command": "graph-check", "output": "/tmp/report.json"}
        )
    with pytest.raises(ValidationError):
        GovernanceReportRequest.model_validate(
            {"command": "provenance-check", "sql": "SELECT * FROM rag_documents"}
        )


@pytest.mark.asyncio
async def test_governance_api_live_postgres_report_survives_restart_and_tenant_isolated() -> None:
    import os
    import uuid

    if os.environ.get("THR_RUN_LIVE_GOVERNANCE_API") != "1":
        pytest.skip("set THR_RUN_LIVE_GOVERNANCE_API=1 for synthetic 55439 governance API check")
    dsn = os.environ.get(
        "THR_GOVERNANCE_API_LIVE_DSN",
        "postgresql://thr_completion_login:thr_synthetic_runtime_only@127.0.0.1:55439/thr_completion",
    )
    if ":55439/" not in dsn:
        pytest.skip("governance API live test only runs against synthetic 55439 database")
    asyncpg = pytest.importorskip("asyncpg")
    from httpx import ASGITransport, AsyncClient

    from triple_hybrid_rag.tenant import TenantScopedPool

    tenant_a = f"governance-api-{uuid.uuid4().hex[:10]}"
    tenant_b = f"{tenant_a}-b"
    subject_id = "governance-live-subject"
    raw_pool = await asyncpg.create_pool(dsn, min_size=1, max_size=2)

    def app_for(pool: Any, tenant_id: str) -> FastAPI:
        scoped_pool = TenantScopedPool(pool, tenant_id)

        async def authorize(_: Any) -> AuthorizedGovernanceContext:
            return AuthorizedGovernanceContext(
                config=RAGConfig(_env_file=None, rag_config_toml_path=""),
                tenant_id=tenant_id,
                subject_id=subject_id,
                pool=scoped_pool,
                roles=("owner",),
                allowed_tenant_ids=(tenant_id,),
            )

        app = FastAPI()
        app.include_router(build_governance_router(authorize))
        return app

    report_id: str | None = None
    try:
        async with AsyncClient(
            transport=ASGITransport(app=app_for(raw_pool, tenant_a)), base_url="http://test"
        ) as client:
            created = await client.post("/v1/governance/reports", json={"command": "graph-check"})
            assert created.status_code == 201, created.text
            payload = created.json()
            report_id = payload["report_id"]
            assert payload["report"]["metadata"]["tenant_scoped_pool"] is True
            assert payload["report"]["metadata"]["collection_scoped"] is True
            assert payload["report"]["status"] in {"pass", "fail"}
            assert payload["report"]["summary"]["passed"] is (payload["report"]["status"] == "pass")
            history = await client.get("/v1/governance/reports?command=graph-check")
            assert history.status_code == 200
            assert report_id in [item["report_id"] for item in history.json()["reports"]]

        await raw_pool.close()
        raw_pool = await asyncpg.create_pool(dsn, min_size=1, max_size=2)
        async with AsyncClient(
            transport=ASGITransport(app=app_for(raw_pool, tenant_a)), base_url="http://test"
        ) as restarted:
            reloaded = await restarted.get(f"/v1/governance/reports/{report_id}")
            assert reloaded.status_code == 200, reloaded.text
            assert reloaded.json()["report"]["report_id"] == report_id

        async with AsyncClient(
            transport=ASGITransport(app=app_for(raw_pool, tenant_b)), base_url="http://test"
        ) as other_tenant:
            hidden = await other_tenant.get(f"/v1/governance/reports/{report_id}")
            assert hidden.status_code == 404
            other_history = await other_tenant.get("/v1/governance/reports?command=graph-check")
            assert other_history.status_code == 200
            assert report_id not in [item["report_id"] for item in other_history.json()["reports"]]
    finally:
        if report_id is not None:
            await TenantScopedPool(raw_pool, tenant_a).execute(
                "DELETE FROM rag_audit_events WHERE tenant_id = $1 AND event_id = $2",
                tenant_a,
                report_id,
            )
        await raw_pool.close()


def test_dashboard_main_mounts_governance_openapi_paths() -> None:
    dashboard_main = _load_dashboard_main()
    schema = dashboard_main.app.openapi()
    routes = [getattr(route, "path", None) for route in dashboard_main.app.routes]

    assert "/v1/governance/commands" in schema["paths"], {
        "module": getattr(dashboard_main, "__file__", None),
        "app_id": id(dashboard_main.app),
        "governance_routes": [route for route in routes if "governance" in str(route)],
    }
    assert "/v1/governance/reports" in schema["paths"]
    assert "/v1/governance/reports/{report_id}" in schema["paths"]


def test_dashboard_main_governance_mount_enforces_roles_and_reads_persisted_reports(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from triple_hybrid_rag.api.workforce import AuthorizedWorkforceContext

    dashboard_main = _load_dashboard_main()
    pool = FakeGovernancePool()
    event_id = "governance-report:graph-check:mounted"
    pool.events[event_id] = {
        "tenant_id": "tenant-mounted",
        "event_id": event_id,
        "action": "governance.report.run",
        "resource_id": event_id,
        "actor": "mounted-subject",
        "outcome": "pass",
        "metadata": {
            "contract": "governance.api.report.v1",
            "action_version": "governance-api.v1",
            "report_id": event_id,
            "tenant_id": "tenant-mounted",
            "subject_id": "mounted-subject",
            "report": {"command": "graph-check", "status": "pass"},
        },
        "created_at": datetime.now(UTC),
    }

    async def workforce_context(request: Any) -> AuthorizedWorkforceContext:
        role = request.headers.get("X-Test-Role", "member")
        request.state.auth_user = type(
            "User",
            (),
            {"roles": [role], "is_admin": role == "admin"},
        )()
        return AuthorizedWorkforceContext(
            config=RAGConfig(_env_file=None, rag_config_toml_path=""),
            tenant_id="tenant-mounted",
            subject_id="mounted-subject",
            pool=pool,
            collection="general",
        )

    monkeypatch.setattr(dashboard_main, "_authorize_workforce_request", workforce_context)
    client = TestClient(dashboard_main.app)

    denied = client.get("/v1/governance/commands", headers={"X-Test-Role": "member"})
    assert denied.status_code == 403

    allowed = client.get(f"/v1/governance/reports/{event_id}", headers={"X-Test-Role": "auditor"})
    assert allowed.status_code == 200, allowed.text
    assert allowed.json()["report"]["report_id"] == event_id
    assert allowed.json()["report"]["report"]["command"] == "graph-check"
