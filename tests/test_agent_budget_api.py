from __future__ import annotations

import json
from typing import Any, cast

from fastapi import FastAPI
from fastapi.testclient import TestClient

from triple_hybrid_rag.agents.session_budget import BUDGET_METADATA_KEY
from triple_hybrid_rag.api.agent_budget import (
    AuthorizedAgentBudgetContext,
    build_agent_budget_router,
)
from triple_hybrid_rag.config import RAGConfig


class _Tx:
    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None


class _Acquire:
    def __init__(self, conn: _FakeConn) -> None:
        self._conn = conn

    async def __aenter__(self) -> _FakeConn:
        return self._conn

    async def __aexit__(self, exc_type: object, exc: object, tb: object) -> None:
        return None


class _FakeConn:
    def __init__(self) -> None:
        self.rows: dict[tuple[str, str, str], dict[str, Any]] = {}
        self.audit_events: list[dict[str, Any]] = []

    def transaction(self) -> _Tx:
        return _Tx()

    async def fetchrow(self, query: str, *args: object) -> dict[str, Any] | None:
        tenant_id, session_id, subject_id = cast(tuple[str, str, str], args[:3])
        row = self.rows.get((tenant_id, session_id, subject_id))
        if row is None:
            return None
        return {
            "metadata": row.get("metadata", {}),
            "tenant_id": tenant_id,
            "session_id": session_id,
            "subject_id": subject_id,
        }

    async def execute(self, query: str, *args: object) -> str:
        if "set_config" in query:
            return "SELECT 1"
        if "UPDATE rag_session_state" in query:
            tenant_id, session_id, subject_id, metadata_json = cast(
                tuple[str, str, str, str], args[:4]
            )
            self.rows[(tenant_id, session_id, subject_id)]["metadata"] = json.loads(metadata_json)
            return "UPDATE 1"
        if "INSERT INTO rag_audit_events" in query:
            self.audit_events.append(
                {
                    "tenant_id": args[0],
                    "event_id": args[1],
                    "action": args[2],
                    "resource_type": args[3],
                    "resource_id": args[4],
                    "outcome": args[5],
                    "actor": args[6],
                    "metadata": json.loads(cast(str, args[7])),
                }
            )
            return "INSERT 0 1"
        raise AssertionError(f"unexpected SQL: {query}")


class _FakePool:
    def __init__(self, conn: _FakeConn) -> None:
        self.conn = conn

    def acquire(self) -> _Acquire:
        return _Acquire(self.conn)


def _config(**overrides: Any) -> RAGConfig:
    values: dict[str, Any] = {
        "_env_file": None,
        "rag_config_toml_path": "",
        "rag_budget_enforcer_enabled": True,
        "rag_budget_max_tokens_per_session": 10,
        "rag_budget_max_cost_per_session": None,
    }
    values.update(overrides)
    return cast(RAGConfig, cast(Any, RAGConfig)(**values))


def _client(
    conn: _FakeConn,
    *,
    subject_id: str = "subject-a",
    roles: tuple[str, ...] = (),
    is_admin: bool = False,
    config: RAGConfig | None = None,
    budget_session_id: str | None = None,
) -> TestClient:
    app = FastAPI()

    def authorize(_request: object) -> AuthorizedAgentBudgetContext:
        return AuthorizedAgentBudgetContext(
            config=config or _config(),
            tenant_id="tenant-a",
            subject_id=subject_id,
            actor=subject_id,
            roles=roles,
            is_admin=is_admin,
            pool=_FakePool(conn),
            budget_session_id=budget_session_id,
        )

    app.include_router(build_agent_budget_router(authorize))
    return TestClient(app)


def test_budget_api_reads_subject_scoped_usage() -> None:
    conn = _FakeConn()
    conn.rows[("tenant-a", "session-1", "subject-a")] = {
        "metadata": {
            BUDGET_METADATA_KEY: {
                "schema_version": 1,
                "used_tokens": 2,
                "reserved_tokens": 3,
                "used_cost": 0.0,
                "reserved_cost": 0.0,
                "reservations": {
                    "reserve-1": {
                        "reservation_id": "reserve-1",
                        "model": "local-model",
                        "max_tokens": 3,
                        "max_cost": None,
                        "status": "pending",
                        "created_at": "2026-09-08T00:00:00+00:00",
                        "finalized_at": None,
                        "actual_tokens": None,
                        "actual_cost": None,
                        "replay_result": {
                            "schema_version": 1,
                            "kind": "llm_generation",
                            "text": "secret answer",
                            "usage": {
                                "prompt_tokens": 1,
                                "completion_tokens": 1,
                                "total_tokens": 2,
                                "model": "local-model",
                                "provider": "unit-provider",
                            },
                        },
                    }
                },
            }
        }
    }

    response = _client(conn).get("/v1/agents/budget/sessions/session-1")

    assert response.status_code == 200
    body = response.json()
    assert body["tenant_id"] == "tenant-a"
    assert body["subject_id"] == "subject-a"
    assert body["used_tokens"] == 2
    assert body["reserved_tokens"] == 3
    assert body["remaining_tokens"] == 5
    assert body["reservations"][0]["reservation_id"] == "reserve-1"
    assert "replay_result" not in body["reservations"][0]
    assert "secret answer" not in json.dumps(body)


def test_budget_api_requires_trusted_context() -> None:
    conn = _FakeConn()
    conn.rows[("tenant-a", "session-1", "subject-a")] = {"metadata": {}}

    assert (
        _client(conn, subject_id="").get("/v1/agents/budget/sessions/session-1").status_code == 401
    )

    app = FastAPI()

    def invalid_authorize(_request: object) -> object:
        return object()

    app.include_router(build_agent_budget_router(invalid_authorize))  # type: ignore[arg-type]
    response = TestClient(app).get("/v1/agents/budget/sessions/session-1")
    assert response.status_code == 503


def test_budget_api_reset_is_admin_only_and_audited() -> None:
    conn = _FakeConn()
    conn.rows[("tenant-a", "session-1", "subject-a")] = {
        "metadata": {
            BUDGET_METADATA_KEY: {
                "schema_version": 1,
                "used_tokens": 0,
                "reserved_tokens": 3,
                "used_cost": 0.0,
                "reserved_cost": 0.0,
                "reservations": {},
            }
        }
    }

    forbidden = _client(conn).post(
        "/v1/agents/budget/sessions/session-1/reset", json={"reason": "operator reset"}
    )
    assert forbidden.status_code == 403

    response = _client(conn, roles=("owner",)).post(
        "/v1/agents/budget/sessions/session-1/reset", json={"reason": "operator reset"}
    )

    assert response.status_code == 200
    assert response.json()["reserved_tokens"] == 0
    assert BUDGET_METADATA_KEY not in conn.rows[("tenant-a", "session-1", "subject-a")]["metadata"]
    assert conn.audit_events[-1]["action"] == "agent_budget.reset"
    assert conn.audit_events[-1]["metadata"]["reason"] == "operator reset"


def test_budget_api_has_no_user_write_endpoint_for_usage() -> None:
    conn = _FakeConn()
    conn.rows[("tenant-a", "session-1", "subject-a")] = {"metadata": {}}

    response = _client(conn).post(
        "/v1/agents/budget/sessions/session-1/reserve",
        json={"reservation_id": "forged", "max_tokens": 1},
    )

    assert response.status_code == 404
    assert json.dumps(conn.rows[("tenant-a", "session-1", "subject-a")]["metadata"]) == "{}"


def test_budget_api_reads_current_server_resolved_budget_session() -> None:
    conn = _FakeConn()
    conn.rows[("tenant-a", "budget:opaque", "subject-a")] = {
        "metadata": {
            BUDGET_METADATA_KEY: {
                "schema_version": 1,
                "used_tokens": 4,
                "reserved_tokens": 0,
                "used_cost": 0.0,
                "reserved_cost": 0.0,
                "reservations": {},
            }
        }
    }

    response = _client(conn, budget_session_id="budget:opaque").get("/v1/agents/budget/current")

    assert response.status_code == 200
    assert response.json()["session_id"] == "budget:opaque"
    assert response.json()["used_tokens"] == 4


def test_budget_api_current_requires_server_resolved_budget_session() -> None:
    conn = _FakeConn()

    response = _client(conn).get("/v1/agents/budget/current")

    assert response.status_code == 404
    assert "not been resolved" in response.json()["detail"]
