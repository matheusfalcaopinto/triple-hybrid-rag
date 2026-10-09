"""S1 ownership/rollback against fresh schema-created PostgreSQL, not migrations."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
import pytest_asyncio
from httpx import ASGITransport, AsyncClient
from pydantic import SecretStr
from sqlalchemy import select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from control_plane.api.routers import ingest, internal_tools
from control_plane.app import app
from control_plane.config import settings
from control_plane.db.models.agent import Agent, AgentVersion
from control_plane.db.models.base import Base
from control_plane.db.models.call import (
    Call,
    CallEngineEventInbox,
    CallEvent,
    CallRecording,
    CallSummary,
    CallToolLog,
    CallTranscriptSegment,
    PostCallJob,
)
from control_plane.db.models.establishment import Establishment
from control_plane.db.models.integration import EstablishmentCrmBinding
from control_plane.db.session import ControlPlaneSession, get_session
from control_plane.services.tool_gateway import ToolGateway
from tests.test_call_engine_ingest import RecordingBroker
from tests.test_internal_tools import FakeCrmAdapter
from tests.test_migrations import _docker, _require_postgres_migration_integration, _start_postgres

TOKEN = "synthetic-s1-postgresql-token"
HEADERS = {"Authorization": f"Bearer {TOKEN}"}
PROJECTION_MODELS = (
    Call, CallEngineEventInbox, CallEvent, CallTranscriptSegment,
    CallRecording, CallSummary, PostCallJob, CallToolLog,
)


@pytest_asyncio.fixture
async def policy_pg_sessions() -> AsyncIterator[async_sessionmaker[ControlPlaneSession]]:
    _require_postgres_migration_integration()
    container_name, port = _start_postgres("ownership-s1")
    engine = None
    owned_volumes: list[str] = []
    try:
        container = json.loads(_docker("inspect", container_name).stdout)[0]
        owned_volumes = [m["Name"] for m in container["Mounts"] if m["Type"] == "volume"]
        print(f"S1 owned PostgreSQL: {container_name}; volumes={owned_volumes}")
        engine = create_async_engine(
            f"postgresql+asyncpg://postgres:postgres@127.0.0.1:{port}/control_plane"
        )
        assert engine.dialect.name == "postgresql"
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)
        yield async_sessionmaker(
            engine, class_=ControlPlaneSession, expire_on_commit=False, autoflush=False,
        )
    finally:
        try:
            if engine is not None:
                await engine.dispose()
        finally:
            _docker("rm", "-f", "--volumes", container_name)
            assert _docker("inspect", container_name, check=False).returncode != 0
            for volume in owned_volumes:
                removed = _docker("volume", "inspect", volume, check=False)
                assert removed.returncode != 0 and "no such volume" in removed.stderr.lower()
            print(f"S1 PostgreSQL cleanup verified: {container_name}")


@pytest_asyncio.fixture
async def policy_pg_client(
    policy_pg_sessions: async_sessionmaker[ControlPlaneSession], monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[AsyncClient]:
    async def session_override() -> AsyncIterator[ControlPlaneSession]:
        async with policy_pg_sessions() as session:
            try:
                yield session
                await session.commit()
            except BaseException:
                await session.rollback()
                raise

    original_overrides = app.dependency_overrides.copy()
    app.dependency_overrides[get_session] = session_override
    monkeypatch.setattr(settings, "call_engine_service_bearer_token", TOKEN)
    monkeypatch.setattr(settings, "tool_gateway_service_token", SecretStr(TOKEN))
    monkeypatch.setattr(settings, "crm_tools_read_enabled", True)
    monkeypatch.setattr(settings, "crm_tools_write_enabled", True)
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            yield client
    finally:
        app.dependency_overrides.clear()
        app.dependency_overrides.update(original_overrides)


async def _seed_graph(sessions: async_sessionmaker[ControlPlaneSession]) -> None:
    async with sessions() as session:
        session.add_all([
            Establishment(id="pg-tenant-a", name="Owned A"),
            Establishment(id="pg-tenant-b", name="Owned B"),
        ])
        await session.flush()
        session.add_all([
            Agent(id="pg-agent-a1", establishment_id="pg-tenant-a", name="A1"),
            Agent(id="pg-agent-a2", establishment_id="pg-tenant-a", name="A2"),
            Agent(id="pg-agent-b1", establishment_id="pg-tenant-b", name="B1"),
        ])
        await session.flush()
        for suffix in ("a1", "a2", "b1"):
            session.add(AgentVersion(
                id=f"pg-version-{suffix}", agent_id=f"pg-agent-{suffix}", name=suffix,
                status="published", prompt="Synthetic policy",
                tools_config={"runtime_tools": {"allowlist": ["get_customer_by_phone"]}},
            ))
        session.add_all([
            EstablishmentCrmBinding(
                id=f"pg-crm-{suffix}", establishment_id=f"pg-tenant-{suffix}",
                provider="supabase", external_account_id=f"org-{suffix}",
                display_name=f"Synthetic CRM {suffix}", is_active=True,
            )
            for suffix in ("a", "b")
        ])
        await session.commit()


def _created(*, agent: str = "pg-agent-a1", version: str = "pg-version-a1") -> dict[str, Any]:
    return {
        "event_id": str(uuid4()), "schema_version": 2, "event_type": "call.created",
        "occurred_at": "2026-09-11T12:00:01Z", "sequence": 1,
        "product_call_id": str(uuid4()), "engine_call_id": str(uuid4()),
        "provider": "twilio", "channel": "pstn", "provider_call_sid": "CA" + uuid4().hex,
        "tenant_id": "pg-tenant-a", "trace_id": "synthetic-s1-pg",
        "payload": {
            "direction": "outbound", "status": "dialing", "provider_status": "initiated",
            "from_e164": "+15550000001", "to_e164": "+15550000002",
            "agent_id": agent, "agent_version_id": version, "runtime_id": None, "metadata": {},
        },
    }


async def _snapshot(sessions: async_sessionmaker[ControlPlaneSession]) -> dict[str, Any]:
    async with sessions() as observer:
        snapshot = {}
        for model in PROJECTION_MODELS:
            rows = await observer.execute(
                select(model.__table__).order_by(*model.__table__.primary_key.columns)
            )
            snapshot[model.__tablename__] = [dict(row) for row in rows.mappings()]
        return snapshot


@pytest.mark.integration
@pytest.mark.parametrize(("agent", "version"), [
    ("pg-agent-b1", "pg-version-b1"),
    ("pg-agent-a1", "pg-version-b1"),
    ("pg-agent-a1", "pg-version-a2"),
])
async def test_foreign_existing_graph_rejection_is_atomic_postgresql(
    policy_pg_sessions: async_sessionmaker[ControlPlaneSession], policy_pg_client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch, agent: str, version: str,
) -> None:
    await _seed_graph(policy_pg_sessions)
    broker = RecordingBroker()
    monkeypatch.setattr(ingest, "event_broker", broker)
    before = await _snapshot(policy_pg_sessions)
    response = await policy_pg_client.post(
        "/api/v2/ingest/call-events", json=_created(agent=agent, version=version), headers=HEADERS,
    )
    assert response.status_code == 409, response.text
    assert response.json()["detail"] == {
        "code": "call_engine_event_conflict", "message": "call policy binding invalid",
    }
    assert await _snapshot(policy_pg_sessions) == before
    assert broker.events == []


@pytest.mark.integration
async def test_replay_invalidated_graph_restores_projection_postgresql(
    policy_pg_sessions: async_sessionmaker[ControlPlaneSession], policy_pg_client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _seed_graph(policy_pg_sessions)
    broker = RecordingBroker()
    monkeypatch.setattr(ingest, "event_broker", broker)
    created = _created()
    events = [created]
    payloads = [
        ("transcript.segment", {
            "segment_id": "pg-segment", "speaker": "customer", "text": "Synthetic transcript",
            "started_at": "2026-09-11T12:00:02Z", "ended_at": "2026-09-11T12:00:03Z",
            "is_final": True, "metadata": {},
        }),
        ("recording.available", {
            "recording_id": "pg-recording", "artifact_uri": "engine://synthetic/recording",
            "content_type": "audio/wav", "duration_seconds": 4, "size_bytes": 32, "metadata": {},
        }),
        ("tool.completed", {
            "invocation_id": str(uuid4()), "tool_name": "get_customer_by_phone",
            "status": "succeeded", "completed_at": "2026-09-11T12:00:04Z",
            "duration_ms": 2, "result": {"synthetic": "preserve-tool-audit"},
            "error": None, "metadata": {},
        }),
        ("call.ended", {
            "status": "completed", "provider_status": "completed",
            "ended_at": "2026-09-11T12:00:05Z", "duration_seconds": 4,
            "hangup_by": "customer", "metadata": {},
        }),
    ]
    for sequence, (event_type, payload) in enumerate(payloads, 2):
        events.append({**created, "event_id": str(uuid4()), "sequence": sequence,
                       "event_type": event_type, "payload": payload})
    for event in events:
        response = await policy_pg_client.post(
            "/api/v2/ingest/call-events", json=event, headers=HEADERS,
        )
        assert response.status_code == 202, response.text
    async with policy_pg_sessions() as setup:
        call = await setup.scalar(select(Call).where(Call.engine_call_id == created["engine_call_id"]))
        assert call is not None
        setup.add(CallSummary(id="pg-summary", call_id=call.id, summary_text="Preserve summary"))
        job = await setup.scalar(select(PostCallJob).where(PostCallJob.call_id == call.id))
        assert job is not None
        job.status = "completed"
        version = await setup.get(AgentVersion, "pg-version-a1")
        assert version is not None
        version.agent_id = "pg-agent-b1"
        await setup.commit()
    before = await _snapshot(policy_pg_sessions)
    assert len(before["call_transcript_segments"]) == 1
    assert len(before["call_recordings"]) == 1
    assert len(before["call_tool_logs"]) == 1
    assert len(before["call_summaries"]) == 1
    assert len(before["post_call_jobs"]) == 1
    broker.events.clear()
    response = await policy_pg_client.post(
        f"/api/v1/ingest/call-events/{created['engine_call_id']}/replay", headers=HEADERS,
    )
    assert response.status_code == 409, response.text
    assert response.json()["detail"]["code"] == "call_engine_replay_conflict"
    assert await _snapshot(policy_pg_sessions) == before
    assert broker.events == []


@pytest.mark.integration
async def test_gateway_foreign_policy_denial_is_durable_postgresql(
    policy_pg_sessions: async_sessionmaker[ControlPlaneSession], policy_pg_client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _seed_graph(policy_pg_sessions)
    async with policy_pg_sessions() as setup:
        setup.add(Call(
            id="pg-old-bad-call", establishment_id="pg-tenant-a", agent_id="pg-agent-a1",
            agent_version_id="pg-version-b1", provider="twilio", direction="inbound",
            from_e164="+15551234567", to_e164="+15557654321", status="in_progress",
        ))
        await setup.commit()
    adapter = FakeCrmAdapter()
    adapter.add_customer("org-a", {"id": "cust-a", "phone": "+15551234567"})
    gateway = ToolGateway(crm_adapter=adapter)
    handler = AsyncMock(wraps=gateway._handlers["get_customer_by_phone"])
    gateway._handlers["get_customer_by_phone"] = handler
    monkeypatch.setattr(internal_tools, "tool_gateway", gateway)
    request = {"call_id": "pg-old-bad-call", "tool_name": "get_customer_by_phone",
               "invocation_id": "pg-denied-once", "arguments": {}}
    response = await policy_pg_client.post(
        "/api/v1/internal/tools/execute", json=request, headers=HEADERS,
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["outcome"] == "denied"
    assert body["error"] == "call_policy_binding_invalid"
    assert body["result"]["error"] == "call_policy_binding_invalid"
    assert handler.await_count == 0
    assert adapter.org_calls == []
    before = await _snapshot(policy_pg_sessions)
    assert len(before["call_tool_logs"]) == 1
    assert before["call_tool_logs"][0]["outcome"] == "denied"
    monkeypatch.setattr(internal_tools, "tool_gateway", ToolGateway(crm_adapter=adapter))
    replay = await policy_pg_client.post(
        "/api/v1/internal/tools/execute", json=request, headers=HEADERS,
    )
    assert replay.status_code == 200
    assert replay.json()["audit_id"] == body["audit_id"]
    assert replay.json()["idempotent_replay"] is True
    assert await _snapshot(policy_pg_sessions) == before
    assert adapter.org_calls == []
