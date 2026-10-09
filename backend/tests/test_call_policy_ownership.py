"""SEP11-S1 call-policy ownership regression tests."""

from __future__ import annotations

import logging
from collections.abc import AsyncGenerator, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from uuid import uuid4

import pytest
import pytest_asyncio
from httpx import AsyncClient
from sqlalchemy import event as sqla_event
from sqlalchemy import func, select, text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from control_plane.api.routers import ingest as ingest_router_module
from control_plane.config import settings
from control_plane.db.models.agent import Agent, AgentVersion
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
from control_plane.db.models.runtime import Runtime
from control_plane.db.session import ControlPlaneSession
from control_plane.schemas.ingest import parse_call_engine_event
from control_plane.schemas.tools import ToolExecutionRequest
from control_plane.services.call_policy import (
    CallPolicyBindingError,
    resolve_call_policy_version,
)
from control_plane.services.call_service import CallEngineEventConflictError, call_service
from control_plane.services.tool_gateway import ToolGateway

SERVICE_TOKEN = "test-s1-call-policy-token"


@dataclass(frozen=True)
class CallPolicyGraph:
    tenant_a: str
    tenant_b: str
    agent_a1: str
    agent_a2: str
    agent_b1: str
    version_a1_published: str
    version_a1_archived: str
    version_a1_draft: str
    version_a2_published: str
    version_b1_published: str


class RecordingBroker:
    def __init__(self) -> None:
        self.events: list[dict[str, Any]] = []

    async def publish(
        self,
        *,
        establishment_id: str,
        channel: str,
        event_type: str,
        data: dict[str, Any],
    ) -> int:
        self.events.append(
            {
                "establishment_id": establishment_id,
                "channel": channel,
                "event_type": event_type,
                "data": data,
            }
        )
        return 1


class FakeCrmAdapter:
    def __init__(self) -> None:
        self.customers: dict[tuple[str, str], dict[str, object]] = {}
        self.org_calls: list[str] = []
        self.phone_calls: list[str] = []

    def add_customer(self, org_id: str, customer: dict[str, object]) -> None:
        phone = str(customer["phone"])
        self.customers[(org_id, phone)] = dict(customer)

    async def get_customer_by_phone(self, *, org_id: str, phone: str) -> dict[str, object] | None:
        self.org_calls.append(org_id)
        self.phone_calls.append(phone)
        return self.customers.get((org_id, phone))


def _set_sqlite_foreign_keys(sync_connection: Any, enabled: bool) -> None:
    dbapi_connection = sync_connection.connection.dbapi_connection
    cursor = dbapi_connection.cursor()
    try:
        cursor.execute(f"PRAGMA foreign_keys={'ON' if enabled else 'OFF'}")
    finally:
        cursor.close()


def _sqlite_foreign_keys_enabled(sync_connection: Any) -> int:
    dbapi_connection = sync_connection.connection.dbapi_connection
    cursor = dbapi_connection.cursor()
    try:
        cursor.execute("PRAGMA foreign_keys")
        row = cursor.fetchone()
        return int(row[0])
    finally:
        cursor.close()


@contextmanager
def capture_sql(async_engine: AsyncEngine) -> Iterator[list[str]]:
    """Capture SQL emitted by the async engine without monkeypatching session APIs."""
    statements: list[str] = []

    def before_cursor_execute(
        _conn: Any,
        _cursor: Any,
        statement: str,
        _parameters: Any,
        _context: Any,
        _executemany: bool,
    ) -> None:
        if statement.strip().upper() != "BEGIN":
            statements.append(statement)

    sqla_event.listen(
        async_engine.sync_engine,
        "before_cursor_execute",
        before_cursor_execute,
    )
    try:
        yield statements
    finally:
        sqla_event.remove(
            async_engine.sync_engine,
            "before_cursor_execute",
            before_cursor_execute,
        )


@pytest.fixture(autouse=True)
def service_bearer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "call_engine_service_bearer_token", SERVICE_TOKEN)


@pytest_asyncio.fixture
async def db_session(test_engine: AsyncEngine) -> AsyncGenerator[AsyncSession, None]:
    """Opt into SQLite FK enforcement for S1 ownership-graph tests only."""
    async with test_engine.connect() as connection:
        await connection.run_sync(_set_sqlite_foreign_keys, True)
        try:
            enabled = await connection.run_sync(_sqlite_foreign_keys_enabled)
            assert enabled == 1
            factory = async_sessionmaker(
                bind=connection,
                class_=ControlPlaneSession,
                expire_on_commit=False,
            )
            async with factory() as session:
                try:
                    yield session
                finally:
                    await session.rollback()
        finally:
            await connection.rollback()
            await connection.run_sync(_set_sqlite_foreign_keys, False)
            disabled = await connection.run_sync(_sqlite_foreign_keys_enabled)
            assert disabled == 0


async def seed_default_call_policy_graph(
    session: AsyncSession,
    *,
    tenant_id: str,
    agent_id: str = "agent-demo",
    agent_version_id: str = "agent-version-demo",
    runtime_id: str | None = None,
    tenant_name: str = "Policy tenant",
) -> tuple[Agent, AgentVersion]:
    """Seed the legacy ingest fixtures with a real owned agent/version graph."""
    session.add(Establishment(id=tenant_id, name=tenant_name))
    await session.flush()
    agent = Agent(id=agent_id, establishment_id=tenant_id, name="Policy Agent")
    session.add(agent)
    await session.flush()
    version = AgentVersion(
        id=agent_version_id,
        agent_id=agent.id,
        name="v1",
        status="published",
        prompt="Policy prompt",
        model_config={},
        tools_config={"runtime_tools": {"allowlist": ["get_customer_by_phone"]}},
        published_at=datetime.now(UTC),
    )
    session.add(version)
    await session.flush()
    if runtime_id is not None:
        session.add(
            Runtime(
                id=runtime_id,
                establishment_id=tenant_id,
                container_name=f"runtime-{runtime_id}",
                image_tag="test-runtime:local",
                host_port=29000,
                base_url="http://runtime.test",
                status="running",
                is_ready=True,
            )
        )
        await session.flush()
    agent.active_version_id = version.id
    await session.flush()
    return agent, version


async def seed_call_policy_graph(session: AsyncSession) -> CallPolicyGraph:
    fk_enabled = (await session.execute(text("PRAGMA foreign_keys"))).scalar_one()
    assert fk_enabled == 1
    graph = CallPolicyGraph(
        tenant_a=f"est-a-{uuid4().hex[:8]}",
        tenant_b=f"est-b-{uuid4().hex[:8]}",
        agent_a1=f"agt-a1-{uuid4().hex[:8]}",
        agent_a2=f"agt-a2-{uuid4().hex[:8]}",
        agent_b1=f"agt-b1-{uuid4().hex[:8]}",
        version_a1_published=f"ver-a1-pub-{uuid4().hex[:8]}",
        version_a1_archived=f"ver-a1-arc-{uuid4().hex[:8]}",
        version_a1_draft=f"ver-a1-draft-{uuid4().hex[:8]}",
        version_a2_published=f"ver-a2-pub-{uuid4().hex[:8]}",
        version_b1_published=f"ver-b1-pub-{uuid4().hex[:8]}",
    )
    session.add_all(
        [
            Establishment(id=graph.tenant_a, name="Tenant A"),
            Establishment(id=graph.tenant_b, name="Tenant B"),
        ]
    )
    await session.flush()
    agents = [
        Agent(id=graph.agent_a1, establishment_id=graph.tenant_a, name="Agent A1"),
        Agent(id=graph.agent_a2, establishment_id=graph.tenant_a, name="Agent A2"),
        Agent(id=graph.agent_b1, establishment_id=graph.tenant_b, name="Agent B1"),
    ]
    session.add_all(agents)
    await session.flush()
    now = datetime.now(UTC)
    versions = [
        AgentVersion(
            id=graph.version_a1_published,
            agent_id=graph.agent_a1,
            name="a1 published",
            status="published",
            prompt="A1 published policy",
            model_config={},
            tools_config={"runtime_tools": {"allowlist": ["get_customer_by_phone"]}},
            published_at=now,
        ),
        AgentVersion(
            id=graph.version_a1_archived,
            agent_id=graph.agent_a1,
            name="a1 archived",
            status="archived",
            prompt="A1 archived policy",
            model_config={},
            tools_config={"runtime_tools": {"allowlist": ["get_customer_by_phone"]}},
            published_at=None,
        ),
        AgentVersion(
            id=graph.version_a1_draft,
            agent_id=graph.agent_a1,
            name="a1 draft",
            status="draft",
            prompt="A1 draft policy",
            model_config={},
            tools_config={"runtime_tools": {"allowlist": ["get_customer_by_phone"]}},
        ),
        AgentVersion(
            id=graph.version_a2_published,
            agent_id=graph.agent_a2,
            name="a2 published",
            status="published",
            prompt="A2 published policy",
            model_config={},
            tools_config={"runtime_tools": {"allowlist": ["search_knowledge_base"]}},
            published_at=now,
        ),
        AgentVersion(
            id=graph.version_b1_published,
            agent_id=graph.agent_b1,
            name="b1 published",
            status="published",
            prompt="B1 published policy",
            model_config={},
            tools_config={"runtime_tools": {"allowlist": ["create_task"], "writes_enabled": True}},
            published_at=now,
        ),
    ]
    session.add_all(versions)
    await session.flush()
    agents[0].active_version_id = graph.version_a1_published
    agents[1].active_version_id = graph.version_a2_published
    agents[2].active_version_id = graph.version_b1_published
    await session.flush()
    fk_check = (await session.execute(text("PRAGMA foreign_key_check"))).all()
    assert fk_check == []
    return graph


def call_created_event(
    *,
    tenant_id: str,
    agent_id: str,
    agent_version_id: str | None = None,
    schema_version: int = 1,
    sequence: int = 1,
    product_call_id: str | None = None,
    engine_call_id: str | None = None,
    provider_call_sid: str | None = None,
    event_id: str | None = None,
) -> dict[str, Any]:
    event: dict[str, Any] = {
        "event_id": event_id or str(uuid4()),
        "schema_version": schema_version,
        "event_type": "call.created",
        "occurred_at": "2026-09-11T12:00:00Z",
        "sequence": sequence,
        "product_call_id": product_call_id or str(uuid4()),
        "engine_call_id": engine_call_id or str(uuid4()),
        "provider": "twilio",
        "provider_call_sid": provider_call_sid or f"CA{uuid4().hex[:32]}",
        "tenant_id": tenant_id,
        "trace_id": "trace-s1-call-policy",
        "payload": {
            "direction": "outbound",
            "status": "dialing",
            "provider_status": "initiated",
            "from_e164": "+15550000001",
            "to_e164": "+15550000002",
            "agent_id": agent_id,
            "runtime_id": None,
            "metadata": {},
        },
    }
    if agent_version_id is not None:
        event["payload"]["agent_version_id"] = agent_version_id
    if schema_version == 2:
        event["provider"] = "meta"
        event["channel"] = "whatsapp"
    return event


def runtime_error_event(
    *,
    created: dict[str, Any],
    sequence: int,
    event_id: str | None = None,
) -> dict[str, Any]:
    event = {
        key: created[key]
        for key in (
            "schema_version",
            "product_call_id",
            "engine_call_id",
            "provider",
            "provider_call_sid",
            "tenant_id",
            "trace_id",
        )
    }
    if "channel" in created:
        event["channel"] = created["channel"]
    event.update(
        {
            "event_id": event_id or str(uuid4()),
            "event_type": "runtime.error",
            "occurred_at": "2026-09-11T12:00:01Z",
            "sequence": sequence,
            "payload": {
                "component": "engine",
                "severity": "warning",
                "message": "Synthetic non-created projection event",
                "fatal": False,
                "metadata": {},
            },
        }
    )
    return event


def engine_event(
    *,
    created: dict[str, Any],
    event_type: str,
    sequence: int,
    payload: dict[str, Any],
    event_id: str | None = None,
) -> dict[str, Any]:
    event = {
        key: created[key]
        for key in (
            "schema_version",
            "product_call_id",
            "engine_call_id",
            "provider",
            "provider_call_sid",
            "tenant_id",
            "trace_id",
        )
    }
    if "channel" in created:
        event["channel"] = created["channel"]
    event.update(
        {
            "event_id": event_id or str(uuid4()),
            "event_type": event_type,
            "occurred_at": f"2026-09-11T12:00:{sequence:02d}Z",
            "sequence": sequence,
            "payload": payload,
        }
    )
    return event


def transcript_event(*, created: dict[str, Any], sequence: int) -> dict[str, Any]:
    return engine_event(
        created=created,
        event_type="transcript.segment",
        sequence=sequence,
        payload={
            "segment_id": f"seg-{sequence}",
            "speaker": "customer",
            "text": f"transcript {sequence}",
            "started_at": f"2026-09-11T12:00:{sequence:02d}Z",
            "ended_at": f"2026-09-11T12:00:{sequence + 1:02d}Z",
            "confidence": 0.95,
            "is_final": True,
            "metadata": {},
        },
    )


def tool_started_event(*, created: dict[str, Any], sequence: int, invocation_id: str) -> dict[str, Any]:
    return engine_event(
        created=created,
        event_type="tool.started",
        sequence=sequence,
        payload={
            "invocation_id": invocation_id,
            "tool_name": "crm.lookup",
            "started_at": f"2026-09-11T12:00:{sequence:02d}Z",
            "arguments": {"phone": "+15550000002"},
            "metadata": {},
        },
    )


def tool_completed_event(
    *,
    created: dict[str, Any],
    sequence: int,
    invocation_id: str,
) -> dict[str, Any]:
    return engine_event(
        created=created,
        event_type="tool.completed",
        sequence=sequence,
        payload={
            "invocation_id": invocation_id,
            "tool_name": "crm.lookup",
            "status": "succeeded",
            "completed_at": f"2026-09-11T12:00:{sequence:02d}Z",
            "duration_ms": 120,
            "result": {"customer_id": "cust-1"},
            "error": None,
            "metadata": {},
        },
    )


def recording_event(*, created: dict[str, Any], sequence: int) -> dict[str, Any]:
    return engine_event(
        created=created,
        event_type="recording.available",
        sequence=sequence,
        payload={
            "recording_id": f"rec-{created['engine_call_id']}",
            "provider_recording_sid": None,
            "artifact_uri": f"engine://recordings/{created['engine_call_id']}",
            "source_url": None,
            "content_type": "audio/wav",
            "duration_seconds": 9,
            "size_bytes": 1024,
            "retention_until": None,
            "metadata": {},
        },
    )


def ended_event(*, created: dict[str, Any], sequence: int) -> dict[str, Any]:
    return engine_event(
        created=created,
        event_type="call.ended",
        sequence=sequence,
        payload={
            "status": "completed",
            "provider_status": "completed",
            "ended_at": f"2026-09-11T12:00:{sequence:02d}Z",
            "duration_seconds": 8,
            "hangup_by": "customer",
            "outcome_classification": "answered",
            "metadata": {},
        },
    )


async def store_raw_event(session: AsyncSession, event: dict[str, Any]) -> None:
    envelope = parse_call_engine_event(event)
    await call_service.store_engine_event(
        session,
        event_id=str(envelope.event_id),
        call_id=None,
        product_call_id=str(envelope.product_call_id),
        engine_call_id=str(envelope.engine_call_id),
        provider_call_sid=envelope.provider_call_sid,
        event_type=envelope.event_type,
        sequence=envelope.sequence,
        tenant_id=envelope.tenant_id,
        trace_id=envelope.trace_id,
        occurred_at=envelope.occurred_at,
        raw_event=envelope.model_dump(mode="json"),
        projection_status="stored",
    )


async def observing_session(
    test_engine: AsyncEngine,
) -> AsyncGenerator[AsyncSession, None]:
    factory = async_sessionmaker(
        test_engine,
        class_=ControlPlaneSession,
        expire_on_commit=False,
    )
    async with factory() as session:
        yield session


async def ingest(client: AsyncClient, event: dict[str, Any]) -> Any:
    return await client.post(
        "/api/v2/ingest/call-events" if event["schema_version"] == 2 else "/api/v1/ingest/call-events",
        json=event,
        headers={"Authorization": f"Bearer {SERVICE_TOKEN}"},
    )


async def projection_snapshot(session: AsyncSession, call_id: str) -> dict[str, Any]:
    call = await session.scalar(select(Call).where(Call.id == call_id))
    assert call is not None
    return {
        "call": {
            "id": call.id,
            "agent_id": call.agent_id,
            "agent_version_id": call.agent_version_id,
            "status": call.status,
            "projected_sequence": call.projected_sequence,
            "transcript_status": call.transcript_status,
            "recording_status": call.recording_status,
            "post_call_status": call.post_call_status,
            "duration_seconds": call.duration_seconds,
        },
        "events": [
            (row.event_type, row.idempotency_key)
            for row in (
                await session.scalars(
                    select(CallEvent).where(CallEvent.call_id == call_id).order_by(CallEvent.occurred_at)
                )
            ).all()
        ],
        "transcripts": [
            (row.segment_id, row.text)
            for row in (
                await session.scalars(
                    select(CallTranscriptSegment)
                    .where(CallTranscriptSegment.call_id == call_id)
                    .order_by(CallTranscriptSegment.started_at)
                )
            ).all()
        ],
        "recordings": [
            (row.engine_recording_id, row.recording_url)
            for row in (
                await session.scalars(
                    select(CallRecording).where(CallRecording.call_id == call_id)
                )
            ).all()
        ],
        "tool_logs": [
            (row.tool_name, row.idempotency_key, row.result, row.error)
            for row in (
                await session.scalars(
                    select(CallToolLog)
                    .where(CallToolLog.call_id == call_id)
                    .order_by(CallToolLog.occurred_at, CallToolLog.idempotency_key)
                )
            ).all()
        ],
        "summary": [
            (row.summary_text, row.resolution_status)
            for row in (
                await session.scalars(
                    select(CallSummary).where(CallSummary.call_id == call_id)
                )
            ).all()
        ],
        "post_call_jobs": [
            (row.status, row.mode, row.attempts, row.processed_at)
            for row in (
                await session.scalars(
                    select(PostCallJob).where(PostCallJob.call_id == call_id)
                )
            ).all()
        ],
        "inbox": [
            (row.event_id, row.sequence, row.projection_status, row.call_id, row.raw_event)
            for row in (
                await session.scalars(
                    select(CallEngineEventInbox)
                    .where(CallEngineEventInbox.call_id == call_id)
                    .order_by(CallEngineEventInbox.sequence)
                )
            ).all()
        ],
    }


@pytest.mark.asyncio
async def test_resolver_returns_none_for_both_null_without_sql_or_session_mutation(
    db_session: AsyncSession,
    test_engine: AsyncEngine,
) -> None:
    pending = Establishment(id=f"pending-{uuid4().hex[:8]}", name="Pending")
    db_session.add(pending)

    with capture_sql(test_engine) as statements:
        resolved = await resolve_call_policy_version(
            db_session,
            establishment_id="any-tenant",
            agent_id=None,
            agent_version_id=None,
        )

    assert resolved is None
    assert statements == []
    assert pending in db_session.new


@pytest.mark.asyncio
async def test_resolver_validates_owned_agent_null_version_with_one_agent_query(
    db_session: AsyncSession,
    test_engine: AsyncEngine,
) -> None:
    graph = await seed_call_policy_graph(db_session)

    with capture_sql(test_engine) as statements:
        resolved = await resolve_call_policy_version(
            db_session,
            establishment_id=graph.tenant_a,
            agent_id=graph.agent_a1,
            agent_version_id=None,
        )

    assert resolved is None
    assert len(statements) == 1
    assert "agents" in statements[0]
    assert "agent_versions" not in statements[0]
    assert "active_version_id" not in statements[0]


@pytest.mark.asyncio
async def test_resolver_validates_specified_version_with_one_joined_query_and_no_active_lookup(
    db_session: AsyncSession,
    test_engine: AsyncEngine,
) -> None:
    graph = await seed_call_policy_graph(db_session)

    with capture_sql(test_engine) as statements:
        resolved = await resolve_call_policy_version(
            db_session,
            establishment_id=graph.tenant_a,
            agent_id=graph.agent_a1,
            agent_version_id=graph.version_a1_published,
        )

    assert resolved is not None
    assert resolved.id == graph.version_a1_published
    assert len(statements) == 1
    assert "JOIN agents" in statements[0]
    assert "agent_versions" in statements[0]
    assert "active_version_id" not in statements[0]


@pytest.mark.asyncio
async def test_resolver_read_does_not_autoflush_pending_or_dirty_rows(
    db_session: AsyncSession,
) -> None:
    graph = await seed_call_policy_graph(db_session)
    agent = await db_session.get(Agent, graph.agent_a1)
    assert agent is not None
    agent.name = "Dirty agent name"
    pending = Establishment(id=f"pending-{uuid4().hex[:8]}", name="Pending")
    db_session.add(pending)

    resolved = await resolve_call_policy_version(
        db_session,
        establishment_id=graph.tenant_a,
        agent_id=graph.agent_a1,
        agent_version_id=graph.version_a1_published,
    )

    assert resolved is not None
    assert pending in db_session.new
    assert agent in db_session.dirty


@pytest.mark.asyncio
async def test_resolver_does_not_cache_after_graph_mutation(
    db_session: AsyncSession,
) -> None:
    graph = await seed_call_policy_graph(db_session)
    first = await resolve_call_policy_version(
        db_session,
        establishment_id=graph.tenant_a,
        agent_id=graph.agent_a1,
        agent_version_id=graph.version_a1_published,
    )
    assert first is not None
    version = await db_session.get(AgentVersion, graph.version_a1_published)
    assert version is not None
    version.status = "draft"
    await db_session.flush()

    with pytest.raises(CallPolicyBindingError, match="call policy binding invalid"):
        await resolve_call_policy_version(
            db_session,
            establishment_id=graph.tenant_a,
            agent_id=graph.agent_a1,
            agent_version_id=graph.version_a1_published,
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("schema_version", [1, 2])
@pytest.mark.parametrize(
    ("tenant_attr", "agent_attr", "version_attr"),
    [
        ("tenant_a", "agent_b1", "version_b1_published"),
        ("tenant_a", "agent_a1", "version_b1_published"),
        ("tenant_a", "agent_a1", "version_a2_published"),
        ("tenant_b", "agent_a1", "version_a1_published"),
    ],
)
async def test_fresh_call_created_rejects_wrong_but_existing_policy_graph_without_effects(
    client: AsyncClient,
    db_session: AsyncSession,
    test_engine: AsyncEngine,
    monkeypatch: pytest.MonkeyPatch,
    schema_version: int,
    tenant_attr: str,
    agent_attr: str,
    version_attr: str,
) -> None:
    graph = await seed_call_policy_graph(db_session)
    broker = RecordingBroker()
    monkeypatch.setattr(ingest_router_module, "event_broker", broker)
    event = call_created_event(
        tenant_id=getattr(graph, tenant_attr),
        agent_id=getattr(graph, agent_attr),
        agent_version_id=getattr(graph, version_attr),
        schema_version=schema_version,
    )

    response = await ingest(client, event)

    assert response.status_code == 409, response.text
    assert response.json()["detail"]["code"] == "call_engine_event_conflict"
    assert response.json()["detail"]["message"] == "call policy binding invalid"
    async for observer in observing_session(test_engine):
        assert await observer.scalar(select(func.count()).select_from(Call)) == 0
        assert await observer.scalar(select(func.count()).select_from(CallEngineEventInbox)) == 0
        assert await observer.scalar(select(func.count()).select_from(CallEvent)) == 0
    assert broker.events == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("agent_id", "version_attr", "expected_message"),
    [
        ("missing-agent", "version_a1_published", "call policy binding invalid"),
        ("agent_a1", "missing-version", "call policy binding invalid"),
        ("agent_a1", "version_a1_draft", "call policy binding invalid"),
        ("agent_a1", "", "call policy binding invalid"),
    ],
)
async def test_fresh_call_created_rejects_unresolvable_or_draft_policy_without_fallback(
    client: AsyncClient,
    db_session: AsyncSession,
    test_engine: AsyncEngine,
    agent_id: str,
    version_attr: str,
    expected_message: str,
) -> None:
    graph = await seed_call_policy_graph(db_session)
    resolved_agent = getattr(graph, agent_id) if hasattr(graph, agent_id) else agent_id
    resolved_version = getattr(graph, version_attr) if hasattr(graph, version_attr) else version_attr
    event = call_created_event(
        tenant_id=graph.tenant_a,
        agent_id=resolved_agent,
        agent_version_id=resolved_version,
    )

    response = await ingest(client, event)

    assert response.status_code == 409, response.text
    assert response.json()["detail"]["message"] == expected_message
    async for observer in observing_session(test_engine):
        assert await observer.scalar(select(func.count()).select_from(Call)) == 0
        assert await observer.scalar(select(func.count()).select_from(CallEngineEventInbox)) == 0


@pytest.mark.asyncio
async def test_policy_binding_conflict_diagnostics_are_categorical_and_omit_foreign_sentinels(
    client: AsyncClient,
    db_session: AsyncSession,
    caplog: pytest.LogCaptureFixture,
) -> None:
    graph = await seed_call_policy_graph(db_session)
    foreign_agent = await db_session.get(Agent, graph.agent_b1)
    foreign_version = await db_session.get(AgentVersion, graph.version_b1_published)
    assert foreign_agent is not None
    assert foreign_version is not None
    foreign_agent.name = "Foreign SECRET_SENTINEL_AGENT"
    foreign_version.prompt = "Foreign SECRET_SENTINEL_POLICY"
    foreign_version.model_config = {"api_key": "FAKE_SECRET_SENTINEL_KEY"}
    foreign_version.tools_config = {"contact": "foreign-sentinel@example.invalid"}
    await db_session.commit()
    event = call_created_event(
        tenant_id=graph.tenant_a,
        agent_id=graph.agent_b1,
        agent_version_id=graph.version_b1_published,
    )

    caplog.set_level(logging.DEBUG, logger="control_plane")
    caplog.clear()
    response = await ingest(client, event)

    assert response.status_code == 409, response.text
    body = response.json()
    assert body["detail"] == {
        "code": "call_engine_event_conflict",
        "message": "call policy binding invalid",
    }
    diagnostic_text = response.text + caplog.text
    for sentinel in (
        graph.tenant_b,
        graph.agent_b1,
        graph.version_b1_published,
        "SECRET_SENTINEL_AGENT",
        "SECRET_SENTINEL_POLICY",
        "FAKE_SECRET_SENTINEL_KEY",
        "foreign-sentinel@example.invalid",
    ):
        assert sentinel not in diagnostic_text


@pytest.mark.asyncio
@pytest.mark.parametrize("version_attr", ["version_a1_published", "version_a1_archived"])
@pytest.mark.parametrize("active_pointer_attr", ["version_a2_published", "version_b1_published", None])
async def test_fresh_call_created_accepts_owned_historical_pin_exactly(
    client: AsyncClient,
    db_session: AsyncSession,
    version_attr: str,
    active_pointer_attr: str | None,
) -> None:
    graph = await seed_call_policy_graph(db_session)
    agent = await db_session.get(Agent, graph.agent_a1)
    assert agent is not None
    agent.is_active = False
    agent.active_version_id = (
        getattr(graph, active_pointer_attr) if active_pointer_attr is not None else None
    )
    version_id = getattr(graph, version_attr)
    event = call_created_event(
        tenant_id=graph.tenant_a,
        agent_id=graph.agent_a1,
        agent_version_id=version_id,
    )

    response = await ingest(client, event)

    assert response.status_code == 202, response.text
    call = await db_session.scalar(select(Call).where(Call.engine_call_id == event["engine_call_id"]))
    assert call is not None
    assert call.agent_id == graph.agent_a1
    assert call.agent_version_id == version_id


@pytest.mark.asyncio
@pytest.mark.parametrize("version_attr", ["version_a1_published", "version_a1_archived"])
async def test_no_call_replay_accepts_owned_historical_pin_exactly(
    client: AsyncClient,
    db_session: AsyncSession,
    version_attr: str,
) -> None:
    graph = await seed_call_policy_graph(db_session)
    agent = await db_session.get(Agent, graph.agent_a1)
    assert agent is not None
    agent.is_active = False
    agent.active_version_id = graph.version_a2_published
    version_id = getattr(graph, version_attr)
    event = call_created_event(
        tenant_id=graph.tenant_a,
        agent_id=graph.agent_a1,
        agent_version_id=version_id,
    )
    await store_raw_event(db_session, event)
    await db_session.commit()

    response = await client.post(
        f"/api/v1/ingest/call-events/{event['engine_call_id']}/replay",
        headers={"Authorization": f"Bearer {SERVICE_TOKEN}"},
    )

    assert response.status_code == 202, response.text
    call = await db_session.scalar(select(Call).where(Call.engine_call_id == event["engine_call_id"]))
    assert call is not None
    assert call.agent_id == graph.agent_a1
    assert call.agent_version_id == version_id


@pytest.mark.asyncio
@pytest.mark.parametrize("include_version_key", [False, True])
async def test_fresh_call_created_accepts_owned_agent_with_null_or_missing_version(
    client: AsyncClient,
    db_session: AsyncSession,
    include_version_key: bool,
) -> None:
    graph = await seed_call_policy_graph(db_session)
    event = call_created_event(
        tenant_id=graph.tenant_a,
        agent_id=graph.agent_a1,
        agent_version_id=None,
    )
    if include_version_key:
        event["payload"]["agent_version_id"] = None

    response = await ingest(client, event)

    assert response.status_code == 202, response.text
    call = await db_session.scalar(select(Call).where(Call.engine_call_id == event["engine_call_id"]))
    assert call is not None
    assert call.agent_id == graph.agent_a1
    assert call.agent_version_id is None


@pytest.mark.asyncio
async def test_existing_null_version_call_rejects_new_incoming_version_pin(
    client: AsyncClient,
    db_session: AsyncSession,
    test_engine: AsyncEngine,
) -> None:
    graph = await seed_call_policy_graph(db_session)
    product_call_id = str(uuid4())
    engine_call_id = str(uuid4())
    provider_call_sid = f"CA{uuid4().hex[:32]}"
    call = Call(
        id=f"call-{uuid4().hex[:12]}",
        establishment_id=graph.tenant_a,
        product_call_id=product_call_id,
        engine_call_id=engine_call_id,
        provider="twilio",
        provider_call_sid=provider_call_sid,
        direction="outbound",
        from_e164="+15550000001",
        to_e164="+15550000002",
        agent_id=graph.agent_a1,
        agent_version_id=None,
        status="queued",
        projected_sequence=7,
    )
    db_session.add(call)
    await db_session.flush()
    call_id = call.id
    await db_session.commit()
    event = call_created_event(
        tenant_id=graph.tenant_a,
        agent_id=graph.agent_a1,
        agent_version_id=graph.version_a1_published,
        sequence=8,
        product_call_id=product_call_id,
        engine_call_id=engine_call_id,
        provider_call_sid=provider_call_sid,
    )

    response = await ingest(client, event)

    assert response.status_code == 409, response.text
    assert response.json()["detail"]["message"] == "call policy binding mismatch"
    async for observer in observing_session(test_engine):
        observed = await observer.scalar(select(Call).where(Call.id == call_id))
        assert observed is not None
        assert observed.agent_version_id is None
        assert observed.projected_sequence == 7
        assert await observer.scalar(select(func.count()).select_from(CallEngineEventInbox)) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("incoming_agent_attr", "incoming_version_attr", "expected_message"),
    [
        ("agent_a2", "version_a2_published", "call policy binding mismatch"),
        ("agent_a1", "version_a2_published", "call policy binding mismatch"),
        ("agent_a1", None, "call policy binding mismatch"),
    ],
)
async def test_existing_call_created_rejects_pin_mismatch_before_rebinding_or_watermark_skip(
    client: AsyncClient,
    db_session: AsyncSession,
    test_engine: AsyncEngine,
    incoming_agent_attr: str,
    incoming_version_attr: str | None,
    expected_message: str,
) -> None:
    graph = await seed_call_policy_graph(db_session)
    product_call_id = str(uuid4())
    engine_call_id = str(uuid4())
    provider_call_sid = f"CA{uuid4().hex[:32]}"
    call = Call(
        id=f"call-{uuid4().hex[:12]}",
        establishment_id=graph.tenant_a,
        product_call_id=product_call_id,
        engine_call_id=engine_call_id,
        provider="twilio",
        provider_call_sid=provider_call_sid,
        direction="outbound",
        from_e164="+15550000001",
        to_e164="+15550000002",
        agent_id=graph.agent_a1,
        agent_version_id=graph.version_a1_published,
        status="queued",
        projected_sequence=7,
    )
    db_session.add(call)
    await db_session.flush()
    call_id = call.id
    await db_session.commit()
    event = call_created_event(
        tenant_id=graph.tenant_a,
        agent_id=getattr(graph, incoming_agent_attr),
        agent_version_id=(
            getattr(graph, incoming_version_attr) if incoming_version_attr is not None else None
        ),
        sequence=8,
        product_call_id=product_call_id,
        engine_call_id=engine_call_id,
        provider_call_sid=provider_call_sid,
    )
    if incoming_version_attr is None:
        event["payload"].pop("agent_version_id", None)

    response = await ingest(client, event)

    assert response.status_code == 409, response.text
    assert response.json()["detail"]["message"] == expected_message
    async for observer in observing_session(test_engine):
        observed = await observer.scalar(select(Call).where(Call.id == call_id))
        assert observed is not None
        assert observed.agent_id == graph.agent_a1
        assert observed.agent_version_id == graph.version_a1_published
        assert observed.projected_sequence == 7
        assert await observer.scalar(select(func.count()).select_from(CallEngineEventInbox)) == 0


@pytest.mark.asyncio
async def test_direct_stale_created_projection_rejects_pin_mismatch_before_watermark_skip(
    db_session: AsyncSession,
) -> None:
    graph = await seed_call_policy_graph(db_session)
    product_call_id = str(uuid4())
    engine_call_id = str(uuid4())
    provider_call_sid = f"CA{uuid4().hex[:32]}"
    call = Call(
        id=f"call-{uuid4().hex[:12]}",
        establishment_id=graph.tenant_a,
        product_call_id=product_call_id,
        engine_call_id=engine_call_id,
        provider="twilio",
        provider_call_sid=provider_call_sid,
        direction="outbound",
        from_e164="+15550000001",
        to_e164="+15550000002",
        agent_id=graph.agent_a1,
        agent_version_id=graph.version_a1_published,
        status="queued",
        projected_sequence=7,
    )
    db_session.add(call)
    await db_session.flush()
    event = call_created_event(
        tenant_id=graph.tenant_a,
        agent_id=graph.agent_a2,
        agent_version_id=graph.version_a2_published,
        sequence=1,
        product_call_id=product_call_id,
        engine_call_id=engine_call_id,
        provider_call_sid=provider_call_sid,
    )

    with pytest.raises(CallEngineEventConflictError, match="call policy binding mismatch"):
        await call_service.apply_engine_event_projection(
            db_session,
            parse_call_engine_event(event),
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("graph_mutation", ["draft_version", "foreign_agent"])
@pytest.mark.parametrize("sequence", [1, 8])
async def test_direct_existing_created_rejects_exact_pins_when_current_graph_is_invalid(
    db_session: AsyncSession,
    test_engine: AsyncEngine,
    graph_mutation: str,
    sequence: int,
) -> None:
    graph = await seed_call_policy_graph(db_session)
    product_call_id = str(uuid4())
    engine_call_id = str(uuid4())
    provider_call_sid = f"CA{uuid4().hex[:32]}"
    call = Call(
        id=f"call-{uuid4().hex[:12]}",
        establishment_id=graph.tenant_a,
        product_call_id=product_call_id,
        engine_call_id=engine_call_id,
        provider="twilio",
        provider_call_sid=provider_call_sid,
        direction="outbound",
        from_e164="+15550000001",
        to_e164="+15550000002",
        agent_id=graph.agent_a1,
        agent_version_id=graph.version_a1_published,
        status="queued",
        projected_sequence=7,
    )
    db_session.add(call)
    await db_session.flush()
    if graph_mutation == "draft_version":
        version = await db_session.get(AgentVersion, graph.version_a1_published)
        assert version is not None
        version.status = "draft"
    else:
        agent = await db_session.get(Agent, graph.agent_a1)
        assert agent is not None
        agent.establishment_id = graph.tenant_b
    await db_session.flush()
    event = call_created_event(
        tenant_id=graph.tenant_a,
        agent_id=graph.agent_a1,
        agent_version_id=graph.version_a1_published,
        sequence=sequence,
        product_call_id=product_call_id,
        engine_call_id=engine_call_id,
        provider_call_sid=provider_call_sid,
    )

    with capture_sql(test_engine) as statements:
        with pytest.raises(CallEngineEventConflictError, match="call policy binding invalid"):
            await call_service.apply_engine_event_projection(
                db_session,
                parse_call_engine_event(event),
            )

    policy_queries = [
        statement
        for statement in statements
        if "agent_versions" in statement or "agents" in statement
    ]
    assert len(policy_queries) == 1
    assert "agent_versions" in policy_queries[0]
    assert "agents" in policy_queries[0]


@pytest.mark.asyncio
async def test_existing_null_version_call_accepts_missing_version_without_rebinding(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    graph = await seed_call_policy_graph(db_session)
    product_call_id = str(uuid4())
    engine_call_id = str(uuid4())
    provider_call_sid = f"CA{uuid4().hex[:32]}"
    call = Call(
        id=f"call-{uuid4().hex[:12]}",
        establishment_id=graph.tenant_a,
        product_call_id=product_call_id,
        engine_call_id=engine_call_id,
        provider="twilio",
        provider_call_sid=provider_call_sid,
        direction="outbound",
        from_e164="+15550000001",
        to_e164="+15550000002",
        agent_id=graph.agent_a1,
        agent_version_id=None,
        status="queued",
    )
    db_session.add(call)
    await db_session.flush()
    event = call_created_event(
        tenant_id=graph.tenant_a,
        agent_id=graph.agent_a1,
        agent_version_id=None,
        product_call_id=product_call_id,
        engine_call_id=engine_call_id,
        provider_call_sid=provider_call_sid,
    )
    event["payload"].pop("agent_version_id", None)

    response = await ingest(client, event)

    assert response.status_code == 202, response.text
    await db_session.refresh(call)
    assert call.agent_id == graph.agent_a1
    assert call.agent_version_id is None
    assert call.projected_sequence == 1


@pytest.mark.asyncio
async def test_call_created_duplicate_ack_bypasses_later_graph_invalidity_without_new_effects(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    graph = await seed_call_policy_graph(db_session)
    event = call_created_event(
        tenant_id=graph.tenant_a,
        agent_id=graph.agent_a1,
        agent_version_id=graph.version_a1_published,
    )
    first = await ingest(client, event)
    assert first.status_code == 202, first.text
    version = await db_session.get(AgentVersion, graph.version_a1_published)
    assert version is not None
    version.status = "draft"
    await db_session.flush()

    duplicate = await ingest(client, event)

    assert duplicate.status_code == 202, duplicate.text
    assert duplicate.json()["status"] == "duplicate"
    assert await db_session.scalar(select(func.count()).select_from(Call)) == 1
    assert await db_session.scalar(select(func.count()).select_from(CallEngineEventInbox)) == 1
    assert await db_session.scalar(select(func.count()).select_from(CallEvent)) == 1


@pytest.mark.asyncio
async def test_non_created_projection_keeps_existing_behavior_after_graph_invalid_without_policy_query(
    client: AsyncClient,
    db_session: AsyncSession,
    test_engine: AsyncEngine,
) -> None:
    graph = await seed_call_policy_graph(db_session)
    created = call_created_event(
        tenant_id=graph.tenant_a,
        agent_id=graph.agent_a1,
        agent_version_id=graph.version_a1_published,
    )
    assert (await ingest(client, created)).status_code == 202
    version = await db_session.get(AgentVersion, graph.version_a1_published)
    assert version is not None
    version.status = "draft"
    await db_session.flush()
    non_created = runtime_error_event(created=created, sequence=2)

    with capture_sql(test_engine) as statements:
        response = await ingest(client, non_created)

    assert response.status_code == 202, response.text
    call = await db_session.scalar(select(Call).where(Call.engine_call_id == created["engine_call_id"]))
    assert call is not None
    assert call.projected_sequence == 2
    policy_queries = [
        statement
        for statement in statements
        if "agent_versions" in statement or "agents" in statement
    ]
    assert policy_queries == []


@pytest.mark.asyncio
@pytest.mark.parametrize("invalid_history", ["foreign", "draft", "missing"])
async def test_replay_without_existing_call_rejects_stored_invalid_policy_history_atomically(
    client: AsyncClient,
    db_session: AsyncSession,
    test_engine: AsyncEngine,
    invalid_history: str,
) -> None:
    graph = await seed_call_policy_graph(db_session)
    if invalid_history == "foreign":
        agent_id = graph.agent_b1
        version_id = graph.version_b1_published
    elif invalid_history == "draft":
        agent_id = graph.agent_a1
        version_id = graph.version_a1_draft
    else:
        agent_id = "missing-agent"
        version_id = "missing-version"
    event = call_created_event(
        tenant_id=graph.tenant_a,
        agent_id=agent_id,
        agent_version_id=version_id,
    )
    await store_raw_event(db_session, event)
    await db_session.commit()

    response = await client.post(
        f"/api/v1/ingest/call-events/{event['engine_call_id']}/replay",
        headers={"Authorization": f"Bearer {SERVICE_TOKEN}"},
    )

    assert response.status_code == 409, response.text
    assert response.json()["detail"]["code"] == "call_engine_replay_conflict"
    assert response.json()["detail"]["message"] == "call policy binding invalid"
    async for observer in observing_session(test_engine):
        rows = list((await observer.scalars(select(CallEngineEventInbox))).all())
        assert len(rows) == 1
        assert rows[0].raw_event["payload"]["agent_id"] == agent_id
        assert rows[0].projection_status == "stored"
        assert rows[0].call_id is None
        assert await observer.scalar(select(func.count()).select_from(Call)) == 0
        assert await observer.scalar(select(func.count()).select_from(CallEvent)) == 0


@pytest.mark.asyncio
async def test_contiguous_projection_rolls_back_valid_created_when_later_created_pin_is_invalid(
    client: AsyncClient,
    db_session: AsyncSession,
    test_engine: AsyncEngine,
) -> None:
    graph = await seed_call_policy_graph(db_session)
    product_call_id = str(uuid4())
    engine_call_id = str(uuid4())
    provider_call_sid = f"CA{uuid4().hex[:32]}"
    valid_created = call_created_event(
        tenant_id=graph.tenant_a,
        agent_id=graph.agent_a1,
        agent_version_id=graph.version_a1_published,
        sequence=1,
        product_call_id=product_call_id,
        engine_call_id=engine_call_id,
        provider_call_sid=provider_call_sid,
    )
    invalid_created = call_created_event(
        tenant_id=graph.tenant_a,
        agent_id=graph.agent_a1,
        agent_version_id=graph.version_a2_published,
        sequence=2,
        product_call_id=product_call_id,
        engine_call_id=engine_call_id,
        provider_call_sid=provider_call_sid,
    )
    await store_raw_event(db_session, valid_created)
    await db_session.commit()

    response = await ingest(client, invalid_created)

    assert response.status_code == 409, response.text
    assert response.json()["detail"]["message"] == "call policy binding mismatch"
    async for observer in observing_session(test_engine):
        assert await observer.scalar(select(func.count()).select_from(Call)) == 0
        assert await observer.scalar(select(func.count()).select_from(CallEvent)) == 0
        rows = list((await observer.scalars(select(CallEngineEventInbox))).all())
        assert len(rows) == 1
        assert rows[0].event_id == valid_created["event_id"]
        assert rows[0].projection_status == "stored"
        assert rows[0].call_id is None


@pytest.mark.asyncio
async def test_replay_rollback_restores_full_projection_artifact_snapshot(
    client: AsyncClient,
    db_session: AsyncSession,
    test_engine: AsyncEngine,
) -> None:
    graph = await seed_call_policy_graph(db_session)
    created = call_created_event(
        tenant_id=graph.tenant_a,
        agent_id=graph.agent_a1,
        agent_version_id=graph.version_a1_published,
    )
    invocation_id = "33333333-3333-4333-8333-333333333333"
    events = [
        created,
        transcript_event(created=created, sequence=2),
        tool_started_event(created=created, sequence=3, invocation_id=invocation_id),
        tool_completed_event(created=created, sequence=4, invocation_id=invocation_id),
        recording_event(created=created, sequence=5),
        ended_event(created=created, sequence=6),
    ]
    for event in events:
        response = await ingest(client, event)
        assert response.status_code == 202, response.text
    call = await db_session.scalar(select(Call).where(Call.engine_call_id == created["engine_call_id"]))
    assert call is not None
    call_id = call.id
    await call_service.add_summary(
        db_session,
        call_id,
        summary_text="Existing post-call summary",
        resolution_status="resolved",
        model_used="test",
    )
    await db_session.commit()
    async for observer in observing_session(test_engine):
        before = await projection_snapshot(observer, call_id)
    version = await db_session.get(AgentVersion, graph.version_a1_published)
    assert version is not None
    version.status = "draft"
    await db_session.commit()

    response = await client.post(
        f"/api/v1/ingest/call-events/{created['engine_call_id']}/replay",
        headers={"Authorization": f"Bearer {SERVICE_TOKEN}"},
    )

    assert response.status_code == 409, response.text
    assert response.json()["detail"]["code"] == "call_engine_replay_conflict"
    async for observer in observing_session(test_engine):
        assert await projection_snapshot(observer, call_id) == before


@pytest.mark.asyncio
async def test_replay_restores_existing_projection_when_created_binding_is_now_invalid(
    client: AsyncClient,
    db_session: AsyncSession,
    test_engine: AsyncEngine,
) -> None:
    graph = await seed_call_policy_graph(db_session)
    created = call_created_event(
        tenant_id=graph.tenant_a,
        agent_id=graph.agent_a1,
        agent_version_id=graph.version_a1_published,
    )
    runtime_error = runtime_error_event(created=created, sequence=2)
    assert (await ingest(client, created)).status_code == 202
    assert (await ingest(client, runtime_error)).status_code == 202
    call = await db_session.scalar(select(Call).where(Call.engine_call_id == created["engine_call_id"]))
    assert call is not None
    before = (call.id, call.agent_id, call.agent_version_id, call.projected_sequence)
    await db_session.commit()
    version = await db_session.get(AgentVersion, graph.version_a1_published)
    assert version is not None
    version.status = "draft"
    await db_session.commit()

    response = await client.post(
        f"/api/v1/ingest/call-events/{created['engine_call_id']}/replay",
        headers={"Authorization": f"Bearer {SERVICE_TOKEN}"},
    )

    assert response.status_code == 409, response.text
    async for observer in observing_session(test_engine):
        observed = await observer.scalar(select(Call).where(Call.id == before[0]))
        assert observed is not None
        assert (
            observed.id,
            observed.agent_id,
            observed.agent_version_id,
            observed.projected_sequence,
        ) == before
        assert await observer.scalar(select(func.count()).select_from(CallEvent)) == 2
        rows = list(
            (
                await observer.scalars(
                    select(CallEngineEventInbox).order_by(CallEngineEventInbox.sequence)
                )
            ).all()
        )
        assert [row.projection_status for row in rows] == ["projected", "projected"]


@pytest.mark.asyncio
async def test_fake_lifecycle_replay_retains_archived_original_policy_pin_and_artifacts(
    client: AsyncClient,
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "crm_tools_read_enabled", True)
    monkeypatch.setattr(settings, "crm_tools_write_enabled", True)
    graph = await seed_call_policy_graph(db_session)
    db_session.add_all(
        [
            EstablishmentCrmBinding(
                id=f"crm-a-{uuid4().hex[:8]}",
                establishment_id=graph.tenant_a,
                provider="supabase",
                external_account_id="org-a",
                display_name="Tenant A CRM",
                is_active=True,
            ),
            EstablishmentCrmBinding(
                id=f"crm-b-{uuid4().hex[:8]}",
                establishment_id=graph.tenant_b,
                provider="supabase",
                external_account_id="org-b",
                display_name="Tenant B CRM",
                is_active=True,
            ),
        ]
    )
    await db_session.flush()
    created = call_created_event(
        tenant_id=graph.tenant_a,
        agent_id=graph.agent_a1,
        agent_version_id=graph.version_a1_published,
    )
    created["provider"] = "fake"
    created["provider_call_sid"] = None
    events = [
        created,
        transcript_event(created=created, sequence=2),
        recording_event(created=created, sequence=3),
        ended_event(created=created, sequence=4),
    ]
    for event in events:
        response = await ingest(client, event)
        assert response.status_code == 202, response.text
    call = await db_session.scalar(select(Call).where(Call.engine_call_id == created["engine_call_id"]))
    assert call is not None
    original_snapshot = await projection_snapshot(db_session, call.id)
    pinned_version = await db_session.get(AgentVersion, graph.version_a1_published)
    assert pinned_version is not None
    pinned_version.status = "archived"
    replacement = AgentVersion(
        id=f"ver-a1-new-{uuid4().hex[:8]}",
        agent_id=graph.agent_a1,
        name="a1 replacement",
        status="published",
        prompt="replacement policy",
        model_config={},
        tools_config={"runtime_tools": {"allowlist": ["search_knowledge_base"]}},
        published_at=datetime.now(UTC),
    )
    db_session.add(replacement)
    agent = await db_session.get(Agent, graph.agent_a1)
    assert agent is not None
    agent.active_version_id = replacement.id
    await db_session.flush()

    replay = await client.post(
        f"/api/v1/ingest/call-events/{created['engine_call_id']}/replay",
        headers={"Authorization": f"Bearer {SERVICE_TOKEN}"},
    )

    assert replay.status_code == 202, replay.text
    await db_session.refresh(call)
    assert call.agent_id == graph.agent_a1
    assert call.agent_version_id == graph.version_a1_published
    assert call.agent_version_id != replacement.id
    assert await projection_snapshot(db_session, call.id) == original_snapshot
    adapter = FakeCrmAdapter()
    adapter.add_customer("org-a", {"id": "cust-a", "phone": "+15550000002", "name": "Ada"})
    adapter.add_customer("org-b", {"id": "cust-b", "phone": "+15550000002", "name": "Babbage"})

    tool_response = await ToolGateway(crm_adapter=adapter).execute(
        db_session,
        ToolExecutionRequest(
            call_id=call.id,
            tool_name="get_customer_by_phone",
            invocation_id="inv-s1-o18-original-policy",
        ),
    )

    assert tool_response.outcome == "success"
    assert tool_response.result is not None
    assert tool_response.result["customer"] == {
        "id": "cust-a",
        "phone": "+15550000002",
        "name": "Ada",
    }
    assert adapter.org_calls == ["org-a"]
    assert adapter.phone_calls == ["+15550000002"]
