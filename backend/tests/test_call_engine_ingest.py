"""Call-engine ingest projection tests."""

import logging
from copy import deepcopy
from typing import Any
from uuid import uuid4

import pytest
from httpx import AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from control_plane.api.routers import ingest as ingest_router_module
from control_plane.config import settings
from control_plane.db.models.call import Call, CallEngineEventInbox
from control_plane.schemas.ingest import parse_call_engine_event
from control_plane.services.call_service import call_service
from tests.test_call_policy_ownership import seed_default_call_policy_graph

SERVICE_TOKEN = "test-service-token"


class FailingBroker:
    async def publish(
        self,
        *,
        establishment_id: str,
        channel: str,
        event_type: str,
        data: dict[str, Any],
    ) -> int:
        _ = (establishment_id, channel, event_type, data)
        raise RuntimeError("redis outage with token secret-from-payload")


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


def _event(
    *,
    tenant_id: str,
    event_type: str = "call.created",
    event_id: str | None = None,
    sequence: int = 1,
    payload: dict[str, Any] | None = None,
) -> dict[str, Any]:
    base_payload = {
        "direction": "outbound",
        "status": "dialing",
        "provider_status": "initiated",
        "from_e164": "+15550000001",
        "to_e164": "+15550000002",
        "agent_id": "agent-demo",
        "agent_version_id": "agent-version-demo",
        "runtime_id": None,
        "metadata": {},
    }
    return {
        "event_id": event_id or str(uuid4()),
        "schema_version": 1,
        "event_type": event_type,
        "occurred_at": "2026-08-24T12:00:01Z",
        "sequence": sequence,
        "product_call_id": "11111111-1111-4111-8111-111111111111",
        "engine_call_id": "22222222-2222-4222-8222-222222222222",
        "provider": "twilio",
        "provider_call_sid": "CA00000000000000000000000000000001",
        "tenant_id": tenant_id,
        "trace_id": "trace-contract-v1",
        "payload": payload or base_payload,
    }


def _event_v2(
    *, tenant_id: str, provider: str = "meta", channel: str = "whatsapp"
) -> dict[str, Any]:
    event = _event(tenant_id=tenant_id)
    event.update(
        {
            "schema_version": 2,
            "product_call_id": "33333333-3333-4333-8333-333333333333",
            "engine_call_id": "44444444-4444-4444-8444-444444444444",
            "provider": provider,
            "channel": channel,
            "provider_call_sid": "wamid.00000000000000000000000000000001",
            "trace_id": "trace-contract-v2",
        }
    )
    return event


@pytest.fixture(autouse=True)
def service_bearer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "call_engine_service_bearer_token", SERVICE_TOKEN)


async def _create_tenant(db_session: AsyncSession, tenant_id: str) -> None:
    await seed_default_call_policy_graph(
        db_session,
        tenant_id=tenant_id,
        tenant_name="Test Tenant",
    )


@pytest.mark.asyncio
async def test_call_created_ingest_creates_projection_and_raw_inbox(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    tenant_id = str(uuid4())
    await _create_tenant(db_session, tenant_id)

    response = await client.post(
        "/api/v1/ingest/call-events",
        json=_event(tenant_id=tenant_id),
        headers={"Authorization": f"Bearer {SERVICE_TOKEN}"},
    )

    assert response.status_code == 202
    assert response.json()["status"] == "accepted"

    call = (
        await db_session.execute(
            select(Call).where(Call.product_call_id == "11111111-1111-4111-8111-111111111111")
        )
    ).scalar_one()
    inbox = (
        await db_session.execute(
            select(CallEngineEventInbox).where(CallEngineEventInbox.call_id == call.id)
        )
    ).scalar_one()

    assert call.engine_call_id == "22222222-2222-4222-8222-222222222222"
    assert call.provider == "twilio"
    assert call.channel == "pstn"
    assert call.provider_call_sid == "CA00000000000000000000000000000001"
    assert call.status == "queued"
    assert call.projected_sequence == 1
    assert inbox.raw_event["event_type"] == "call.created"
    assert inbox.projection_status == "projected"


@pytest.mark.asyncio
async def test_ingest_broker_outage_still_accepts_and_persists_projection(
    client: AsyncClient,
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    tenant_id = str(uuid4())
    await _create_tenant(db_session, tenant_id)
    monkeypatch.setattr(ingest_router_module, "event_broker", FailingBroker())

    with caplog.at_level(logging.WARNING):
        response = await client.post(
            "/api/v1/ingest/call-events",
            json=_event(tenant_id=tenant_id),
            headers={"Authorization": f"Bearer {SERVICE_TOKEN}"},
        )

    assert response.status_code == 202
    assert response.json()["status"] == "accepted"
    call = (
        await db_session.execute(
            select(Call).where(Call.product_call_id == "11111111-1111-4111-8111-111111111111")
        )
    ).scalar_one()
    inbox = (
        await db_session.execute(
            select(CallEngineEventInbox).where(CallEngineEventInbox.call_id == call.id)
        )
    ).scalar_one()
    assert call.projected_sequence == 1
    assert inbox.projection_status == "projected"
    assert "Post-commit callback failed: RuntimeError" in caplog.text
    assert "secret-from-payload" not in caplog.text


@pytest.mark.asyncio
async def test_ingest_failed_commit_does_not_publish_event(
    client: AsyncClient,
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tenant_id = str(uuid4())
    await _create_tenant(db_session, tenant_id)
    broker = RecordingBroker()
    monkeypatch.setattr(ingest_router_module, "event_broker", broker)

    async def fail_commit() -> None:
        await db_session.rollback()
        raise RuntimeError("commit failed")

    monkeypatch.setattr(db_session, "commit", fail_commit)

    with pytest.raises(RuntimeError, match="commit failed"):
        await client.post(
            "/api/v1/ingest/call-events",
            json=_event(tenant_id=tenant_id),
            headers={"Authorization": f"Bearer {SERVICE_TOKEN}"},
        )

    assert broker.events == []


@pytest.mark.asyncio
async def test_call_engine_v2_meta_whatsapp_ingest_persists_provider_and_channel(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    tenant_id = str(uuid4())
    await _create_tenant(db_session, tenant_id)

    response = await client.post(
        "/api/v1/ingest/call-events",
        json=_event_v2(tenant_id=tenant_id),
        headers={"Authorization": f"Bearer {SERVICE_TOKEN}"},
    )

    assert response.status_code == 202
    assert response.json()["status"] == "accepted"
    call = (
        await db_session.execute(
            select(Call).where(Call.product_call_id == "33333333-3333-4333-8333-333333333333")
        )
    ).scalar_one()
    assert call.provider == "meta"
    assert call.channel == "whatsapp"


@pytest.mark.asyncio
async def test_call_engine_v2_rejects_invalid_provider_channel_pair(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    tenant_id = str(uuid4())
    await _create_tenant(db_session, tenant_id)

    response = await client.post(
        "/api/v1/ingest/call-events",
        json=_event_v2(tenant_id=tenant_id, provider="meta", channel="pstn"),
        headers={"Authorization": f"Bearer {SERVICE_TOKEN}"},
    )

    assert response.status_code == 422


@pytest.mark.asyncio
async def test_call_created_ingest_finalizes_pending_outbound_dispatch(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    tenant_id = str(uuid4())
    await _create_tenant(db_session, tenant_id)
    call = Call(
        id=str(uuid4()),
        establishment_id=tenant_id,
        product_call_id="11111111-1111-4111-8111-111111111111",
        engine_call_id="22222222-2222-4222-8222-222222222222",
        provider="twilio",
        provider_call_sid=None,
        outbound_idempotency_key="pending-provider-placement",
        outbound_request_fingerprint="a" * 64,
        outbound_dispatch_status="dispatching",
        direction="outbound",
        from_e164="+15550000001",
        to_e164="+15550000002",
        agent_id="agent-demo",
        agent_version_id="agent-version-demo",
        status="queued",
    )
    db_session.add(call)
    await db_session.flush()

    response = await client.post(
        "/api/v1/ingest/call-events",
        json=_event(tenant_id=tenant_id),
        headers={"Authorization": f"Bearer {SERVICE_TOKEN}"},
    )
    await db_session.refresh(call)

    assert response.status_code == 202
    assert call.provider_call_sid == "CA00000000000000000000000000000001"
    assert call.outbound_dispatch_status == "dispatched"
    assert call.outbound_dispatched_at is not None


@pytest.mark.asyncio
async def test_duplicate_event_id_is_noop(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    tenant_id = str(uuid4())
    event = _event(tenant_id=tenant_id)
    await _create_tenant(db_session, tenant_id)

    headers = {"Authorization": f"Bearer {SERVICE_TOKEN}"}
    first = await client.post("/api/v1/ingest/call-events", json=event, headers=headers)
    second = await client.post("/api/v1/ingest/call-events", json=event, headers=headers)

    assert first.status_code == 202
    assert second.status_code == 202
    assert second.json()["status"] == "duplicate"

    inbox_count = (
        await db_session.execute(select(CallEngineEventInbox))
    ).scalars().all()
    assert len(inbox_count) == 1


@pytest.mark.asyncio
async def test_same_event_id_with_different_payload_conflicts(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    tenant_id = str(uuid4())
    event = _event(tenant_id=tenant_id)
    conflicting = deepcopy(event)
    conflicting["tenant_id"] = str(uuid4())
    conflicting["payload"]["to_e164"] = "+15559999999"
    await _create_tenant(db_session, tenant_id)

    headers = {"Authorization": f"Bearer {SERVICE_TOKEN}"}
    first = await client.post("/api/v1/ingest/call-events", json=event, headers=headers)
    second = await client.post("/api/v1/ingest/call-events", json=conflicting, headers=headers)

    assert first.status_code == 202
    assert second.status_code == 409
    assert second.json()["detail"]["code"] == "call_engine_event_conflict"


@pytest.mark.asyncio
async def test_engine_identity_matching_multiple_calls_conflicts(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    tenant_id = str(uuid4())
    await _create_tenant(db_session, tenant_id)
    await call_service.create_call(
        db_session,
        establishment_id=tenant_id,
        provider="twilio",
        provider_call_sid=None,
        direction="outbound",
        from_e164="+15550000001",
        to_e164="+15550000002",
        product_call_id="11111111-1111-4111-8111-111111111111",
    )
    await call_service.create_call(
        db_session,
        establishment_id=tenant_id,
        provider="twilio",
        provider_call_sid=None,
        direction="outbound",
        from_e164="+15550000001",
        to_e164="+15550000002",
        engine_call_id="22222222-2222-4222-8222-222222222222",
    )
    event = _event(tenant_id=tenant_id)
    event["provider_call_sid"] = None

    response = await client.post(
        "/api/v1/ingest/call-events",
        json=event,
        headers={"Authorization": f"Bearer {SERVICE_TOKEN}"},
    )

    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "call_engine_event_conflict"


@pytest.mark.asyncio
async def test_terminal_status_does_not_regress_from_contiguous_late_event(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    tenant_id = str(uuid4())
    await _create_tenant(db_session, tenant_id)
    headers = {"Authorization": f"Bearer {SERVICE_TOKEN}"}

    created = _event(tenant_id=tenant_id)
    ended = _event(
        tenant_id=tenant_id,
        event_type="call.ended",
        event_id=str(uuid4()),
        sequence=2,
        payload={
            "status": "completed",
            "provider_status": "completed",
            "ended_at": "2026-08-24T12:00:11Z",
            "duration_seconds": 8,
            "hangup_by": "customer",
            "outcome_classification": "answered",
            "metadata": {},
        },
    )
    late_failed = _event(
        tenant_id=tenant_id,
        event_type="call.failed",
        event_id=str(uuid4()),
        sequence=3,
        payload={
            "status": "failed",
            "provider_status": "failed",
            "ended_at": "2026-08-24T12:00:12Z",
            "failure_class": "provider_error",
            "failure_reason": "late conflicting terminal",
            "metadata": {},
        },
    )

    assert (await client.post("/api/v1/ingest/call-events", json=created, headers=headers)).status_code == 202
    assert (await client.post("/api/v1/ingest/call-events", json=ended, headers=headers)).status_code == 202
    failed_response = await client.post("/api/v1/ingest/call-events", json=late_failed, headers=headers)
    assert failed_response.status_code == 409
    assert failed_response.json()["detail"]["code"] == "call_engine_event_conflict"

    call = (
        await db_session.execute(
            select(Call).where(Call.product_call_id == created["product_call_id"])
        )
    ).scalar_one()
    assert call.status == "completed"
    assert call.projected_sequence == 2


@pytest.mark.asyncio
async def test_terminal_call_still_accepts_post_terminal_artifacts(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    tenant_id = str(uuid4())
    await _create_tenant(db_session, tenant_id)
    headers = {"Authorization": f"Bearer {SERVICE_TOKEN}"}

    created = _event(tenant_id=tenant_id)
    ended = _event(
        tenant_id=tenant_id,
        event_type="call.ended",
        event_id=str(uuid4()),
        sequence=2,
        payload={
            "status": "completed",
            "provider_status": "completed",
            "ended_at": "2026-08-24T12:00:11Z",
            "duration_seconds": 8,
            "hangup_by": "customer",
            "outcome_classification": "answered",
            "metadata": {},
        },
    )
    transcript = _event(
        tenant_id=tenant_id,
        event_type="transcript.segment",
        event_id=str(uuid4()),
        sequence=3,
        payload={
            "segment_id": "seg-post-terminal",
            "speaker": "customer",
            "text": "Please send the confirmation.",
            "started_at": "2026-08-24T12:00:05Z",
            "ended_at": "2026-08-24T12:00:07Z",
            "confidence": 0.95,
            "is_final": True,
            "metadata": {},
        },
    )
    recording = _event(
        tenant_id=tenant_id,
        event_type="recording.available",
        event_id=str(uuid4()),
        sequence=4,
        payload={
            "recording_id": "engine-rec-post-terminal",
            "artifact_uri": "engine://recordings/post-terminal",
            "content_type": "audio/wav",
            "duration_seconds": 8,
            "size_bytes": 1024,
            "metadata": {},
        },
    )

    assert (await client.post("/api/v1/ingest/call-events", json=created, headers=headers)).status_code == 202
    assert (await client.post("/api/v1/ingest/call-events", json=ended, headers=headers)).status_code == 202
    assert (await client.post("/api/v1/ingest/call-events", json=transcript, headers=headers)).status_code == 202
    assert (await client.post("/api/v1/ingest/call-events", json=recording, headers=headers)).status_code == 202

    call = (
        await db_session.execute(
            select(Call).where(Call.product_call_id == created["product_call_id"])
        )
    ).scalar_one()

    assert call.status == "completed"
    assert call.projected_sequence == 4
    assert call.transcript_status == "available"
    assert call.recording_status == "available"


@pytest.mark.asyncio
async def test_same_engine_sequence_with_different_event_conflicts(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    tenant_id = str(uuid4())
    event = _event(tenant_id=tenant_id)
    conflicting = deepcopy(event)
    conflicting["event_id"] = str(uuid4())
    await _create_tenant(db_session, tenant_id)

    headers = {"Authorization": f"Bearer {SERVICE_TOKEN}"}
    first = await client.post("/api/v1/ingest/call-events", json=event, headers=headers)
    second = await client.post("/api/v1/ingest/call-events", json=conflicting, headers=headers)

    assert first.status_code == 202
    assert second.status_code == 409
    assert second.json()["detail"]["code"] == "call_engine_event_conflict"


@pytest.mark.asyncio
async def test_projection_identity_lookup_uses_for_update_for_postgresql() -> None:
    class _Dialect:
        name = "postgresql"

    class _Bind:
        dialect = _Dialect()

    class _Scalars:
        def all(self) -> list[Call]:
            return []

    class _Result:
        def scalars(self) -> _Scalars:
            return _Scalars()

    class _Session:
        captured_statement = None
        flushed = False

        def get_bind(self) -> _Bind:
            return _Bind()

        async def flush(self) -> None:
            self.flushed = True

        async def execute(self, statement):  # type: ignore[no-untyped-def]
            assert self.flushed
            self.captured_statement = statement
            return _Result()

    session = _Session()

    call = await call_service.get_call_by_engine_identity(
        session,  # type: ignore[arg-type]
        product_call_id="11111111-1111-4111-8111-111111111111",
        for_update=True,
    )

    assert call is None
    assert session.captured_statement is not None
    assert session.captured_statement._for_update_arg is not None
    assert session.captured_statement.get_execution_options()["populate_existing"] is True


@pytest.fixture
def inbox_read_sizes(
    db_session: AsyncSession, monkeypatch: pytest.MonkeyPatch
) -> list[int]:
    """Count real SQL result rows, before production code can slice/filter them."""
    sizes: list[int] = []
    execute = db_session.execute

    async def counted_execute(statement: Any, *args: Any, **kwargs: Any) -> Any:
        result = await execute(statement, *args, **kwargs)
        if any(
            column.get("expr") is CallEngineEventInbox
            for column in getattr(statement, "column_descriptions", [])
        ):
            frozen = result.freeze()
            sizes.append(len(frozen.data))
            return frozen()
        return result

    monkeypatch.setattr(db_session, "execute", counted_execute)
    return sizes


def _audit_event(tenant_id: str, sequence: int) -> dict[str, Any]:
    return _event(
        tenant_id=tenant_id,
        event_type="runtime.error",
        sequence=sequence,
        payload={
            "component": "engine",
            "severity": "warning",
            "message": "Synthetic projection work-count event",
            "fatal": False,
            "metadata": {},
        },
    )


async def _store_raw_event(db_session: AsyncSession, event: dict[str, Any]) -> None:
    envelope = parse_call_engine_event(event)
    await call_service.store_engine_event(
        db_session,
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


@pytest.mark.asyncio
@pytest.mark.parametrize("event_count", [32, 96])
async def test_normal_ingest_reads_linear_inbox_rows(
    client: AsyncClient,
    db_session: AsyncSession,
    inbox_read_sizes: list[int],
    event_count: int,
) -> None:
    tenant_id = str(uuid4())
    await _create_tenant(db_session, tenant_id)
    for sequence in range(1, event_count + 1):
        event = _event(tenant_id=tenant_id) if sequence == 1 else _audit_event(tenant_id, sequence)
        response = await client.post(
            "/api/v1/ingest/call-events",
            json=event,
            headers={"Authorization": f"Bearer {SERVICE_TOKEN}"},
        )
        assert response.status_code == 202, response.text
        assert response.json()["projected_sequence"] == sequence

    rows_read = sum(inbox_read_sizes)
    assert rows_read <= 2 * event_count, (event_count, rows_read)
    assert max(inbox_read_sizes) == 1


@pytest.mark.asyncio
async def test_ingest_pages_pending_suffix_but_replay_reads_full_history(
    client: AsyncClient,
    db_session: AsyncSession,
    inbox_read_sizes: list[int],
) -> None:
    tenant_id = str(uuid4())
    await _create_tenant(db_session, tenant_id)
    created = _event(tenant_id=tenant_id)
    response = await client.post(
        "/api/v1/ingest/call-events",
        json=created,
        headers={"Authorization": f"Bearer {SERVICE_TOKEN}"},
    )
    assert response.status_code == 202
    engine_call_id = created["engine_call_id"]
    # More than three pages are waiting behind missing sequence 2.
    for sequence in range(3, 304):
        await _store_raw_event(db_session, _audit_event(tenant_id, sequence))

    inbox_read_sizes.clear()
    call, count, watermark = await call_service.project_available_engine_events(
        db_session, engine_call_id=engine_call_id
    )
    assert call is not None
    assert (count, watermark) == (0, 1)
    assert sum(inbox_read_sizes) <= 101, inbox_read_sizes

    await _store_raw_event(db_session, _audit_event(tenant_id, 2))
    inbox_read_sizes.clear()
    call, count, watermark = await call_service.project_available_engine_events(
        db_session, engine_call_id=engine_call_id
    )
    assert call is not None
    assert (count, watermark) == (302, 303)
    assert max(inbox_read_sizes) <= 100
    assert sum(inbox_read_sizes) <= 303
    rows = list((await db_session.scalars(select(CallEngineEventInbox))).all())
    before = deepcopy({
        row.event_id: (row.raw_event, row.call_id, row.projection_status) for row in rows
    })
    assert all(row.call_id == call.id and row.projection_status == "projected" for row in rows)

    inbox_read_sizes.clear()
    _, count, watermark = await call_service.project_available_engine_events(
        db_session, engine_call_id=engine_call_id
    )
    assert (count, watermark) == (0, 303)
    assert sum(inbox_read_sizes) <= 1

    inbox_read_sizes.clear()
    _, replayed = await call_service.replay_engine_events(db_session, engine_call_id=engine_call_id)
    assert replayed == 303
    assert inbox_read_sizes == [1, 303]  # Immutable identity anchor, then full history under lock.
    rows = list((await db_session.scalars(select(CallEngineEventInbox))).all())
    assert {row.event_id: (row.raw_event, row.call_id, row.projection_status) for row in rows} == before
