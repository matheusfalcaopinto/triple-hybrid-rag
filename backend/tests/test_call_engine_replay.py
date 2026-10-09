"""Deterministic call-engine inbox replay tests."""

import logging
from typing import Any, cast
from uuid import uuid4

import pytest
from httpx import AsyncClient
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from control_plane.api.routers import ingest as ingest_router_module
from control_plane.config import settings
from control_plane.db.models.call import (
    Call,
    CallEngineEventInbox,
    CallEvent,
    CallRecording,
    CallTranscriptSegment,
)
from control_plane.db.models.establishment import Establishment
from tests.test_call_engine_ingest import _store_raw_event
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


@pytest.fixture(autouse=True)
def service_bearer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "call_engine_service_bearer_token", SERVICE_TOKEN)


async def _create_tenant(
    db_session: AsyncSession,
    tenant_id: str,
    *,
    seed_policy: bool = True,
) -> None:
    if not seed_policy:
        db_session.add(Establishment(id=tenant_id, name="Replay Tenant"))
        await db_session.flush()
        return
    await seed_default_call_policy_graph(
        db_session,
        tenant_id=tenant_id,
        tenant_name="Replay Tenant",
    )


def _event(
    *,
    tenant_id: str,
    product_call_id: str,
    engine_call_id: str,
    provider_call_sid: str,
    sequence: int,
    event_type: str,
) -> dict[str, Any]:
    payloads = {
        "call.created": {
            "direction": "outbound",
            "status": "dialing",
            "provider_status": "initiated",
            "from_e164": "+15550000001",
            "to_e164": "+15550000002",
            "agent_id": "agent-demo",
            "agent_version_id": "agent-version-demo",
            "runtime_id": None,
            "metadata": {},
        },
        "call.ringing": {
            "status": "ringing",
            "provider_status": "ringing",
            "ringing_at": "2026-08-24T12:00:02Z",
            "metadata": {},
        },
        "call.ended": {
            "status": "completed",
            "provider_status": "completed",
            "ended_at": "2026-08-24T12:00:12Z",
            "duration_seconds": 10,
            "hangup_by": "customer",
            "outcome_classification": "answered",
            "metadata": {},
        },
        "transcript.segment": {
            "segment_id": f"seg-{engine_call_id}",
            "speaker": "customer",
            "text": "Please send the confirmation.",
            "started_at": "2026-08-24T12:00:04Z",
            "ended_at": "2026-08-24T12:00:05Z",
            "confidence": 0.95,
            "is_final": True,
            "metadata": {},
        },
        "recording.available": {
            "recording_id": f"rec-{engine_call_id}",
            "artifact_uri": f"engine://recordings/{engine_call_id}",
            "content_type": "audio/wav",
            "duration_seconds": 10,
            "size_bytes": 2048,
            "metadata": {},
        },
    }
    return {
        "event_id": str(uuid4()),
        "schema_version": 1,
        "event_type": event_type,
        "occurred_at": f"2026-08-24T12:00:0{min(sequence, 9)}Z",
        "sequence": sequence,
        "product_call_id": product_call_id,
        "engine_call_id": engine_call_id,
        "provider": "twilio",
        "provider_call_sid": provider_call_sid,
        "tenant_id": tenant_id,
        "trace_id": f"trace-{engine_call_id}",
        "payload": payloads[event_type],
    }


async def _ingest(client: AsyncClient, event: dict[str, Any]) -> dict[str, Any]:
    response = await client.post(
        "/api/v1/ingest/call-events",
        json=event,
        headers={"Authorization": f"Bearer {SERVICE_TOKEN}"},
    )
    assert response.status_code == 202, response.text
    return cast(dict[str, Any], response.json())


async def _call_snapshot(db_session: AsyncSession, engine_call_id: str) -> dict[str, Any]:
    call = (
        await db_session.execute(select(Call).where(Call.engine_call_id == engine_call_id))
    ).scalar_one()
    recording = (
        await db_session.execute(select(CallRecording).where(CallRecording.call_id == call.id))
    ).scalar_one()
    transcript = (
        await db_session.execute(
            select(CallTranscriptSegment).where(CallTranscriptSegment.call_id == call.id)
        )
    ).scalar_one()
    event_count = (
        await db_session.execute(
            select(func.count()).select_from(CallEvent).where(CallEvent.call_id == call.id)
        )
    ).scalar_one()
    recording_count = (
        await db_session.execute(
            select(func.count()).select_from(CallRecording).where(CallRecording.call_id == call.id)
        )
    ).scalar_one()
    transcript_count = (
        await db_session.execute(
            select(func.count())
            .select_from(CallTranscriptSegment)
            .where(CallTranscriptSegment.call_id == call.id)
        )
    ).scalar_one()
    assert recording.recording_url == f"engine://recordings/{engine_call_id}"
    assert transcript.text == "Please send the confirmation."
    return {
        "status": call.status,
        "projected_sequence": call.projected_sequence,
        "recording_status": call.recording_status,
        "transcript_status": call.transcript_status,
        "duration_seconds": call.duration_seconds,
        "event_count": event_count,
        "recording_count": recording_count,
        "transcript_count": transcript_count,
    }


@pytest.mark.asyncio
async def test_replay_requires_service_bearer(client: AsyncClient) -> None:
    response = await client.post(f"/api/v1/ingest/call-events/{uuid4()}/replay")

    assert response.status_code == 401


@pytest.mark.asyncio
async def test_replay_empty_history_is_a_conflict(client: AsyncClient) -> None:
    response = await client.post(
        f"/api/v1/ingest/call-events/{uuid4()}/replay",
        headers={"Authorization": f"Bearer {SERVICE_TOKEN}"},
    )
    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "call_engine_replay_conflict"


@pytest.mark.asyncio
async def test_replay_creates_projection_from_raw_inbox_without_existing_call(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    tenant_id, product_call_id, engine_call_id = (str(uuid4()) for _ in range(3))
    await _create_tenant(db_session, tenant_id)
    events = [
        _event(
            tenant_id=tenant_id,
            product_call_id=product_call_id,
            engine_call_id=engine_call_id,
            provider_call_sid="CA00000000000000000000000000004001",
            sequence=sequence,
            event_type=event_type,
        )
        for sequence, event_type in enumerate(
            ("call.created", "transcript.segment", "call.ended", "recording.available"), start=1
        )
    ]
    for event in events:
        await _store_raw_event(db_session, event)
    await db_session.commit()
    assert await db_session.scalar(select(func.count()).select_from(Call)) == 0

    response = await client.post(
        f"/api/v1/ingest/call-events/{engine_call_id}/replay",
        headers={"Authorization": f"Bearer {SERVICE_TOKEN}"},
    )
    assert response.status_code == 202, response.text
    assert response.json()["replayed_events"] == 4
    snapshot = await _call_snapshot(db_session, engine_call_id)
    assert snapshot == {
        "status": "completed",
        "projected_sequence": 4,
        "recording_status": "available",
        "transcript_status": "available",
        "duration_seconds": 10,
        "event_count": 4,
        "recording_count": 1,
        "transcript_count": 1,
    }
    call = (await db_session.scalars(select(Call))).one()
    assert (call.product_call_id, call.engine_call_id, call.provider_call_sid) == (
        product_call_id, engine_call_id, events[0]["provider_call_sid"]
    )
    rows = list((await db_session.scalars(select(CallEngineEventInbox))).all())
    assert len(rows) == 4
    assert all(row.projection_status == "projected" and row.call_id == call.id for row in rows)


@pytest.mark.asyncio
@pytest.mark.parametrize("identity_field", ["product_call_id", "provider_call_sid", "tenant_id"])
@pytest.mark.parametrize("existing_projection", [False, True])
async def test_replay_identity_mismatch_rolls_back_projection(
    client: AsyncClient,
    db_session: AsyncSession,
    identity_field: str,
    existing_projection: bool,
) -> None:
    tenant_id, product_call_id, engine_call_id = (str(uuid4()) for _ in range(3))
    await _create_tenant(db_session, tenant_id)
    created, transcript = [
        _event(
            tenant_id=tenant_id,
            product_call_id=product_call_id,
            engine_call_id=engine_call_id,
            provider_call_sid="CA00000000000000000000000000005001",
            sequence=sequence,
            event_type=event_type,
        )
        for sequence, event_type in enumerate(("call.created", "transcript.segment"), start=1)
    ]
    if existing_projection:
        await _ingest(client, created)
    else:
        await _store_raw_event(db_session, created)
    transcript[identity_field] = (
        "CA00000000000000000000000000005999"
        if identity_field == "provider_call_sid" else str(uuid4())
    )
    if identity_field == "tenant_id":
        await _create_tenant(db_session, transcript["tenant_id"], seed_policy=False)
    await _store_raw_event(db_session, transcript)
    await db_session.commit()

    response = await client.post(
        f"/api/v1/ingest/call-events/{engine_call_id}/replay",
        headers={"Authorization": f"Bearer {SERVICE_TOKEN}"},
    )
    assert response.status_code == 409, response.text
    assert response.json()["detail"]["code"] == "call_engine_replay_conflict"
    db_session.expire_all()
    calls = list((await db_session.scalars(select(Call))).all())
    assert len(calls) == int(existing_projection)
    if existing_projection:
        assert (calls[0].status, calls[0].projected_sequence) == ("queued", 1)
    event_ids = list((await db_session.scalars(select(CallEvent.idempotency_key))).all())
    assert event_ids == ([created["event_id"]] if existing_projection else [])
    assert await db_session.scalar(select(func.count()).select_from(CallTranscriptSegment)) == 0
    assert await db_session.scalar(select(func.count()).select_from(CallRecording)) == 0
    rows = list((await db_session.scalars(
        select(CallEngineEventInbox).order_by(CallEngineEventInbox.sequence)
    )).all())
    assert [row.projection_status for row in rows] == [
        "projected" if existing_projection else "stored", "stored"
    ]


@pytest.mark.asyncio
async def test_replay_detects_sequence_gap(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    tenant_id = str(uuid4())
    product_call_id = str(uuid4())
    engine_call_id = str(uuid4())
    await _create_tenant(db_session, tenant_id)

    await _ingest(
        client,
        _event(
            tenant_id=tenant_id,
            product_call_id=product_call_id,
            engine_call_id=engine_call_id,
            provider_call_sid="CA00000000000000000000000000001001",
            sequence=1,
            event_type="call.created",
        ),
    )
    gap_event = _event(
        tenant_id=tenant_id,
        product_call_id=product_call_id,
        engine_call_id=engine_call_id,
        provider_call_sid="CA00000000000000000000000000001001",
        sequence=3,
        event_type="call.ended",
    )
    stored = await _ingest(client, gap_event)
    assert stored["status"] == "stored"

    response = await client.post(
        f"/api/v1/ingest/call-events/{engine_call_id}/replay",
        headers={"Authorization": f"Bearer {SERVICE_TOKEN}"},
    )

    assert response.status_code == 409
    assert response.json()["detail"]["code"] == "call_engine_replay_conflict"


@pytest.mark.asyncio
async def test_replay_rebuilds_out_of_order_stream_to_canonical_projection(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    tenant_id = str(uuid4())
    await _create_tenant(db_session, tenant_id)

    ordered_product_call_id = str(uuid4())
    ordered_engine_call_id = str(uuid4())
    out_of_order_product_call_id = str(uuid4())
    out_of_order_engine_call_id = str(uuid4())
    event_types = [
        "call.created",
        "call.ringing",
        "call.ended",
        "transcript.segment",
        "recording.available",
    ]

    for sequence, event_type in enumerate(event_types, start=1):
        await _ingest(
            client,
            _event(
                tenant_id=tenant_id,
                product_call_id=ordered_product_call_id,
                engine_call_id=ordered_engine_call_id,
                provider_call_sid="CA00000000000000000000000000002001",
                sequence=sequence,
                event_type=event_type,
            ),
        )
    ordered_snapshot = await _call_snapshot(db_session, ordered_engine_call_id)

    out_of_order_sequences = [1, 5, 4, 3, 2]
    for sequence in out_of_order_sequences:
        await _ingest(
            client,
            _event(
                tenant_id=tenant_id,
                product_call_id=out_of_order_product_call_id,
                engine_call_id=out_of_order_engine_call_id,
                provider_call_sid="CA00000000000000000000000000002002",
                sequence=sequence,
                event_type=event_types[sequence - 1],
            ),
        )

    response = await client.post(
        f"/api/v1/ingest/call-events/{out_of_order_engine_call_id}/replay",
        headers={"Authorization": f"Bearer {SERVICE_TOKEN}"},
    )

    assert response.status_code == 202
    assert response.json()["status"] == "replayed"
    assert await _call_snapshot(db_session, out_of_order_engine_call_id) == ordered_snapshot


@pytest.mark.asyncio
async def test_replay_broker_outage_still_accepts_and_persists_projection(
    client: AsyncClient,
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    tenant_id = str(uuid4())
    product_call_id = str(uuid4())
    engine_call_id = str(uuid4())
    await _create_tenant(db_session, tenant_id)

    await _ingest(
        client,
        _event(
            tenant_id=tenant_id,
            product_call_id=product_call_id,
            engine_call_id=engine_call_id,
            provider_call_sid="CA00000000000000000000000000004001",
            sequence=1,
            event_type="call.created",
        ),
    )
    await _ingest(
        client,
        _event(
            tenant_id=tenant_id,
            product_call_id=product_call_id,
            engine_call_id=engine_call_id,
            provider_call_sid="CA00000000000000000000000000004001",
            sequence=3,
            event_type="call.ended",
        ),
    )
    await _ingest(
        client,
        _event(
            tenant_id=tenant_id,
            product_call_id=product_call_id,
            engine_call_id=engine_call_id,
            provider_call_sid="CA00000000000000000000000000004001",
            sequence=2,
            event_type="call.ringing",
        ),
    )
    monkeypatch.setattr(ingest_router_module, "event_broker", FailingBroker())

    with caplog.at_level(logging.WARNING):
        response = await client.post(
            f"/api/v1/ingest/call-events/{engine_call_id}/replay",
            headers={"Authorization": f"Bearer {SERVICE_TOKEN}"},
        )

    assert response.status_code == 202
    assert response.json()["status"] == "replayed"
    call = (
        await db_session.execute(select(Call).where(Call.engine_call_id == engine_call_id))
    ).scalar_one()
    assert call.projected_sequence == 3
    assert "Post-commit callback failed: RuntimeError" in caplog.text
    assert "secret-from-payload" not in caplog.text


@pytest.mark.asyncio
async def test_replay_failed_commit_does_not_publish_event(
    client: AsyncClient,
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tenant_id = str(uuid4())
    product_call_id = str(uuid4())
    engine_call_id = str(uuid4())
    await _create_tenant(db_session, tenant_id)
    await _ingest(
        client,
        _event(
            tenant_id=tenant_id,
            product_call_id=product_call_id,
            engine_call_id=engine_call_id,
            provider_call_sid="CA00000000000000000000000000005001",
            sequence=1,
            event_type="call.created",
        ),
    )
    broker = RecordingBroker()
    monkeypatch.setattr(ingest_router_module, "event_broker", broker)

    async def fail_commit() -> None:
        await db_session.rollback()
        raise RuntimeError("commit failed")

    monkeypatch.setattr(db_session, "commit", fail_commit)

    with pytest.raises(RuntimeError, match="commit failed"):
        await client.post(
            f"/api/v1/ingest/call-events/{engine_call_id}/replay",
            headers={"Authorization": f"Bearer {SERVICE_TOKEN}"},
        )

    assert broker.events == []


@pytest.mark.asyncio
async def test_replay_repairs_corrupted_engine_derived_projection_without_duplicates(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    tenant_id = str(uuid4())
    product_call_id = str(uuid4())
    engine_call_id = str(uuid4())
    await _create_tenant(db_session, tenant_id)
    event_types = [
        "call.created",
        "call.ringing",
        "call.ended",
        "transcript.segment",
        "recording.available",
    ]

    for sequence, event_type in enumerate(event_types, start=1):
        await _ingest(
            client,
            _event(
                tenant_id=tenant_id,
                product_call_id=product_call_id,
                engine_call_id=engine_call_id,
                provider_call_sid="CA00000000000000000000000000003001",
                sequence=sequence,
                event_type=event_type,
            ),
        )
    canonical_snapshot = await _call_snapshot(db_session, engine_call_id)

    call = (
        await db_session.execute(select(Call).where(Call.engine_call_id == engine_call_id))
    ).scalar_one()
    call.status = "failed"
    call.projected_sequence = 99
    call.duration_seconds = 999
    call.transcript_status = "failed"
    call.recording_status = "failed"
    event = (
        await db_session.execute(select(CallEvent).where(CallEvent.call_id == call.id).limit(1))
    ).scalar_one()
    event.event_type = "corrupted"
    recording = (
        await db_session.execute(select(CallRecording).where(CallRecording.call_id == call.id))
    ).scalar_one()
    recording.recording_url = "engine://recordings/corrupted"
    transcript = (
        await db_session.execute(
            select(CallTranscriptSegment).where(CallTranscriptSegment.call_id == call.id)
        )
    ).scalar_one()
    transcript.text = "corrupted"
    await db_session.flush()

    first_replay = await client.post(
        f"/api/v1/ingest/call-events/{engine_call_id}/replay",
        headers={"Authorization": f"Bearer {SERVICE_TOKEN}"},
    )
    second_replay = await client.post(
        f"/api/v1/ingest/call-events/{engine_call_id}/replay",
        headers={"Authorization": f"Bearer {SERVICE_TOKEN}"},
    )

    assert first_replay.status_code == 202
    assert second_replay.status_code == 202
    assert await _call_snapshot(db_session, engine_call_id) == canonical_snapshot
