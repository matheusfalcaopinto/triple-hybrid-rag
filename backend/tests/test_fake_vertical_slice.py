"""P0.5 fake product-to-engine-to-product vertical slice."""

from uuid import uuid4

import pytest
from fastapi import Response
from httpx import AsyncClient
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from control_plane.api.routers.calls import (
    get_call,
    get_call_recording,
    get_call_tool_log,
    get_call_transcript,
    initiate_outbound_call,
)
from control_plane.config import settings
from control_plane.db.models.agent import Agent, AgentVersion
from control_plane.db.models.call import Call
from control_plane.db.models.establishment import Establishment
from control_plane.db.models.user import EstablishmentUser, User
from control_plane.events.broker import event_broker
from control_plane.schemas.call import OutboundCallRequest

SERVICE_TOKEN = "slice-service-token"


def _user(user_id: str, establishment_id: str, role: str) -> User:
    user = User(
        id=user_id,
        email=f"{user_id}@example.com",
        hashed_password="hash",
        display_name=user_id,
        is_active=True,
        is_superuser=False,
    )
    user.memberships = [
        EstablishmentUser(
            id=f"member_{user_id}",
            user_id=user_id,
            establishment_id=establishment_id,
            role=role,
        )
    ]
    return user


async def _published_agent(
    db_session: AsyncSession,
    *,
    tenant_id: str,
    agent_id: str = "agent-demo",
    version_id: str = "agent-version-demo",
) -> None:
    agent = Agent(
        id=agent_id,
        establishment_id=tenant_id,
        name="Demo Agent",
        is_active=True,
        active_version_id=version_id,
    )
    version = AgentVersion(
        id=version_id,
        agent_id=agent_id,
        name="published",
        status="published",
        prompt="Qualify the caller and confirm the appointment.",
        model_config={},
        tools_config={},
    )
    db_session.add_all([agent, version])
    await db_session.flush()


def _event(
    *,
    event_type: str,
    sequence: int,
    product_call_id: str,
    engine_call_id: str,
    tenant_id: str,
    payload: dict,
) -> dict:
    return {
        "event_id": str(uuid4()),
        "schema_version": 1,
        "event_type": event_type,
        "occurred_at": f"2026-08-24T12:00:{sequence:02d}Z",
        "sequence": sequence,
        "product_call_id": product_call_id,
        "engine_call_id": engine_call_id,
        "provider": "fake",
        "provider_call_sid": None,
        "tenant_id": tenant_id,
        "trace_id": "trace-fake-slice",
        "payload": payload,
    }


@pytest.mark.asyncio
async def test_fake_outbound_slice_projects_artifacts_and_notifies_broker(
    client: AsyncClient,
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tenant_id = str(uuid4())
    db_session.add(Establishment(id=tenant_id, name="Slice Tenant"))
    await _published_agent(db_session, tenant_id=tenant_id)
    await db_session.flush()
    monkeypatch.setattr(settings, "call_engine_mode", "fake")
    monkeypatch.setattr(settings, "call_engine_service_bearer_token", SERVICE_TOKEN)

    broker_queue = await event_broker.subscribe(tenant_id, "calls")

    outbound = await initiate_outbound_call(
        OutboundCallRequest(
            provider="fake",
            to_e164="+15550000002",
            from_e164="+15550000001",
            agent_id="agent-demo",
            agent_version_id="agent-version-demo",
            idempotency_key="fake-vertical-public-key",
        ),
        db_session,
        _user("operator", tenant_id, "operator"),
        Response(),
        tenant_id,
    )

    assert outbound.product_call_id is not None
    assert outbound.engine_call_id is not None
    assert outbound.provider == "fake"
    assert outbound.provider_call_sid is None

    headers = {"Authorization": f"Bearer {SERVICE_TOKEN}"}
    events = [
        _event(
            event_type="call.created",
            sequence=1,
            product_call_id=outbound.product_call_id,
            engine_call_id=outbound.engine_call_id,
            tenant_id=tenant_id,
            payload={
                "direction": "outbound",
                "status": "dialing",
                "provider_status": "fake-created",
                "from_e164": "+15550000001",
                "to_e164": "+15550000002",
                "agent_id": "agent-demo",
                "agent_version_id": "agent-version-demo",
                "runtime_id": None,
                "metadata": {},
            },
        ),
        _event(
            event_type="call.ringing",
            sequence=2,
            product_call_id=outbound.product_call_id,
            engine_call_id=outbound.engine_call_id,
            tenant_id=tenant_id,
            payload={
                "status": "ringing",
                "provider_status": "fake-ringing",
                "ringing_at": "2026-08-24T12:00:02Z",
                "metadata": {},
            },
        ),
        _event(
            event_type="call.in_progress",
            sequence=3,
            product_call_id=outbound.product_call_id,
            engine_call_id=outbound.engine_call_id,
            tenant_id=tenant_id,
            payload={
                "status": "in_progress",
                "provider_status": "fake-in-progress",
                "started_at": "2026-08-24T12:00:03Z",
                "metadata": {},
            },
        ),
        _event(
            event_type="transcript.segment",
            sequence=4,
            product_call_id=outbound.product_call_id,
            engine_call_id=outbound.engine_call_id,
            tenant_id=tenant_id,
            payload={
                "segment_id": "seg-1",
                "speaker": "customer",
                "text": "hello",
                "started_at": "2026-08-24T12:00:04Z",
                "ended_at": "2026-08-24T12:00:05Z",
                "confidence": 0.98,
                "is_final": True,
                "metadata": {},
            },
        ),
        _event(
            event_type="tool.started",
            sequence=5,
            product_call_id=outbound.product_call_id,
            engine_call_id=outbound.engine_call_id,
            tenant_id=tenant_id,
            payload={
                "invocation_id": "33333333-3333-4333-8333-333333333333",
                "tool_name": "crm.lookup",
                "started_at": "2026-08-24T12:00:05Z",
                "arguments": {"phone": "+15550000002"},
                "metadata": {},
            },
        ),
        _event(
            event_type="tool.completed",
            sequence=6,
            product_call_id=outbound.product_call_id,
            engine_call_id=outbound.engine_call_id,
            tenant_id=tenant_id,
            payload={
                "invocation_id": "33333333-3333-4333-8333-333333333333",
                "tool_name": "crm.lookup",
                "status": "succeeded",
                "completed_at": "2026-08-24T12:00:06Z",
                "duration_ms": 120,
                "result": {"customer_id": "cust-1"},
                "error": None,
                "metadata": {},
            },
        ),
        _event(
            event_type="recording.available",
            sequence=7,
            product_call_id=outbound.product_call_id,
            engine_call_id=outbound.engine_call_id,
            tenant_id=tenant_id,
            payload={
                "recording_id": "rec-1",
                "provider_recording_sid": None,
                "artifact_uri": "s3://recordings/fake.wav",
                "source_url": None,
                "content_type": "audio/wav",
                "duration_seconds": 9,
                "size_bytes": 1024,
                "retention_until": None,
                "metadata": {},
            },
        ),
        _event(
            event_type="call.ended",
            sequence=8,
            product_call_id=outbound.product_call_id,
            engine_call_id=outbound.engine_call_id,
            tenant_id=tenant_id,
            payload={
                "status": "completed",
                "provider_status": "completed",
                "ended_at": "2026-08-24T12:00:08Z",
                "duration_seconds": 8,
                "hangup_by": "customer",
                "outcome_classification": "answered",
                "metadata": {},
            },
        ),
    ]

    for event in events:
        response = await client.post("/api/v1/ingest/call-events", json=event, headers=headers)
        assert response.status_code == 202

    call = (
        await db_session.execute(
            select(Call).where(Call.product_call_id == outbound.product_call_id)
        )
    ).scalar_one()
    viewer = _user("viewer", tenant_id, "viewer")

    detail = await get_call(call.id, db_session, viewer)
    transcript = await get_call_transcript(call.id, db_session, viewer)
    recording = await get_call_recording(call.id, db_session, viewer)
    tool_log = await get_call_tool_log(call.id, db_session, viewer)

    assert detail.status == "completed"
    assert detail.engine_call_id == outbound.engine_call_id
    assert detail.product_call_id == outbound.product_call_id
    assert detail.duration_seconds == 8
    assert detail.artifacts.transcript == "available"
    assert detail.artifacts.recording == "available"
    assert detail.artifacts.post_call == "pending"
    assert transcript.items[0].text == "hello"
    assert transcript.is_complete is True
    assert recording["status"] == "available"
    assert recording["recording_url"] == f"/api/v1/calls/{call.id}/recording/content"
    assert "s3://" not in str(recording)
    assert tool_log["items"][0]["tool_name"] == "crm.lookup"
    assert call.projected_sequence == 8

    delivered = [broker_queue.get_nowait()["type"] for _ in events]
    assert delivered == [event["event_type"] for event in events]

    await event_broker.unsubscribe(tenant_id, "calls", broker_queue)
