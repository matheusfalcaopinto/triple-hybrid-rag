"""P0.4 call-engine adapter and inbox tests."""

from copy import deepcopy

import pytest
from httpx import AsyncClient
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from control_plane.config import settings
from control_plane.db.models.call import Call, CallEngineEventInbox, CallEvent
from control_plane.services.call_engine import FakeCallEngineClient, StartOutboundCallCommand
from tests.test_call_policy_ownership import seed_default_call_policy_graph


def _event(event_type: str, *, event_id: str, sequence: int, payload: dict) -> dict:
    return {
        "event_id": event_id,
        "schema_version": 1,
        "event_type": event_type,
        "occurred_at": f"2026-08-24T12:00:{sequence:02d}Z",
        "sequence": sequence,
        "product_call_id": "11111111-1111-4111-8111-111111111111",
        "engine_call_id": "22222222-2222-4222-8222-222222222222",
        "provider": "twilio",
        "provider_call_sid": "CA00000000000000000000000000000001",
        "tenant_id": "tenant-demo",
        "trace_id": "trace-contract-v1",
        "payload": payload,
    }


def _call_created_event() -> dict:
    return _event(
        "call.created",
        event_id="00000000-0000-4000-8000-000000000101",
        sequence=1,
        payload={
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
    )


async def _seed_contract_graph(db_session: AsyncSession) -> None:
    await seed_default_call_policy_graph(
        db_session,
        tenant_id="tenant-demo",
        tenant_name="P0.4 tenant",
    )


def _call_ended_event() -> dict:
    return _event(
        "call.ended",
        event_id="00000000-0000-4000-8000-000000000105",
        sequence=3,
        payload={
            "status": "completed",
            "provider_status": "completed",
            "ended_at": "2026-08-24T12:00:03Z",
            "duration_seconds": 42,
            "hangup_by": "customer",
            "outcome_classification": "answered",
            "metadata": {},
        },
    )


def _call_ringing_event() -> dict:
    return _event(
        "call.ringing",
        event_id="00000000-0000-4000-8000-000000000102",
        sequence=2,
        payload={
            "status": "ringing",
            "provider_status": "ringing",
            "ringing_at": "2026-08-24T12:00:02Z",
            "metadata": {},
        },
    )


@pytest.mark.asyncio
async def test_fake_engine_is_deterministic_for_idempotency_key() -> None:
    client = FakeCallEngineClient()
    command = StartOutboundCallCommand(
        product_call_id="11111111-1111-4111-8111-111111111111",
        tenant_id="tenant-demo",
        agent_id="agent-demo",
        to_number="+15550000002",
        from_number="+15550000001",
        trace_id="trace-demo",
    )

    first = await client.start_outbound_call(
        command,
        idempotency_key="00000000-0000-4000-8000-000000000001",
    )
    second = await client.start_outbound_call(
        command,
        idempotency_key="00000000-0000-4000-8000-000000000001",
    )

    assert first.engine_call_id == second.engine_call_id
    assert first.provider == "fake"
    assert first.provider_call_sid is None


@pytest.mark.asyncio
async def test_call_engine_ingest_requires_service_bearer(
    client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "runtime_service_bearer_token", "ingest-secret")
    monkeypatch.setattr(settings, "call_engine_service_bearer_token", "ingest-secret")

    response = await client.post("/api/v1/ingest/call-events", json=_call_created_event())

    assert response.status_code == 401


@pytest.mark.asyncio
async def test_call_engine_ingest_rejects_runtime_service_credential(
    client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "runtime_service_bearer_token", "runtime-secret")
    monkeypatch.setattr(settings, "call_engine_service_bearer_token", "engine-secret")

    response = await client.post(
        "/api/v1/ingest/call-events",
        json=_call_created_event(),
        headers={"Authorization": "Bearer runtime-secret"},
    )

    assert response.status_code == 401


@pytest.mark.asyncio
async def test_call_engine_ingest_is_idempotent_by_event_id(
    client: AsyncClient,
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "runtime_service_bearer_token", "ingest-secret")
    monkeypatch.setattr(settings, "call_engine_service_bearer_token", "ingest-secret")
    await _seed_contract_graph(db_session)
    headers = {"Authorization": "Bearer ingest-secret"}
    event = _call_created_event()

    first = await client.post("/api/v1/ingest/call-events", json=event, headers=headers)
    second = await client.post("/api/v1/ingest/call-events", json=event, headers=headers)

    assert first.status_code == 202
    assert first.json()["status"] == "accepted"
    assert second.status_code == 202
    assert second.json()["status"] == "duplicate"

    inbox_count = await db_session.scalar(select(func.count()).select_from(CallEngineEventInbox))
    call_count = await db_session.scalar(select(func.count()).select_from(Call))

    assert inbox_count == 1
    assert call_count == 1


@pytest.mark.asyncio
async def test_out_of_order_event_does_not_regress_terminal_projection(
    client: AsyncClient,
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "runtime_service_bearer_token", "ingest-secret")
    monkeypatch.setattr(settings, "call_engine_service_bearer_token", "ingest-secret")
    await _seed_contract_graph(db_session)
    headers = {"Authorization": "Bearer ingest-secret"}

    for event in [_call_created_event(), _call_ended_event(), _call_ringing_event()]:
        response = await client.post(
            "/api/v1/ingest/call-events",
            json=deepcopy(event),
            headers=headers,
        )
        assert response.status_code == 202

    call = await db_session.scalar(
        select(Call).where(Call.engine_call_id == _call_created_event()["engine_call_id"])
    )
    inbox_count = await db_session.scalar(select(func.count()).select_from(CallEngineEventInbox))

    assert call is not None
    assert call.status == "completed"
    assert call.projected_sequence == 3
    assert inbox_count == 3


@pytest.mark.asyncio
async def test_runtime_error_keeps_canonical_event_type_without_duplicate(
    client: AsyncClient,
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "runtime_service_bearer_token", "ingest-secret")
    monkeypatch.setattr(settings, "call_engine_service_bearer_token", "ingest-secret")
    await _seed_contract_graph(db_session)
    headers = {"Authorization": "Bearer ingest-secret"}

    created = await client.post(
        "/api/v1/ingest/call-events",
        json=_call_created_event(),
        headers=headers,
    )
    runtime_error = _event(
        "runtime.error",
        event_id="00000000-0000-4000-8000-000000000103",
        sequence=2,
        payload={
            "component": "recording",
            "severity": "error",
            "code": "recording.failed",
            "message": "provider recording failed",
            "fatal": False,
            "metadata": {},
        },
    )
    failed = await client.post(
        "/api/v1/ingest/call-events",
        json=runtime_error,
        headers=headers,
    )

    assert created.status_code == 202
    assert failed.status_code == 202

    events = list(
        (
            await db_session.execute(
                select(CallEvent).order_by(CallEvent.occurred_at, CallEvent.id)
            )
        ).scalars()
    )
    call = await db_session.scalar(
        select(Call).where(Call.engine_call_id == runtime_error["engine_call_id"])
    )

    assert [event.event_type for event in events] == ["call.created", "runtime.error"]
    assert call is not None
    assert call.recording_status == "failed"
