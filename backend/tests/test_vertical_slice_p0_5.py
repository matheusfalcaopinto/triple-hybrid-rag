"""P0.5 fake vertical slice tests."""

import asyncio
import json
from datetime import UTC, datetime, timedelta
from uuid import UUID, uuid4

import httpx
import pytest
from fastapi import HTTPException, Response
from httpx import AsyncClient
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from control_plane.api.routers.calls import (
    _normalize_outbound_idempotency_key,
    initiate_outbound_call,
)
from control_plane.app import app
from control_plane.auth.jwt import create_access_token
from control_plane.config import settings
from control_plane.db.models.agent import Agent, AgentVersion
from control_plane.db.models.call import (
    Call,
    CallRecording,
    CallToolLog,
    CallTranscriptSegment,
    WhatsAppCallPermission,
)
from control_plane.db.models.establishment import Establishment
from control_plane.db.models.lead import Lead
from control_plane.db.models.user import EstablishmentUser, User
from control_plane.db.session import get_session_factory
from control_plane.events.broker import event_broker
from control_plane.schemas.call import OutboundCallRequest
from control_plane.services.call_engine import (
    CallCommandResult,
    CallEngineError,
    HttpCallEngineClient,
    StartOutboundCallCommand,
)
from control_plane.services.call_service import call_service

SERVICE_TOKEN = "slice-service-token"


def test_outbound_idempotency_key_accepts_public_strings() -> None:
    assert _normalize_outbound_idempotency_key(" public-request-key ", None) == "public-request-key"
    assert _normalize_outbound_idempotency_key(None, " header-request-key ") == "header-request-key"

    with pytest.raises(HTTPException) as exc_info:
        _normalize_outbound_idempotency_key("body-request-key", "header-request-key")

    assert exc_info.value.status_code == 409
    assert exc_info.value.detail["code"] == "idempotency_key_conflict"

    with pytest.raises(HTTPException) as exc_info:
        _normalize_outbound_idempotency_key("short", None)
    assert exc_info.value.status_code == 422
    assert exc_info.value.detail["code"] == "idempotency_key_invalid_length"


def _operator(user_id: str, establishment_id: str) -> User:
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
            role="operator",
        )
    ]
    return user


async def _published_agent(
    db_session: AsyncSession,
    *,
    tenant_id: str,
    agent_id: str = "agent-demo",
    version_id: str = "agent-version-demo",
    prompt: str = "Qualify the caller and confirm the appointment.",
) -> tuple[Agent, AgentVersion]:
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
        prompt=prompt,
        model_config={},
        tools_config={},
    )
    db_session.add_all([agent, version])
    await db_session.flush()
    return agent, version


class CapturingEngineClient:
    def __init__(self) -> None:
        self.commands: list[StartOutboundCallCommand] = []
        self.idempotency_keys: list[str] = []

    async def start_outbound_call(
        self,
        command: StartOutboundCallCommand,
        *,
        idempotency_key: str,
    ) -> CallCommandResult:
        self.commands.append(command)
        self.idempotency_keys.append(idempotency_key)
        return CallCommandResult(
            product_call_id=command.product_call_id,
            engine_call_id=str(uuid4()),
            provider="fake",
            provider_call_sid=None,
            direction="outbound",
            status="dialing",
            trace_id=command.trace_id,
            created_at=datetime.now(UTC),
        )

    async def fetch_recording_content(self, recording_id: str):  # pragma: no cover
        raise AssertionError("not used")


class FailsOnceEngineClient(CapturingEngineClient):
    async def start_outbound_call(
        self,
        command: StartOutboundCallCommand,
        *,
        idempotency_key: str,
    ) -> CallCommandResult:
        self.commands.append(command)
        self.idempotency_keys.append(idempotency_key)
        if len(self.commands) == 1:
            raise CallEngineError("temporary engine outage")
        return CallCommandResult(
            product_call_id=command.product_call_id,
            engine_call_id=str(uuid4()),
            provider="fake",
            provider_call_sid=None,
            direction="outbound",
            status="dialing",
            trace_id=command.trace_id,
            created_at=datetime.now(UTC),
        )


class SlowEngineClient(CapturingEngineClient):
    async def start_outbound_call(
        self,
        command: StartOutboundCallCommand,
        *,
        idempotency_key: str,
    ) -> CallCommandResult:
        await asyncio.sleep(0.05)
        return await super().start_outbound_call(command, idempotency_key=idempotency_key)


class PendingEngineClient(CapturingEngineClient):
    def __init__(self) -> None:
        super().__init__()
        self.engine_call_id = str(uuid4())

    async def start_outbound_call(
        self,
        command: StartOutboundCallCommand,
        *,
        idempotency_key: str,
    ) -> CallCommandResult:
        self.commands.append(command)
        self.idempotency_keys.append(idempotency_key)
        return CallCommandResult(
            product_call_id=command.product_call_id,
            engine_call_id=self.engine_call_id,
            provider="twilio",
            provider_call_sid=None,
            direction="outbound",
            status="created",
            trace_id=command.trace_id,
            created_at=datetime.now(UTC),
            accepted_pending=True,
        )


def _assert_valid_uuid(value: str) -> None:
    assert str(UUID(value)) == value


def _event(
    *,
    product_call_id: str,
    engine_call_id: str,
    tenant_id: str,
    event_type: str,
    sequence: int,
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
async def test_fake_outbound_slice_projects_artifacts_and_publishes_events(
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

    command_response = await initiate_outbound_call(
        OutboundCallRequest(
            to_e164="+15550000002",
            from_e164="+15550000001",
            provider="fake",
            agent_id="agent-demo",
            idempotency_key="fake-slice-public-key",
        ),
        db_session,
        _operator("user_operator", tenant_id),
        Response(),
        tenant_id,
    )
    assert command_response.product_call_id is not None
    assert command_response.engine_call_id is not None
    assert command_response.provider == "fake"
    assert command_response.provider_call_sid is None


    event_queue = await event_broker.subscribe(UUID(tenant_id), "calls")
    headers = {"Authorization": f"Bearer {SERVICE_TOKEN}"}
    base = {
        "product_call_id": command_response.product_call_id,
        "engine_call_id": command_response.engine_call_id,
        "tenant_id": tenant_id,
    }
    started_at = "2026-08-24T12:00:01Z"

    events = [
        _event(
            **base,
            event_type="call.in_progress",
            sequence=1,
            payload={
                "status": "in_progress",
                "provider_status": "answered",
                "started_at": started_at,
                "metadata": {},
            },
        ),
        _event(
            **base,
            event_type="transcript.segment",
            sequence=2,
            payload={
                "segment_id": "seg-1",
                "speaker": "customer",
                "text": "hello",
                "started_at": "2026-08-24T12:00:02Z",
                "ended_at": "2026-08-24T12:00:03Z",
                "confidence": 0.9,
                "is_final": True,
                "metadata": {},
            },
        ),
        _event(
            **base,
            event_type="tool.started",
            sequence=3,
            payload={
                "invocation_id": str(uuid4()),
                "tool_name": "crm.lookup",
                "started_at": "2026-08-24T12:00:04Z",
                "arguments": {"phone": "+15550000002"},
                "metadata": {},
            },
        ),
        _event(
            **base,
            event_type="recording.available",
            sequence=4,
            payload={
                "recording_id": "rec-1",
                "artifact_uri": "s3://recordings/fake.wav",
                "content_type": "audio/wav",
                "duration_seconds": 6,
                "size_bytes": 1024,
                "metadata": {},
            },
        ),
        _event(
            **base,
            event_type="call.ended",
            sequence=5,
            payload={
                "status": "completed",
                "provider_status": "completed",
                "ended_at": "2026-08-24T12:00:06Z",
                "duration_seconds": 6,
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
        await db_session.execute(select(Call).where(Call.id == command_response.call_id))
    ).scalar_one()
    assert call.product_call_id == command_response.product_call_id
    assert call.engine_call_id == command_response.engine_call_id
    assert call.status == "completed"
    assert call.duration_seconds == 6

    transcript = (
        await db_session.execute(
            select(CallTranscriptSegment).where(CallTranscriptSegment.call_id == call.id)
        )
    ).scalar_one()
    recording = (
        await db_session.execute(select(CallRecording).where(CallRecording.call_id == call.id))
    ).scalar_one()
    tool_log = (
        await db_session.execute(select(CallToolLog).where(CallToolLog.call_id == call.id))
    ).scalar_one()

    assert transcript.text == "hello"
    assert recording.recording_url == "s3://recordings/fake.wav"
    assert tool_log.tool_name == "crm.lookup"

    published = []
    while not event_queue.empty():
        published.append(event_queue.get_nowait())
    assert [event["type"] for event in published] == [event["event_type"] for event in events]

    await event_broker.unsubscribe(UUID(tenant_id), "calls", event_queue)


@pytest.mark.asyncio
async def test_outbound_requires_published_agent_version_and_sends_prompt(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tenant_id = str(uuid4())
    prompt = "Use the selected published prompt for this outbound call."
    db_session.add(Establishment(id=tenant_id, name="Slice Tenant"))
    await _published_agent(db_session, tenant_id=tenant_id, prompt=prompt)
    lead = Lead(
        id="lead-demo",
        establishment_id=tenant_id,
        phone_e164="+15550000002",
        name="Lead Demo",
        status="new",
        source="manual",
        notes="Use a concise opening.",
        custom_fields={"secret": "do-not-send"},
    )
    db_session.add(lead)
    await db_session.flush()

    engine = CapturingEngineClient()
    monkeypatch.setattr("control_plane.api.routers.calls.get_call_engine_client", lambda: engine)

    response = await initiate_outbound_call(
        OutboundCallRequest(
            to_e164="+15550000002",
            from_e164="+15550000001",
            provider="fake",
            agent_id="agent-demo",
            lead_id="lead-demo",
            idempotency_key="lead-context-public-key",
        ),
        db_session,
        _operator("user_operator", tenant_id),
        Response(),
        tenant_id,
    )

    assert response.agent_version_id == "agent-version-demo"
    assert len(engine.commands) == 1
    command = engine.commands[0]
    assert command.agent_id == "agent-demo"
    assert command.agent_version_id == "agent-version-demo"
    assert command.objective == prompt
    assert command.context is not None
    assert "Lead Demo" in command.context
    assert "Use a concise opening." in command.context
    assert command.metadata is not None
    assert command.metadata["lead_context"] == {
        "lead_id": "lead-demo",
        "status": "new",
        "name": "Lead Demo",
        "source": "manual",
        "notes": "Use a concise opening.",
    }
    _assert_valid_uuid(engine.idempotency_keys[0])
    assert engine.idempotency_keys[0] != "lead-context-public-key"
    assert engine.idempotency_keys[0] != response.product_call_id


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "channel", "idempotency_key"),
    [
        ("fake", "pstn", "manual-fake-pstn-key"),
        ("meta", "whatsapp", "manual-meta-whatsapp-key"),
    ],
)
async def test_manual_outbound_forwards_provider_channel_in_serialized_http_command(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    channel: str,
    idempotency_key: str,
) -> None:
    tenant_id = str(uuid4())
    db_session.add(Establishment(id=tenant_id, name="HTTP Command Tenant"))
    await _published_agent(db_session, tenant_id=tenant_id)
    if channel == "whatsapp":
        db_session.add(
            WhatsAppCallPermission(
                id=f"wap_{idempotency_key}",
                establishment_id=tenant_id,
                phone_e164="+15550000002",
                status="granted",
                provider=provider,
                source="provider_callback",
                requested_at=datetime.now(UTC),
                granted_at=datetime.now(UTC),
                expires_at=datetime.now(UTC) + timedelta(days=1),
            )
        )
    await db_session.flush()
    serialized_payloads: list[dict[str, object]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode())
        serialized_payloads.append(payload)
        metadata = payload["metadata"]
        assert isinstance(metadata, dict)
        return httpx.Response(
            200,
            json={
                "schema_version": 1,
                "product_call_id": payload["product_call_id"],
                "engine_call_id": str(uuid4()),
                "provider": metadata["provider"],
                "provider_call_sid": None,
                "direction": "outbound",
                "status": "dialing",
                "trace_id": payload["trace_id"],
                "created_at": datetime.now(UTC).isoformat(),
            },
        )

    engine = HttpCallEngineClient(
        "https://engine.test",
        "service-token",
        transport=httpx.MockTransport(handler),
    )
    monkeypatch.setattr("control_plane.api.routers.calls.get_call_engine_client", lambda: engine)

    response = await initiate_outbound_call(
        OutboundCallRequest(
            to_e164="+15550000002",
            from_e164="+15550000001",
            provider=provider,
            channel=channel,
            agent_id="agent-demo",
            idempotency_key=idempotency_key,
        ),
        db_session,
        _operator("user_operator", tenant_id),
        Response(),
        tenant_id,
    )

    assert response.provider == provider
    assert response.channel == channel
    assert len(serialized_payloads) == 1
    metadata = serialized_payloads[0]["metadata"]
    assert isinstance(metadata, dict)
    assert metadata["provider"] == provider
    assert metadata["channel"] == channel


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("response_status", "engine_status"),
    [
        (200, "dialing"),
        (202, "created"),
    ],
)
async def test_manual_outbound_rejects_http_provider_mismatch_before_mapping(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
    response_status: int,
    engine_status: str,
) -> None:
    tenant_id = str(uuid4())
    db_session.add(Establishment(id=tenant_id, name="Provider Mismatch Tenant"))
    await _published_agent(db_session, tenant_id=tenant_id)
    await db_session.flush()
    serialized_payloads: list[dict[str, object]] = []
    idempotency_key = f"provider-mismatch-{response_status}"

    def handler(request: httpx.Request) -> httpx.Response:
        payload = json.loads(request.content.decode())
        serialized_payloads.append(payload)
        return httpx.Response(
            response_status,
            json={
                "schema_version": 1,
                "product_call_id": payload["product_call_id"],
                "engine_call_id": str(uuid4()),
                "provider": "fake",
                "provider_call_sid": None,
                "direction": "outbound",
                "status": engine_status,
                "trace_id": payload["trace_id"],
                "created_at": datetime.now(UTC).isoformat(),
            },
        )

    engine = HttpCallEngineClient(
        "https://engine.test",
        "service-token",
        transport=httpx.MockTransport(handler),
    )
    monkeypatch.setattr("control_plane.api.routers.calls.get_call_engine_client", lambda: engine)

    with pytest.raises(HTTPException) as exc_info:
        await initiate_outbound_call(
            OutboundCallRequest(
                to_e164="+15550000002",
                from_e164="+15550000001",
                provider="twilio",
                channel="pstn",
                agent_id="agent-demo",
                idempotency_key=idempotency_key,
            ),
            db_session,
            _operator("user_operator", tenant_id),
            Response(),
            tenant_id,
        )

    call = (
        await db_session.execute(select(Call).where(Call.outbound_idempotency_key == idempotency_key))
    ).scalar_one()

    assert exc_info.value.status_code == 503
    assert exc_info.value.detail["code"] == "manual_provider_mismatch"
    assert len(serialized_payloads) == 1
    assert call.provider == "twilio"
    assert call.outbound_dispatch_status == "dispatch_failed"
    assert call.outbound_dispatch_error == "manual_provider_mismatch"


@pytest.mark.asyncio
async def test_outbound_replays_same_idempotency_key_without_dispatching_again(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tenant_id = str(uuid4())
    db_session.add(Establishment(id=tenant_id, name="Slice Tenant"))
    await _published_agent(db_session, tenant_id=tenant_id)
    await db_session.flush()

    engine = CapturingEngineClient()
    monkeypatch.setattr("control_plane.api.routers.calls.get_call_engine_client", lambda: engine)
    request = OutboundCallRequest(
        to_e164="+15550000002",
        from_e164="+15550000001",
        provider="fake",
        agent_id="agent-demo",
        idempotency_key="same-request-idempotency",
    )

    first = await initiate_outbound_call(
        request,
        db_session,
        _operator("user_operator", tenant_id),
        Response(),
        tenant_id,
    )
    second = await initiate_outbound_call(
        request,
        db_session,
        _operator("user_operator", tenant_id),
        Response(),
        tenant_id,
    )
    call_count = await db_session.scalar(select(func.count()).select_from(Call))
    call = (
        await db_session.execute(
            select(Call).where(Call.outbound_idempotency_key == "same-request-idempotency")
        )
    ).scalar_one()

    assert first.call_id == second.call_id
    assert first.product_call_id == second.product_call_id
    assert first.engine_call_id == second.engine_call_id
    assert second.outbound_dispatch_status == "dispatched"
    assert call.outbound_idempotency_key == "same-request-idempotency"
    assert len(engine.commands) == 1
    _assert_valid_uuid(engine.idempotency_keys[0])
    assert engine.idempotency_keys[0] != "same-request-idempotency"
    assert engine.idempotency_keys[0] != first.product_call_id
    assert call_count == 1


@pytest.mark.asyncio
async def test_outbound_rejects_different_request_for_same_idempotency_key(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tenant_id = str(uuid4())
    db_session.add(Establishment(id=tenant_id, name="Slice Tenant"))
    await _published_agent(db_session, tenant_id=tenant_id)
    await db_session.flush()

    engine = CapturingEngineClient()
    monkeypatch.setattr("control_plane.api.routers.calls.get_call_engine_client", lambda: engine)

    await initiate_outbound_call(
        OutboundCallRequest(
            to_e164="+15550000002",
            from_e164="+15550000001",
            provider="fake",
            agent_id="agent-demo",
            idempotency_key="conflicting-idempotency",
        ),
        db_session,
        _operator("user_operator", tenant_id),
        Response(),
        tenant_id,
    )
    with pytest.raises(HTTPException) as exc_info:
        await initiate_outbound_call(
            OutboundCallRequest(
                to_e164="+15550000003",
                from_e164="+15550000001",
                provider="fake",
                agent_id="agent-demo",
                idempotency_key="conflicting-idempotency",
            ),
            db_session,
            _operator("user_operator", tenant_id),
            Response(),
            tenant_id,
        )

    assert getattr(exc_info.value, "status_code", None) == 409
    assert len(engine.commands) == 1


@pytest.mark.asyncio
async def test_outbound_retry_after_503_uses_same_reservation_and_idempotency_key(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tenant_id = str(uuid4())
    db_session.add(Establishment(id=tenant_id, name="Slice Tenant"))
    await _published_agent(db_session, tenant_id=tenant_id)
    await db_session.flush()

    engine = FailsOnceEngineClient()
    monkeypatch.setattr("control_plane.api.routers.calls.get_call_engine_client", lambda: engine)
    request = OutboundCallRequest(
        to_e164="+15550000002",
        from_e164="+15550000001",
        provider="fake",
        agent_id="agent-demo",
        idempotency_key="retry-after-503-idempotency",
    )

    with pytest.raises(HTTPException) as exc_info:
        await initiate_outbound_call(
            request,
            db_session,
            _operator("user_operator", tenant_id),
            Response(),
            tenant_id,
        )
    failed_call = (
        await db_session.execute(
            select(Call).where(Call.outbound_idempotency_key == "retry-after-503-idempotency")
        )
    ).scalar_one()
    assert failed_call.outbound_dispatch_status == "dispatch_failed"

    retry = await initiate_outbound_call(
        request,
        db_session,
        _operator("user_operator", tenant_id),
        Response(),
        tenant_id,
    )
    call_count = await db_session.scalar(select(func.count()).select_from(Call))

    assert getattr(exc_info.value, "status_code", None) == 503
    assert retry.call_id == failed_call.id
    assert retry.product_call_id == failed_call.product_call_id
    assert retry.outbound_dispatch_status == "dispatched"
    assert len(engine.commands) == 2
    assert {command.product_call_id for command in engine.commands} == {failed_call.product_call_id}
    assert len(set(engine.idempotency_keys)) == 1
    _assert_valid_uuid(engine.idempotency_keys[0])
    assert engine.idempotency_keys[0] != "retry-after-503-idempotency"
    assert engine.idempotency_keys[0] != failed_call.product_call_id
    assert call_count == 1


@pytest.mark.asyncio
async def test_outbound_pending_engine_response_remains_dispatching(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tenant_id = str(uuid4())
    db_session.add(Establishment(id=tenant_id, name="Slice Tenant"))
    await _published_agent(db_session, tenant_id=tenant_id)
    await db_session.flush()

    engine = PendingEngineClient()
    monkeypatch.setattr("control_plane.api.routers.calls.get_call_engine_client", lambda: engine)
    request = OutboundCallRequest(
        to_e164="+15550000002",
        from_e164="+15550000001",
        agent_id="agent-demo",
        idempotency_key="pending-provider-placement",
    )
    first_http_response = Response()

    first = await initiate_outbound_call(
        request,
        db_session,
        _operator("user_operator", tenant_id),
        first_http_response,
        tenant_id,
    )
    replay_http_response = Response()
    replay = await initiate_outbound_call(
        request,
        db_session,
        _operator("user_operator", tenant_id),
        replay_http_response,
        tenant_id,
    )

    assert first_http_response.status_code == 202
    assert replay_http_response.status_code == 202
    assert first.call_id == replay.call_id
    assert first.engine_call_id == engine.engine_call_id
    assert first.outbound_dispatch_status == "dispatching"
    assert first.provider_call_sid is None
    assert len(engine.commands) == 1


@pytest.mark.asyncio
async def test_pending_response_cannot_downgrade_projected_dispatch(
    db_session: AsyncSession,
) -> None:
    tenant_id = str(uuid4())
    engine_call_id = str(uuid4())
    dispatched_at = datetime.now(UTC)
    db_session.add(Establishment(id=tenant_id, name="Slice Tenant"))
    call = Call(
        id=str(uuid4()),
        establishment_id=tenant_id,
        product_call_id=str(uuid4()),
        engine_call_id=engine_call_id,
        provider="twilio",
        provider_call_sid="CA00000000000000000000000000000001",
        outbound_idempotency_key="event-won-before-pending-response",
        outbound_request_fingerprint="b" * 64,
        outbound_dispatch_status="dispatched",
        outbound_dispatched_at=dispatched_at,
        direction="outbound",
        from_e164="+15550000001",
        to_e164="+15550000002",
        status="queued",
    )
    db_session.add(call)
    await db_session.commit()
    await db_session.refresh(call)
    persisted_dispatched_at = call.outbound_dispatched_at

    result = await call_service.mark_outbound_dispatch_pending(
        db_session,
        call,
        engine_call_id=engine_call_id,
        provider="twilio",
        engine_status="created",
    )
    await db_session.commit()

    assert result.outbound_dispatch_status == "dispatched"
    assert result.provider_call_sid == "CA00000000000000000000000000000001"
    assert result.outbound_dispatched_at == persisted_dispatched_at


@pytest.mark.asyncio
async def test_concurrent_outbound_same_idempotency_key_shares_reservation(
    test_engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tenant_id = str(uuid4())
    session_factory = async_sessionmaker(
        test_engine,
        class_=AsyncSession,
        expire_on_commit=False,
    )
    async with session_factory() as setup_session:
        setup_session.add(Establishment(id=tenant_id, name="Slice Tenant"))
        await _published_agent(setup_session, tenant_id=tenant_id)
        await setup_session.commit()

    engine = SlowEngineClient()
    monkeypatch.setattr("control_plane.api.routers.calls.get_call_engine_client", lambda: engine)
    request = OutboundCallRequest(
        to_e164="+15550000002",
        from_e164="+15550000001",
        provider="fake",
        agent_id="agent-demo",
        idempotency_key="concurrent-idempotency",
    )

    async def start_call() -> str:
        async with session_factory() as session:
            result = await initiate_outbound_call(
                request,
                session,
                _operator(str(uuid4()), tenant_id),
                Response(),
                tenant_id,
            )
            return result.call_id

    first_id, second_id = await asyncio.gather(start_call(), start_call())
    async with session_factory() as verify_session:
        call_count = await verify_session.scalar(select(func.count()).select_from(Call))
        call = (
            await verify_session.execute(
                select(Call).where(Call.outbound_idempotency_key == "concurrent-idempotency")
            )
        ).scalar_one()

    assert first_id == second_id
    assert call_count == 1
    assert call.outbound_dispatch_status == "dispatched"
    assert call.outbound_idempotency_key == "concurrent-idempotency"
    assert len(engine.commands) == 1
    _assert_valid_uuid(engine.idempotency_keys[0])
    assert engine.idempotency_keys[0] != "concurrent-idempotency"
    assert engine.idempotency_keys[0] != call.product_call_id


@pytest.mark.asyncio
async def test_concurrent_authenticated_outbound_releases_validation_read_transaction(
    test_engine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real auth reads must not keep the duplicate request's SQLite lock alive."""
    tenant_id, user_id = str(uuid4()), str(uuid4())
    sessions = get_session_factory()
    async with sessions() as setup:
        setup.add(Establishment(id=tenant_id, name="Authenticated concurrency tenant"))
        await _published_agent(setup, tenant_id=tenant_id)
        setup.add(_operator(user_id, tenant_id))
        await setup.commit()

    engine = SlowEngineClient()
    monkeypatch.setattr("control_plane.api.routers.calls.get_call_engine_client", lambda: engine)
    token = create_access_token(data={"sub": user_id})
    payload = {
        "to_e164": "+15550000002",
        "from_e164": "+15550000001",
        "provider": "fake",
        "agent_id": "agent-demo",
        "idempotency_key": "authenticated-concurrent-idempotency",
    }
    async with AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://test",
    ) as http:
        responses = await asyncio.gather(*(
            http.post(
                "/api/v1/calls/outbound",
                params={"establishment_id": tenant_id},
                json=payload,
                headers={"Authorization": f"Bearer {token}"},
            )
            for _ in range(2)
        ))

    assert all(response.status_code in {200, 201, 202} for response in responses), [
        response.text for response in responses
    ]
    assert len({response.json()["call_id"] for response in responses}) == 1
    async with sessions() as observer:
        calls = (await observer.scalars(select(Call))).all()
        assert len(calls) == 1
        assert calls[0].outbound_dispatch_status == "dispatched"
    assert len(engine.commands) == 1


@pytest.mark.asyncio
async def test_outbound_rejects_cross_tenant_agent_version_and_lead(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tenant_id = str(uuid4())
    other_tenant_id = str(uuid4())
    db_session.add_all(
        [
            Establishment(id=tenant_id, name="Slice Tenant"),
            Establishment(id=other_tenant_id, name="Other Tenant"),
        ]
    )
    await _published_agent(db_session, tenant_id=tenant_id)
    await _published_agent(
        db_session,
        tenant_id=other_tenant_id,
        agent_id="other-agent",
        version_id="other-version",
    )
    db_session.add(
        Lead(
            id="other-lead",
            establishment_id=other_tenant_id,
            phone_e164="+15550000003",
            status="new",
        )
    )
    db_session.add(
        Lead(
            id="wrong-phone-lead",
            establishment_id=tenant_id,
            phone_e164="+15550000009",
            status="new",
            name="Wrong Contact",
        )
    )
    await db_session.flush()

    engine = CapturingEngineClient()
    monkeypatch.setattr("control_plane.api.routers.calls.get_call_engine_client", lambda: engine)

    with pytest.raises(HTTPException) as agent_exc:
        await initiate_outbound_call(
            OutboundCallRequest(
                to_e164="+15550000002",
                agent_id="other-agent",
                idempotency_key="99999999-9999-4999-8999-999999999991",
            ),
            db_session,
            _operator("user_operator", tenant_id),
            Response(),
            tenant_id,
        )
    assert getattr(agent_exc.value, "status_code", None) == 404

    with pytest.raises(HTTPException) as version_exc:
        await initiate_outbound_call(
            OutboundCallRequest(
                to_e164="+15550000002",
                agent_id="agent-demo",
                agent_version_id="other-version",
                idempotency_key="99999999-9999-4999-8999-999999999992",
            ),
            db_session,
            _operator("user_operator", tenant_id),
            Response(),
            tenant_id,
        )
    assert getattr(version_exc.value, "status_code", None) == 404

    with pytest.raises(HTTPException) as lead_exc:
        await initiate_outbound_call(
            OutboundCallRequest(
                to_e164="+15550000002",
                agent_id="agent-demo",
                lead_id="other-lead",
                idempotency_key="99999999-9999-4999-8999-999999999993",
            ),
            db_session,
            _operator("user_operator", tenant_id),
            Response(),
            tenant_id,
        )
    assert getattr(lead_exc.value, "status_code", None) == 404

    with pytest.raises(HTTPException) as phone_exc:
        await initiate_outbound_call(
            OutboundCallRequest(
                to_e164="+15550000002",
                agent_id="agent-demo",
                lead_id="wrong-phone-lead",
                idempotency_key="99999999-9999-4999-8999-999999999994",
            ),
            db_session,
            _operator("user_operator", tenant_id),
            Response(),
            tenant_id,
        )
    assert getattr(phone_exc.value, "status_code", None) == 409
    assert engine.commands == []
