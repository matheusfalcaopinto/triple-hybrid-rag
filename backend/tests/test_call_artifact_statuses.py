"""P1.2 artifact state contract tests."""

from datetime import UTC, datetime

import pytest
from fastapi import HTTPException
from httpx import MockTransport, Request, Response
from sqlalchemy.ext.asyncio import AsyncSession

import control_plane.api.routers.calls as calls_router
from control_plane.api.routers.calls import get_call, get_call_recording, get_call_recording_content
from control_plane.config import settings
from control_plane.db.models.call import Call
from control_plane.db.models.user import EstablishmentUser, User
from control_plane.services.call_engine import (
    CallEngineError,
    HttpCallEngineClient,
    RecordingContent,
)
from control_plane.services.call_service import call_service


def _user(user_id: str, establishment_id: str) -> User:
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
            role="viewer",
        )
    ]
    return user


@pytest.mark.asyncio
async def test_terminal_call_without_artifacts_reports_explicit_pending_states(
    db_session: AsyncSession,
) -> None:
    call = Call(
        id="call_artifact_pending",
        establishment_id="est_artifact",
        provider="twilio",
        provider_call_sid="CAartifactpending",
        direction="inbound",
        from_e164="+15550001001",
        to_e164="+15550001002",
        status="completed",
        ended_at=datetime.now(UTC),
        transcript_status="pending",
        recording_status="pending",
        post_call_status="pending",
    )
    db_session.add(call)
    await db_session.flush()

    viewer = _user("viewer_artifact", "est_artifact")
    detail = await get_call(call.id, db_session, viewer)
    recording = await get_call_recording(call.id, db_session, viewer)

    assert detail.artifacts.transcript == "pending"
    assert detail.artifacts.recording == "pending"
    assert detail.artifacts.post_call == "pending"
    assert recording == {
        "call_id": call.id,
        "status": "pending",
        "recording_url": None,
        "content_type": None,
        "duration_seconds": None,
    }


@pytest.mark.asyncio
async def test_artifact_writes_promote_statuses_to_available(db_session: AsyncSession) -> None:
    call = await call_service.create_call(
        db_session,
        establishment_id="est_artifact",
        provider="twilio",
        provider_call_sid="CAartifactavailable",
        direction="inbound",
        from_e164="+15550001001",
        to_e164="+15550001002",
    )

    await call_service.add_transcript_segment(
        db_session,
        call_id=call.id,
        segment_id="seg-1",
        speaker="customer",
        text="hello",
        started_at=datetime.now(UTC),
        ended_at=datetime.now(UTC),
        idempotency_key="seg-1",
    )
    call.transcript_status = "available"
    await call_service.add_recording(
        db_session,
        call_id=call.id,
        recording_url="s3://recordings/call.wav",
        storage_provider="call-engine",
        engine_recording_id="engine-rec-available",
    )
    call.recording_status = "available"
    await call_service.add_summary(db_session, call.id, "summary")

    assert call.transcript_status == "available"
    assert call.recording_status == "available"
    assert call.post_call_status == "available"

    recording_metadata = await get_call_recording(call.id, db_session, _user("viewer_artifact", "est_artifact"))
    assert recording_metadata["recording_url"] == f"/api/v1/calls/{call.id}/recording/content"
    assert "engine://" not in str(recording_metadata)
    assert "s3://" not in str(recording_metadata)


@pytest.mark.asyncio
async def test_recording_content_requires_same_tenant(db_session: AsyncSession) -> None:
    call = await call_service.create_call(
        db_session,
        establishment_id="est_recording_owner",
        provider="twilio",
        provider_call_sid="CArecordingtenant",
        direction="inbound",
        from_e164="+15550001001",
        to_e164="+15550001002",
    )
    call.recording_status = "available"
    await call_service.add_recording(
        db_session,
        call_id=call.id,
        recording_url="engine://recording/tenant",
        storage_provider="call-engine",
        engine_recording_id="engine-rec-tenant",
    )

    with pytest.raises(HTTPException) as exc:
        await get_call_recording_content(
            call.id,
            db_session,
            _user("viewer_other_tenant", "est_recording_other"),
        )

    assert exc.value.status_code == 403


@pytest.mark.asyncio
async def test_recording_content_rejects_unavailable_recording(db_session: AsyncSession) -> None:
    call = await call_service.create_call(
        db_session,
        establishment_id="est_recording_failed",
        provider="twilio",
        provider_call_sid="CArecordingfailed",
        direction="inbound",
        from_e164="+15550001001",
        to_e164="+15550001002",
    )
    call.recording_status = "failed"

    with pytest.raises(HTTPException) as exc:
        await get_call_recording_content(
            call.id,
            db_session,
            _user("viewer_recording_failed", "est_recording_failed"),
        )

    assert exc.value.status_code == 404


@pytest.mark.asyncio
async def test_recording_content_proxies_engine_artifact(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakeEngine:
        async def fetch_recording_content(self, recording_id: str) -> RecordingContent:
            assert recording_id == "engine-rec-content"
            return RecordingContent(
                content=b"RIFFfake",
                content_type="audio/wav",
                content_length=8,
            )

    call = await call_service.create_call(
        db_session,
        establishment_id="est_recording_content",
        provider="twilio",
        provider_call_sid="CArecordingcontent",
        direction="inbound",
        from_e164="+15550001001",
        to_e164="+15550001002",
    )
    call.recording_status = "available"
    await call_service.add_recording(
        db_session,
        call_id=call.id,
        recording_url="engine://recording/content",
        storage_provider="call-engine",
        engine_recording_id="engine-rec-content",
    )
    monkeypatch.setattr(calls_router, "get_call_engine_client", lambda: FakeEngine())

    response = await get_call_recording_content(
        call.id,
        db_session,
        _user("viewer_recording_content", "est_recording_content"),
    )

    assert response.media_type == "audio/wav"
    assert response.body == b"RIFFfake"


@pytest.mark.asyncio
async def test_http_call_engine_recording_download_validates_audio_and_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "call_engine_recording_max_bytes", 16)

    def handler(request: Request) -> Response:
        assert request.url.path == "/v1/recordings/engine-rec-http"
        assert request.headers["authorization"] == "Bearer service-token"
        return Response(
            200,
            content=b"RIFFhttp",
            headers={"content-type": "audio/wav", "content-length": "8"},
        )

    client = HttpCallEngineClient(
        "https://engine.test",
        "service-token",
        transport=MockTransport(handler),
    )

    content = await client.fetch_recording_content("engine-rec-http")

    assert content.content == b"RIFFhttp"
    assert content.content_type == "audio/wav"
    assert content.content_length == 8


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("headers", "body", "message"),
    [
        ({"content-type": "application/json", "content-length": "2"}, b"{}", "non-audio"),
        ({"content-type": "audio/wav", "content-length": "-1"}, b"", "invalid content length"),
        ({"content-type": "audio/wav", "content-length": "32"}, b"RIFF", "maximum size"),
        ({"content-type": "audio/wav"}, b"01234567890123456789", "maximum size"),
    ],
)
async def test_http_call_engine_recording_download_rejects_invalid_artifacts(
    headers: dict[str, str],
    body: bytes,
    message: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "call_engine_recording_max_bytes", 16)

    client = HttpCallEngineClient(
        "https://engine.test",
        "service-token",
        transport=MockTransport(lambda request: Response(200, content=body, headers=headers)),
    )

    with pytest.raises(CallEngineError, match=message):
        await client.fetch_recording_content("engine-rec-invalid")
