"""Twilio callback authentication tests for the control-plane."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest
from httpx import AsyncClient
from pydantic import SecretStr
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from twilio.request_validator import RequestValidator

from control_plane.config import settings
from control_plane.db.models.call import Call
from control_plane.db.models.establishment import Establishment


def _signature(url: str, params: dict[str, str], token: str) -> str:
    return RequestValidator(token).compute_signature(url, params)


@pytest.fixture(autouse=True)
def strict_twilio_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "app_env", "production")
    monkeypatch.setattr(settings, "twilio_validate_signature", True)
    monkeypatch.setattr(settings, "twilio_signature_bypass", False)
    monkeypatch.setattr(settings, "legacy_twilio_webhooks_enabled", True)
    monkeypatch.setattr(settings, "twilio_auth_token", SecretStr("twilio-auth-token"))
    monkeypatch.setattr(settings, "control_plane_public_base_url", None)


@pytest.mark.asyncio
async def test_forged_status_callback_cannot_mutate_call(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    db_session.add(Establishment(id="est_twilio_security", name="Tenant"))
    call = Call(
        id="call_twilio_security",
        establishment_id="est_twilio_security",
        provider="twilio",
        provider_call_sid="CA_SECURITY",
        direction="inbound",
        from_e164="+15550001001",
        to_e164="+15550001002",
        status="ringing",
        started_at=datetime.now(UTC),
    )
    db_session.add(call)
    await db_session.commit()
    call_id = call.id

    response = await client.post(
        "/api/v1/webhooks/twilio/call-status",
        data={"CallSid": "CA_SECURITY", "CallStatus": "completed", "CallDuration": "30"},
        headers={"X-Twilio-Signature": "forged"},
    )

    assert response.status_code == 403
    db_session.expire_all()
    persisted = await db_session.scalar(select(Call).where(Call.id == call_id))
    assert persisted is not None
    assert persisted.status == "ringing"


@pytest.mark.asyncio
async def test_valid_status_callback_updates_call(
    client: AsyncClient,
    db_session: AsyncSession,
) -> None:
    db_session.add(Establishment(id="est_twilio_valid", name="Tenant"))
    call = Call(
        id="call_twilio_valid",
        establishment_id="est_twilio_valid",
        provider="twilio",
        provider_call_sid="CA_VALID",
        direction="inbound",
        from_e164="+15550001001",
        to_e164="+15550001002",
        status="ringing",
    )
    db_session.add(call)
    await db_session.commit()
    call_id = call.id

    params = {"CallSid": "CA_VALID", "CallStatus": "completed", "CallDuration": "30"}
    signature = _signature(
        "http://test/api/v1/webhooks/twilio/call-status",
        params,
        "twilio-auth-token",
    )
    response = await client.post(
        "/api/v1/webhooks/twilio/call-status",
        data=params,
        headers={"X-Twilio-Signature": signature},
    )

    assert response.status_code == 200
    db_session.expire_all()
    persisted = await db_session.scalar(select(Call).where(Call.id == call_id))
    assert persisted is not None
    assert persisted.status == "completed"


@pytest.mark.asyncio
async def test_signature_bypass_is_limited_to_explicit_development(
    client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "app_env", "development")
    monkeypatch.setattr(settings, "twilio_signature_bypass", True)

    response = await client.post(
        "/api/v1/webhooks/twilio/call-status",
        data={"CallSid": "CA_UNKNOWN", "CallStatus": "ringing"},
    )

    assert response.status_code == 200


@pytest.mark.asyncio
async def test_legacy_control_plane_twilio_webhooks_are_disabled_by_default(
    client: AsyncClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "legacy_twilio_webhooks_enabled", False)

    response = await client.post(
        "/api/v1/webhooks/twilio/call-status",
        data={"CallSid": "CA_UNKNOWN", "CallStatus": "ringing"},
    )

    assert response.status_code == 404
