"""Browser-facing URLs must not expose engine-internal signaling endpoints."""

import json
from datetime import UTC, datetime, timedelta

import httpx
import pytest

from control_plane.api.routers import calls
from control_plane.config import settings
from control_plane.db.models.call import Call
from control_plane.db.models.establishment import Establishment, EstablishmentTelephonyPolicy
from control_plane.db.models.user import EstablishmentUser, User
from control_plane.schemas.call import CallHandoffRequest, HandoffClaimRequest
from control_plane.services.call_engine import FakeCallEngineClient, HttpCallEngineClient


@pytest.mark.asyncio
@pytest.mark.parametrize("engine_url", [
    "/v2/handoffs/engine-browser/signaling",
    "wss://engine.internal/v2/handoffs/engine-browser/signaling",
    None,
])
async def test_claim_exposes_product_proxy_and_preserves_internal_engine_url(
    db_session, monkeypatch, engine_url,
):
    monkeypatch.setattr(settings, "operator_handoff_enabled", True)
    establishment_id = "est_browser_contract"
    db_session.add(Establishment(id=establishment_id, name="Browser contract"))
    db_session.add(EstablishmentTelephonyPolicy(
        id="policy_browser_contract", establishment_id=establishment_id,
        handoff_e164="+15550009999",
    ))
    call = Call(
        id="call_browser_contract", establishment_id=establishment_id,
        product_call_id="11111111-1111-4111-8111-111111111111",
        engine_call_id="22222222-2222-4222-8222-222222222222",
        provider="twilio", direction="inbound", from_e164="+15550000001",
        to_e164="+15550000002", status="in_progress",
    )
    db_session.add(call)
    operator = User(
        id="operator_browser_contract", email="browser@example.com", hashed_password="hash",
        display_name="Browser operator", is_active=True, is_superuser=False,
    )
    operator.memberships = [EstablishmentUser(
        id="member_browser_contract", user_id=operator.id,
        establishment_id=establishment_id, role="operator",
    )]
    db_session.add(operator)
    await db_session.flush()
    requests = []

    def handle(request):
        requests.append(request)
        assert request.url.path == "/v2/handoffs/warm"
        assert request.headers["Authorization"] == "Bearer inert-engine-token"
        body = json.loads(request.content)
        return httpx.Response(201, json={
            "schema_version": 2, "handoff_id": body["handoff_id"],
            "engine_handoff_id": "engine-browser", "media_session_id": "media-browser",
            "signaling_url": engine_url, "status": "bridging", "trace_id": body["trace_id"],
            "expires_at": (datetime.now(UTC) + timedelta(minutes=2)).isoformat(),
        })

    adapter = (
        HttpCallEngineClient("https://engine.internal", "inert-engine-token",
                             transport=httpx.MockTransport(handle))
        if engine_url else FakeCallEngineClient()
    )
    monkeypatch.setattr(calls, "get_call_engine_client", lambda: adapter)
    queued = await calls.handoff_call(
        call.id, CallHandoffRequest(reason="operator requested"), db_session, operator,
    )
    assert queued.signaling_url is None
    claimed = await calls.claim_handoff(
        queued.handoff_id, HandoffClaimRequest(), db_session, operator,
    )
    stored = await db_session.get(calls.HandoffRequestModel, claimed.handoff_id)
    expected_internal = engine_url or f"/v2/handoffs/{stored.engine_handoff_id}/signaling"
    assert stored.id != stored.engine_handoff_id
    assert stored.signaling_url == expected_internal
    expected_browser = f"/api/v1/calls/handoffs/{stored.id}/signaling"
    assert claimed.signaling_url == expected_browser
    assert calls._handoff_to_queue_item(stored).signaling_url == expected_browser
    assert calls._handoff_response(stored, call.id).signaling_url == expected_browser
    assert claimed.media_ticket
    assert len(requests) == (1 if engine_url else 0)
