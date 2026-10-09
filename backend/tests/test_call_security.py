"""Call artifact tenant isolation tests."""

from datetime import UTC, datetime

import pytest
from fastapi import HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from control_plane.api.routers.calls import (
    _outbound_request_fingerprint,
    get_call_tool_log,
    handoff_call,
    list_calls,
)
from control_plane.config import settings
from control_plane.db.models.call import Call, CallToolLog
from control_plane.db.models.establishment import Establishment, EstablishmentTelephonyPolicy
from control_plane.db.models.user import EstablishmentUser, User
from control_plane.schemas.call import CallHandoffRequest, OutboundCallRequest


def _user(user_id: str, establishment_id: str, role: str = "viewer") -> User:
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


def _call(call_id: str, establishment_id: str) -> Call:
    return Call(
        id=call_id,
        establishment_id=establishment_id,
        provider="twilio",
        provider_call_sid=f"CA{call_id}",
        direction="inbound",
        from_e164="+15550001001",
        to_e164="+15550001002",
        status="completed",
    )


@pytest.mark.asyncio
async def test_tool_log_requires_same_establishment(db_session: AsyncSession) -> None:
    call = _call("call_a", "est_a")
    db_session.add(call)
    db_session.add(
        CallToolLog(
            id="tool_a",
            call_id=call.id,
            tool_name="crm_lookup",
            occurred_at=datetime.now(UTC),
            idempotency_key="tool_a_once",
        )
    )
    await db_session.flush()

    response = await get_call_tool_log(call.id, db_session, _user("user_a", "est_a"))

    assert response["call_id"] == call.id
    assert len(response["items"]) == 1


@pytest.mark.asyncio
async def test_tool_log_rejects_cross_establishment_user(db_session: AsyncSession) -> None:
    call = _call("call_b", "est_a")
    db_session.add(call)
    await db_session.flush()

    with pytest.raises(HTTPException) as exc_info:
        await get_call_tool_log(call.id, db_session, _user("user_b", "est_b"))

    assert exc_info.value.status_code == 403


@pytest.mark.asyncio
async def test_list_calls_uses_user_default_establishment(db_session: AsyncSession) -> None:
    db_session.add(_call("call_first_est", "est_a"))
    call = _call("call_default_est", "est_b")
    db_session.add(call)
    await db_session.flush()

    user = User(
        id="user_default_est",
        email="user_default_est@example.com",
        hashed_password="hash",
        display_name="user_default_est",
        default_establishment_id="est_b",
        is_active=True,
        is_superuser=False,
    )
    user.memberships = [
        EstablishmentUser(
            id="member_user_default_est_a",
            user_id=user.id,
            establishment_id="est_a",
            role="viewer",
        ),
        EstablishmentUser(
            id="member_user_default_est_b",
            user_id=user.id,
            establishment_id="est_b",
            role="viewer",
        ),
    ]

    response = await list_calls(db_session, user)

    assert response.total == 1
    assert response.items[0].call_id == call.id


def test_outbound_request_fingerprint_includes_provider_and_channel() -> None:
    common = {
        "establishment_id": "est_a",
        "agent_id": "agent_a",
        "agent_version_id": "version_a",
        "objective": "Call the customer.",
        "context": None,
    }

    pstn = _outbound_request_fingerprint(
        request=OutboundCallRequest(
            to_e164="+15550001001",
            from_e164="+15550001002",
            provider="twilio",
            channel="pstn",
            agent_id="agent_a",
            idempotency_key="fingerprint-key",
        ),
        **common,
    )
    whatsapp = _outbound_request_fingerprint(
        request=OutboundCallRequest(
            to_e164="+15550001001",
            from_e164="+15550001002",
            provider="meta",
            channel="whatsapp",
            agent_id="agent_a",
            idempotency_key="fingerprint-key",
        ),
        **common,
    )

    assert pstn != whatsapp


@pytest.mark.asyncio
async def test_handoff_queues_request_without_local_status_mutation(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "operator_handoff_enabled", True)
    db_session.add(Establishment(id="est_handoff", name="Tenant"))
    call = _call("call_handoff", "est_handoff")
    call.status = "in_progress"
    call.product_call_id = "11111111-1111-4111-8111-111111111111"
    call.engine_call_id = "22222222-2222-4222-8222-222222222222"
    db_session.add(call)
    db_session.add(
        EstablishmentTelephonyPolicy(
            id="policy_handoff",
            establishment_id="est_handoff",
            handoff_e164="+15550009999",
        )
    )
    await db_session.flush()

    response = await handoff_call(
        call.id,
        CallHandoffRequest(reason="operator"),
        db_session,
        _user("user_operator", "est_handoff", role="operator"),
    )

    assert response.call_id == call.id
    assert response.status == "queued"
    assert response.fallback_mode == "pstn_cold_transfer"
    assert response.handoff_e164 == "+15550009999"
    assert call.status == "in_progress"


@pytest.mark.asyncio
async def test_handoff_creation_respects_global_operator_handoff_gate(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "operator_handoff_enabled", False)
    db_session.add(Establishment(id="est_handoff_disabled", name="Tenant"))
    call = _call("call_handoff_disabled", "est_handoff_disabled")
    call.status = "in_progress"
    db_session.add(call)
    await db_session.flush()

    with pytest.raises(HTTPException) as exc_info:
        await handoff_call(
            call.id,
            CallHandoffRequest(reason="operator"),
            db_session,
            _user("user_operator_disabled", "est_handoff_disabled", role="operator"),
        )

    assert exc_info.value.status_code == 403
    assert exc_info.value.detail["code"] == "operator_handoff_disabled"
