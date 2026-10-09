"""Shared outbound dialing policy regressions."""

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from fastapi import HTTPException, Response
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from control_plane.api.routers.calls import initiate_outbound_call
from control_plane.config import settings
from control_plane.db.models.agent import Agent, AgentVersion
from control_plane.db.models.call import Call, WhatsAppCallPermission
from control_plane.db.models.campaign import Campaign
from control_plane.db.models.establishment import (
    Establishment,
    EstablishmentTelephonyPolicy,
    PhoneNumber,
)
from control_plane.db.models.lead import Lead
from control_plane.db.models.user import EstablishmentUser, User
from control_plane.schemas.call import OutboundCallRequest
from control_plane.services.call_engine import CallCommandResult, StartOutboundCallCommand
from control_plane.services.campaign_service import campaign_service


class CapturingEngine:
    def __init__(self) -> None:
        self.commands: list[StartOutboundCallCommand] = []

    async def start_outbound_call(
        self,
        command: StartOutboundCallCommand,
        *,
        idempotency_key: str,
    ) -> CallCommandResult:
        self.commands.append(command)
        return CallCommandResult(
            product_call_id=command.product_call_id,
            engine_call_id=f"eng_{len(self.commands)}",
            provider=command.metadata["provider"] if command.metadata else "fake",
            provider_call_sid=None,
            direction="outbound",
            status="queued",
            trace_id=command.trace_id,
            created_at=datetime.now(UTC),
        )


def _operator(user_id: str, establishment_id: str, role: str = "operator") -> User:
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


async def _seed_agent(
    session: AsyncSession,
    *,
    establishment_id: str = "est_outbound_policy",
    agent_id: str = "agent_outbound_policy",
    version_id: str = "version_outbound_policy",
) -> None:
    session.add(Establishment(id=establishment_id, name=f"{establishment_id} Tenant"))
    session.add(
        Agent(
            id=agent_id,
            establishment_id=establishment_id,
            name=f"{establishment_id} Agent",
            is_active=True,
            active_version_id=version_id,
        )
    )
    session.add(
        AgentVersion(
            id=version_id,
            agent_id=agent_id,
            name="published",
            status="published",
            prompt="Call the lead.",
            model_config={},
            tools_config={},
        )
    )
    await session.flush()


def _lead(
    lead_id: str,
    phone_e164: str,
    *,
    establishment_id: str = "est_outbound_policy",
    status: str = "new",
    custom_fields: dict[str, Any] | None = None,
) -> Lead:
    return Lead(
        id=lead_id,
        establishment_id=establishment_id,
        phone_e164=phone_e164,
        name=lead_id,
        status=status,
        source="test",
        custom_fields=custom_fields,
    )


async def _assert_no_reserved_call(session: AsyncSession, establishment_id: str) -> None:
    call = await session.scalar(select(Call).where(Call.establishment_id == establishment_id))
    assert call is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("lead_status", "custom_fields", "expected_code"),
    [
        ("do_not_call", None, "lead_do_not_call"),
        ("invalid", None, "lead_invalid"),
        ("new", {"do_not_call": True}, "lead_do_not_call"),
        ("new", {"call_permission": False}, "lead_call_permission_denied"),
        ("new", {"marketing_consent": False}, "lead_marketing_consent_denied"),
    ],
)
async def test_manual_outbound_denies_suppressed_lead_before_reservation_and_engine_io(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
    lead_status: str,
    custom_fields: dict[str, Any] | None,
    expected_code: str,
) -> None:
    await _seed_agent(db_session)
    db_session.add(
        _lead(
            f"lead_{expected_code}",
            "+15550002001",
            status=lead_status,
            custom_fields=custom_fields,
        )
    )
    await db_session.flush()
    engine = CapturingEngine()
    monkeypatch.setattr("control_plane.api.routers.calls.get_call_engine_client", lambda: engine)

    with pytest.raises(HTTPException) as exc_info:
        await initiate_outbound_call(
            OutboundCallRequest(
                provider="fake",
                channel="pstn",
                to_e164="+15550002001",
                from_e164="+15550001000",
                agent_id="agent_outbound_policy",
                lead_id=f"lead_{expected_code}",
                idempotency_key=f"manual-{expected_code}",
            ),
            db_session,
            _operator("operator_outbound_policy", "est_outbound_policy"),
            Response(),
            "est_outbound_policy",
        )

    assert exc_info.value.status_code == 409
    assert exc_info.value.detail["code"] == expected_code
    assert engine.commands == []
    await _assert_no_reserved_call(db_session, "est_outbound_policy")


@pytest.mark.asyncio
async def test_manual_outbound_denies_establishment_blacklist_without_lead_id(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _seed_agent(db_session)
    db_session.add(
        EstablishmentTelephonyPolicy(
            id="policy_outbound_policy",
            establishment_id="est_outbound_policy",
            blacklist_e164=["+15550002002"],
        )
    )
    db_session.add(_lead("lead_blacklisted_phone", "+15550002002"))
    await db_session.flush()
    engine = CapturingEngine()
    monkeypatch.setattr("control_plane.api.routers.calls.get_call_engine_client", lambda: engine)

    with pytest.raises(HTTPException) as exc_info:
        await initiate_outbound_call(
            OutboundCallRequest(
                provider="fake",
                channel="pstn",
                to_e164="+15550002002",
                from_e164="+15550001000",
                agent_id="agent_outbound_policy",
                idempotency_key="manual-blacklisted-phone",
            ),
            db_session,
            _operator("operator_outbound_policy", "est_outbound_policy"),
            Response(),
            "est_outbound_policy",
        )

    assert exc_info.value.status_code == 409
    assert exc_info.value.detail["code"] == "establishment_blacklist"
    assert engine.commands == []
    await _assert_no_reserved_call(db_session, "est_outbound_policy")


@pytest.mark.asyncio
async def test_manual_outbound_selected_clean_lead_cannot_bypass_suppressed_duplicate_phone(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _seed_agent(db_session)
    db_session.add_all(
        [
            _lead("lead_clean_selected", "+15550002006"),
            _lead("lead_suppressed_duplicate", "+15550002006", status="do_not_call"),
        ]
    )
    await db_session.flush()
    engine = CapturingEngine()
    monkeypatch.setattr("control_plane.api.routers.calls.get_call_engine_client", lambda: engine)

    with pytest.raises(HTTPException) as exc_info:
        await initiate_outbound_call(
            OutboundCallRequest(
                provider="fake",
                channel="pstn",
                to_e164="+15550002006",
                from_e164="+15550001000",
                agent_id="agent_outbound_policy",
                lead_id="lead_clean_selected",
                idempotency_key="manual-duplicate-phone",
            ),
            db_session,
            _operator("operator_outbound_policy", "est_outbound_policy"),
            Response(),
            "est_outbound_policy",
        )

    assert exc_info.value.status_code == 409
    assert exc_info.value.detail["code"] == "lead_do_not_call"
    assert engine.commands == []
    await _assert_no_reserved_call(db_session, "est_outbound_policy")


@pytest.mark.asyncio
async def test_manual_outbound_suppression_lookup_is_tenant_scoped(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _seed_agent(db_session, establishment_id="est_allowed")
    await _seed_agent(
        db_session,
        establishment_id="est_suppressed_other",
        agent_id="agent_suppressed_other",
        version_id="version_suppressed_other",
    )
    db_session.add(
        EstablishmentTelephonyPolicy(
            id="policy_suppressed_other",
            establishment_id="est_suppressed_other",
            blacklist_e164=["+15550002003"],
        )
    )
    db_session.add(
        _lead(
            "lead_suppressed_other",
            "+15550002003",
            establishment_id="est_suppressed_other",
            status="do_not_call",
        )
    )
    await db_session.flush()
    engine = CapturingEngine()
    monkeypatch.setattr("control_plane.api.routers.calls.get_call_engine_client", lambda: engine)

    response = await initiate_outbound_call(
        OutboundCallRequest(
            provider="fake",
            channel="pstn",
            to_e164="+15550002003",
            from_e164="+15550001000",
            agent_id="agent_outbound_policy",
            idempotency_key="manual-cross-tenant-allowed",
        ),
        db_session,
        _operator("operator_allowed", "est_allowed"),
        Response(),
        "est_allowed",
    )

    assert response.outbound_dispatch_status == "dispatched"
    assert len(engine.commands) == 1


@pytest.mark.asyncio
async def test_campaign_selected_clean_lead_cannot_bypass_suppressed_duplicate_phone(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "campaign_dialer_enabled", True)
    monkeypatch.setattr(settings, "campaign_live_approved", True)
    await _seed_agent(db_session, establishment_id="est_campaign_duplicate")
    campaign = Campaign(
        id="cmp_duplicate_phone",
        establishment_id="est_campaign_duplicate",
        name="Duplicate Phone Campaign",
        agent_id="agent_outbound_policy",
        agent_version_id="version_outbound_policy",
        provider="fake",
        channel="pstn",
        from_e164="+15550001000",
        status="created",
        pace_config={"calls_per_minute": 1, "max_concurrent": 1},
        schedule={
            "timezone": "UTC",
            "days": ["mon", "tue", "wed", "thu", "fri", "sat", "sun"],
            "start": "00:00",
            "end": "23:59",
        },
    )
    db_session.add(campaign)
    db_session.add(
        PhoneNumber(
            id="phone_duplicate_policy",
            establishment_id="est_campaign_duplicate",
            e164="+15550001000",
            provider="fake",
            channel="pstn",
            is_active=True,
        )
    )
    db_session.add_all(
        [
            _lead("lead_campaign_clean", "+15550002007", establishment_id="est_campaign_duplicate"),
            _lead(
                "lead_campaign_suppressed_duplicate",
                "+15550002007",
                establishment_id="est_campaign_duplicate",
                status="do_not_call",
            ),
        ]
    )
    await db_session.flush()
    await campaign_service.enroll_leads(db_session, campaign.id, {"status": "new"})
    campaign.status = "running"
    engine = CapturingEngine()

    result = await campaign_service.process_campaign(db_session, campaign, engine_client=engine)

    assert result.dispatched == 0
    assert result.skipped == 1
    assert engine.commands == []


@pytest.mark.asyncio
async def test_manual_outbound_replays_existing_dispatched_call_under_later_blacklist(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _seed_agent(db_session)
    engine = CapturingEngine()
    monkeypatch.setattr("control_plane.api.routers.calls.get_call_engine_client", lambda: engine)

    first = await initiate_outbound_call(
        OutboundCallRequest(
            provider="fake",
            channel="pstn",
            to_e164="+15550002004",
            from_e164="+15550001000",
            agent_id="agent_outbound_policy",
            idempotency_key="manual-later-blacklist",
        ),
        db_session,
        _operator("operator_outbound_policy", "est_outbound_policy"),
        Response(),
        "est_outbound_policy",
    )
    db_session.add(
        EstablishmentTelephonyPolicy(
            id="policy_later_blacklist",
            establishment_id="est_outbound_policy",
            blacklist_e164=["+15550002004"],
        )
    )
    await db_session.flush()

    replay_response = Response()
    replay = await initiate_outbound_call(
        OutboundCallRequest(
            provider="fake",
            channel="pstn",
            to_e164="+15550002004",
            from_e164="+15550001000",
            agent_id="agent_outbound_policy",
            idempotency_key="manual-later-blacklist",
        ),
        db_session,
        _operator("operator_outbound_policy", "est_outbound_policy"),
        replay_response,
        "est_outbound_policy",
    )

    assert replay.call_id == first.call_id
    assert replay_response.status_code == 200
    assert len(engine.commands) == 1


@pytest.mark.asyncio
async def test_manual_outbound_changed_lead_suppression_preserves_idempotency_conflict(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    await _seed_agent(db_session)
    db_session.add(_lead("lead_later_dnc", "+15550002005"))
    await db_session.flush()
    engine = CapturingEngine()
    monkeypatch.setattr("control_plane.api.routers.calls.get_call_engine_client", lambda: engine)

    await initiate_outbound_call(
        OutboundCallRequest(
            provider="fake",
            channel="pstn",
            to_e164="+15550002005",
            from_e164="+15550001000",
            agent_id="agent_outbound_policy",
            lead_id="lead_later_dnc",
            idempotency_key="manual-later-dnc",
        ),
        db_session,
        _operator("operator_outbound_policy", "est_outbound_policy"),
        Response(),
        "est_outbound_policy",
    )
    lead = await db_session.scalar(select(Lead).where(Lead.id == "lead_later_dnc"))
    assert lead is not None
    lead.status = "do_not_call"
    await db_session.flush()

    with pytest.raises(HTTPException) as exc_info:
        await initiate_outbound_call(
            OutboundCallRequest(
                provider="fake",
                channel="pstn",
                to_e164="+15550002005",
                from_e164="+15550001000",
                agent_id="agent_outbound_policy",
                lead_id="lead_later_dnc",
                idempotency_key="manual-later-dnc",
            ),
            db_session,
            _operator("operator_outbound_policy", "est_outbound_policy"),
            Response(),
            "est_outbound_policy",
        )

    assert exc_info.value.status_code == 409
    assert exc_info.value.detail["code"] == "outbound_idempotency_conflict"
    assert len(engine.commands) == 1


@pytest.mark.asyncio
async def test_campaign_policy_preserves_allowlist_and_whatsapp_grant(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "campaign_destination_allowlist", "+15550002011")
    monkeypatch.setattr(settings, "campaign_dialer_enabled", True)
    monkeypatch.setattr(settings, "campaign_live_approved", True)
    await _seed_agent(db_session, establishment_id="est_campaign_policy")
    campaign = Campaign(
        id="cmp_outbound_policy",
        establishment_id="est_campaign_policy",
        name="Campaign Policy",
        agent_id="agent_outbound_policy",
        agent_version_id="version_outbound_policy",
        provider="fake",
        channel="whatsapp",
        from_e164="+15550001000",
        status="created",
        pace_config={"calls_per_minute": 2, "max_concurrent": 2},
        schedule={
            "timezone": "UTC",
            "days": ["mon", "tue", "wed", "thu", "fri", "sat", "sun"],
            "start": "00:00",
            "end": "23:59",
        },
    )
    db_session.add(campaign)
    db_session.add(
        PhoneNumber(
            id="phone_outbound_policy",
            establishment_id="est_campaign_policy",
            e164="+15550001000",
            provider="fake",
            channel="whatsapp",
            is_active=True,
        )
    )
    db_session.add(_lead("lead_allowlisted", "+15550002011", establishment_id="est_campaign_policy"))
    db_session.add(_lead("lead_not_allowlisted", "+15550002012", establishment_id="est_campaign_policy"))
    db_session.add(
        WhatsAppCallPermission(
            id="wap_outbound_policy",
            establishment_id="est_campaign_policy",
            phone_e164="+15550002011",
            provider="fake",
            status="granted",
            source="test",
            requested_at=datetime.now(UTC) - timedelta(minutes=2),
            granted_at=datetime.now(UTC) - timedelta(minutes=1),
            expires_at=datetime.now(UTC) + timedelta(days=1),
        )
    )
    await db_session.flush()
    await campaign_service.enroll_leads(db_session, campaign.id)
    campaign.status = "running"
    engine = CapturingEngine()

    result = await campaign_service.process_campaign(db_session, campaign, engine_client=engine)

    assert result.dispatched == 1
    assert result.skipped == 1
    assert len(engine.commands) == 1
    assert engine.commands[0].to_number == "+15550002011"
