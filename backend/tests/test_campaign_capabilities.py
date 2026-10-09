"""Campaign capability gate tests."""

import pytest
from fastapi import HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from control_plane.api.routers.campaigns import pause_campaign, start_campaign
from control_plane.config import Settings, settings
from control_plane.db.models.campaign import Campaign
from control_plane.db.models.user import EstablishmentUser, User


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


def test_campaign_settings_default_fail_closed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CAMPAIGN_DIALER_ENABLED", raising=False)
    monkeypatch.delenv("CAMPAIGN_LIVE_APPROVED", raising=False)

    defaults = Settings(_env_file=None)

    assert defaults.campaign_dialer_enabled is False
    assert defaults.campaign_live_approved is False


@pytest.mark.asyncio
async def test_campaign_start_is_capability_unavailable_without_certified_dialer(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "campaign_dialer_enabled", False)
    campaign = Campaign(
        id="cmp_disabled",
        establishment_id="est_campaign",
        name="Disabled campaign",
        agent_id="agent_campaign",
        status="created",
        pace_config={"calls_per_minute": 1, "max_concurrent": 1},
        schedule={"timezone": "UTC", "days": ["mon"], "start": "09:00", "end": "18:00"},
    )
    db_session.add(campaign)
    await db_session.flush()

    with pytest.raises(HTTPException) as exc_info:
        await start_campaign(campaign.id, db_session, _operator("operator", "est_campaign"))

    assert exc_info.value.status_code == 501
    assert exc_info.value.detail["code"] == "capability_unavailable"
    assert exc_info.value.detail["capability"] == "campaigns.dialer"
    assert campaign.status == "created"
    assert campaign.started_at is None


@pytest.mark.asyncio
async def test_campaign_pause_is_capability_unavailable_without_mutation(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "campaign_dialer_enabled", False)
    campaign = Campaign(
        id="cmp_pause_disabled",
        establishment_id="est_campaign",
        name="Disabled campaign pause",
        agent_id="agent_campaign",
        status="running",
        pace_config={"calls_per_minute": 1, "max_concurrent": 1},
        schedule={"timezone": "UTC", "days": ["mon"], "start": "09:00", "end": "18:00"},
    )
    db_session.add(campaign)
    await db_session.flush()

    with pytest.raises(HTTPException) as exc_info:
        await pause_campaign(campaign.id, db_session, _operator("operator", "est_campaign"))

    assert exc_info.value.status_code == 501
    assert exc_info.value.detail["code"] == "capability_unavailable"
    assert exc_info.value.detail["capability"] == "campaigns.dialer"
    assert campaign.status == "running"


@pytest.mark.asyncio
async def test_campaign_flag_passes_capability_gate_to_runtime_validation(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(settings, "campaign_dialer_enabled", True)
    monkeypatch.setattr(settings, "campaign_live_approved", True)
    campaign = Campaign(
        id="cmp_flag_does_not_promote",
        establishment_id="est_campaign",
        name="Still unavailable",
        agent_id="agent_campaign",
        status="created",
        pace_config={"calls_per_minute": 1, "max_concurrent": 1},
        schedule={"timezone": "UTC", "days": ["mon"], "start": "09:00", "end": "18:00"},
    )
    db_session.add(campaign)
    await db_session.flush()

    with pytest.raises(HTTPException) as exc_info:
        await start_campaign(campaign.id, db_session, _operator("operator_flag", "est_campaign"))

    assert exc_info.value.status_code == 400
    assert "Establishment" in exc_info.value.detail
    assert campaign.status == "created"
