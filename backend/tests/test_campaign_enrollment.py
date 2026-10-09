"""Campaign enrollment regressions."""

from __future__ import annotations

from typing import Any

import pytest
from sqlalchemy import event, func, select
from sqlalchemy.engine import Engine
from sqlalchemy.ext.asyncio import AsyncSession

from control_plane.db.models.agent import Agent, AgentVersion
from control_plane.db.models.campaign import Campaign, CampaignEnrollment
from control_plane.db.models.establishment import Establishment
from control_plane.db.models.lead import Lead
from control_plane.services.campaign_service import CampaignService


class QueryCounter:
    def __init__(self, engine: Engine) -> None:
        self.engine = engine
        self.count = 0

    def __enter__(self) -> QueryCounter:
        event.listen(self.engine, "before_cursor_execute", self._count)
        return self

    def __exit__(self, *_exc: object) -> None:
        event.remove(self.engine, "before_cursor_execute", self._count)

    def _count(self, *_args: object) -> None:
        self.count += 1


async def _seed_campaign(
    session: AsyncSession,
    *,
    establishment_id: str = "est_enrollment",
    campaign_id: str = "cmp_enrollment",
    campaign_filter: dict[str, Any] | None = None,
) -> Campaign:
    establishment = Establishment(
        id=establishment_id,
        name=f"{establishment_id} clinic",
        timezone="UTC",
        locale="en-US",
        is_active=True,
    )
    agent = Agent(
        id=f"agent_{campaign_id}",
        establishment_id=establishment.id,
        name=f"{campaign_id} agent",
        is_active=True,
        active_version_id=f"version_{campaign_id}",
    )
    version = AgentVersion(
        id=f"version_{campaign_id}",
        agent_id=agent.id,
        name="v1",
        status="published",
        prompt="Call the lead.",
        model_config={},
        tools_config={},
    )
    campaign = Campaign(
        id=campaign_id,
        establishment_id=establishment.id,
        name=f"{campaign_id} campaign",
        agent_id=agent.id,
        agent_version_id=version.id,
        lead_filter=campaign_filter,
        pace_config={"calls_per_minute": 2, "max_concurrent": 2},
        schedule={
            "timezone": "UTC",
            "days": ["mon", "tue", "wed", "thu", "fri"],
            "start": "09:00",
            "end": "18:00",
        },
    )
    session.add_all([establishment, agent, version, campaign])
    await session.flush()
    return campaign


def _lead(
    lead_id: str,
    *,
    establishment_id: str = "est_enrollment",
    status: str = "new",
    source: str = "web",
) -> Lead:
    return Lead(
        id=lead_id,
        establishment_id=establishment_id,
        phone_e164=f"+1555{abs(hash(lead_id)) % 10000000:07d}",
        name=lead_id,
        status=status,
        source=source,
    )


async def _enrollment_count(session: AsyncSession, campaign_id: str) -> int:
    count = await session.scalar(
        select(func.count())
        .select_from(CampaignEnrollment)
        .where(CampaignEnrollment.campaign_id == campaign_id)
    )
    return int(count or 0)


@pytest.mark.asyncio
async def test_enroll_leads_preserves_filter_precedence_and_tenant_scope(
    db_session: AsyncSession,
) -> None:
    campaign = await _seed_campaign(
        db_session,
        campaign_id="cmp_filter_precedence",
        campaign_filter={"source": "campaign-default"},
    )
    other_campaign = await _seed_campaign(
        db_session,
        establishment_id="est_other_enrollment",
        campaign_id="cmp_other_tenant",
    )
    db_session.add_all(
        [
            _lead("lead_explicit_source", status="qualified", source="explicit"),
            _lead("lead_campaign_source", source="campaign-default"),
            _lead("lead_bad_status", status="converted", source="explicit"),
            _lead(
                "lead_other_tenant",
                establishment_id=other_campaign.establishment_id,
                source="explicit",
            ),
        ]
    )
    await db_session.flush()

    enrolled = await CampaignService().enroll_leads(
        db_session,
        campaign.id,
        {"source": "explicit"},
    )

    assert enrolled == 1
    enrollments = (
        await db_session.scalars(
            select(CampaignEnrollment).where(CampaignEnrollment.campaign_id == campaign.id)
        )
    ).all()
    assert [enrollment.lead_id for enrollment in enrollments] == ["lead_explicit_source"]
    assert await _enrollment_count(db_session, other_campaign.id) == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("lead_filter", [None, {}], ids=["none", "empty"])
async def test_enroll_leads_falls_back_to_campaign_filter(
    db_session: AsyncSession,
    lead_filter: dict[str, Any] | None,
) -> None:
    campaign = await _seed_campaign(
        db_session,
        campaign_filter={"status": "contacted", "source": "campaign-default"},
    )
    db_session.add_all(
        [
            _lead("lead_matching", status="contacted", source="campaign-default"),
            _lead("lead_wrong_status", status="new", source="campaign-default"),
            _lead("lead_wrong_source", status="contacted", source="other"),
        ]
    )
    await db_session.flush()

    assert await CampaignService().enroll_leads(db_session, campaign.id, lead_filter) == 1
    enrolled_ids = await db_session.scalars(
        select(CampaignEnrollment.lead_id).where(CampaignEnrollment.campaign_id == campaign.id)
    )
    assert list(enrolled_ids) == ["lead_matching"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("lead_filter", "expected_ids"),
    [
        ({"status": "contacted"}, {"lead_contacted", "lead_other_source"}),
        ({"source": "explicit"}, {"lead_new", "lead_contacted", "lead_qualified"}),
        ({"status": "qualified", "source": "explicit"}, {"lead_qualified"}),
        ({"status": "converted", "source": "explicit"}, set()),
    ],
    ids=["status-only", "source-only", "status-and-source", "ineligible-status"],
)
async def test_enroll_leads_applies_explicit_filters_without_merging_campaign_defaults(
    db_session: AsyncSession,
    lead_filter: dict[str, Any],
    expected_ids: set[str],
) -> None:
    campaign = await _seed_campaign(
        db_session,
        campaign_filter={"status": "new", "source": "campaign-default"},
    )
    db_session.add_all(
        [
            _lead("lead_new", source="explicit"),
            _lead("lead_contacted", status="contacted", source="explicit"),
            _lead("lead_qualified", status="qualified", source="explicit"),
            _lead("lead_converted", status="converted", source="explicit"),
            _lead("lead_other_source", status="contacted", source="other"),
            _lead("lead_campaign_default", source="campaign-default"),
        ]
    )
    await db_session.flush()

    assert await CampaignService().enroll_leads(db_session, campaign.id, lead_filter) == len(
        expected_ids
    )
    enrolled_ids = await db_session.scalars(
        select(CampaignEnrollment.lead_id).where(CampaignEnrollment.campaign_id == campaign.id)
    )
    assert set(enrolled_ids) == expected_ids


@pytest.mark.asyncio
async def test_enroll_leads_is_idempotent_and_counts_only_new_rows(
    db_session: AsyncSession,
) -> None:
    campaign = await _seed_campaign(db_session, campaign_id="cmp_idempotent")
    db_session.add_all([_lead("lead_existing"), _lead("lead_new")])
    db_session.add(
        CampaignEnrollment(
            id="enr_existing",
            campaign_id=campaign.id,
            lead_id="lead_existing",
            status="completed",
            max_attempts=5,
        )
    )
    await db_session.flush()

    first = await CampaignService().enroll_leads(db_session, campaign.id)
    second = await CampaignService().enroll_leads(db_session, campaign.id)
    await db_session.refresh(campaign)

    assert first == 1
    assert second == 0
    assert await _enrollment_count(db_session, campaign.id) == 2
    assert campaign.total_leads == 1
    existing = await db_session.get(CampaignEnrollment, "enr_existing")
    assert existing is not None
    assert existing.status == "completed"
    assert existing.max_attempts == 5


@pytest.mark.asyncio
@pytest.mark.parametrize("new_lead_count", [500, 501, 1001])
async def test_enroll_leads_crosses_batch_boundaries_without_reenrolling_existing_rows(
    db_session: AsyncSession,
    new_lead_count: int,
) -> None:
    campaign = await _seed_campaign(db_session)
    existing_ids = {"lead_0000", "lead_0250", "lead_0500"}
    all_ids = {f"lead_{index:04d}" for index in range(new_lead_count + len(existing_ids))}
    db_session.add_all(_lead(lead_id) for lead_id in sorted(all_ids))
    db_session.add_all(
        CampaignEnrollment(
            id=f"enr_{lead_id}",
            campaign_id=campaign.id,
            lead_id=lead_id,
            status="completed",
            max_attempts=5,
        )
        for lead_id in sorted(existing_ids)
    )
    campaign.total_leads = len(existing_ids)
    await db_session.flush()
    service = CampaignService()

    assert await service.enroll_leads(db_session, campaign.id) == new_lead_count
    assert await service.enroll_leads(db_session, campaign.id) == 0
    await db_session.refresh(campaign)
    enrollments = (
        await db_session.scalars(
            select(CampaignEnrollment).where(CampaignEnrollment.campaign_id == campaign.id)
        )
    ).all()

    assert len(enrollments) == len(all_ids)
    assert {enrollment.lead_id for enrollment in enrollments} == all_ids
    assert campaign.total_leads == len(all_ids)
    for enrollment in enrollments:
        if enrollment.lead_id in existing_ids:
            assert enrollment.status == "completed"
            assert enrollment.max_attempts == 5
        else:
            assert enrollment.status == "pending"
            assert enrollment.max_attempts == 3


@pytest.mark.asyncio
async def test_enroll_leads_query_count_does_not_scale_per_lead(
    db_session: AsyncSession,
    test_engine: Any,
) -> None:
    campaign = await _seed_campaign(db_session, campaign_id="cmp_query_budget")
    db_session.add_all(_lead(f"lead_small_{index}") for index in range(3))
    await db_session.flush()

    with QueryCounter(test_engine.sync_engine) as small_counter:
        assert await CampaignService().enroll_leads(db_session, campaign.id) == 3

    larger = await _seed_campaign(
        db_session,
        establishment_id="est_enrollment_large",
        campaign_id="cmp_query_budget_large",
    )
    db_session.add_all(
        _lead(
            f"lead_large_{index}",
            establishment_id=larger.establishment_id,
        )
        for index in range(13)
    )
    await db_session.flush()

    with QueryCounter(test_engine.sync_engine) as large_counter:
        assert await CampaignService().enroll_leads(db_session, larger.id) == 13

    assert large_counter.count <= small_counter.count + 2
