"""PostgreSQL campaign enrollment concurrency regressions."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from control_plane.db.models.campaign import Campaign, CampaignEnrollment
from control_plane.db.models.lead import Lead
from control_plane.demo.seed import seed_demo_database
from control_plane.services.campaign_service import CampaignService
from tests.test_migrations import (
    _alembic,
    _cleanup_postgres_container,
    _require_postgres_migration_integration,
    _start_postgres,
)


@asynccontextmanager
async def _campaign_enrollment_database(
    name_prefix: str,
) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    _require_postgres_migration_integration()
    container_name, port = _start_postgres(name_prefix)
    database_url = f"postgresql+asyncpg://postgres:postgres@127.0.0.1:{port}/control_plane"
    try:
        db_engine = create_async_engine(database_url)
        try:
            _alembic("upgrade", "head", database_url=database_url)
            yield async_sessionmaker(db_engine, expire_on_commit=False)
        finally:
            await db_engine.dispose()
    finally:
        _cleanup_postgres_container(container_name)


async def _seed_campaign(
    sessions: async_sessionmaker[AsyncSession],
    *,
    campaign_id: str,
    source: str,
    lead_count: int,
) -> None:
    async with sessions() as session:
        await seed_demo_database(session)
        session.add(
            Campaign(
                id=campaign_id,
                establishment_id="demo_est_aurora",
                name="Concurrent enrollment fixture",
                agent_id="demo_agent_lia",
                agent_version_id="demo_agent_lia_v1",
                provider="fake",
                channel="pstn",
                from_e164="+551140420260",
                status="created",
                lead_filter={"source": source},
                pace_config={"max_concurrent": 1, "calls_per_minute": 1},
                schedule={
                    "timezone": "UTC",
                    "days": ["mon", "tue", "wed", "thu", "fri"],
                    "start": "09:00",
                    "end": "18:00",
                },
            )
        )
        for index in range(lead_count):
            session.add(
                Lead(
                    id=f"pg_enroll_lead_{index}",
                    establishment_id="demo_est_aurora",
                    name=f"Concurrent fixture {index}",
                    phone_e164=f"+15550008{index:03d}",
                    status="new",
                    source=source,
                )
            )
        await session.commit()


@pytest.mark.integration
@pytest.mark.parametrize("lead_count", [20, 500, 1001])
async def test_concurrent_enroll_leads_counts_only_inserted_rows_postgresql(
    lead_count: int,
) -> None:
    campaign_id = "cmp_concurrent_enrollment"
    async with _campaign_enrollment_database("campaign-enrollment-concurrent") as sessions:
        await _seed_campaign(
            sessions,
            campaign_id=campaign_id,
            source="pg-concurrent",
            lead_count=lead_count,
        )

        async def enroll() -> int:
            async with sessions() as session:
                enrolled = await CampaignService().enroll_leads(session, campaign_id)
                await session.commit()
                return enrolled

        results = await asyncio.gather(enroll(), enroll())

        assert sum(results) == lead_count
        async with sessions() as session:
            assert await CampaignService().enroll_leads(session, campaign_id) == 0
            await session.commit()
            enrollment_count = await session.scalar(
                select(func.count())
                .select_from(CampaignEnrollment)
                .where(CampaignEnrollment.campaign_id == campaign_id)
            )
            campaign = await session.get(Campaign, campaign_id)
        assert enrollment_count == lead_count
        assert campaign is not None
        assert campaign.total_leads == lead_count
