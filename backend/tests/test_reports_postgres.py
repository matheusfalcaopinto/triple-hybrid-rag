"""PostgreSQL reporting semantics."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta, tzinfo
from typing import Self, cast
from uuid import uuid4

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from control_plane.db.models.call import Call
from control_plane.db.models.establishment import Establishment
from control_plane.services.report_service import report_service
from tests.test_migrations import (
    _alembic,
    _cleanup_postgres_container,
    _require_postgres_migration_integration,
    _start_postgres,
)


class _FrozenDateTime(datetime):
    _now = datetime(2026, 9, 5, 13, 0, tzinfo=UTC)

    @classmethod
    def now(cls, tz: tzinfo | None = None) -> Self:
        if tz is None:
            return cast(Self, cls._now.replace(tzinfo=None))
        return cast(Self, cls._now.astimezone(tz))


@asynccontextmanager
async def _report_database(name_prefix: str) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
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


@pytest.mark.integration
async def test_call_volume_postgresql_buckets_are_utc_when_session_timezone_changes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PostgreSQL bucketing must not inherit the connection's session time zone."""
    from control_plane.services import report_service as report_service_module

    monkeypatch.setattr(report_service_module, "datetime", _FrozenDateTime)
    tenant_id = f"est_{uuid4().hex[:12]}"
    async with _report_database("reports-utc-buckets") as sessions:
        async with sessions() as setup_session:
            setup_session.add(Establishment(id=tenant_id, name="Postgres Reports Tenant"))
            await setup_session.flush()
            setup_session.add_all(
                [
                    Call(
                        id=f"call_{uuid4().hex[:12]}",
                        establishment_id=tenant_id,
                        provider="fake",
                        direction="outbound",
                        from_e164="+15550000001",
                        to_e164="+15550000002",
                        status="completed",
                        started_at=datetime(2026, 9, 5, 12, 30, tzinfo=UTC),
                    ),
                    Call(
                        id=f"call_{uuid4().hex[:12]}",
                        establishment_id=tenant_id,
                        provider="fake",
                        direction="outbound",
                        from_e164="+15550000001",
                        to_e164="+15550000003",
                        status="completed",
                        started_at=datetime(2026, 9, 5, 1, 30, tzinfo=UTC),
                    ),
                ]
            )
            await setup_session.commit()

        async with sessions() as kathmandu_session:
            await kathmandu_session.execute(text("SET TIME ZONE 'Asia/Kathmandu'"))
            hourly = await report_service.call_volume(
                kathmandu_session,
                establishment_id=tenant_id,
                range_name="24h",
            )

        hourly_by_timestamp = {point.timestamp: point.value for point in hourly}
        assert hourly_by_timestamp[datetime(2026, 9, 5, 12, 0, tzinfo=UTC)] == 1

        async with sessions() as sao_paulo_session:
            await sao_paulo_session.execute(text("SET TIME ZONE 'America/Sao_Paulo'"))
            daily = await report_service.call_volume(
                sao_paulo_session,
                establishment_id=tenant_id,
                range_name="7d",
            )

        daily_by_timestamp = {point.timestamp: point.value for point in daily}
        assert daily_by_timestamp[datetime(2026, 9, 5, 0, 0, tzinfo=UTC)] == 2


@pytest.mark.integration
async def test_calls_report_postgresql_daily_breakdown_is_utc_when_session_timezone_changes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Daily calls-report buckets must stay UTC under non-UTC PostgreSQL sessions."""
    from control_plane.services import report_service as report_service_module

    monkeypatch.setattr(report_service_module, "datetime", _FrozenDateTime)
    tenant_id = f"est_{uuid4().hex[:12]}"
    async with _report_database("reports-calls-utc-days") as sessions:
        async with sessions() as setup_session:
            setup_session.add(Establishment(id=tenant_id, name="Postgres Calls Report Tenant"))
            await setup_session.flush()
            setup_session.add_all(
                [
                    Call(
                        id=f"call_{uuid4().hex[:12]}",
                        establishment_id=tenant_id,
                        provider="fake",
                        direction="outbound",
                        from_e164="+15550000001",
                        to_e164="+15550000002",
                        status="completed",
                        started_at=datetime(2026, 9, 5, 0, 30, tzinfo=UTC),
                        duration_seconds=0,
                    ),
                    Call(
                        id=f"call_{uuid4().hex[:12]}",
                        establishment_id=tenant_id,
                        provider="fake",
                        direction="outbound",
                        from_e164="+15550000001",
                        to_e164="+15550000003",
                        status="failed",
                        started_at=datetime(2026, 9, 4, 23, 30, tzinfo=UTC),
                        duration_seconds=None,
                    ),
                ]
            )
            await setup_session.commit()

        async with sessions() as kathmandu_session:
            await kathmandu_session.execute(text("SET TIME ZONE 'Asia/Kathmandu'"))
            report = await report_service.calls_report(
                kathmandu_session,
                establishment_id=tenant_id,
                days=2,
            )

        assert report.total_calls == 2
        by_day = {bucket.date: bucket for bucket in report.by_day}
        assert by_day[datetime(2026, 9, 4, 0, 0, tzinfo=UTC)].total_calls == 1
        assert by_day[datetime(2026, 9, 4, 0, 0, tzinfo=UTC)].avg_duration_seconds == 0.0
        assert by_day[datetime(2026, 9, 5, 0, 0, tzinfo=UTC)].total_calls == 1

        async with sessions() as sao_paulo_session:
            await sao_paulo_session.execute(text("SET TIME ZONE 'America/Sao_Paulo'"))
            sao_paulo_report = await report_service.calls_report(
                sao_paulo_session,
                establishment_id=tenant_id,
                days=2,
            )

        assert [bucket.date for bucket in sao_paulo_report.by_day] == [
            _FrozenDateTime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
            - timedelta(days=2),
            _FrozenDateTime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
            - timedelta(days=1),
            _FrozenDateTime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0),
        ]
