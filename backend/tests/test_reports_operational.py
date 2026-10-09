"""Operational reports tests."""

from __future__ import annotations

import csv
from datetime import UTC, datetime, timedelta, tzinfo
from io import StringIO
from typing import Self, cast

import pytest
from httpx import AsyncClient
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from control_plane.db.models.agent import Agent
from control_plane.db.models.call import Call, CallToolLog, HandoffRequest
from control_plane.db.models.establishment import Establishment
from control_plane.db.models.user import EstablishmentUser, User


class _FrozenDateTime(datetime):
    _now = datetime(2026, 9, 5, 12, 30, tzinfo=UTC)

    @classmethod
    def now(cls, tz: tzinfo | None = None) -> Self:
        if tz is None:
            return cast(Self, cls._now.replace(tzinfo=None))
        return cast(Self, cls._now.astimezone(tz))


class _MidnightTickDateTime(datetime):
    _calls = 0

    @classmethod
    def now(cls, tz: tzinfo | None = None) -> Self:
        values = (
            datetime(2026, 9, 5, 23, 59, 59, tzinfo=UTC),
            datetime(2026, 9, 6, 0, 0, 1, tzinfo=UTC),
        )
        value = values[min(cls._calls, len(values) - 1)]
        cls._calls += 1
        if tz is None:
            return cast(Self, value.replace(tzinfo=None))
        return cast(Self, value.astimezone(tz))


def _parse_utc(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(UTC)


async def _seed_reporting_data(
    session: AsyncSession, *, establishment_id: str, user_id: str
) -> None:
    now = datetime.now(UTC)
    establishment = Establishment(id=establishment_id, name="Report Clinic")
    user = User(
        id=user_id,
        email="report@example.com",
        hashed_password="hash",
        display_name="Reporter",
    )
    membership = EstablishmentUser(
        id="eu-report",
        establishment_id=establishment_id,
        user_id=user_id,
        role="admin",
    )
    call_one = Call(
        id="call-report-1",
        establishment_id=establishment_id,
        provider="twilio",
        direction="outbound",
        from_e164="+15550000001",
        to_e164="+15550000002",
        status="completed",
        campaign_id="cmp-report",
        started_at=now,
        duration_seconds=42,
    )
    call_two = Call(
        id="call-report-2",
        establishment_id=establishment_id,
        provider="meta",
        channel="whatsapp",
        direction="inbound",
        from_e164="+15550000003",
        to_e164="+15550000004",
        status="handoff",
        started_at=now,
    )
    tool_log = CallToolLog(
        id="tl-report",
        call_id=call_one.id,
        tool_name="get_customer_by_phone",
        arguments={},
        result={"success": True},
        occurred_at=now,
        duration_ms=12,
        idempotency_key="tl-report-key",
    )
    handoff = HandoffRequest(
        id="hof-report",
        establishment_id=establishment_id,
        call_id=call_two.id,
        idempotency_key="hof-report-key",
        status="queued",
        mode="warm_browser",
        fallback_mode="none",
        trace_id="trace-report",
        expires_at=now,
    )
    session.add_all([establishment, user, membership, call_one, call_two, tool_log, handoff])
    await session.flush()


async def test_operational_report_includes_provider_channel_campaign_handoff_and_tools(
    client: AsyncClient,
    db_session: AsyncSession,
    auth_headers: dict[str, str],
    establishment_id: str,
    user_id: str,
) -> None:
    await _seed_reporting_data(db_session, establishment_id=establishment_id, user_id=user_id)

    response = await client.get(
        "/api/v1/reports/operational",
        params={"establishment_id": establishment_id, "days": 1},
        headers=auth_headers,
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["by_provider"] == {"twilio": 1, "meta": 1}
    assert payload["by_channel"] == {"whatsapp": 1, "pstn": 1}
    assert payload["by_campaign"] == {"cmp-report": 1}
    assert payload["handoffs"] == {"queued": 1}
    assert payload["tools"][0]["tool_name"] == "get_customer_by_phone"


async def test_operational_report_includes_required_status_totals_and_excludes_other_tenants(
    monkeypatch: pytest.MonkeyPatch,
    client: AsyncClient,
    db_session: AsyncSession,
    auth_headers: dict[str, str],
    establishment_id: str,
    user_id: str,
) -> None:
    from control_plane.services import report_service as report_service_module

    monkeypatch.setattr(report_service_module, "datetime", _FrozenDateTime)
    now = _FrozenDateTime.now(UTC)
    other_establishment_id = "other-operational-est"
    db_session.add_all(
        [
            Establishment(id=establishment_id, name="Report Clinic"),
            Establishment(id=other_establishment_id, name="Other Report Clinic"),
            User(
                id=user_id,
                email="operational-totals@example.com",
                hashed_password="hash",
                display_name="Reporter",
            ),
            EstablishmentUser(
                id="eu-operational-totals",
                establishment_id=establishment_id,
                user_id=user_id,
                role="admin",
            ),
        ]
    )
    await db_session.flush()
    statuses = ["completed", "failed", "no_answer", "busy", "cancelled", "handoff"]
    db_session.add_all(
        [
            Call(
                id=f"call-operational-{status_name}",
                establishment_id=establishment_id,
                provider="twilio",
                direction="outbound",
                from_e164="+15550000001",
                to_e164=f"+1555000001{index}",
                status=status_name,
                started_at=now - timedelta(hours=1),
            )
            for index, status_name in enumerate(statuses)
        ]
        + [
            Call(
                id="call-operational-old",
                establishment_id=establishment_id,
                provider="twilio",
                direction="outbound",
                from_e164="+15550000001",
                to_e164="+15550000099",
                status="completed",
                started_at=now - timedelta(days=3),
            ),
            Call(
                id="call-operational-other-tenant",
                establishment_id=other_establishment_id,
                provider="twilio",
                direction="outbound",
                from_e164="+15550000001",
                to_e164="+15550000098",
                status="failed",
                started_at=now - timedelta(hours=1),
            ),
            Call(
                id="call-operational-future",
                establishment_id=establishment_id,
                provider="twilio",
                direction="outbound",
                from_e164="+15550000001",
                to_e164="+15550000097",
                status="completed",
                started_at=now + timedelta(seconds=1),
            ),
        ]
    )
    await db_session.flush()

    response = await client.get(
        "/api/v1/reports/operational",
        params={"establishment_id": establishment_id, "days": 1},
        headers=auth_headers,
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["total_calls"] == 6
    assert payload["completed_calls"] == 1
    assert payload["failed_calls"] == 1
    assert payload["by_status"] == {
        "completed": 1,
        "failed": 1,
        "no_answer": 1,
        "busy": 1,
        "cancelled": 1,
        "handoff": 1,
    }


async def test_dashboard_kpis_preserve_zero_sentiment(
    monkeypatch: pytest.MonkeyPatch,
    client: AsyncClient,
    db_session: AsyncSession,
    auth_headers: dict[str, str],
    establishment_id: str,
    user_id: str,
) -> None:
    from control_plane.api.routers import dashboard as dashboard_module

    monkeypatch.setattr(dashboard_module, "datetime", _FrozenDateTime)
    now = _FrozenDateTime.now(UTC)
    db_session.add_all(
        [
            Establishment(id=establishment_id, name="Zero Sentiment Clinic"),
            User(
                id=user_id,
                email="zero-sentiment@example.com",
                hashed_password="hash",
                display_name="Reporter",
            ),
            EstablishmentUser(
                id="eu-zero-sentiment",
                establishment_id=establishment_id,
                user_id=user_id,
                role="viewer",
            ),
            Call(
                id="call-zero-sentiment",
                establishment_id=establishment_id,
                provider="twilio",
                direction="outbound",
                from_e164="+15550000001",
                to_e164="+15550000002",
                status="completed",
                started_at=now - timedelta(hours=1),
                sentiment_score=0.0,
            ),
        ]
    )
    await db_session.flush()

    response = await client.get(
        "/api/v1/dashboard/kpis",
        params={"establishment_id": establishment_id, "days": 1},
        headers=auth_headers,
    )

    assert response.status_code == 200
    assert response.json()["sentiment_score"] == {
        "value": 0.0,
        "change": None,
        "trend": None,
    }


async def test_dashboard_kpis_omit_sentiment_when_all_values_are_null(
    monkeypatch: pytest.MonkeyPatch,
    client: AsyncClient,
    db_session: AsyncSession,
    auth_headers: dict[str, str],
    establishment_id: str,
    user_id: str,
) -> None:
    from control_plane.api.routers import dashboard as dashboard_module

    monkeypatch.setattr(dashboard_module, "datetime", _FrozenDateTime)
    now = _FrozenDateTime.now(UTC)
    db_session.add_all(
        [
            Establishment(id=establishment_id, name="Null Sentiment Clinic"),
            User(
                id=user_id,
                email="null-sentiment@example.com",
                hashed_password="hash",
                display_name="Reporter",
            ),
            EstablishmentUser(
                id="eu-null-sentiment",
                establishment_id=establishment_id,
                user_id=user_id,
                role="viewer",
            ),
            Call(
                id="call-null-sentiment",
                establishment_id=establishment_id,
                provider="twilio",
                direction="outbound",
                from_e164="+15550000001",
                to_e164="+15550000002",
                status="completed",
                started_at=now - timedelta(hours=1),
                sentiment_score=None,
            ),
        ]
    )
    await db_session.flush()

    response = await client.get(
        "/api/v1/dashboard/kpis",
        params={"establishment_id": establishment_id, "days": 1},
        headers=auth_headers,
    )

    assert response.status_code == 200
    assert response.json()["sentiment_score"] is None


async def test_dashboard_kpis_exclude_future_calls_from_current_window(
    monkeypatch: pytest.MonkeyPatch,
    client: AsyncClient,
    db_session: AsyncSession,
    auth_headers: dict[str, str],
    establishment_id: str,
    user_id: str,
) -> None:
    from control_plane.api.routers import dashboard as dashboard_module

    monkeypatch.setattr(dashboard_module, "datetime", _FrozenDateTime)
    now = _FrozenDateTime.now(UTC)
    db_session.add_all(
        [
            Establishment(id=establishment_id, name="Bounded KPI Clinic"),
            User(
                id=user_id,
                email="bounded-kpis@example.com",
                hashed_password="hash",
                display_name="Reporter",
            ),
            EstablishmentUser(
                id="eu-bounded-kpis",
                establishment_id=establishment_id,
                user_id=user_id,
                role="viewer",
            ),
            Call(
                id="call-kpi-now",
                establishment_id=establishment_id,
                provider="twilio",
                direction="outbound",
                from_e164="+15550000001",
                to_e164="+15550000002",
                status="completed",
                started_at=now - timedelta(hours=1),
                duration_seconds=10,
            ),
            Call(
                id="call-kpi-future",
                establishment_id=establishment_id,
                provider="twilio",
                direction="outbound",
                from_e164="+15550000001",
                to_e164="+15550000003",
                status="completed",
                started_at=now + timedelta(seconds=1),
                duration_seconds=999,
            ),
        ]
    )
    await db_session.flush()

    response = await client.get(
        "/api/v1/dashboard/kpis",
        params={"establishment_id": establishment_id, "days": 1},
        headers=auth_headers,
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["total_calls"]["value"] == 1
    assert payload["avg_call_duration"]["value"] == 10.0


async def test_calls_report_includes_real_daily_breakdown_and_filters_window_and_tenant(
    monkeypatch: pytest.MonkeyPatch,
    client: AsyncClient,
    db_session: AsyncSession,
    auth_headers: dict[str, str],
    establishment_id: str,
    user_id: str,
) -> None:
    from control_plane.services import report_service as report_service_module

    monkeypatch.setattr(report_service_module, "datetime", _FrozenDateTime)
    now = _FrozenDateTime.now(UTC)
    current_day = now.replace(hour=0, minute=0, second=0, microsecond=0)
    prior_day = current_day - timedelta(days=1)
    first_partial_day = current_day - timedelta(days=2)
    period_start = now - timedelta(days=2)
    other_establishment_id = "other-calls-report-est"
    db_session.add_all(
        [
            Establishment(id=establishment_id, name="Calls Report Clinic"),
            Establishment(id=other_establishment_id, name="Other Calls Report Clinic"),
            User(
                id=user_id,
                email="calls-report@example.com",
                hashed_password="hash",
                display_name="Reporter",
            ),
            EstablishmentUser(
                id="eu-calls-report",
                establishment_id=establishment_id,
                user_id=user_id,
                role="viewer",
            ),
        ]
    )
    await db_session.flush()
    db_session.add_all(
        [
            Call(
                id="call-report-prior-completed-zero",
                establishment_id=establishment_id,
                provider="twilio",
                direction="inbound",
                from_e164="+15550000001",
                to_e164="+15550000002",
                status="completed",
                started_at=prior_day + timedelta(hours=1),
                duration_seconds=0,
            ),
            Call(
                id="call-report-period-start",
                establishment_id=establishment_id,
                provider="twilio",
                direction="inbound",
                from_e164="+15550000001",
                to_e164="+15550000008",
                status="completed",
                started_at=period_start,
                duration_seconds=0,
            ),
            Call(
                id="call-report-today-failed-null",
                establishment_id=establishment_id,
                provider="twilio",
                direction="outbound",
                from_e164="+15550000001",
                to_e164="+15550000003",
                status="failed",
                started_at=now - timedelta(hours=1),
                duration_seconds=None,
            ),
            Call(
                id="call-report-today-busy",
                establishment_id=establishment_id,
                provider="twilio",
                direction="outbound",
                from_e164="+15550000001",
                to_e164="+15550000004",
                status="busy",
                started_at=now,
                duration_seconds=20,
            ),
            Call(
                id="call-report-future",
                establishment_id=establishment_id,
                provider="twilio",
                direction="outbound",
                from_e164="+15550000001",
                to_e164="+15550000005",
                status="completed",
                started_at=now + timedelta(seconds=1),
                duration_seconds=999,
            ),
            Call(
                id="call-report-old",
                establishment_id=establishment_id,
                provider="twilio",
                direction="inbound",
                from_e164="+15550000001",
                to_e164="+15550000006",
                status="completed",
                started_at=period_start - timedelta(microseconds=1),
                duration_seconds=999,
            ),
            Call(
                id="call-report-other-tenant",
                establishment_id=other_establishment_id,
                provider="twilio",
                direction="inbound",
                from_e164="+15550000001",
                to_e164="+15550000007",
                status="completed",
                started_at=now,
                duration_seconds=999,
            ),
        ]
    )
    await db_session.flush()

    response = await client.get(
        "/api/v1/reports/calls",
        params={"establishment_id": establishment_id, "days": 2},
        headers=auth_headers,
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["total_calls"] == 4
    assert payload["inbound_calls"] == 2
    assert payload["outbound_calls"] == 2
    assert payload["answered_calls"] == 2
    assert payload["missed_calls"] == 2
    assert payload["avg_duration_seconds"] == pytest.approx(20 / 3)
    assert payload["by_status"] == {"completed": 2, "failed": 1, "busy": 1}
    assert [_parse_utc(bucket["date"]) for bucket in payload["by_day"]] == [
        first_partial_day,
        prior_day,
        current_day,
    ]
    assert payload["by_day"][0] == {
        "date": payload["by_day"][0]["date"],
        "total_calls": 1,
        "answered_calls": 1,
        "missed_calls": 0,
        "avg_duration_seconds": 0.0,
    }
    assert payload["by_day"][1] == {
        "date": payload["by_day"][1]["date"],
        "total_calls": 1,
        "answered_calls": 1,
        "missed_calls": 0,
        "avg_duration_seconds": 0.0,
    }
    assert payload["by_day"][2] == {
        "date": payload["by_day"][2]["date"],
        "total_calls": 2,
        "answered_calls": 0,
        "missed_calls": 2,
        "avg_duration_seconds": 20.0,
    }


async def test_calls_report_empty_dataset_returns_zero_daily_buckets(
    monkeypatch: pytest.MonkeyPatch,
    client: AsyncClient,
    db_session: AsyncSession,
    auth_headers: dict[str, str],
    establishment_id: str,
    user_id: str,
) -> None:
    from control_plane.services import report_service as report_service_module

    monkeypatch.setattr(report_service_module, "datetime", _FrozenDateTime)
    now = _FrozenDateTime.now(UTC)
    current_day = now.replace(hour=0, minute=0, second=0, microsecond=0)
    prior_day = current_day - timedelta(days=1)
    first_partial_day = current_day - timedelta(days=2)
    db_session.add_all(
        [
            Establishment(id=establishment_id, name="Empty Calls Report Clinic"),
            User(
                id=user_id,
                email="empty-calls-report@example.com",
                hashed_password="hash",
                display_name="Reporter",
            ),
            EstablishmentUser(
                id="eu-empty-calls-report",
                establishment_id=establishment_id,
                user_id=user_id,
                role="viewer",
            ),
        ]
    )
    await db_session.flush()

    response = await client.get(
        "/api/v1/reports/calls",
        params={"establishment_id": establishment_id, "days": 2},
        headers=auth_headers,
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["total_calls"] == 0
    assert payload["avg_duration_seconds"] == 0.0
    assert payload["by_status"] == {}
    assert [_parse_utc(bucket["date"]) for bucket in payload["by_day"]] == [
        first_partial_day,
        prior_day,
        current_day,
    ]
    assert all(bucket["total_calls"] == 0 for bucket in payload["by_day"])
    assert all(bucket["avg_duration_seconds"] == 0.0 for bucket in payload["by_day"])


async def test_calls_report_uses_one_captured_window_across_midnight(
    monkeypatch: pytest.MonkeyPatch,
    client: AsyncClient,
    db_session: AsyncSession,
    auth_headers: dict[str, str],
    establishment_id: str,
    user_id: str,
) -> None:
    from control_plane.services import report_service as report_service_module

    _MidnightTickDateTime._calls = 0
    monkeypatch.setattr(report_service_module, "datetime", _MidnightTickDateTime)
    now = datetime(2026, 9, 5, 23, 59, 59, tzinfo=UTC)
    current_day = now.replace(hour=0, minute=0, second=0, microsecond=0)
    prior_day = current_day - timedelta(days=1)
    db_session.add_all(
        [
            Establishment(id=establishment_id, name="Midnight Calls Report Clinic"),
            User(
                id=user_id,
                email="midnight-calls-report@example.com",
                hashed_password="hash",
                display_name="Reporter",
            ),
            EstablishmentUser(
                id="eu-midnight-calls-report",
                establishment_id=establishment_id,
                user_id=user_id,
                role="viewer",
            ),
            Call(
                id="call-report-before-midnight",
                establishment_id=establishment_id,
                provider="twilio",
                direction="outbound",
                from_e164="+15550000001",
                to_e164="+15550000002",
                status="completed",
                started_at=now,
            ),
        ]
    )
    await db_session.flush()

    response = await client.get(
        "/api/v1/reports/calls",
        params={"establishment_id": establishment_id, "days": 1},
        headers=auth_headers,
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["total_calls"] == 1
    assert [_parse_utc(bucket["date"]) for bucket in payload["by_day"]] == [
        prior_day,
        current_day,
    ]
    assert payload["by_day"][-1]["total_calls"] == 1


async def test_operational_report_empty_aggregates_return_zero_totals(
    client: AsyncClient,
    db_session: AsyncSession,
    auth_headers: dict[str, str],
    establishment_id: str,
    user_id: str,
) -> None:
    db_session.add_all(
        [
            Establishment(id=establishment_id, name="Empty Report Clinic"),
            User(
                id=user_id,
                email="empty-operational@example.com",
                hashed_password="hash",
                display_name="Reporter",
            ),
            EstablishmentUser(
                id="eu-empty-operational",
                establishment_id=establishment_id,
                user_id=user_id,
                role="admin",
            ),
        ]
    )
    await db_session.flush()

    response = await client.get(
        "/api/v1/reports/operational",
        params={"establishment_id": establishment_id, "days": 1},
        headers=auth_headers,
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["total_calls"] == 0
    assert payload["completed_calls"] == 0
    assert payload["failed_calls"] == 0
    assert payload["by_status"] == {}
    assert payload["tools"] == []


async def test_calls_csv_is_tenant_scoped_and_bounded(
    client: AsyncClient,
    db_session: AsyncSession,
    auth_headers: dict[str, str],
    establishment_id: str,
    user_id: str,
) -> None:
    await _seed_reporting_data(db_session, establishment_id=establishment_id, user_id=user_id)

    response = await client.get(
        "/api/v1/reports/calls.csv",
        params={"establishment_id": establishment_id, "days": 1, "limit": 1},
        headers=auth_headers,
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/csv")
    assert response.headers["content-disposition"] == (
        f'attachment; filename="calls-{establishment_id[:12]}.csv"'
    )
    lines = response.text.strip().splitlines()
    assert len(lines) == 2
    assert lines[0].startswith("id,started_at,direction,provider,channel")


async def test_calls_csv_keeps_channel_independent_from_provider(
    client: AsyncClient,
    db_session: AsyncSession,
    auth_headers: dict[str, str],
    establishment_id: str,
    user_id: str,
) -> None:
    await _seed_reporting_data(db_session, establishment_id=establishment_id, user_id=user_id)

    response = await client.get(
        "/api/v1/reports/calls.csv",
        params={"establishment_id": establishment_id, "days": 1, "limit": 10},
        headers=auth_headers,
    )

    assert response.status_code == 200
    rows = list(csv.DictReader(StringIO(response.text)))
    channels_by_provider = {row["provider"]: row["channel"] for row in rows}
    assert channels_by_provider == {"twilio": "pstn", "meta": "whatsapp"}


async def test_calls_csv_preserves_zero_duration(
    monkeypatch: pytest.MonkeyPatch,
    client: AsyncClient,
    db_session: AsyncSession,
    auth_headers: dict[str, str],
    establishment_id: str,
    user_id: str,
) -> None:
    from control_plane.services import report_service as report_service_module

    monkeypatch.setattr(report_service_module, "datetime", _FrozenDateTime)
    now = _FrozenDateTime.now(UTC)
    db_session.add_all(
        [
            Establishment(id=establishment_id, name="Report Clinic"),
            User(
                id=user_id,
                email="zero-duration@example.com",
                hashed_password="hash",
                display_name="Reporter",
            ),
            EstablishmentUser(
                id="eu-zero-duration",
                establishment_id=establishment_id,
                user_id=user_id,
                role="admin",
            ),
            Call(
                id="call-zero-duration",
                establishment_id=establishment_id,
                provider="twilio",
                direction="outbound",
                from_e164="+15550000001",
                to_e164="+15550000002",
                status="completed",
                started_at=now,
                duration_seconds=0,
            ),
            Call(
                id="call-csv-future",
                establishment_id=establishment_id,
                provider="twilio",
                direction="outbound",
                from_e164="+15550000001",
                to_e164="+15550000003",
                status="completed",
                started_at=now + timedelta(seconds=1),
                duration_seconds=999,
            ),
        ]
    )
    await db_session.flush()

    response = await client.get(
        "/api/v1/reports/calls.csv",
        params={"establishment_id": establishment_id, "days": 1},
        headers=auth_headers,
    )

    assert response.status_code == 200
    rows = list(csv.DictReader(StringIO(response.text)))
    assert [row["id"] for row in rows] == ["call-zero-duration"]
    assert rows[0]["duration_seconds"] == "0"


async def test_agent_performance_totals_are_call_weighted_null_safe_and_tenant_scoped(
    monkeypatch: pytest.MonkeyPatch,
    client: AsyncClient,
    db_session: AsyncSession,
    auth_headers: dict[str, str],
    establishment_id: str,
    user_id: str,
) -> None:
    from control_plane.api.routers import reports as reports_module

    monkeypatch.setattr(reports_module, "datetime", _FrozenDateTime)
    now = _FrozenDateTime.now(UTC)
    other_establishment_id = "other-report-est"
    db_session.add_all(
        [
            Establishment(id=establishment_id, name="Report Clinic"),
            Establishment(id=other_establishment_id, name="Other Report Clinic"),
            User(
                id=user_id,
                email="agent-performance@example.com",
                hashed_password="hash",
                display_name="Reporter",
            ),
            EstablishmentUser(
                id="eu-agent-performance",
                establishment_id=establishment_id,
                user_id=user_id,
                role="admin",
            ),
            Agent(id="agt-report-a", establishment_id=establishment_id, name="Agent A"),
            Agent(id="agt-report-b", establishment_id=establishment_id, name="Agent B"),
            Agent(id="agt-report-other", establishment_id=other_establishment_id, name="Other"),
        ]
    )
    await db_session.flush()
    db_session.add_all(
        [
            Call(
                id="call-agent-a-1",
                establishment_id=establishment_id,
                agent_id="agt-report-a",
                provider="twilio",
                direction="outbound",
                from_e164="+15550000001",
                to_e164="+15550000002",
                status="completed",
                started_at=now,
                duration_seconds=10,
                sentiment_score=1.0,
            ),
            Call(
                id="call-agent-a-2",
                establishment_id=establishment_id,
                agent_id="agt-report-a",
                provider="twilio",
                direction="outbound",
                from_e164="+15550000001",
                to_e164="+15550000003",
                status="failed",
                started_at=now,
                duration_seconds=20,
                sentiment_score=1.0,
            ),
            Call(
                id="call-agent-a-3",
                establishment_id=establishment_id,
                agent_id="agt-report-a",
                provider="twilio",
                direction="outbound",
                from_e164="+15550000001",
                to_e164="+15550000004",
                status="completed",
                started_at=now,
                duration_seconds=None,
                sentiment_score=None,
            ),
            Call(
                id="call-agent-b-1",
                establishment_id=establishment_id,
                agent_id="agt-report-b",
                provider="twilio",
                direction="outbound",
                from_e164="+15550000001",
                to_e164="+15550000005",
                status="completed",
                started_at=now,
                duration_seconds=0,
                sentiment_score=0.0,
            ),
            Call(
                id="call-agent-other",
                establishment_id=other_establishment_id,
                agent_id="agt-report-other",
                provider="twilio",
                direction="outbound",
                from_e164="+15550000001",
                to_e164="+15550000006",
                status="completed",
                started_at=now,
                duration_seconds=999,
                sentiment_score=-1.0,
            ),
            Call(
                id="call-agent-future",
                establishment_id=establishment_id,
                agent_id="agt-report-a",
                provider="twilio",
                direction="outbound",
                from_e164="+15550000001",
                to_e164="+15550000007",
                status="completed",
                started_at=now + timedelta(seconds=1),
                duration_seconds=999,
                sentiment_score=-1.0,
            ),
        ]
    )
    await db_session.flush()

    response = await client.get(
        "/api/v1/reports/agent-performance",
        params={"establishment_id": establishment_id, "days": 1},
        headers=auth_headers,
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["totals"]["total_calls"] == 4
    assert payload["totals"]["answered_calls"] == 3
    assert payload["totals"]["avg_duration"] == 10.0
    assert payload["totals"]["avg_sentiment"] == pytest.approx(2 / 3)
    agents = {agent["agent_id"]: agent for agent in payload["agents"]}
    assert agents["agt-report-b"]["avg_duration_seconds"] == 0.0
    assert agents["agt-report-b"]["avg_sentiment_score"] == 0.0
    assert (
        await db_session.scalar(select(func.count(Call.id)).where(Call.establishment_id == establishment_id))
    ) == 5
