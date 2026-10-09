"""Dashboard call volume tests."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, tzinfo
from typing import Self, cast

import pytest
from httpx import AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession

from control_plane.db.models.call import Call
from control_plane.db.models.establishment import Establishment
from control_plane.db.models.user import EstablishmentUser, User


class _FrozenDateTime(datetime):
    _now = datetime(2026, 9, 5, 0, 30, tzinfo=UTC)

    @classmethod
    def now(cls, tz: tzinfo | None = None) -> Self:
        if tz is None:
            return cast(Self, cls._now.replace(tzinfo=None))
        return cast(Self, cls._now.astimezone(tz))


def _parse_utc(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00")).astimezone(UTC)


async def _seed_dashboard_user(
    session: AsyncSession,
    *,
    establishment_id: str,
    user_id: str,
) -> None:
    session.add_all(
        [
            Establishment(id=establishment_id, name="Dashboard Clinic"),
            User(
                id=user_id,
                email="dashboard@example.com",
                hashed_password="hash",
                display_name="Dashboard User",
            ),
            EstablishmentUser(
                id="eu-dashboard",
                establishment_id=establishment_id,
                user_id=user_id,
                role="viewer",
            ),
        ]
    )
    await session.flush()


async def test_dashboard_call_volume_returns_24_zero_filled_hourly_buckets(
    monkeypatch: pytest.MonkeyPatch,
    client: AsyncClient,
    db_session: AsyncSession,
    auth_headers: dict[str, str],
    establishment_id: str,
    user_id: str,
) -> None:
    from control_plane.services import report_service as report_service_module

    monkeypatch.setattr(report_service_module, "datetime", _FrozenDateTime)
    await _seed_dashboard_user(db_session, establishment_id=establishment_id, user_id=user_id)
    now = _FrozenDateTime.now(UTC)
    current_hour = now.replace(minute=0, second=0, microsecond=0)
    first_bucket = current_hour - timedelta(hours=23)
    other_establishment_id = "other-call-volume-est"
    db_session.add_all(
        [
            Establishment(id=other_establishment_id, name="Other Call Volume Clinic"),
            Call(
                id="call-volume-first",
                establishment_id=establishment_id,
                provider="twilio",
                direction="outbound",
                from_e164="+15550000001",
                to_e164="+15550000002",
                status="completed",
                started_at=first_bucket,
            ),
            Call(
                id="call-volume-current",
                establishment_id=establishment_id,
                provider="twilio",
                direction="outbound",
                from_e164="+15550000001",
                to_e164="+15550000003",
                status="failed",
                started_at=now,
            ),
            Call(
                id="call-volume-old",
                establishment_id=establishment_id,
                provider="twilio",
                direction="outbound",
                from_e164="+15550000001",
                to_e164="+15550000004",
                status="completed",
                started_at=first_bucket - timedelta(microseconds=1),
            ),
            Call(
                id="call-volume-future",
                establishment_id=establishment_id,
                provider="twilio",
                direction="outbound",
                from_e164="+15550000001",
                to_e164="+15550000005",
                status="completed",
                started_at=now + timedelta(hours=1),
            ),
            Call(
                id="call-volume-other-tenant",
                establishment_id=other_establishment_id,
                provider="twilio",
                direction="outbound",
                from_e164="+15550000001",
                to_e164="+15550000006",
                status="completed",
                started_at=now,
            ),
        ]
    )
    await db_session.flush()

    response = await client.get(
        "/api/v1/dashboard/call-volume",
        params={"establishment_id": establishment_id, "range": "24h"},
        headers=auth_headers,
    )

    assert response.status_code == 200
    payload = response.json()
    assert len(payload) == 24
    assert _parse_utc(payload[0]["timestamp"]) == first_bucket
    assert payload[0]["value"] == 1
    assert _parse_utc(payload[-1]["timestamp"]) == current_hour
    assert payload[-1]["value"] == 1
    assert sum(bucket["value"] for bucket in payload) == 2
    assert [_parse_utc(bucket["timestamp"]) for bucket in payload] == sorted(
        _parse_utc(bucket["timestamp"]) for bucket in payload
    )


async def test_dashboard_call_volume_returns_daily_ranges_and_zero_fill(
    monkeypatch: pytest.MonkeyPatch,
    client: AsyncClient,
    db_session: AsyncSession,
    auth_headers: dict[str, str],
    establishment_id: str,
    user_id: str,
) -> None:
    from control_plane.services import report_service as report_service_module

    monkeypatch.setattr(report_service_module, "datetime", _FrozenDateTime)
    await _seed_dashboard_user(db_session, establishment_id=establishment_id, user_id=user_id)
    now = _FrozenDateTime.now(UTC)
    current_day = now.replace(hour=0, minute=0, second=0, microsecond=0)
    first_bucket = current_day - timedelta(days=6)
    db_session.add(
        Call(
            id="call-volume-day",
            establishment_id=establishment_id,
            provider="twilio",
            direction="outbound",
            from_e164="+15550000001",
            to_e164="+15550000002",
            status="completed",
            started_at=now,
        )
    )
    await db_session.flush()

    response = await client.get(
        "/api/v1/dashboard/call-volume",
        params={"establishment_id": establishment_id, "range": "7d"},
        headers=auth_headers,
    )

    assert response.status_code == 200
    payload = response.json()
    assert len(payload) == 7
    assert _parse_utc(payload[0]["timestamp"]) == first_bucket
    assert payload[0]["value"] == 0
    assert _parse_utc(payload[-1]["timestamp"]) == current_day
    assert payload[-1]["value"] == 1
    assert sum(bucket["value"] for bucket in payload) == 1

    thirty_day_response = await client.get(
        "/api/v1/dashboard/call-volume",
        params={"establishment_id": establishment_id, "range": "30d"},
        headers=auth_headers,
    )
    assert thirty_day_response.status_code == 200
    assert len(thirty_day_response.json()) == 30


async def test_dashboard_call_volume_empty_dataset_returns_zero_buckets(
    monkeypatch: pytest.MonkeyPatch,
    client: AsyncClient,
    db_session: AsyncSession,
    auth_headers: dict[str, str],
    establishment_id: str,
    user_id: str,
) -> None:
    from control_plane.services import report_service as report_service_module

    monkeypatch.setattr(report_service_module, "datetime", _FrozenDateTime)
    await _seed_dashboard_user(db_session, establishment_id=establishment_id, user_id=user_id)

    response = await client.get(
        "/api/v1/dashboard/call-volume",
        params={"establishment_id": establishment_id, "range": "24h"},
        headers=auth_headers,
    )

    assert response.status_code == 200
    payload = response.json()
    assert len(payload) == 24
    assert all(bucket["value"] == 0 for bucket in payload)


async def test_dashboard_call_volume_rejects_unrelated_tenant_member(
    client: AsyncClient,
    db_session: AsyncSession,
    auth_headers: dict[str, str],
    establishment_id: str,
    user_id: str,
) -> None:
    other_establishment_id = "other-dashboard-est"
    db_session.add_all(
        [
            Establishment(id=establishment_id, name="Dashboard Clinic"),
            Establishment(id=other_establishment_id, name="Other Dashboard Clinic"),
            User(
                id=user_id,
                email="dashboard-denied@example.com",
                hashed_password="hash",
                display_name="Dashboard User",
            ),
            EstablishmentUser(
                id="eu-dashboard-other",
                establishment_id=other_establishment_id,
                user_id=user_id,
                role="viewer",
            ),
        ]
    )
    await db_session.flush()

    response = await client.get(
        "/api/v1/dashboard/call-volume",
        params={"establishment_id": establishment_id, "range": "24h"},
        headers=auth_headers,
    )

    assert response.status_code == 403


async def test_dashboard_call_volume_rejects_invalid_range(
    client: AsyncClient,
    db_session: AsyncSession,
    auth_headers: dict[str, str],
    establishment_id: str,
    user_id: str,
) -> None:
    await _seed_dashboard_user(db_session, establishment_id=establishment_id, user_id=user_id)

    response = await client.get(
        "/api/v1/dashboard/call-volume",
        params={"establishment_id": establishment_id, "range": "90d"},
        headers=auth_headers,
    )

    assert response.status_code == 422
