"""Operational reporting service."""

from __future__ import annotations

import csv
from datetime import UTC, datetime, timedelta
from io import StringIO
from typing import Any

from sqlalchemy import case, desc, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from control_plane.db.models.call import Call, CallToolLog, HandoffRequest
from control_plane.schemas.report import (
    CallsByDayBucket,
    CallsReport,
    CallVolumePoint,
    CallVolumeRange,
)

_COMPLETED_STATUS = "completed"
_FAILED_STATUS = "failed"
_DATETIME_TYPE = datetime


class ReportService:
    """Tenant-scoped operational analytics and exports."""

    async def operational_analytics(
        self, session: AsyncSession, *, establishment_id: str, days: int
    ) -> dict[str, Any]:
        now = datetime.now(UTC)
        period_start = now - timedelta(days=days)
        base_filter = (
            Call.establishment_id == establishment_id,
            Call.started_at >= period_start,
            Call.started_at <= now,
        )

        provider_rows = (
            await session.execute(
                select(Call.provider, func.count(Call.id))
                .where(*base_filter)
                .group_by(Call.provider)
            )
        ).all()
        channel_rows = (
            await session.execute(
                select(Call.channel, func.count(Call.id))
                .where(*base_filter)
                .group_by(Call.channel)
            )
        ).all()
        campaign_rows = (
            await session.execute(
                select(Call.campaign_id, func.count(Call.id))
                .where(*base_filter, Call.campaign_id.isnot(None))
                .group_by(Call.campaign_id)
            )
        ).all()
        handoff_rows = (
            await session.execute(
                select(HandoffRequest.status, func.count(HandoffRequest.id))
                .join(Call, Call.id == HandoffRequest.call_id)
                .where(*base_filter)
                .group_by(HandoffRequest.status)
            )
        ).all()
        status_rows = (
            await session.execute(
                select(Call.status, func.count(Call.id))
                .where(*base_filter)
                .group_by(Call.status)
            )
        ).all()
        tool_rows = (
            await session.execute(
                select(
                    CallToolLog.tool_name,
                    func.count(CallToolLog.id).label("total"),
                    func.count(case((CallToolLog.error.isnot(None), 1))).label("failed"),
                    func.avg(CallToolLog.duration_ms).label("avg_duration_ms"),
                )
                .join(Call, Call.id == CallToolLog.call_id)
                .where(*base_filter)
                .group_by(CallToolLog.tool_name)
            )
        ).all()

        by_provider = {row[0]: row[1] for row in provider_rows}
        by_channel = {row[0]: row[1] for row in channel_rows}
        by_status = {row[0]: row[1] for row in status_rows}
        return {
            "period_start": period_start.isoformat(),
            "period_end": now.isoformat(),
            "total_calls": sum(by_status.values()),
            "completed_calls": by_status.get(_COMPLETED_STATUS, 0),
            "failed_calls": by_status.get(_FAILED_STATUS, 0),
            "by_status": by_status,
            "by_channel": by_channel,
            "by_provider": by_provider,
            "by_campaign": {row[0]: row[1] for row in campaign_rows},
            "handoffs": {row[0]: row[1] for row in handoff_rows},
            "tools": [
                {
                    "tool_name": row.tool_name,
                    "total": row.total or 0,
                    "failed": row.failed or 0,
                    "avg_duration_ms": float(row.avg_duration_ms or 0),
                }
                for row in tool_rows
            ],
        }

    async def calls_csv(
        self, session: AsyncSession, *, establishment_id: str, days: int, limit: int
    ) -> str:
        now = datetime.now(UTC)
        period_start = now - timedelta(days=days)
        rows = (
            await session.execute(
                select(Call)
                .where(
                    Call.establishment_id == establishment_id,
                    Call.started_at >= period_start,
                    Call.started_at <= now,
                )
                .order_by(desc(Call.started_at), desc(Call.created_at))
                .limit(limit)
            )
        ).scalars().all()

        output = StringIO()
        writer = csv.DictWriter(
            output,
            fieldnames=[
                "id",
                "started_at",
                "direction",
                "provider",
                "channel",
                "status",
                "campaign_id",
                "lead_id",
                "duration_seconds",
                "sentiment_label",
            ],
        )
        writer.writeheader()
        for call in rows:
            writer.writerow(
                {
                    "id": call.id,
                    "started_at": call.started_at.isoformat() if call.started_at else "",
                    "direction": call.direction,
                    "provider": call.provider,
                    "channel": call.channel,
                    "status": call.status,
                    "campaign_id": call.campaign_id or "",
                    "lead_id": call.lead_id or "",
                    "duration_seconds": (
                        call.duration_seconds if call.duration_seconds is not None else ""
                    ),
                    "sentiment_label": call.sentiment_label or "",
                }
            )
        return output.getvalue()

    async def calls_report(
        self,
        session: AsyncSession,
        *,
        establishment_id: str,
        days: int,
    ) -> CallsReport:
        now = datetime.now(UTC)
        period_start = now - timedelta(days=days)
        base_filter = (
            Call.establishment_id == establishment_id,
            Call.started_at >= period_start,
            Call.started_at <= now,
        )

        stats_result = await session.execute(
            select(
                func.count(Call.id).label("total"),
                func.count(case((Call.direction == "inbound", 1))).label("inbound"),
                func.count(case((Call.direction == "outbound", 1))).label("outbound"),
                func.count(case((Call.status == "completed", 1))).label("answered"),
                func.count(case((Call.status.in_(["no_answer", "busy", "failed"]), 1))).label(
                    "missed"
                ),
                func.avg(Call.duration_seconds).label("avg_duration"),
            ).where(*base_filter)
        )
        stats = stats_result.one()

        status_result = await session.execute(
            select(Call.status, func.count(Call.id))
            .where(*base_filter)
            .group_by(Call.status)
        )
        by_status = {row[0]: row[1] for row in status_result.all()}
        by_day = await self._calls_by_day(
            session,
            base_filter=base_filter,
            period_start=period_start,
            period_end=now,
        )

        return CallsReport(
            period_start=period_start,
            period_end=now,
            total_calls=stats.total or 0,
            inbound_calls=stats.inbound or 0,
            outbound_calls=stats.outbound or 0,
            answered_calls=stats.answered or 0,
            missed_calls=stats.missed or 0,
            avg_duration_seconds=float(stats.avg_duration or 0),
            by_status=by_status,
            by_day=by_day,
        )

    async def call_volume(
        self,
        session: AsyncSession,
        *,
        establishment_id: str,
        range_name: CallVolumeRange,
    ) -> list[CallVolumePoint]:
        now = datetime.now(UTC)
        bucket_count, step, first_bucket = self._volume_window(now, range_name)
        bucket_lookup = {
            (first_bucket + (step * index)).isoformat(): 0 for index in range(bucket_count)
        }
        bucket_expression = self._bucket_expression(session, range_name)

        rows = (
            await session.execute(
                select(
                    bucket_expression.label("bucket"),
                    func.count(Call.id).label("value"),
                )
                .where(
                    Call.establishment_id == establishment_id,
                    Call.started_at >= first_bucket,
                    Call.started_at <= now,
                )
                .group_by(bucket_expression)
                .order_by(bucket_expression)
            )
        ).all()

        for row in rows:
            key = self._bucket_key(row.bucket, range_name)
            if key in bucket_lookup:
                bucket_lookup[key] = row.value or 0

        return [
            CallVolumePoint(timestamp=_DATETIME_TYPE.fromisoformat(timestamp), value=value)
            for timestamp, value in bucket_lookup.items()
        ]

    def _volume_window(
        self,
        now: datetime,
        range_name: CallVolumeRange,
    ) -> tuple[int, timedelta, datetime]:
        if range_name == "24h":
            current_bucket = now.replace(minute=0, second=0, microsecond=0)
            return 24, timedelta(hours=1), current_bucket - timedelta(hours=23)

        days = 7 if range_name == "7d" else 30
        current_bucket = now.replace(hour=0, minute=0, second=0, microsecond=0)
        return days, timedelta(days=1), current_bucket - timedelta(days=days - 1)

    def _bucket_expression(self, session: AsyncSession, range_name: CallVolumeRange) -> Any:
        bind = session.get_bind()
        dialect_name = bind.dialect.name if bind is not None else ""
        if dialect_name == "sqlite":
            if range_name == "24h":
                return func.strftime("%Y-%m-%dT%H:00:00+00:00", Call.started_at)
            return func.strftime("%Y-%m-%dT00:00:00+00:00", Call.started_at)

        precision = "hour" if range_name == "24h" else "day"
        return func.date_trunc(precision, Call.started_at, "UTC")

    def _bucket_key(self, bucket: Any, range_name: CallVolumeRange) -> str:
        if isinstance(bucket, str):
            return bucket

        if not isinstance(bucket, _DATETIME_TYPE):
            return str(bucket)

        bucket_dt = bucket
        if bucket_dt.tzinfo is None:
            bucket_dt = bucket_dt.replace(tzinfo=UTC)
        else:
            bucket_dt = bucket_dt.astimezone(UTC)

        if range_name == "24h":
            bucket_dt = bucket_dt.replace(minute=0, second=0, microsecond=0)
        else:
            bucket_dt = bucket_dt.replace(hour=0, minute=0, second=0, microsecond=0)
        return bucket_dt.isoformat()

    async def _calls_by_day(
        self,
        session: AsyncSession,
        *,
        base_filter: tuple[Any, ...],
        period_start: datetime,
        period_end: datetime,
    ) -> list[CallsByDayBucket]:
        first_day = period_start.astimezone(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
        last_day = period_end.astimezone(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
        day_count = (last_day - first_day).days + 1
        daily_lookup = {
            (first_day + timedelta(days=index)).isoformat(): CallsByDayBucket(
                date=first_day + timedelta(days=index),
                total_calls=0,
                answered_calls=0,
                missed_calls=0,
                avg_duration_seconds=0.0,
            )
            for index in range(day_count)
        }
        bucket_expression = self._bucket_expression(session, "7d")

        rows = (
            await session.execute(
                select(
                    bucket_expression.label("bucket"),
                    func.count(Call.id).label("total_calls"),
                    func.count(case((Call.status == "completed", 1))).label("answered_calls"),
                    func.count(case((Call.status.in_(["no_answer", "busy", "failed"]), 1))).label(
                        "missed_calls"
                    ),
                    func.avg(Call.duration_seconds).label("avg_duration_seconds"),
                )
                .where(*base_filter)
                .group_by(bucket_expression)
                .order_by(bucket_expression)
            )
        ).all()

        for row in rows:
            key = self._bucket_key(row.bucket, "7d")
            if key in daily_lookup:
                daily_lookup[key] = CallsByDayBucket(
                    date=_DATETIME_TYPE.fromisoformat(key),
                    total_calls=row.total_calls or 0,
                    answered_calls=row.answered_calls or 0,
                    missed_calls=row.missed_calls or 0,
                    avg_duration_seconds=float(row.avg_duration_seconds or 0),
                )

        return list(daily_lookup.values())


report_service = ReportService()
