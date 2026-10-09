"""Campaign service for progressive outbound dialing."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, cast
from uuid import UUID, uuid4, uuid5
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from sqlalchemy import Select, and_, func, or_, select, update
from sqlalchemy.dialects.postgresql import insert as postgresql_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.ext.asyncio import AsyncSession

from control_plane.config import settings
from control_plane.db.models.agent import Agent, AgentVersion
from control_plane.db.models.call import Call
from control_plane.db.models.campaign import (
    Campaign,
    CampaignAttempt,
    CampaignEnrollment,
    CampaignRun,
)
from control_plane.db.models.establishment import (
    Establishment,
    PhoneNumber,
)
from control_plane.db.models.lead import Lead
from control_plane.services.call_engine import (
    CallEngineClient,
    StartOutboundCallCommand,
    get_call_engine_client,
)
from control_plane.services.call_service import call_service
from control_plane.services.outbound_policy import evaluate_outbound_eligibility
from control_plane.services.service_timezone import pin_call_service_timezone

logger = logging.getLogger(__name__)

CAMPAIGN_NAMESPACE = UUID("55c707b1-18a9-4e89-a4de-205d4fbcc42e")
DAY_NAMES = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
TERMINAL_CALL_STATUSES = {"completed", "busy", "failed", "no_answer", "cancelled"}
_CAMPAIGN_ENROLLMENT_BATCH_SIZE = 500
_CAMPAIGN_PROCESS_LOCKS: dict[str, asyncio.Lock] = {}


class CampaignReservationCommitError(RuntimeError):
    """Raised when a campaign reservation cannot be durably committed before I/O."""


@dataclass(frozen=True)
class CampaignDispatchResult:
    """Summary for one campaign dispatch tick."""

    leased: int = 0
    dispatched: int = 0
    retried: int = 0
    failed: int = 0
    skipped: int = 0


class CampaignService:
    """Service for managing campaigns and dialing."""

    async def create_campaign(
        self,
        session: AsyncSession,
        establishment_id: str,
        name: str,
        agent_id: str,
        agent_version_id: str | None = None,
        provider: str = "twilio",
        channel: str = "pstn",
        profile_id: str | None = None,
        from_e164: str | None = None,
        lead_filter: dict[str, Any] | None = None,
        pace_config: dict[str, Any] | None = None,
        schedule: dict[str, Any] | None = None,
    ) -> Campaign:
        """Create a new campaign."""
        establishment = await session.scalar(
            select(Establishment).where(Establishment.id == establishment_id)
        )
        campaign = Campaign(
            id=f"cmp_{uuid4().hex[:12]}",
            establishment_id=establishment_id,
            name=name,
            agent_id=agent_id,
            agent_version_id=agent_version_id,
            provider=provider,
            channel=channel,
            profile_id=profile_id,
            from_e164=from_e164,
            lead_filter=lead_filter,
            pace_config=pace_config
            or {
                "calls_per_minute": settings.campaign_default_calls_per_minute,
                "max_concurrent": settings.campaign_default_max_concurrent,
            },
            schedule=schedule
            or {
                "timezone": establishment.timezone if establishment else "UTC",
                "days": ["mon", "tue", "wed", "thu", "fri"],
                "start": "09:00",
                "end": "18:00",
            },
            status="created",
        )
        session.add(campaign)
        await session.flush()
        return campaign

    async def get_campaign(self, session: AsyncSession, campaign_id: str) -> Campaign | None:
        """Get a campaign by ID."""
        campaign = await session.scalar(select(Campaign).where(Campaign.id == campaign_id))
        return campaign

    async def get_campaigns(
        self,
        session: AsyncSession,
        establishment_id: str | None = None,
        status: str | None = None,
    ) -> list[Campaign]:
        """Get campaigns, optionally scoped to an establishment."""
        query = select(Campaign)
        if establishment_id is not None:
            query = query.where(Campaign.establishment_id == establishment_id)
        if status:
            query = query.where(Campaign.status == status)
        query = query.order_by(Campaign.created_at.desc())
        result = await session.execute(query)
        return list(result.scalars().all())

    async def enroll_leads(
        self,
        session: AsyncSession,
        campaign_id: str,
        lead_filter: dict[str, Any] | None = None,
    ) -> int:
        """Enroll leads into a campaign based on filter."""
        campaign = await self.get_campaign(session, campaign_id)
        if not campaign:
            raise ValueError(f"Campaign {campaign_id} not found")

        lead_conditions = [
            Lead.establishment_id == campaign.establishment_id,
            Lead.status.in_(["new", "contacted", "qualified"]),
        ]
        filter_criteria = lead_filter or campaign.lead_filter or {}
        if filter_criteria.get("status"):
            lead_conditions.append(Lead.status == filter_criteria["status"])
        if filter_criteria.get("source"):
            lead_conditions.append(Lead.source == filter_criteria["source"])
        lead_conditions.append(
            ~select(CampaignEnrollment.id)
            .where(
                CampaignEnrollment.campaign_id == campaign_id,
                CampaignEnrollment.lead_id == Lead.id,
            )
            .exists()
        )

        enrolled = 0
        while True:
            lead_ids = list(
                (
                    await session.scalars(
                        select(Lead.id)
                        .where(*lead_conditions)
                        .order_by(Lead.created_at.asc(), Lead.id.asc())
                        .limit(_CAMPAIGN_ENROLLMENT_BATCH_SIZE)
                    )
                ).all()
            )
            if not lead_ids:
                break
            rows = [
                {
                    "id": f"enr_{uuid4().hex[:12]}",
                    "campaign_id": campaign_id,
                    "lead_id": lead_id,
                    "status": "pending",
                    "max_attempts": 3,
                }
                for lead_id in lead_ids
            ]
            enrolled += await self._insert_campaign_enrollments(session, rows)
            if len(lead_ids) < _CAMPAIGN_ENROLLMENT_BATCH_SIZE:
                break

        await session.execute(
            update(Campaign)
            .where(Campaign.id == campaign_id)
            .values(total_leads=Campaign.total_leads + enrolled)
        )
        await session.flush()
        return enrolled

    async def _insert_campaign_enrollments(
        self,
        session: AsyncSession,
        rows: list[dict[str, Any]],
    ) -> int:
        dialect = session.get_bind().dialect.name
        table: Any = CampaignEnrollment.__table__
        statement: Any
        if dialect == "postgresql":
            statement = (
                postgresql_insert(table)
                .values(rows)
                .on_conflict_do_nothing(index_elements=["campaign_id", "lead_id"])
            )
        elif dialect == "sqlite":
            statement = (
                sqlite_insert(table)
                .values(rows)
                .on_conflict_do_nothing(index_elements=["campaign_id", "lead_id"])
            )
        else:
            statement = table.insert().values(rows)
        result: Any = await session.execute(statement)
        return max(int(result.rowcount or 0), 0)

    async def start_campaign(self, session: AsyncSession, campaign_id: str) -> Campaign | None:
        """Start a campaign."""
        campaign = await self.get_campaign(session, campaign_id)
        if not campaign:
            return None
        campaign = await self._lock_campaign_for_update(session, campaign)
        if campaign is None:
            return None
        if campaign.status not in ["created", "paused"]:
            raise ValueError(f"Cannot start campaign in status {campaign.status}")
        establishment = await session.scalar(
            select(Establishment).where(
                Establishment.id == campaign.establishment_id,
                Establishment.is_active.is_(True),
            )
        )
        if establishment is None:
            raise ValueError("Establishment is unavailable")
        if not self._campaign_live_enabled():
            raise ValueError("Campaign dialer is not approved for live dispatch")
        if not self.is_valid_schedule(campaign.schedule):
            raise ValueError("Campaign schedule is invalid")
        if campaign.status == "created":
            await self.enroll_leads(session, campaign_id)
        await self._validate_campaign_ready(session, campaign)

        campaign.status = "running"
        campaign.started_at = campaign.started_at or datetime.now(UTC)
        session.add(
            CampaignRun(
                id=f"run_{uuid4().hex[:12]}",
                campaign_id=campaign_id,
                started_at=datetime.now(UTC),
                status="running",
            )
        )
        await session.flush()
        return campaign

    async def pause_campaign(self, session: AsyncSession, campaign_id: str) -> Campaign | None:
        """Pause a campaign."""
        campaign = await self.get_campaign(session, campaign_id)
        if not campaign:
            return None
        campaign = await self._lock_campaign_for_update(session, campaign)
        if campaign is None:
            return None
        if campaign.status != "running":
            raise ValueError(f"Cannot pause campaign in status {campaign.status}")
        campaign.status = "paused"
        await session.flush()
        return campaign

    async def cancel_campaign(self, session: AsyncSession, campaign_id: str) -> Campaign | None:
        """Cancel a campaign and skip pending future attempts without touching active calls."""
        campaign = await self.get_campaign(session, campaign_id)
        if not campaign:
            return None
        campaign = await self._lock_campaign_for_update(session, campaign)
        if campaign is None:
            return None
        if campaign.status in {"completed", "cancelled"}:
            raise ValueError(f"Cannot cancel campaign in status {campaign.status}")

        campaign.status = "cancelled"
        campaign.completed_at = campaign.completed_at or datetime.now(UTC)
        await session.execute(
            update(CampaignEnrollment)
            .where(
                CampaignEnrollment.campaign_id == campaign_id,
                CampaignEnrollment.status.in_(["pending", "retry"]),
            )
            .values(
                status="skipped",
                locked_until=None,
                lease_owner=None,
                last_error="campaign_cancelled",
            )
        )
        await session.execute(
            update(CampaignRun)
            .where(CampaignRun.campaign_id == campaign_id, CampaignRun.status == "running")
            .values(status="completed", ended_at=campaign.completed_at)
        )
        await session.flush()
        return campaign

    async def dispatch_due_campaign(
        self,
        session: AsyncSession,
        campaign: Campaign,
        *,
        worker_id: str,
        now: datetime | None = None,
        engine_client: CallEngineClient | None = None,
    ) -> CampaignDispatchResult:
        """Lease and dispatch due campaign enrollments."""
        now = now or datetime.now(UTC)
        locked_campaign = await self._lock_campaign_for_dispatch(session, campaign)
        if locked_campaign is None:
            return CampaignDispatchResult()
        campaign = locked_campaign
        if campaign.status != "running":
            return CampaignDispatchResult()
        if not self._campaign_live_enabled():
            return CampaignDispatchResult()
        if not self.is_within_schedule(campaign.schedule, now=now):
            return CampaignDispatchResult()
        await self._normalize_active_dispatched_enrollments(session, campaign)
        await self.recover_expired_leases(session, campaign, now=now)

        capacity = await self._available_capacity(session, campaign, now=now)
        if capacity <= 0:
            return CampaignDispatchResult()

        due = await self.lease_due_enrollments(
            session,
            campaign,
            limit=capacity,
            worker_id=worker_id,
            now=now,
        )
        dispatched = 0
        failed = 0
        retried = 0
        skipped = 0
        due_ids = [enrollment.id for enrollment, _lead in due]
        for enrollment_id in due_ids:
            current = await self._current_dispatch_candidate(
                session,
                campaign_id=campaign.id,
                enrollment_id=enrollment_id,
                worker_id=worker_id,
                now=now,
            )
            if current is None:
                refreshed_campaign = await self._refresh_campaign(
                    session, campaign.id, for_update=True
                )
                if refreshed_campaign is not None and refreshed_campaign.status != "running":
                    recovered = await self._recover_owned_predispatch_leases_for_stopped_campaign(
                        session,
                        campaign=refreshed_campaign,
                        worker_id=worker_id,
                    )
                    if refreshed_campaign.status == "cancelled":
                        skipped += recovered
                    await session.commit()
                    break
                continue
            campaign, enrollment, lead = current
            skip_reason = await self._skip_reason(session, campaign, lead)
            if skip_reason:
                await self.mark_enrollment_skipped(session, enrollment, skip_reason)
                skipped += 1
                continue
            try:
                await self.dispatch_enrollment(
                    session,
                    campaign,
                    enrollment,
                    lead,
                    now=now,
                    engine_client=engine_client,
                )
                dispatched += 1
            except CampaignReservationCommitError:
                raise
            except Exception as exc:
                logger.warning(
                    "Campaign %s enrollment %s dispatch failed: %s",
                    campaign.id,
                    enrollment.id,
                    type(exc).__name__,
                )
                if enrollment.status == "in_progress" and enrollment.last_call_id:
                    await self._mark_current_attempt(
                        session,
                        enrollment=enrollment,
                        status="dispatch_failed",
                        error=str(exc),
                        next_attempt_at=None,
                        locked_until=None,
                    )
                else:
                    await self.mark_enrollment_retry(
                        session, campaign, enrollment, str(exc), now=now
                    )
                    retried += 1
                failed += 1
        campaign = await self._refresh_campaign(session, campaign.id, for_update=True) or campaign
        await self._complete_campaign_if_finished(session, campaign, now=now)
        return CampaignDispatchResult(
            leased=len(due),
            dispatched=dispatched,
            retried=retried,
            failed=failed,
            skipped=skipped,
        )

    async def process_campaign(
        self,
        session: AsyncSession,
        campaign: Campaign,
        *,
        engine_client: CallEngineClient | None = None,
    ) -> CampaignDispatchResult:
        """Compatibility entry point for dispatching one campaign."""
        lock = _CAMPAIGN_PROCESS_LOCKS.setdefault(campaign.id, asyncio.Lock())
        async with lock:
            return await self.dispatch_due_campaign(
                session,
                campaign,
                worker_id="control-plane-worker",
                now=datetime.now(UTC),
                engine_client=engine_client,
            )

    async def process_due_campaigns(self, session: AsyncSession) -> CampaignDispatchResult:
        """Process all running campaigns for one worker tick."""
        now = datetime.now(UTC)
        await self.reconcile_terminal_enrollments(session, now=now)
        campaigns = await self.get_campaigns(session, None, status="running")
        total = CampaignDispatchResult()
        for campaign in campaigns:
            result = await self.dispatch_due_campaign(
                session,
                campaign,
                worker_id="control-plane-worker",
                now=now,
            )
            total = CampaignDispatchResult(
                leased=total.leased + result.leased,
                dispatched=total.dispatched + result.dispatched,
                retried=total.retried + result.retried,
                failed=total.failed + result.failed,
                skipped=total.skipped + result.skipped,
            )
        return total

    async def lease_due_enrollments(
        self,
        session: AsyncSession,
        campaign: Campaign,
        *,
        limit: int,
        worker_id: str,
        now: datetime | None = None,
    ) -> list[tuple[CampaignEnrollment, Lead]]:
        """Lease due enrollments for one worker tick."""
        now = now or datetime.now(UTC)
        expires_at = now + timedelta(seconds=settings.campaign_lease_seconds)
        statement: Select[tuple[CampaignEnrollment, Lead]] = (
            select(CampaignEnrollment, Lead)
            .join(Lead, Lead.id == CampaignEnrollment.lead_id)
            .where(
                CampaignEnrollment.campaign_id == campaign.id,
                CampaignEnrollment.status.in_(["pending", "retry"]),
                or_(
                    CampaignEnrollment.next_attempt_at.is_(None),
                    CampaignEnrollment.next_attempt_at <= now,
                ),
                or_(
                    CampaignEnrollment.locked_until.is_(None),
                    CampaignEnrollment.locked_until <= now,
                ),
                CampaignEnrollment.attempts < CampaignEnrollment.max_attempts,
            )
            .order_by(
                CampaignEnrollment.next_attempt_at.asc().nullsfirst(),
                CampaignEnrollment.created_at.asc(),
            )
            .limit(limit)
        )
        if session.get_bind().dialect.name == "postgresql":
            statement = statement.with_for_update(skip_locked=True)
        result = await session.execute(statement)
        rows = [(enrollment, lead) for enrollment, lead in result.all()]
        for enrollment, _lead in rows:
            enrollment.status = "in_progress"
            enrollment.attempts += 1
            enrollment.last_attempt_at = now
            enrollment.locked_until = expires_at
            enrollment.lease_owner = worker_id
        for enrollment, lead in rows:
            await self._upsert_campaign_attempt(
                session,
                campaign=campaign,
                enrollment=enrollment,
                lead=lead,
                attempt_number=enrollment.attempts,
                idempotency_key=self._attempt_idempotency_key(
                    campaign.id,
                    enrollment.id,
                    enrollment.attempts,
                ),
                status="leased",
                from_e164=campaign.from_e164,
                call_id=None,
                error=None,
                lease_owner=worker_id,
                locked_until=expires_at,
                next_attempt_at=enrollment.next_attempt_at,
            )
        await session.flush()
        return rows

    async def recover_expired_leases(
        self,
        session: AsyncSession,
        campaign: Campaign,
        *,
        now: datetime | None = None,
    ) -> int:
        """Return abandoned pre-dispatch leases to the retry queue."""
        now = now or datetime.now(UTC)
        result = await session.execute(
            select(CampaignEnrollment).where(
                CampaignEnrollment.campaign_id == campaign.id,
                CampaignEnrollment.status == "in_progress",
                CampaignEnrollment.last_call_id.is_(None),
                CampaignEnrollment.locked_until.is_not(None),
                CampaignEnrollment.locked_until <= now,
            )
        )
        enrollments = list(result.scalars().all())
        for enrollment in enrollments:
            enrollment.locked_until = None
            enrollment.lease_owner = None
            enrollment.last_error = "lease_expired"
            if enrollment.attempts >= enrollment.max_attempts:
                enrollment.status = "failed"
                enrollment.next_attempt_at = None
            else:
                enrollment.status = "retry"
                enrollment.next_attempt_at = now
            await self._mark_current_attempt(
                session,
                enrollment=enrollment,
                status=enrollment.status,
                error="lease_expired",
                next_attempt_at=enrollment.next_attempt_at,
                locked_until=None,
            )
        await session.flush()
        return len(enrollments)

    async def heartbeat_leases(
        self,
        session: AsyncSession,
        *,
        campaign_id: str,
        worker_id: str,
        now: datetime | None = None,
    ) -> int:
        """Extend active leases held by one worker."""
        now = now or datetime.now(UTC)
        locked_until = now + timedelta(seconds=settings.campaign_lease_seconds)
        result = await session.execute(
            update(CampaignEnrollment)
            .where(
                CampaignEnrollment.campaign_id == campaign_id,
                CampaignEnrollment.status == "in_progress",
                CampaignEnrollment.lease_owner == worker_id,
                CampaignEnrollment.locked_until.is_not(None),
                CampaignEnrollment.locked_until > now,
            )
            .values(locked_until=locked_until)
            .execution_options(synchronize_session=False)
        )
        await session.execute(
            update(CampaignAttempt)
            .where(
                CampaignAttempt.campaign_id == campaign_id,
                CampaignAttempt.status.in_(["leased", "dispatching"]),
                CampaignAttempt.lease_owner == worker_id,
                CampaignAttempt.locked_until.is_not(None),
                CampaignAttempt.locked_until > now,
            )
            .values(locked_until=locked_until)
        )
        await session.flush()
        return int(getattr(result, "rowcount", 0) or 0)

    async def dispatch_enrollment(
        self,
        session: AsyncSession,
        campaign: Campaign,
        enrollment: CampaignEnrollment,
        lead: Lead,
        *,
        now: datetime | None = None,
        engine_client: CallEngineClient | None = None,
    ) -> Call:
        """Reserve and dispatch one campaign call idempotently."""
        now = now or datetime.now(UTC)
        version = await self._resolve_campaign_agent_version(session, campaign)
        idempotency_key = self._attempt_idempotency_key(
            campaign.id,
            enrollment.id,
            enrollment.attempts,
        )
        product_call_id = str(uuid5(CAMPAIGN_NAMESPACE, f"product:{idempotency_key}"))
        trace_id = f"trace_{uuid5(CAMPAIGN_NAMESPACE, f'trace:{idempotency_key}').hex}"
        context = self._campaign_context(campaign, lead)
        from_e164 = await self._resolve_from_e164(session, campaign)
        fingerprint = self._dispatch_fingerprint(campaign, lead, version, context, from_e164)
        attempt = await self._upsert_campaign_attempt(
            session,
            campaign=campaign,
            enrollment=enrollment,
            lead=lead,
            attempt_number=enrollment.attempts,
            idempotency_key=idempotency_key,
            status="dispatching",
            from_e164=from_e164,
            call_id=None,
            error=None,
            lease_owner=enrollment.lease_owner,
            locked_until=enrollment.locked_until,
            next_attempt_at=enrollment.next_attempt_at,
        )

        call, _created = await call_service.reserve_outbound_call(
            session,
            establishment_id=campaign.establishment_id,
            provider=campaign.provider,
            from_e164=from_e164,
            to_e164=lead.phone_e164,
            agent_id=campaign.agent_id,
            agent_version_id=version.id,
            campaign_id=campaign.id,
            lead_id=lead.id,
            product_call_id=product_call_id,
            idempotency_key=idempotency_key,
            request_fingerprint=fingerprint,
            channel=campaign.channel,
        )
        attempt.call_id = call.id
        enrollment.last_call_id = call.id
        service_timezone = await pin_call_service_timezone(session, call, new_call=_created)
        call = await call_service.mark_outbound_dispatching(session, call)
        await session.flush()
        try:
            await session.commit()
        except Exception as exc:
            await session.rollback()
            raise CampaignReservationCommitError("reservation_commit_failed") from exc

        engine = engine_client or get_call_engine_client()
        try:
            engine_result = await engine.start_outbound_call(
                StartOutboundCallCommand(
                    product_call_id=product_call_id,
                    tenant_id=campaign.establishment_id,
                    agent_id=campaign.agent_id,
                    agent_version_id=version.id,
                    to_number=lead.phone_e164,
                    from_number=from_e164,
                    trace_id=trace_id,
                    objective=version.prompt[:4096],
                    context=context,
                    service_timezone=service_timezone,
                    metadata={
                        "campaign_id": campaign.id,
                        "enrollment_id": enrollment.id,
                        "lead_id": lead.id,
                        "channel": campaign.channel,
                        "provider": campaign.provider,
                        "profile_id": campaign.profile_id,
                    },
                ),
                idempotency_key=str(uuid5(CAMPAIGN_NAMESPACE, f"engine:{idempotency_key}")),
            )
        except Exception as exc:
            call, attempt, enrollment, _lead, _campaign = await self._refresh_dispatch_records(
                session,
                call_id=call.id,
                attempt_id=attempt.id,
                enrollment_id=enrollment.id,
                lead_id=lead.id,
                campaign_id=campaign.id,
            )
            await call_service.mark_outbound_dispatch_failed(
                session,
                call,
                error=type(exc).__name__,
            )
            attempt.status = "dispatch_failed"
            attempt.call_id = call.id
            attempt.last_error = str(exc)[:255]
            attempt.next_attempt_at = None
            attempt.locked_until = None
            attempt.lease_owner = None
            enrollment.last_call_id = call.id
            enrollment.locked_until = None
            enrollment.lease_owner = None
            enrollment.last_error = str(exc)[:255]
            await session.flush()
            await session.commit()
            raise
        call, attempt, enrollment, lead, campaign = await self._refresh_dispatch_records(
            session,
            call_id=call.id,
            attempt_id=attempt.id,
            enrollment_id=enrollment.id,
            lead_id=lead.id,
            campaign_id=campaign.id,
        )
        if engine_result.provider != campaign.provider:
            await call_service.mark_outbound_dispatch_failed(
                session,
                call,
                error="campaign_provider_mismatch",
            )
            attempt.status = "dispatch_failed"
            attempt.last_error = "campaign_provider_mismatch"
            attempt.next_attempt_at = None
            attempt.locked_until = None
            attempt.lease_owner = None
            enrollment.status = "in_progress"
            enrollment.next_attempt_at = None
            enrollment.locked_until = None
            enrollment.lease_owner = None
            enrollment.last_error = "campaign_provider_mismatch"
            await session.flush()
            await session.commit()
            raise ValueError("Campaign provider changed during dispatch")
        if engine_result.accepted_pending:
            call = await call_service.mark_outbound_dispatch_pending(
                session,
                call,
                engine_call_id=engine_result.engine_call_id,
                provider=engine_result.provider,
                engine_status=engine_result.status,
            )
        else:
            call = await call_service.mark_outbound_dispatch_accepted(
                session,
                call,
                engine_call_id=engine_result.engine_call_id,
                provider=engine_result.provider,
                provider_call_sid=engine_result.provider_call_sid,
                engine_status=engine_result.status,
                dispatched_at=engine_result.created_at,
            )

        attempt.status = "dispatched"
        attempt.call_id = call.id
        attempt.last_error = None
        enrollment.last_call_id = call.id
        enrollment.status = "in_progress"
        enrollment.next_attempt_at = None
        enrollment.locked_until = None
        enrollment.lease_owner = None
        enrollment.last_error = None
        attempt.next_attempt_at = None
        attempt.locked_until = None
        attempt.lease_owner = None
        campaign.leads_contacted += 1
        lead.last_contacted_at = now
        lead.last_call_id = call.id
        lead.total_calls += 1
        if lead.status == "new":
            lead.status = "contacted"
        await session.flush()
        await session.commit()
        return call

    async def _current_dispatch_candidate(
        self,
        session: AsyncSession,
        *,
        campaign_id: str,
        enrollment_id: str,
        worker_id: str,
        now: datetime,
    ) -> tuple[Campaign, CampaignEnrollment, Lead] | None:
        campaign = await self._refresh_campaign(session, campaign_id, for_update=True)
        if campaign is None or campaign.status != "running":
            return None
        statement: Select[tuple[CampaignEnrollment, Lead]] = (
            select(CampaignEnrollment, Lead)
            .join(Lead, Lead.id == CampaignEnrollment.lead_id)
            .where(
                CampaignEnrollment.id == enrollment_id,
                CampaignEnrollment.campaign_id == campaign_id,
                CampaignEnrollment.status == "in_progress",
                CampaignEnrollment.lease_owner == worker_id,
                CampaignEnrollment.last_call_id.is_(None),
                CampaignEnrollment.locked_until.is_not(None),
                CampaignEnrollment.locked_until > now,
            )
            .execution_options(populate_existing=True)
        )
        if session.get_bind().dialect.name == "postgresql":
            statement = statement.with_for_update()
        row = (await session.execute(statement)).one_or_none()
        if row is None:
            return None
        enrollment, lead = row
        return campaign, enrollment, lead

    async def _refresh_campaign(
        self,
        session: AsyncSession,
        campaign_id: str,
        *,
        for_update: bool = False,
    ) -> Campaign | None:
        statement: Select[tuple[Campaign]] = (
            select(Campaign)
            .where(Campaign.id == campaign_id)
            .execution_options(populate_existing=True)
        )
        if for_update and session.get_bind().dialect.name == "postgresql":
            statement = statement.with_for_update()
        return cast(Campaign | None, await session.scalar(statement))

    async def _refresh_dispatch_records(
        self,
        session: AsyncSession,
        *,
        call_id: str,
        attempt_id: str,
        enrollment_id: str,
        lead_id: str,
        campaign_id: str,
    ) -> tuple[Call, CampaignAttempt, CampaignEnrollment, Lead, Campaign]:
        call_statement: Select[tuple[Call]] = (
            select(Call).where(Call.id == call_id).execution_options(populate_existing=True)
        )
        attempt_statement: Select[tuple[CampaignAttempt]] = (
            select(CampaignAttempt)
            .where(CampaignAttempt.id == attempt_id)
            .execution_options(populate_existing=True)
        )
        enrollment_statement: Select[tuple[CampaignEnrollment]] = (
            select(CampaignEnrollment)
            .where(CampaignEnrollment.id == enrollment_id)
            .execution_options(populate_existing=True)
        )
        lead_statement: Select[tuple[Lead]] = (
            select(Lead).where(Lead.id == lead_id).execution_options(populate_existing=True)
        )
        if session.get_bind().dialect.name == "postgresql":
            call_statement = call_statement.with_for_update()
            attempt_statement = attempt_statement.with_for_update()
            enrollment_statement = enrollment_statement.with_for_update()
            lead_statement = lead_statement.with_for_update()
        call = await session.scalar(call_statement)
        attempt = await session.scalar(attempt_statement)
        enrollment = await session.scalar(enrollment_statement)
        lead = await session.scalar(lead_statement)
        campaign = await self._refresh_campaign(session, campaign_id, for_update=True)
        if (
            call is None
            or attempt is None
            or enrollment is None
            or lead is None
            or campaign is None
        ):
            raise ValueError("Campaign dispatch reservation disappeared")
        return call, attempt, enrollment, lead, campaign

    async def _recover_owned_predispatch_leases_for_stopped_campaign(
        self,
        session: AsyncSession,
        *,
        campaign: Campaign,
        worker_id: str,
    ) -> int:
        statement: Select[tuple[CampaignEnrollment]] = (
            select(CampaignEnrollment)
            .where(
                CampaignEnrollment.campaign_id == campaign.id,
                CampaignEnrollment.status == "in_progress",
                CampaignEnrollment.lease_owner == worker_id,
                CampaignEnrollment.last_call_id.is_(None),
            )
            .execution_options(populate_existing=True)
        )
        if session.get_bind().dialect.name == "postgresql":
            statement = statement.with_for_update()
        result = await session.execute(statement)
        enrollments = list(result.scalars().all())
        for enrollment in enrollments:
            attempt = await session.scalar(
                select(CampaignAttempt).where(
                    CampaignAttempt.campaign_id == campaign.id,
                    CampaignAttempt.enrollment_id == enrollment.id,
                    CampaignAttempt.attempt_number == enrollment.attempts,
                )
            )
            prior_next_attempt_at = attempt.next_attempt_at if attempt else enrollment.next_attempt_at
            reason = (
                "campaign_cancelled"
                if campaign.status == "cancelled"
                else f"campaign_{campaign.status}"
            )
            if attempt is not None:
                attempt.status = "skipped" if campaign.status == "cancelled" else "released"
                attempt.last_error = reason
                attempt.next_attempt_at = prior_next_attempt_at
                attempt.locked_until = None
                attempt.lease_owner = None
            enrollment.locked_until = None
            enrollment.lease_owner = None
            enrollment.last_error = reason
            if campaign.status == "cancelled":
                enrollment.status = "skipped"
                enrollment.next_attempt_at = None
            else:
                enrollment.attempts = max(enrollment.attempts - 1, 0)
                enrollment.status = "retry" if prior_next_attempt_at else "pending"
                enrollment.next_attempt_at = prior_next_attempt_at
                if enrollment.attempts == 0:
                    enrollment.last_attempt_at = None
        await session.flush()
        return len(enrollments)

    async def _skip_reason(
        self,
        session: AsyncSession,
        campaign: Campaign,
        lead: Lead,
    ) -> str | None:
        if lead.establishment_id != campaign.establishment_id:
            return "lead_wrong_establishment"
        eligibility = await evaluate_outbound_eligibility(
            session,
            establishment_id=campaign.establishment_id,
            to_e164=lead.phone_e164,
            provider=campaign.provider,
            channel=campaign.channel,
            lead_id=lead.id,
            enforce_campaign_allowlist=True,
        )
        return eligibility.denial_reason

    def _attempt_idempotency_key(
        self,
        campaign_id: str,
        enrollment_id: str,
        attempt_number: int,
    ) -> str:
        return f"campaign:{campaign_id}:{enrollment_id}:attempt:{attempt_number}"

    async def _upsert_campaign_attempt(
        self,
        session: AsyncSession,
        *,
        campaign: Campaign,
        enrollment: CampaignEnrollment,
        lead: Lead,
        attempt_number: int,
        idempotency_key: str,
        status: str,
        from_e164: str | None,
        call_id: str | None,
        error: str | None,
        lease_owner: str | None,
        locked_until: datetime | None,
        next_attempt_at: datetime | None,
    ) -> CampaignAttempt:
        attempt = await session.scalar(
            select(CampaignAttempt).where(
                CampaignAttempt.campaign_id == campaign.id,
                CampaignAttempt.idempotency_key == idempotency_key,
            )
        )
        if attempt is None:
            attempt = CampaignAttempt(
                id=f"cat_{uuid4().hex[:12]}",
                campaign_id=campaign.id,
                enrollment_id=enrollment.id,
                lead_id=lead.id,
                attempt_number=attempt_number,
                idempotency_key=idempotency_key,
                provider=campaign.provider,
                channel=campaign.channel,
                from_e164=from_e164,
                to_e164=lead.phone_e164,
                status=status,
                call_id=call_id,
                lease_owner=lease_owner,
                locked_until=locked_until,
                next_attempt_at=next_attempt_at,
                last_error=error[:255] if error else None,
            )
            session.add(attempt)
        else:
            attempt.provider = campaign.provider
            attempt.channel = campaign.channel
            attempt.from_e164 = from_e164
            attempt.to_e164 = lead.phone_e164
            attempt.status = status
            attempt.call_id = call_id or attempt.call_id
            attempt.lease_owner = lease_owner
            attempt.locked_until = locked_until
            attempt.next_attempt_at = next_attempt_at
            attempt.last_error = error[:255] if error else None
        await session.flush()
        return attempt

    async def _mark_current_attempt(
        self,
        session: AsyncSession,
        *,
        enrollment: CampaignEnrollment,
        status: str,
        error: str | None,
        next_attempt_at: datetime | None,
        locked_until: datetime | None,
    ) -> None:
        attempt = await session.scalar(
            select(CampaignAttempt).where(
                CampaignAttempt.campaign_id == enrollment.campaign_id,
                CampaignAttempt.enrollment_id == enrollment.id,
                CampaignAttempt.attempt_number == enrollment.attempts,
            )
        )
        if attempt is None:
            return
        attempt.status = status
        attempt.last_error = error[:255] if error else None
        attempt.next_attempt_at = next_attempt_at
        attempt.locked_until = locked_until
        attempt.lease_owner = enrollment.lease_owner
        attempt.call_id = enrollment.last_call_id or attempt.call_id

    async def reconcile_terminal_enrollments(
        self,
        session: AsyncSession,
        limit: int = 100,
        *,
        now: datetime | None = None,
    ) -> int:
        """Project terminal call outcomes back onto campaign enrollments."""
        now = now or datetime.now(UTC)
        result = await session.execute(
            select(CampaignEnrollment.campaign_id)
            .join(Call, Call.id == CampaignEnrollment.last_call_id)
            .outerjoin(
                CampaignAttempt,
                and_(
                    CampaignAttempt.campaign_id == CampaignEnrollment.campaign_id,
                    CampaignAttempt.enrollment_id == CampaignEnrollment.id,
                    CampaignAttempt.attempt_number == CampaignEnrollment.attempts,
                ),
            )
            .where(
                or_(
                    CampaignEnrollment.status == "in_progress",
                    (
                        (CampaignEnrollment.status == "retry")
                        & (CampaignAttempt.status == "dispatched")
                    ),
                ),
                Call.status.in_(TERMINAL_CALL_STATUSES),
            )
            .distinct()
            .limit(limit)
        )
        campaign_ids = sorted(result.scalars().all())
        count = 0
        for campaign_id in campaign_ids:
            campaign = await self.get_campaign(session, campaign_id)
            if campaign is None:
                continue
            campaign = await self._lock_campaign_for_dispatch(session, campaign)
            if campaign is None:
                continue
            remaining = limit - count
            if remaining <= 0:
                break
            rows_result = await session.execute(
                select(CampaignEnrollment, Call)
                .join(Call, Call.id == CampaignEnrollment.last_call_id)
                .outerjoin(
                    CampaignAttempt,
                    and_(
                        CampaignAttempt.campaign_id == CampaignEnrollment.campaign_id,
                        CampaignAttempt.enrollment_id == CampaignEnrollment.id,
                        CampaignAttempt.attempt_number == CampaignEnrollment.attempts,
                    ),
                )
                .where(
                    CampaignEnrollment.campaign_id == campaign.id,
                    or_(
                        CampaignEnrollment.status == "in_progress",
                        (
                            (CampaignEnrollment.status == "retry")
                            & (CampaignAttempt.status == "dispatched")
                        ),
                    ),
                    Call.status.in_(TERMINAL_CALL_STATUSES),
                )
                .limit(remaining)
            )
            for enrollment, call in rows_result.all():
                count += 1
                enrollment.locked_until = None
                enrollment.lease_owner = None
                if call.status == "completed":
                    enrollment.status = "completed"
                    enrollment.next_attempt_at = None
                elif (
                    campaign.status in {"running", "paused"}
                    and enrollment.attempts < enrollment.max_attempts
                ):
                    enrollment.status = "retry"
                    enrollment.next_attempt_at = self._next_retry_at(
                        campaign,
                        enrollment.attempts,
                        now,
                    )
                else:
                    enrollment.status = "failed"
                    enrollment.next_attempt_at = None
                await self._mark_current_attempt(
                    session,
                    enrollment=enrollment,
                    status=enrollment.status,
                    error=None,
                    next_attempt_at=enrollment.next_attempt_at,
                    locked_until=None,
                )
            await self._complete_campaign_if_finished(session, campaign, now=now)
        await session.flush()
        return count

    async def mark_enrollment_skipped(
        self,
        session: AsyncSession,
        enrollment: CampaignEnrollment,
        reason: str,
    ) -> None:
        enrollment.status = "skipped"
        enrollment.locked_until = None
        enrollment.lease_owner = None
        enrollment.last_error = reason
        await self._mark_current_attempt(
            session,
            enrollment=enrollment,
            status="skipped",
            error=reason,
            next_attempt_at=None,
            locked_until=None,
        )
        await session.flush()

    async def mark_enrollment_retry(
        self,
        session: AsyncSession,
        campaign: Campaign,
        enrollment: CampaignEnrollment,
        error: str,
        *,
        now: datetime | None = None,
    ) -> None:
        now = now or datetime.now(UTC)
        if enrollment.status != "in_progress":
            enrollment.attempts += 1
        enrollment.last_attempt_at = now
        enrollment.locked_until = None
        enrollment.lease_owner = None
        enrollment.last_error = error[:255]
        if enrollment.attempts >= enrollment.max_attempts:
            enrollment.status = "failed"
            enrollment.next_attempt_at = None
        else:
            enrollment.status = "retry"
            enrollment.next_attempt_at = self._next_retry_at(campaign, enrollment.attempts, now)
        await self._mark_current_attempt(
            session,
            enrollment=enrollment,
            status=enrollment.status,
            error=error,
            next_attempt_at=enrollment.next_attempt_at,
            locked_until=None,
        )
        await session.flush()

    async def get_next_leads_to_call(
        self,
        session: AsyncSession,
        campaign_id: str,
        limit: int = 10,
    ) -> list[Lead]:
        """Compatibility helper returning due leads without leasing them."""
        result = await session.execute(
            select(Lead)
            .join(CampaignEnrollment, CampaignEnrollment.lead_id == Lead.id)
            .where(
                CampaignEnrollment.campaign_id == campaign_id,
                CampaignEnrollment.status.in_(["pending", "retry"]),
            )
            .limit(limit)
        )
        return list(result.scalars().all())

    def is_valid_schedule(self, schedule: dict[str, Any]) -> bool:
        """Validate campaign schedule configuration."""
        try:
            self._schedule_now(schedule, datetime.now(UTC))
            start = datetime.strptime(str(schedule.get("start", "")), "%H:%M").time()
            end = datetime.strptime(str(schedule.get("end", "")), "%H:%M").time()
        except (TypeError, ValueError, ZoneInfoNotFoundError):
            return False
        days = schedule.get("days")
        return (
            isinstance(days, list)
            and bool(days)
            and all(day in DAY_NAMES for day in days)
            and start < end
        )

    def is_within_schedule(self, schedule: dict[str, Any], now: datetime | None = None) -> bool:
        """Check if current time is within campaign schedule, failing closed."""
        now = now or datetime.now(UTC)
        try:
            local_now = self._schedule_now(schedule, now)
            start = datetime.strptime(str(schedule.get("start", "09:00")), "%H:%M").time()
            end = datetime.strptime(str(schedule.get("end", "18:00")), "%H:%M").time()
        except (TypeError, ValueError, ZoneInfoNotFoundError):
            return False

        days = schedule.get("days")
        if not isinstance(days, list) or DAY_NAMES[local_now.weekday()] not in days:
            return False
        return start <= local_now.time() <= end

    def _schedule_now(self, schedule: dict[str, Any], now: datetime) -> datetime:
        timezone = ZoneInfo(str(schedule.get("timezone", "UTC")))
        if now.tzinfo is None:
            now = now.replace(tzinfo=UTC)
        return now.astimezone(timezone)

    async def _available_capacity(
        self, session: AsyncSession, campaign: Campaign, *, now: datetime | None = None
    ) -> int:
        now = now or datetime.now(UTC)
        max_concurrent = int(campaign.pace_config.get("max_concurrent", 2))
        calls_per_minute = int(campaign.pace_config.get("calls_per_minute", 2))
        result = await session.execute(
            select(func.count())
            .select_from(Call)
            .where(
                Call.campaign_id == campaign.id,
                Call.status.in_(["queued", "ringing", "in_progress"]),
            )
        )
        active_calls = int(result.scalar_one() or 0)
        attempt_with_call = (
            select(CampaignAttempt.id)
            .where(
                CampaignAttempt.campaign_id == CampaignEnrollment.campaign_id,
                CampaignAttempt.enrollment_id == CampaignEnrollment.id,
                CampaignAttempt.attempt_number == CampaignEnrollment.attempts,
                CampaignAttempt.call_id.is_not(None),
            )
            .exists()
        )
        predispatch_leases = await session.scalar(
            select(func.count())
            .select_from(CampaignEnrollment)
            .where(
                CampaignEnrollment.campaign_id == campaign.id,
                CampaignEnrollment.status == "in_progress",
                CampaignEnrollment.last_call_id.is_(None),
                CampaignEnrollment.locked_until.is_not(None),
                CampaignEnrollment.locked_until > now,
                ~attempt_with_call,
            )
        )
        active = active_calls + int(predispatch_leases or 0)
        recent = await session.scalar(
            select(func.count())
            .select_from(CampaignEnrollment)
            .where(
                CampaignEnrollment.campaign_id == campaign.id,
                CampaignEnrollment.last_attempt_at >= now - timedelta(minutes=1),
            )
        )
        return min(
            max(max_concurrent - active, 0),
            max(calls_per_minute - int(recent or 0), 0),
        )

    async def _normalize_active_dispatched_enrollments(
        self,
        session: AsyncSession,
        campaign: Campaign,
    ) -> int:
        """Repair pre-patch retry rows that actually have a live dispatched call."""
        result = await session.execute(
            select(CampaignEnrollment)
            .join(Call, Call.id == CampaignEnrollment.last_call_id)
            .join(
                CampaignAttempt,
                and_(
                    CampaignAttempt.campaign_id == CampaignEnrollment.campaign_id,
                    CampaignAttempt.enrollment_id == CampaignEnrollment.id,
                    CampaignAttempt.attempt_number == CampaignEnrollment.attempts,
                ),
            )
            .where(
                CampaignEnrollment.campaign_id == campaign.id,
                CampaignEnrollment.status == "retry",
                CampaignAttempt.status == "dispatched",
                Call.status.not_in(TERMINAL_CALL_STATUSES),
            )
        )
        enrollments = list(result.scalars().all())
        for enrollment in enrollments:
            enrollment.status = "in_progress"
            enrollment.next_attempt_at = None
            enrollment.locked_until = None
            enrollment.lease_owner = None
        await session.flush()
        return len(enrollments)

    async def _resolve_campaign_agent_version(
        self,
        session: AsyncSession,
        campaign: Campaign,
    ) -> AgentVersion:
        agent = await session.scalar(select(Agent).where(Agent.id == campaign.agent_id))
        if (
            agent is None
            or agent.establishment_id != campaign.establishment_id
            or not agent.is_active
        ):
            raise ValueError("Campaign agent is unavailable")
        version_id = campaign.agent_version_id or agent.active_version_id
        if not version_id:
            raise ValueError("Campaign agent has no active version")
        version = await session.scalar(
            select(AgentVersion).where(
                AgentVersion.id == version_id,
                AgentVersion.agent_id == agent.id,
                AgentVersion.status == "published",
            )
        )
        if version is None:
            raise ValueError("Campaign agent version is unavailable")
        return version

    async def _validate_campaign_ready(self, session: AsyncSession, campaign: Campaign) -> None:
        establishment = await session.scalar(
            select(Establishment).where(
                Establishment.id == campaign.establishment_id,
                Establishment.is_active.is_(True),
            )
        )
        if establishment is None:
            raise ValueError("Establishment is inactive or missing")
        supported_pairs = {
            ("fake", "pstn"),
            ("fake", "whatsapp"),
            ("twilio", "pstn"),
            ("twilio", "whatsapp"),
            ("meta", "whatsapp"),
        }
        if (campaign.provider, campaign.channel) not in supported_pairs:
            raise ValueError("Campaign provider/channel is not supported")
        await self._resolve_campaign_agent_version(session, campaign)
        establishment_allowlist = _csv_setting(settings.campaign_establishment_allowlist)
        if establishment_allowlist and campaign.establishment_id not in establishment_allowlist:
            raise ValueError("Campaign establishment is not allowlisted for dialing")

        destination_allowlist = _csv_setting(settings.campaign_destination_allowlist)
        if destination_allowlist:
            result = await session.execute(
                select(Lead.phone_e164)
                .join(CampaignEnrollment, CampaignEnrollment.lead_id == Lead.id)
                .where(CampaignEnrollment.campaign_id == campaign.id)
            )
            destinations = {row[0] for row in result.all()}
            blocked = sorted(destinations - destination_allowlist)
            if blocked:
                raise ValueError("Campaign has destinations outside the dialing allowlist")
        campaign.from_e164 = await self._resolve_from_e164(session, campaign)

    async def _lock_campaign_for_dispatch(
        self,
        session: AsyncSession,
        campaign: Campaign,
    ) -> Campaign | None:
        """Refresh and, on PostgreSQL, skip campaigns currently owned by another worker."""
        statement: Select[tuple[Campaign]] = (
            select(Campaign)
            .where(Campaign.id == campaign.id)
            .execution_options(populate_existing=True)
        )
        if session.get_bind().dialect.name == "postgresql":
            statement = statement.with_for_update(skip_locked=True)
        return cast(Campaign | None, await session.scalar(statement))

    async def _lock_campaign_for_update(
        self,
        session: AsyncSession,
        campaign: Campaign,
    ) -> Campaign | None:
        """Refresh and lock one campaign before mutating campaign/enrollment state."""
        statement: Select[tuple[Campaign]] = (
            select(Campaign)
            .where(Campaign.id == campaign.id)
            .execution_options(populate_existing=True)
        )
        if session.get_bind().dialect.name == "postgresql":
            statement = statement.with_for_update()
        return cast(Campaign | None, await session.scalar(statement))

    async def _complete_campaign_if_finished(
        self,
        session: AsyncSession,
        campaign: Campaign,
        *,
        now: datetime,
    ) -> None:
        """Derive progress and complete running campaigns with no remaining work."""
        completed = await session.scalar(
            select(func.count())
            .select_from(CampaignEnrollment)
            .where(
                CampaignEnrollment.campaign_id == campaign.id,
                CampaignEnrollment.status == "completed",
            )
        )
        campaign.leads_completed = int(completed or 0)
        if campaign.status != "running":
            await session.flush()
            return

        remaining = await session.scalar(
            select(func.count())
            .select_from(CampaignEnrollment)
            .where(
                CampaignEnrollment.campaign_id == campaign.id,
                CampaignEnrollment.status.in_(["pending", "retry", "in_progress"]),
            )
        )
        if int(remaining or 0) > 0:
            await session.flush()
            return

        campaign.status = "completed"
        campaign.completed_at = now
        runs = await session.scalars(
            select(CampaignRun).where(
                CampaignRun.campaign_id == campaign.id,
                CampaignRun.status == "running",
            )
        )
        for run in runs:
            run.status = "completed"
            run.ended_at = now
        await session.flush()

    async def _resolve_from_e164(self, session: AsyncSession, campaign: Campaign) -> str:
        """Resolve the outbound caller ID for a campaign dispatch.

        Campaigns may pin a number explicitly. When they do not, use the first active tenant
        number matching the campaign provider. There is no provider fallback for campaigns.
        """
        if campaign.from_e164:
            phone = await session.scalar(
                select(PhoneNumber).where(
                    PhoneNumber.establishment_id == campaign.establishment_id,
                    PhoneNumber.e164 == campaign.from_e164,
                    PhoneNumber.provider == campaign.provider,
                    PhoneNumber.channel == campaign.channel,
                    PhoneNumber.is_active.is_(True),
                )
            )
            if phone is None:
                raise ValueError("Campaign outbound phone number is inactive or unavailable")
            return campaign.from_e164

        phone = await session.scalar(
            select(PhoneNumber)
            .where(
                PhoneNumber.establishment_id == campaign.establishment_id,
                PhoneNumber.provider == campaign.provider,
                PhoneNumber.channel == campaign.channel,
                PhoneNumber.is_active.is_(True),
            )
            .order_by(PhoneNumber.created_at.asc())
            .limit(1)
        )
        if phone is None:
            raise ValueError("Campaign has no active outbound phone number")
        return cast(str, phone.e164)

    def _campaign_context(self, campaign: Campaign, lead: Lead) -> str:
        parts = [
            f"Campaign: {campaign.name}",
            f"Lead status: {lead.status}",
        ]
        if lead.name:
            parts.append(f"Lead name: {lead.name}")
        if lead.source:
            parts.append(f"Lead source: {lead.source}")
        if lead.notes:
            parts.append(f"Lead notes: {lead.notes[:500]}")
        return "\n".join(parts)[:4096]

    def _dispatch_fingerprint(
        self,
        campaign: Campaign,
        lead: Lead,
        version: AgentVersion,
        context: str,
        from_e164: str,
    ) -> str:
        payload = {
            "campaign_id": campaign.id,
            "lead_id": lead.id,
            "phone": lead.phone_e164,
            "from_e164": from_e164,
            "agent_id": campaign.agent_id,
            "agent_version_id": version.id,
            "provider": campaign.provider,
            "channel": campaign.channel,
            "profile_id": campaign.profile_id,
            "context": context,
        }
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()

    def _next_retry_at(self, campaign: Campaign, attempts: int, now: datetime) -> datetime | None:
        if attempts <= 1:
            candidate = now + timedelta(minutes=30)
            if self.is_within_schedule(campaign.schedule, candidate):
                return candidate
            return self._next_schedule_opening(campaign.schedule, candidate)
        return self._next_schedule_opening(campaign.schedule, now, include_current_window=False)

    def _next_schedule_opening(
        self,
        schedule: dict[str, Any],
        after: datetime,
        *,
        include_current_window: bool = True,
    ) -> datetime:
        local_after = self._schedule_now(schedule, after)
        start = datetime.strptime(str(schedule.get("start", "09:00")), "%H:%M").time()
        days = schedule.get("days")
        if not isinstance(days, list):
            raise ValueError("Campaign schedule days are invalid")
        timezone = ZoneInfo(str(schedule.get("timezone", "UTC")))

        for offset in range(0, 15):
            local_date = local_after.date() + timedelta(days=offset)
            day_name = DAY_NAMES[local_date.weekday()]
            if day_name not in days:
                continue
            local_open = datetime.combine(local_date, start, tzinfo=timezone)
            if offset == 0:
                if not include_current_window:
                    continue
                if local_after <= local_open:
                    return local_open.astimezone(UTC)
                continue
            return local_open.astimezone(UTC)
        raise ValueError("Campaign schedule has no opening in the next 15 days")

    def _campaign_live_enabled(self) -> bool:
        return bool(settings.campaign_dialer_enabled and settings.campaign_live_approved)


campaign_service = CampaignService()


def _csv_setting(value: str) -> set[str]:
    return {item.strip() for item in value.split(",") if item.strip()}
