"""Campaign dialer service tests."""

import asyncio
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from control_plane.config import settings
from control_plane.db.models.agent import Agent, AgentDeployment, AgentVersion
from control_plane.db.models.call import Call, WhatsAppCallPermission
from control_plane.db.models.campaign import (
    Campaign,
    CampaignAttempt,
    CampaignEnrollment,
    CampaignRun,
)
from control_plane.db.models.establishment import (
    Establishment,
    EstablishmentTelephonyPolicy,
    PhoneNumber,
)
from control_plane.db.models.lead import Lead
from control_plane.db.models.runtime import Runtime
from control_plane.services.call_engine import CallCommandResult, StartOutboundCallCommand
from control_plane.services.campaign_service import campaign_service


class CapturingEngine:
    """Deterministic fake that captures campaign outbound commands."""

    def __init__(self) -> None:
        self.commands: list[StartOutboundCallCommand] = []
        self.idempotency_keys: list[str] = []

    async def start_outbound_call(
        self,
        command: StartOutboundCallCommand,
        *,
        idempotency_key: str,
    ) -> CallCommandResult:
        self.commands.append(command)
        self.idempotency_keys.append(idempotency_key)
        return CallCommandResult(
            product_call_id=command.product_call_id,
            engine_call_id=f"engine_{len(self.commands)}",
            provider=command.metadata["provider"],
            provider_call_sid=None,
            direction="outbound",
            status="dialing",
            trace_id=command.trace_id,
            created_at=datetime.now(UTC),
        )

    async def fetch_recording_content(self, recording_id: str) -> Any:
        raise AssertionError(recording_id)


class FallbackEngine(CapturingEngine):
    """Fake that attempts to swap providers to prove campaigns fail closed."""

    async def start_outbound_call(
        self,
        command: StartOutboundCallCommand,
        *,
        idempotency_key: str,
    ) -> CallCommandResult:
        result = await super().start_outbound_call(command, idempotency_key=idempotency_key)
        return replace(result, provider="fake")


class FailingEngine(CapturingEngine):
    """Fake that fails before returning an engine acceptance."""

    async def start_outbound_call(
        self,
        command: StartOutboundCallCommand,
        *,
        idempotency_key: str,
    ) -> CallCommandResult:
        self.commands.append(command)
        self.idempotency_keys.append(idempotency_key)
        raise RuntimeError("engine_unavailable")


@pytest.fixture(autouse=True)
def _approve_campaign_dialer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "campaign_dialer_enabled", True)
    monkeypatch.setattr(settings, "campaign_live_approved", True)
    monkeypatch.setattr(settings, "campaign_establishment_allowlist", "")
    monkeypatch.setattr(settings, "campaign_destination_allowlist", "")


async def _seed_ready_campaign(
    db_session: AsyncSession,
    *,
    campaign_id: str = "cmp_dialer",
    pace_config: dict[str, int] | None = None,
    include_legacy_runtime: bool = True,
) -> Campaign:
    establishment = Establishment(
        id="est_dialer",
        name="Dialer clinic",
        timezone="UTC",
        locale="en-US",
        is_active=True,
    )
    agent = Agent(
        id="agent_dialer",
        establishment_id=establishment.id,
        name="Dialer agent",
        is_active=True,
        active_version_id="version_dialer",
    )
    version = AgentVersion(
        id="version_dialer",
        agent_id=agent.id,
        name="v1",
        status="published",
        prompt="Call the lead and qualify interest.",
        model_config={},
        tools_config={},
    )
    runtime = Runtime(
        id="runtime_dialer",
        establishment_id=establishment.id,
        container_name="runtime-dialer",
        image_tag="test",
        host_port=18111,
        base_url="http://runtime",
        status="running",
        is_ready=True,
    )
    deployment = AgentDeployment(
        id="dep_dialer",
        agent_id=agent.id,
        version_id=version.id,
        runtime_id=runtime.id,
        status="active",
    )
    phone = PhoneNumber(
        id="phone_dialer",
        establishment_id=establishment.id,
        e164="+15550001000",
        provider="twilio",
        is_active=True,
    )
    campaign = Campaign(
        id=campaign_id,
        establishment_id=establishment.id,
        name="Campaign",
        agent_id=agent.id,
        agent_version_id=version.id,
        provider="twilio",
        channel="pstn",
        from_e164=phone.e164,
        status="created",
        pace_config=pace_config or {"calls_per_minute": 2, "max_concurrent": 2},
        schedule={
            "timezone": "UTC",
            "days": ["mon", "tue", "wed", "thu", "fri", "sat", "sun"],
            "start": "00:00",
            "end": "23:59",
        },
    )
    records: list[Any] = [establishment, agent, version, phone, campaign]
    if include_legacy_runtime:
        records.extend([runtime, deployment])
    db_session.add_all(records)
    await db_session.flush()
    return campaign


def _lead(lead_id: str, phone: str, **kwargs: Any) -> Lead:
    return Lead(
        id=lead_id,
        establishment_id="est_dialer",
        phone_e164=phone,
        name=lead_id,
        status=kwargs.pop("status", "new"),
        source=kwargs.pop("source", "test"),
        custom_fields=kwargs.pop("custom_fields", None),
        **kwargs,
    )


def _campaign_call(
    *,
    call_id: str,
    campaign: Campaign,
    lead_id: str,
    to_e164: str,
    status: str,
) -> Call:
    return Call(
        id=call_id,
        establishment_id=campaign.establishment_id,
        provider=campaign.provider,
        channel=campaign.channel,
        direction="outbound",
        from_e164=campaign.from_e164 or "+15550001000",
        to_e164=to_e164,
        agent_id=campaign.agent_id,
        agent_version_id=campaign.agent_version_id,
        campaign_id=campaign.id,
        lead_id=lead_id,
        status=status,
        transcript_status="pending",
        recording_status="pending",
        post_call_status="pending",
        outbound_dispatch_status="dispatched",
    )


@pytest.mark.asyncio
async def test_campaign_start_enrolls_and_worker_dispatches_with_fixed_campaign_context(
    db_session: AsyncSession,
) -> None:
    campaign = await _seed_ready_campaign(db_session)
    db_session.add(_lead("lead_1", "+15550002001"))
    await db_session.flush()

    started = await campaign_service.start_campaign(db_session, campaign.id)
    assert started is not None
    assert started.status == "running"

    engine = CapturingEngine()
    result = await campaign_service.process_campaign(db_session, campaign, engine_client=engine)

    assert result.dispatched == 1
    assert len(engine.commands) == 1
    assert engine.commands[0].metadata["campaign_id"] == campaign.id
    assert engine.commands[0].metadata["provider"] == "twilio"
    call = await db_session.scalar(select(Call).where(Call.campaign_id == campaign.id))
    assert call is not None
    assert call.lead_id == "lead_1"
    assert call.outbound_dispatch_status == "dispatched"
    attempt = await db_session.scalar(
        select(CampaignAttempt).where(CampaignAttempt.campaign_id == campaign.id)
    )
    assert attempt is not None
    assert attempt.call_id == call.id
    assert attempt.status == "dispatched"
    assert attempt.provider == "twilio"
    assert attempt.channel == "pstn"


@pytest.mark.asyncio
async def test_campaign_start_does_not_require_legacy_runtime_deployment(
    db_session: AsyncSession,
) -> None:
    campaign = await _seed_ready_campaign(
        db_session,
        campaign_id="cmp_no_legacy_runtime",
        include_legacy_runtime=False,
    )
    db_session.add(_lead("lead_no_legacy_runtime", "+15550002011"))
    await db_session.flush()

    started = await campaign_service.start_campaign(db_session, campaign.id)

    assert started is not None
    assert started.status == "running"


@pytest.mark.asyncio
async def test_campaign_dialer_uses_active_tenant_number_when_campaign_has_no_from_e164(
    db_session: AsyncSession,
) -> None:
    campaign = await _seed_ready_campaign(db_session, campaign_id="cmp_default_from")
    campaign.from_e164 = None
    db_session.add(_lead("lead_default_from", "+15550002009"))
    await db_session.flush()
    await campaign_service.enroll_leads(db_session, campaign.id)

    campaign.status = "running"
    engine = CapturingEngine()
    result = await campaign_service.process_campaign(db_session, campaign, engine_client=engine)

    assert result.dispatched == 1
    assert engine.commands[0].from_number == "+15550001000"
    call = await db_session.scalar(select(Call).where(Call.campaign_id == campaign.id))
    assert call is not None
    assert call.from_e164 == "+15550001000"


@pytest.mark.asyncio
async def test_campaign_dialer_fails_closed_when_engine_changes_provider(
    db_session: AsyncSession,
) -> None:
    campaign = await _seed_ready_campaign(
        db_session,
        campaign_id="cmp_provider_mismatch",
        pace_config={"calls_per_minute": 3, "max_concurrent": 1},
    )
    db_session.add_all(
        [
            _lead("lead_provider_mismatch", "+15550002010"),
            _lead("lead_provider_mismatch_next", "+15550002011"),
        ]
    )
    await db_session.flush()
    await campaign_service.enroll_leads(db_session, campaign.id)
    campaign.status = "running"

    engine = FallbackEngine()
    result = await campaign_service.process_campaign(db_session, campaign, engine_client=engine)
    retry = await campaign_service.dispatch_due_campaign(
        db_session,
        campaign,
        worker_id="worker-a",
        now=datetime(2026, 8, 24, 12, 0, tzinfo=UTC),
        engine_client=CapturingEngine(),
    )

    assert result.dispatched == 0
    assert result.failed == 1
    assert result.retried == 0
    assert retry.dispatched == 0
    call = await db_session.scalar(select(Call).where(Call.campaign_id == campaign.id))
    assert call is not None
    assert call.provider == "twilio"
    assert call.outbound_dispatch_status == "dispatch_failed"
    enrollment = await db_session.scalar(
        select(CampaignEnrollment).where(CampaignEnrollment.campaign_id == campaign.id)
    )
    assert enrollment is not None
    assert enrollment.status == "in_progress"
    assert enrollment.last_call_id == call.id
    assert enrollment.next_attempt_at is None


@pytest.mark.asyncio
async def test_campaign_dialer_skips_dnc_blacklist_and_permission_denied_leads(
    db_session: AsyncSession,
) -> None:
    campaign = await _seed_ready_campaign(db_session)
    db_session.add_all(
        [
            EstablishmentTelephonyPolicy(
                id="policy_dialer",
                establishment_id="est_dialer",
                blacklist_e164=["+15550002002"],
            ),
            _lead("lead_dnc", "+15550002001", status="do_not_call"),
            _lead("lead_blacklist", "+15550002002"),
            _lead("lead_permission", "+15550002003", custom_fields={"call_permission": False}),
        ]
    )
    await db_session.flush()
    await campaign_service.enroll_leads(db_session, campaign.id)

    engine = CapturingEngine()
    campaign.status = "running"
    result = await campaign_service.process_campaign(db_session, campaign, engine_client=engine)

    assert result.dispatched == 0
    assert result.skipped == 2
    assert len(engine.commands) == 0


@pytest.mark.asyncio
async def test_campaign_dialer_honors_pacing_and_concurrency_limits(
    db_session: AsyncSession,
) -> None:
    campaign = await _seed_ready_campaign(
        db_session,
        campaign_id="cmp_pacing",
        pace_config={"calls_per_minute": 2, "max_concurrent": 2},
    )
    db_session.add_all(
        [
            _lead("lead_pace_1", "+15550003001"),
            _lead("lead_pace_2", "+15550003002"),
            _lead("lead_pace_3", "+15550003003"),
        ]
    )
    await db_session.flush()
    await campaign_service.enroll_leads(db_session, campaign.id)

    campaign.status = "running"
    engine = CapturingEngine()
    result = await campaign_service.process_campaign(db_session, campaign, engine_client=engine)

    assert result.dispatched == 2
    assert len(engine.commands) == 2
    pending = await db_session.scalar(
        select(func.count())
        .select_from(CampaignEnrollment)
        .where(
            CampaignEnrollment.campaign_id == campaign.id,
            CampaignEnrollment.status == "pending",
        )
    )
    assert pending == 1


@pytest.mark.asyncio
async def test_competing_workers_do_not_dispatch_the_same_enrollment_twice(
    db_session: AsyncSession,
) -> None:
    campaign = await _seed_ready_campaign(db_session, campaign_id="cmp_compete")
    db_session.add(_lead("lead_compete", "+15550004001"))
    await db_session.flush()
    await campaign_service.enroll_leads(db_session, campaign.id)
    campaign.status = "running"
    engine = CapturingEngine()

    results = await asyncio.gather(
        campaign_service.process_campaign(db_session, campaign, engine_client=engine),
        campaign_service.process_campaign(db_session, campaign, engine_client=engine),
    )

    assert sum(result.dispatched for result in results) == 1
    assert len(engine.commands) == 1
    calls = await db_session.scalar(select(func.count()).select_from(Call))
    assert calls == 1


@pytest.mark.asyncio
async def test_campaign_dispatch_is_progressive_only_for_running_campaigns(
    db_session: AsyncSession,
) -> None:
    campaign = await _seed_ready_campaign(db_session, campaign_id="cmp_pause_blocks")
    db_session.add(_lead("lead_pause_blocks", "+15550005001"))
    await db_session.flush()
    await campaign_service.enroll_leads(db_session, campaign.id)
    campaign.status = "paused"

    engine = CapturingEngine()
    result = await campaign_service.process_campaign(db_session, campaign, engine_client=engine)

    assert result.dispatched == 0
    assert len(engine.commands) == 0
    enrollment = await db_session.scalar(
        select(CampaignEnrollment).where(CampaignEnrollment.campaign_id == campaign.id)
    )
    assert enrollment is not None
    assert enrollment.status == "pending"


@pytest.mark.asyncio
async def test_campaign_cancel_skips_pending_attempts_without_touching_active_calls(
    db_session: AsyncSession,
) -> None:
    campaign = await _seed_ready_campaign(db_session, campaign_id="cmp_cancel")
    db_session.add_all(
        [
            _lead("lead_cancel_pending", "+15550006001"),
            _lead("lead_cancel_active", "+15550006002"),
        ]
    )
    await db_session.flush()
    await campaign_service.enroll_leads(db_session, campaign.id)
    campaign.status = "running"
    active_call = Call(
        id="call_cancel_active",
        establishment_id=campaign.establishment_id,
        provider=campaign.provider,
        direction="outbound",
        from_e164=campaign.from_e164 or "+15550001000",
        to_e164="+15550006002",
        agent_id=campaign.agent_id,
        agent_version_id=campaign.agent_version_id,
        campaign_id=campaign.id,
        lead_id="lead_cancel_active",
        status="in_progress",
        transcript_status="pending",
        recording_status="pending",
        post_call_status="pending",
    )
    active_enrollment = await db_session.scalar(
        select(CampaignEnrollment).where(CampaignEnrollment.lead_id == "lead_cancel_active")
    )
    assert active_enrollment is not None
    active_enrollment.status = "in_progress"
    active_enrollment.last_call_id = active_call.id
    db_session.add(active_call)
    await db_session.flush()

    cancelled = await campaign_service.cancel_campaign(db_session, campaign.id)
    engine = CapturingEngine()
    result = await campaign_service.process_campaign(db_session, campaign, engine_client=engine)

    assert cancelled is not None
    assert cancelled.status == "cancelled"
    assert result.dispatched == 0
    assert len(engine.commands) == 0
    assert active_call.status == "in_progress"
    pending_enrollment = await db_session.scalar(
        select(CampaignEnrollment).where(CampaignEnrollment.lead_id == "lead_cancel_pending")
    )
    assert pending_enrollment is not None
    assert pending_enrollment.status == "skipped"
    assert active_enrollment.status == "in_progress"


@pytest.mark.asyncio
async def test_retry_calendar_uses_thirty_minutes_then_next_business_opening(
    db_session: AsyncSession,
) -> None:
    campaign = await _seed_ready_campaign(db_session, campaign_id="cmp_retry_calendar")
    campaign.schedule = {
        "timezone": "UTC",
        "days": ["mon", "tue", "wed", "thu", "fri"],
        "start": "09:00",
        "end": "18:00",
    }
    lead = _lead("lead_retry_calendar", "+15550007001")
    db_session.add(lead)
    await db_session.flush()
    await campaign_service.enroll_leads(db_session, campaign.id)
    enrollment = await db_session.scalar(
        select(CampaignEnrollment).where(CampaignEnrollment.campaign_id == campaign.id)
    )
    assert enrollment is not None

    enrollment.status = "in_progress"
    enrollment.attempts = 1
    await campaign_service.mark_enrollment_retry(
        db_session,
        campaign,
        enrollment,
        "provider_busy",
        now=datetime(2026, 8, 24, 17, 45, tzinfo=UTC),
    )
    assert enrollment.status == "retry"
    assert enrollment.next_attempt_at == datetime(2026, 8, 25, 9, 0, tzinfo=UTC)

    enrollment.status = "in_progress"
    enrollment.attempts = 2
    await campaign_service.mark_enrollment_retry(
        db_session,
        campaign,
        enrollment,
        "provider_busy_again",
        now=datetime(2026, 8, 25, 10, 0, tzinfo=UTC),
    )
    assert enrollment.status == "retry"
    assert enrollment.next_attempt_at == datetime(2026, 8, 26, 9, 0, tzinfo=UTC)


@pytest.mark.asyncio
async def test_expired_lease_recovers_once_and_heartbeat_extends_owned_lease(
    db_session: AsyncSession,
) -> None:
    campaign = await _seed_ready_campaign(db_session, campaign_id="cmp_lease_recovery")
    db_session.add(_lead("lead_lease_recovery", "+15550008001"))
    await db_session.flush()
    await campaign_service.enroll_leads(db_session, campaign.id)
    now = datetime(2026, 8, 24, 12, 0, tzinfo=UTC)

    first = await campaign_service.lease_due_enrollments(
        db_session,
        campaign,
        limit=1,
        worker_id="worker-a",
        now=now,
    )
    assert len(first) == 1
    second = await campaign_service.lease_due_enrollments(
        db_session,
        campaign,
        limit=1,
        worker_id="worker-b",
        now=now + timedelta(seconds=1),
    )
    assert second == []

    extended = await campaign_service.heartbeat_leases(
        db_session,
        campaign_id=campaign.id,
        worker_id="worker-a",
        now=now + timedelta(seconds=10),
    )
    assert extended == 1
    enrollment = first[0][0]
    await db_session.refresh(enrollment)
    assert enrollment.locked_until is not None
    assert enrollment.locked_until.replace(tzinfo=UTC) == now + timedelta(seconds=70)
    attempt = await db_session.scalar(
        select(CampaignAttempt).where(
            CampaignAttempt.campaign_id == campaign.id,
            CampaignAttempt.enrollment_id == enrollment.id,
            CampaignAttempt.attempt_number == 1,
        )
    )
    assert attempt is not None
    assert attempt.status == "leased"
    assert attempt.locked_until is not None
    assert attempt.locked_until.replace(tzinfo=UTC) == now + timedelta(seconds=70)
    assert attempt.lease_owner == "worker-a"

    recovered = await campaign_service.recover_expired_leases(
        db_session,
        campaign,
        now=now + timedelta(seconds=71),
    )
    await db_session.refresh(attempt)
    assert recovered == 1
    assert attempt.status == "retry"
    assert attempt.locked_until is None
    assert attempt.last_error == "lease_expired"
    third = await campaign_service.lease_due_enrollments(
        db_session,
        campaign,
        limit=1,
        worker_id="worker-b",
        now=now + timedelta(seconds=72),
    )
    assert len(third) == 1
    assert third[0][0].lease_owner == "worker-b"


@pytest.mark.asyncio
async def test_exhausted_expired_predispatch_lease_fails_and_completes_campaign(
    db_session: AsyncSession,
) -> None:
    campaign = await _seed_ready_campaign(
        db_session,
        campaign_id="cmp_exhausted_lease",
        pace_config={"calls_per_minute": 3, "max_concurrent": 1},
    )
    lead = _lead("lead_exhausted_lease", "+15550008002")
    db_session.add(lead)
    await db_session.flush()
    await campaign_service.enroll_leads(db_session, campaign.id)
    enrollment = await db_session.scalar(
        select(CampaignEnrollment).where(CampaignEnrollment.campaign_id == campaign.id)
    )
    assert enrollment is not None
    campaign.status = "running"
    run = CampaignRun(
        id="run_exhausted_lease",
        campaign_id=campaign.id,
        started_at=datetime(2026, 8, 24, 11, 0, tzinfo=UTC),
        status="running",
    )
    enrollment.status = "in_progress"
    enrollment.attempts = enrollment.max_attempts
    enrollment.last_attempt_at = datetime(2026, 8, 24, 11, 58, tzinfo=UTC)
    enrollment.locked_until = datetime(2026, 8, 24, 11, 59, tzinfo=UTC)
    enrollment.lease_owner = "worker-a"
    db_session.add_all(
        [
            run,
            CampaignAttempt(
                id="cat_exhausted_lease",
                campaign_id=campaign.id,
                enrollment_id=enrollment.id,
                lead_id=lead.id,
                attempt_number=enrollment.attempts,
                status="leased",
                provider=campaign.provider,
                channel=campaign.channel,
                from_e164=campaign.from_e164,
                to_e164=lead.phone_e164,
                lease_owner="worker-a",
                locked_until=enrollment.locked_until,
                idempotency_key="campaign:exhausted:lease",
            ),
        ]
    )
    await db_session.flush()

    result = await campaign_service.dispatch_due_campaign(
        db_session,
        campaign,
        worker_id="worker-b",
        now=datetime(2026, 8, 24, 12, 0, tzinfo=UTC),
        engine_client=CapturingEngine(),
    )

    assert result.dispatched == 0
    assert enrollment.status == "failed"
    assert enrollment.next_attempt_at is None
    assert enrollment.locked_until is None
    attempt = await db_session.scalar(
        select(CampaignAttempt).where(CampaignAttempt.id == "cat_exhausted_lease")
    )
    assert attempt is not None
    assert attempt.status == "failed"
    assert campaign.status == "completed"
    assert run.status == "completed"


@pytest.mark.asyncio
async def test_whatsapp_campaign_requires_exact_provider_permission_and_number(
    db_session: AsyncSession,
) -> None:
    campaign = await _seed_ready_campaign(db_session, campaign_id="cmp_whatsapp_permission")
    campaign.provider = "meta"
    campaign.channel = "whatsapp"
    campaign.from_e164 = "+15550009999"
    phone = PhoneNumber(
        id="phone_meta_whatsapp",
        establishment_id=campaign.establishment_id,
        e164="+15550009999",
        provider="meta",
        channel="whatsapp",
        is_active=True,
    )
    lead = _lead("lead_whatsapp_permission", "+15550009001")
    wrong_provider_permission = WhatsAppCallPermission(
        id="wperm_wrong_provider",
        establishment_id=campaign.establishment_id,
        phone_e164=lead.phone_e164,
        provider="twilio",
        status="granted",
        source="test",
        requested_at=datetime(2026, 8, 24, 12, 0, tzinfo=UTC),
        granted_at=datetime(2026, 8, 24, 12, 0, tzinfo=UTC),
    )
    db_session.add_all([phone, lead, wrong_provider_permission])
    await db_session.flush()
    await campaign_service.enroll_leads(db_session, campaign.id)
    campaign.status = "running"

    engine = CapturingEngine()
    result = await campaign_service.process_campaign(db_session, campaign, engine_client=engine)

    assert result.dispatched == 0
    assert result.skipped == 1
    assert len(engine.commands) == 0
    enrollment = await db_session.scalar(
        select(CampaignEnrollment).where(CampaignEnrollment.campaign_id == campaign.id)
    )
    assert enrollment is not None
    assert enrollment.last_error == "whatsapp_call_permission_required"


@pytest.mark.asyncio
async def test_whatsapp_campaign_dispatch_persists_call_channel_and_attempt_audit(
    db_session: AsyncSession,
) -> None:
    campaign = await _seed_ready_campaign(db_session, campaign_id="cmp_whatsapp_dispatch")
    campaign.provider = "meta"
    campaign.channel = "whatsapp"
    campaign.from_e164 = "+15550009998"
    lead = _lead("lead_whatsapp_dispatch", "+15550009002")
    db_session.add_all(
        [
            PhoneNumber(
                id="phone_meta_whatsapp_dispatch",
                establishment_id=campaign.establishment_id,
                e164="+15550009998",
                provider="meta",
                channel="whatsapp",
                is_active=True,
            ),
            WhatsAppCallPermission(
                id="wperm_whatsapp_dispatch",
                establishment_id=campaign.establishment_id,
                phone_e164=lead.phone_e164,
                provider="meta",
                status="granted",
                source="test",
                requested_at=datetime(2026, 8, 24, 12, 0, tzinfo=UTC),
                granted_at=datetime(2026, 8, 24, 12, 0, tzinfo=UTC),
            ),
            lead,
        ]
    )
    await db_session.flush()
    await campaign_service.enroll_leads(db_session, campaign.id)
    campaign.status = "running"

    engine = CapturingEngine()
    result = await campaign_service.process_campaign(db_session, campaign, engine_client=engine)

    assert result.dispatched == 1
    assert engine.commands[0].metadata["provider"] == "meta"
    assert engine.commands[0].metadata["channel"] == "whatsapp"
    call = await db_session.scalar(select(Call).where(Call.campaign_id == campaign.id))
    assert call is not None
    assert call.provider == "meta"
    assert call.channel == "whatsapp"
    attempt = await db_session.scalar(
        select(CampaignAttempt).where(CampaignAttempt.campaign_id == campaign.id)
    )
    assert attempt is not None
    assert attempt.call_id == call.id
    assert attempt.status == "dispatched"
    assert attempt.provider == "meta"
    assert attempt.channel == "whatsapp"
    assert attempt.from_e164 == "+15550009998"
    assert attempt.to_e164 == lead.phone_e164


@pytest.mark.asyncio
async def test_active_accepted_call_is_not_redialed_when_retry_delay_passes(
    db_session: AsyncSession,
) -> None:
    campaign = await _seed_ready_campaign(
        db_session,
        campaign_id="cmp_active_not_redialed",
        pace_config={"calls_per_minute": 3, "max_concurrent": 3},
    )
    db_session.add(_lead("lead_active_not_redialed", "+15550010001"))
    await db_session.flush()
    await campaign_service.enroll_leads(db_session, campaign.id)
    campaign.status = "running"
    now = datetime(2026, 8, 24, 12, 0, tzinfo=UTC)
    engine = CapturingEngine()

    first = await campaign_service.dispatch_due_campaign(
        db_session,
        campaign,
        worker_id="worker-a",
        now=now,
        engine_client=engine,
    )
    second = await campaign_service.dispatch_due_campaign(
        db_session,
        campaign,
        worker_id="worker-a",
        now=now + timedelta(minutes=31),
        engine_client=engine,
    )

    assert first.dispatched == 1
    assert second.dispatched == 0
    assert len(engine.commands) == 1
    enrollment = await db_session.scalar(
        select(CampaignEnrollment).where(CampaignEnrollment.campaign_id == campaign.id)
    )
    assert enrollment is not None
    assert enrollment.status == "in_progress"
    assert enrollment.next_attempt_at is None


@pytest.mark.asyncio
async def test_terminal_reconcile_does_not_postpone_existing_retry(
    db_session: AsyncSession,
) -> None:
    campaign = await _seed_ready_campaign(db_session, campaign_id="cmp_reconcile_once")
    lead = _lead("lead_reconcile_once", "+15550010002")
    db_session.add(lead)
    await db_session.flush()
    await campaign_service.enroll_leads(db_session, campaign.id)
    enrollment = await db_session.scalar(
        select(CampaignEnrollment).where(CampaignEnrollment.campaign_id == campaign.id)
    )
    assert enrollment is not None
    call = _campaign_call(
        call_id="call_reconcile_once",
        campaign=campaign,
        lead_id=lead.id,
        to_e164=lead.phone_e164,
        status="busy",
    )
    enrollment.status = "in_progress"
    enrollment.attempts = 1
    enrollment.last_call_id = call.id
    campaign.status = "running"
    db_session.add(call)
    await db_session.flush()

    first_count = await campaign_service.reconcile_terminal_enrollments(
        db_session,
        now=datetime(2026, 8, 24, 12, 0, tzinfo=UTC),
    )
    first_retry_at = enrollment.next_attempt_at
    second_count = await campaign_service.reconcile_terminal_enrollments(
        db_session,
        now=datetime(2026, 8, 24, 12, 10, tzinfo=UTC),
    )

    assert first_count == 1
    assert second_count == 0
    assert enrollment.status == "retry"
    assert enrollment.next_attempt_at == first_retry_at


@pytest.mark.asyncio
async def test_paused_campaign_terminal_call_remains_retryable_for_resume(
    db_session: AsyncSession,
) -> None:
    campaign = await _seed_ready_campaign(db_session, campaign_id="cmp_paused_reconcile")
    lead = _lead("lead_paused_reconcile", "+15550010010")
    db_session.add(lead)
    await db_session.flush()
    await campaign_service.enroll_leads(db_session, campaign.id)
    enrollment = await db_session.scalar(
        select(CampaignEnrollment).where(CampaignEnrollment.campaign_id == campaign.id)
    )
    assert enrollment is not None
    call = _campaign_call(
        call_id="call_paused_reconcile",
        campaign=campaign,
        lead_id=lead.id,
        to_e164=lead.phone_e164,
        status="busy",
    )
    campaign.status = "paused"
    enrollment.status = "in_progress"
    enrollment.attempts = 1
    enrollment.last_call_id = call.id
    db_session.add(call)
    await db_session.flush()

    count = await campaign_service.reconcile_terminal_enrollments(
        db_session,
        now=datetime(2026, 8, 24, 12, 0, tzinfo=UTC),
    )

    assert count == 1
    assert campaign.status == "paused"
    assert enrollment.status == "retry"
    assert enrollment.next_attempt_at == datetime(2026, 8, 24, 12, 30, tzinfo=UTC)


@pytest.mark.asyncio
async def test_cancelled_campaign_terminal_call_does_not_resurrect_retry(
    db_session: AsyncSession,
) -> None:
    campaign = await _seed_ready_campaign(db_session, campaign_id="cmp_cancelled_reconcile")
    lead = _lead("lead_cancelled_reconcile", "+15550010003")
    db_session.add(lead)
    await db_session.flush()
    await campaign_service.enroll_leads(db_session, campaign.id)
    enrollment = await db_session.scalar(
        select(CampaignEnrollment).where(CampaignEnrollment.campaign_id == campaign.id)
    )
    assert enrollment is not None
    call = _campaign_call(
        call_id="call_cancelled_reconcile",
        campaign=campaign,
        lead_id=lead.id,
        to_e164=lead.phone_e164,
        status="failed",
    )
    campaign.status = "cancelled"
    enrollment.status = "in_progress"
    enrollment.attempts = 1
    enrollment.last_call_id = call.id
    db_session.add(call)
    await db_session.flush()

    count = await campaign_service.reconcile_terminal_enrollments(
        db_session,
        now=datetime(2026, 8, 24, 12, 0, tzinfo=UTC),
    )

    assert count == 1
    assert enrollment.status == "failed"
    assert enrollment.next_attempt_at is None


@pytest.mark.asyncio
async def test_terminal_reconcile_completes_running_campaign_and_run(
    db_session: AsyncSession,
) -> None:
    campaign = await _seed_ready_campaign(db_session, campaign_id="cmp_natural_completion")
    completed_lead = _lead("lead_natural_completed", "+15550010004")
    skipped_lead = _lead("lead_natural_skipped", "+15550010005")
    db_session.add_all([completed_lead, skipped_lead])
    await db_session.flush()
    await campaign_service.enroll_leads(db_session, campaign.id)
    campaign.status = "running"
    run = CampaignRun(
        id="run_natural_completion",
        campaign_id=campaign.id,
        started_at=datetime(2026, 8, 24, 11, 0, tzinfo=UTC),
        status="running",
    )
    completed_call = _campaign_call(
        call_id="call_natural_completed",
        campaign=campaign,
        lead_id=completed_lead.id,
        to_e164=completed_lead.phone_e164,
        status="completed",
    )
    completed_enrollment = await db_session.scalar(
        select(CampaignEnrollment).where(CampaignEnrollment.lead_id == completed_lead.id)
    )
    skipped_enrollment = await db_session.scalar(
        select(CampaignEnrollment).where(CampaignEnrollment.lead_id == skipped_lead.id)
    )
    assert completed_enrollment is not None
    assert skipped_enrollment is not None
    completed_enrollment.status = "in_progress"
    completed_enrollment.attempts = 1
    completed_enrollment.last_call_id = completed_call.id
    skipped_enrollment.status = "skipped"
    db_session.add_all([run, completed_call])
    await db_session.flush()

    count = await campaign_service.reconcile_terminal_enrollments(
        db_session,
        now=datetime(2026, 8, 24, 12, 0, tzinfo=UTC),
    )

    assert count == 1
    assert campaign.status == "completed"
    assert campaign.leads_completed == 1
    assert campaign.completed_at == datetime(2026, 8, 24, 12, 0, tzinfo=UTC)
    assert run.status == "completed"
    assert run.ended_at == datetime(2026, 8, 24, 12, 0, tzinfo=UTC)


@pytest.mark.asyncio
async def test_running_campaign_with_no_enrollments_completes_on_worker_tick(
    db_session: AsyncSession,
) -> None:
    campaign = await _seed_ready_campaign(db_session, campaign_id="cmp_empty_completion")
    campaign.status = "running"
    run = CampaignRun(
        id="run_empty_completion",
        campaign_id=campaign.id,
        started_at=datetime(2026, 8, 24, 11, 0, tzinfo=UTC),
        status="running",
    )
    db_session.add(run)
    await db_session.flush()

    result = await campaign_service.process_due_campaigns(db_session)

    assert result.dispatched == 0
    assert campaign.status == "completed"
    assert campaign.leads_completed == 0
    assert run.status == "completed"
    assert run.ended_at is not None


@pytest.mark.asyncio
async def test_active_predispatch_lease_consumes_capacity_once(
    db_session: AsyncSession,
) -> None:
    campaign = await _seed_ready_campaign(
        db_session,
        campaign_id="cmp_predispatch_capacity",
        pace_config={"calls_per_minute": 3, "max_concurrent": 1},
    )
    db_session.add_all(
        [
            _lead("lead_predispatch_active", "+15550010006"),
            _lead("lead_predispatch_pending", "+15550010007"),
        ]
    )
    await db_session.flush()
    await campaign_service.enroll_leads(db_session, campaign.id)
    active_enrollment = await db_session.scalar(
        select(CampaignEnrollment).where(CampaignEnrollment.lead_id == "lead_predispatch_active")
    )
    assert active_enrollment is not None
    active_enrollment.status = "in_progress"
    active_enrollment.attempts = 1
    active_enrollment.locked_until = datetime(2026, 8, 24, 12, 1, tzinfo=UTC)
    campaign.status = "running"
    await db_session.flush()

    engine = CapturingEngine()
    result = await campaign_service.dispatch_due_campaign(
        db_session,
        campaign,
        worker_id="worker-a",
        now=datetime(2026, 8, 24, 12, 0, tzinfo=UTC),
        engine_client=engine,
    )

    assert result.dispatched == 0
    assert len(engine.commands) == 0


@pytest.mark.asyncio
async def test_legacy_retry_with_active_dispatched_call_is_not_redialed(
    db_session: AsyncSession,
) -> None:
    campaign = await _seed_ready_campaign(
        db_session,
        campaign_id="cmp_legacy_active_retry",
        pace_config={"calls_per_minute": 3, "max_concurrent": 3},
    )
    lead = _lead("lead_legacy_active_retry", "+15550010011")
    db_session.add(lead)
    await db_session.flush()
    await campaign_service.enroll_leads(db_session, campaign.id)
    enrollment = await db_session.scalar(
        select(CampaignEnrollment).where(CampaignEnrollment.campaign_id == campaign.id)
    )
    assert enrollment is not None
    call = _campaign_call(
        call_id="call_legacy_active_retry",
        campaign=campaign,
        lead_id=lead.id,
        to_e164=lead.phone_e164,
        status="queued",
    )
    enrollment.status = "retry"
    enrollment.attempts = 1
    enrollment.last_call_id = call.id
    enrollment.next_attempt_at = datetime(2026, 8, 24, 12, 0, tzinfo=UTC)
    campaign.status = "running"
    db_session.add_all(
        [
            call,
            CampaignAttempt(
                id="cat_legacy_active_retry",
                campaign_id=campaign.id,
                enrollment_id=enrollment.id,
                lead_id=lead.id,
                call_id=call.id,
                attempt_number=1,
                status="dispatched",
                provider=campaign.provider,
                channel=campaign.channel,
                from_e164=campaign.from_e164,
                to_e164=lead.phone_e164,
                idempotency_key="campaign:legacy:active",
            ),
        ]
    )
    await db_session.flush()

    engine = CapturingEngine()
    result = await campaign_service.dispatch_due_campaign(
        db_session,
        campaign,
        worker_id="worker-a",
        now=datetime(2026, 8, 24, 12, 1, tzinfo=UTC),
        engine_client=engine,
    )

    assert result.dispatched == 0
    assert len(engine.commands) == 0
    assert enrollment.status == "in_progress"
    assert enrollment.next_attempt_at is None


@pytest.mark.asyncio
async def test_legacy_retry_with_terminal_dispatched_call_reconciles_once(
    db_session: AsyncSession,
) -> None:
    campaign = await _seed_ready_campaign(db_session, campaign_id="cmp_legacy_terminal_retry")
    lead = _lead("lead_legacy_terminal_retry", "+15550010012")
    db_session.add(lead)
    await db_session.flush()
    await campaign_service.enroll_leads(db_session, campaign.id)
    enrollment = await db_session.scalar(
        select(CampaignEnrollment).where(CampaignEnrollment.campaign_id == campaign.id)
    )
    assert enrollment is not None
    call = _campaign_call(
        call_id="call_legacy_terminal_retry",
        campaign=campaign,
        lead_id=lead.id,
        to_e164=lead.phone_e164,
        status="busy",
    )
    enrollment.status = "retry"
    enrollment.attempts = 1
    enrollment.last_call_id = call.id
    enrollment.next_attempt_at = datetime(2026, 8, 24, 12, 0, tzinfo=UTC)
    campaign.status = "running"
    db_session.add_all(
        [
            call,
            CampaignAttempt(
                id="cat_legacy_terminal_retry",
                campaign_id=campaign.id,
                enrollment_id=enrollment.id,
                lead_id=lead.id,
                call_id=call.id,
                attempt_number=1,
                status="dispatched",
                provider=campaign.provider,
                channel=campaign.channel,
                from_e164=campaign.from_e164,
                to_e164=lead.phone_e164,
                idempotency_key="campaign:legacy:terminal",
            ),
        ]
    )
    await db_session.flush()

    first = await campaign_service.reconcile_terminal_enrollments(
        db_session,
        now=datetime(2026, 8, 24, 12, 1, tzinfo=UTC),
    )
    first_retry_at = enrollment.next_attempt_at
    second = await campaign_service.reconcile_terminal_enrollments(
        db_session,
        now=datetime(2026, 8, 24, 12, 10, tzinfo=UTC),
    )

    assert first == 1
    assert second == 0
    assert enrollment.status == "retry"
    assert first_retry_at == datetime(2026, 8, 24, 12, 31, tzinfo=UTC)
    assert enrollment.next_attempt_at == first_retry_at


@pytest.mark.asyncio
async def test_engine_exception_quarantines_reserved_call_and_preserves_capacity(
    db_session: AsyncSession,
) -> None:
    campaign = await _seed_ready_campaign(
        db_session,
        campaign_id="cmp_engine_exception",
        pace_config={"calls_per_minute": 3, "max_concurrent": 1},
    )
    db_session.add_all(
        [
            _lead("lead_engine_exception", "+15550010008"),
            _lead("lead_engine_pending", "+15550010009"),
        ]
    )
    await db_session.flush()
    await campaign_service.enroll_leads(db_session, campaign.id)
    campaign.status = "running"
    now = datetime(2026, 8, 24, 12, 0, tzinfo=UTC)

    failed = await campaign_service.dispatch_due_campaign(
        db_session,
        campaign,
        worker_id="worker-a",
        now=now,
        engine_client=FailingEngine(),
    )
    retry = await campaign_service.dispatch_due_campaign(
        db_session,
        campaign,
        worker_id="worker-a",
        now=now + timedelta(seconds=1),
        engine_client=CapturingEngine(),
    )

    assert failed.failed == 1
    assert failed.retried == 0
    assert retry.dispatched == 0
    calls = (await db_session.scalars(select(Call).where(Call.campaign_id == campaign.id))).all()
    failed_call = next(call for call in calls if call.to_e164 == "+15550010008")
    assert failed_call.outbound_dispatch_status == "dispatch_failed"
    assert all(call.to_e164 != "+15550010009" for call in calls)
    failed_enrollment = await db_session.scalar(
        select(CampaignEnrollment).where(CampaignEnrollment.lead_id == "lead_engine_exception")
    )
    assert failed_enrollment is not None
    assert failed_enrollment.status == "in_progress"
    assert failed_enrollment.last_call_id == failed_call.id
    assert failed_enrollment.next_attempt_at is None
