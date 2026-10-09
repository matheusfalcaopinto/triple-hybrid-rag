"""Campaign capacity guarantees across independent PostgreSQL transactions."""

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import cast
from uuid import uuid4

import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from control_plane.config import settings
from control_plane.db.models.call import Call
from control_plane.db.models.campaign import Campaign, CampaignAttempt, CampaignEnrollment
from control_plane.db.models.lead import Lead
from control_plane.demo.seed import seed_demo_database
from control_plane.services.call_engine import (
    CallCommandResult,
    CallEngineClient,
    StartOutboundCallCommand,
)
from control_plane.services.campaign_service import CampaignService
from tests.test_migrations import (
    _alembic,
    _cleanup_postgres_container,
    _require_postgres_migration_integration,
    _start_postgres,
)


@asynccontextmanager
async def _campaign_database(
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


class _GatedEngine:
    """Hold the first dispatch open while another DB transaction attempts work."""

    def __init__(self) -> None:
        self.commands: list[StartOutboundCallCommand] = []
        self.first_entered = asyncio.Event()
        self.second_entered = asyncio.Event()
        self.release_first = asyncio.Event()

    async def start_outbound_call(
        self, command: StartOutboundCallCommand, *, idempotency_key: str
    ) -> CallCommandResult:
        self.commands.append(command)
        engine_call_id = str(uuid4())
        if len(self.commands) == 1:
            self.first_entered.set()
            await self.release_first.wait()
        else:
            self.second_entered.set()
        return CallCommandResult(
            product_call_id=command.product_call_id,
            engine_call_id=engine_call_id,
            provider="fake",
            provider_call_sid=None,
            direction="outbound",
            status="dialing",
            trace_id=command.trace_id,
            created_at=datetime.now(UTC),
        )


class _IndependentReaderEngine:
    """Capture whether reservation state is committed before engine invocation."""

    def __init__(self, sessions: async_sessionmaker[AsyncSession]) -> None:
        self.sessions = sessions
        self.commands: list[StartOutboundCallCommand] = []
        self.visible_call = False
        self.visible_attempt = False
        self.visible_enrollment = False

    async def start_outbound_call(
        self, command: StartOutboundCallCommand, *, idempotency_key: str
    ) -> CallCommandResult:
        self.commands.append(command)
        async with self.sessions() as reader_session:
            call = await reader_session.scalar(
                select(Call).where(Call.product_call_id == command.product_call_id)
            )
            self.visible_call = call is not None and call.outbound_dispatch_status == "dispatching"
            if call is not None:
                attempt = await reader_session.scalar(
                    select(CampaignAttempt).where(CampaignAttempt.call_id == call.id)
                )
                enrollment = await reader_session.scalar(
                    select(CampaignEnrollment).where(CampaignEnrollment.last_call_id == call.id)
                )
                self.visible_attempt = (
                    attempt is not None
                    and attempt.status == "dispatching"
                    and attempt.call_id == call.id
                )
                self.visible_enrollment = (
                    enrollment is not None
                    and enrollment.status == "in_progress"
                    and enrollment.last_call_id == call.id
                )
        return CallCommandResult(
            product_call_id=command.product_call_id,
            engine_call_id=str(uuid4()),
            provider="fake",
            provider_call_sid=None,
            direction="outbound",
            status="dialing",
            trace_id=command.trace_id,
            created_at=datetime.now(UTC),
        )


class _FailingAfterCommandEngine:
    """Record a command and then raise to model unknown external execution."""

    def __init__(self) -> None:
        self.commands: list[StartOutboundCallCommand] = []
        self.idempotency_keys: list[str] = []

    async def start_outbound_call(
        self, command: StartOutboundCallCommand, *, idempotency_key: str
    ) -> CallCommandResult:
        self.commands.append(command)
        self.idempotency_keys.append(idempotency_key)
        raise RuntimeError("engine_timeout_after_submit")


async def _seed_running_campaign(
    sessions: async_sessionmaker[AsyncSession],
    *,
    campaign_id: str,
    source: str,
    pace: dict[str, int],
    lead_count: int,
) -> None:
    async with sessions() as session:
        await seed_demo_database(session)
        session.add(Campaign(
            id=campaign_id,
            establishment_id="demo_est_aurora",
            name="Owned PostgreSQL capacity fixture",
            agent_id="demo_agent_lia",
            agent_version_id="demo_agent_lia_v1",
            provider="fake",
            channel="pstn",
            from_e164="+551140420260",
            status="running",
            lead_filter={"source": source},
            pace_config=pace,
            schedule={
                "timezone": "UTC",
                "days": ["sat"],
                "start": "09:00",
                "end": "18:00",
            },
        ))
        for index in range(lead_count):
            session.add(Lead(
                id=f"{source}_lead_{index}",
                establishment_id="demo_est_aurora",
                name=f"Capacity fixture {index}",
                phone_e164=f"+15550004{index:03d}",
                status="new",
                source=source,
            ))
        await session.flush()
        await CampaignService().enroll_leads(session, campaign_id)
        await session.commit()


@pytest.mark.integration
async def test_engine_invocation_sees_committed_reservation_from_independent_reader(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The engine must not see a command until product reservation state is durable."""
    monkeypatch.setattr(settings, "campaign_dialer_enabled", True)
    monkeypatch.setattr(settings, "campaign_live_approved", True)
    monkeypatch.setattr(settings, "campaign_destination_allowlist", "")
    monkeypatch.setattr(settings, "campaign_establishment_allowlist", "")
    campaign_id = "cmp_committed_reservation"
    async with _campaign_database("campaign-committed-reservation") as sessions:
        await _seed_running_campaign(
            sessions,
            campaign_id=campaign_id,
            source="pg-durable",
            pace={"max_concurrent": 1, "calls_per_minute": 1},
            lead_count=1,
        )
        engine = _IndependentReaderEngine(sessions)

        async with sessions() as worker_session:
            campaign = await worker_session.get(Campaign, campaign_id)
            assert campaign is not None
            result = await CampaignService().dispatch_due_campaign(
                worker_session,
                campaign,
                worker_id="durability-worker",
                now=datetime(2026, 9, 5, 12, tzinfo=UTC),
                engine_client=cast(CallEngineClient, engine),
            )
            await worker_session.commit()

        assert result.dispatched == 1
        assert len(engine.commands) == 1
        assert engine.visible_call is True
        assert engine.visible_attempt is True
        assert engine.visible_enrollment is True


@pytest.mark.integration
async def test_reservation_commit_failure_sends_no_engine_command(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If the reservation cannot commit, no external engine command is allowed."""
    monkeypatch.setattr(settings, "campaign_dialer_enabled", True)
    monkeypatch.setattr(settings, "campaign_live_approved", True)
    monkeypatch.setattr(settings, "campaign_destination_allowlist", "")
    monkeypatch.setattr(settings, "campaign_establishment_allowlist", "")
    campaign_id = "cmp_commit_failure"
    gated = _GatedEngine()
    gated.release_first.set()
    async with _campaign_database("campaign-commit-failure") as sessions:
        await _seed_running_campaign(
            sessions,
            campaign_id=campaign_id,
            source="postgres-commit-failure",
            pace={"max_concurrent": 1, "calls_per_minute": 1},
            lead_count=1,
        )

        async with sessions() as worker_session:
            campaign = await worker_session.get(Campaign, campaign_id)
            assert campaign is not None
            real_commit = worker_session.commit
            commit_attempts = 0

            async def fail_first_commit() -> None:
                nonlocal commit_attempts
                commit_attempts += 1
                if commit_attempts == 1:
                    raise RuntimeError("reservation_commit_failed")
                await real_commit()

            monkeypatch.setattr(worker_session, "commit", fail_first_commit)
            with pytest.raises(RuntimeError, match="reservation_commit_failed"):
                await CampaignService().dispatch_due_campaign(
                    worker_session,
                    campaign,
                    worker_id="commit-failure-worker",
                    now=datetime(2026, 9, 5, 12, tzinfo=UTC),
                    engine_client=cast(CallEngineClient, gated),
                )
                await worker_session.commit()

        assert commit_attempts == 1
        assert gated.commands == []


@pytest.mark.integration
async def test_cancel_after_durable_prelease_does_not_dial_or_strand_later_leases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancellation after a durable prelease must quarantine only the active command."""
    monkeypatch.setattr(settings, "campaign_dialer_enabled", True)
    monkeypatch.setattr(settings, "campaign_live_approved", True)
    monkeypatch.setattr(settings, "campaign_destination_allowlist", "")
    monkeypatch.setattr(settings, "campaign_establishment_allowlist", "")
    campaign_id = "cmp_cancel_preleased"
    gated = _GatedEngine()
    async with _campaign_database("campaign-cancel-preleased") as sessions:
        await _seed_running_campaign(
            sessions,
            campaign_id=campaign_id,
            source="postgres-cancel-preleased",
            pace={"max_concurrent": 2, "calls_per_minute": 2},
            lead_count=3,
        )

        async def dispatch() -> int:
            async with sessions() as worker_session:
                campaign = await worker_session.get(Campaign, campaign_id)
                assert campaign is not None
                result = await CampaignService().dispatch_due_campaign(
                    worker_session,
                    campaign,
                    worker_id="cancel-preleased-worker",
                    now=datetime(2026, 9, 5, 12, tzinfo=UTC),
                    engine_client=cast(CallEngineClient, gated),
                )
                await worker_session.commit()
                return result.dispatched

        async def cancel() -> bool:
            async with sessions() as controller_session:
                stopped = await CampaignService().cancel_campaign(controller_session, campaign_id)
                await controller_session.commit()
                return stopped is not None

        dispatch_task = asyncio.create_task(dispatch())
        cancel_task: asyncio.Task[bool] | None = None
        try:
            await asyncio.wait_for(gated.first_entered.wait(), timeout=10)
            cancel_task = asyncio.create_task(cancel())
            await asyncio.sleep(0.1)
        except BaseException:
            dispatch_task.cancel()
            await asyncio.gather(dispatch_task, return_exceptions=True)
            raise
        finally:
            gated.release_first.set()

        assert cancel_task is not None
        try:
            dispatched, cancelled = await asyncio.wait_for(
                asyncio.gather(dispatch_task, cancel_task),
                timeout=15,
            )
        except BaseException:
            dispatch_task.cancel()
            cancel_task.cancel()
            await asyncio.gather(dispatch_task, cancel_task, return_exceptions=True)
            raise

        assert dispatched == 1
        assert cancelled is True
        assert len(gated.commands) == 1
        async with sessions() as session:
            stranded = await session.scalar(
                select(func.count())
                .select_from(CampaignEnrollment)
                .where(
                    CampaignEnrollment.campaign_id == campaign_id,
                    CampaignEnrollment.status == "in_progress",
                    CampaignEnrollment.last_call_id.is_(None),
                )
            )
            assert stranded == 0
            skipped = await session.scalar(
                select(func.count())
                .select_from(CampaignEnrollment)
                .where(
                    CampaignEnrollment.campaign_id == campaign_id,
                    CampaignEnrollment.status == "skipped",
                    CampaignEnrollment.last_error == "campaign_cancelled",
                )
            )
            assert skipped == 2


@pytest.mark.integration
async def test_pause_after_durable_prelease_releases_later_leases_without_dialing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Pause after one command must release no-call preleases for a later resume."""
    monkeypatch.setattr(settings, "campaign_dialer_enabled", True)
    monkeypatch.setattr(settings, "campaign_live_approved", True)
    monkeypatch.setattr(settings, "campaign_destination_allowlist", "")
    monkeypatch.setattr(settings, "campaign_establishment_allowlist", "")
    campaign_id = "cmp_pause_preleased"
    gated = _GatedEngine()
    async with _campaign_database("campaign-pause-preleased") as sessions:
        await _seed_running_campaign(
            sessions,
            campaign_id=campaign_id,
            source="postgres-pause-preleased",
            pace={"max_concurrent": 2, "calls_per_minute": 2},
            lead_count=3,
        )

        async def dispatch() -> int:
            async with sessions() as worker_session:
                campaign = await worker_session.get(Campaign, campaign_id)
                assert campaign is not None
                result = await CampaignService().dispatch_due_campaign(
                    worker_session,
                    campaign,
                    worker_id="pause-preleased-worker",
                    now=datetime(2026, 9, 5, 12, tzinfo=UTC),
                    engine_client=cast(CallEngineClient, gated),
                )
                await worker_session.commit()
                return result.dispatched

        async def pause() -> bool:
            async with sessions() as controller_session:
                stopped = await CampaignService().pause_campaign(controller_session, campaign_id)
                await controller_session.commit()
                return stopped is not None

        dispatch_task = asyncio.create_task(dispatch())
        pause_task: asyncio.Task[bool] | None = None
        try:
            await asyncio.wait_for(gated.first_entered.wait(), timeout=10)
            pause_task = asyncio.create_task(pause())
            await asyncio.sleep(0.1)
        except BaseException:
            dispatch_task.cancel()
            await asyncio.gather(dispatch_task, return_exceptions=True)
            raise
        finally:
            gated.release_first.set()

        assert pause_task is not None
        try:
            dispatched, paused = await asyncio.wait_for(
                asyncio.gather(dispatch_task, pause_task),
                timeout=15,
            )
        except BaseException:
            dispatch_task.cancel()
            pause_task.cancel()
            await asyncio.gather(dispatch_task, pause_task, return_exceptions=True)
            raise

        assert dispatched == 1
        assert paused is True
        assert len(gated.commands) == 1
        async with sessions() as session:
            campaign = await session.get(Campaign, campaign_id)
            assert campaign is not None
            assert campaign.status == "paused"
            stranded = await session.scalar(
                select(func.count())
                .select_from(CampaignEnrollment)
                .where(
                    CampaignEnrollment.campaign_id == campaign_id,
                    CampaignEnrollment.status == "in_progress",
                    CampaignEnrollment.last_call_id.is_(None),
                )
            )
            assert stranded == 0
            callable_later = await session.scalar(
                select(func.count())
                .select_from(CampaignEnrollment)
                .where(
                    CampaignEnrollment.campaign_id == campaign_id,
                    CampaignEnrollment.status == "pending",
                    CampaignEnrollment.last_call_id.is_(None),
                )
            )
            assert callable_later == 2


@pytest.mark.integration
async def test_unknown_engine_execution_survives_worker_rollback_without_redial(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A timeout after submit is quarantined durably even if the caller rolls back."""
    monkeypatch.setattr(settings, "campaign_dialer_enabled", True)
    monkeypatch.setattr(settings, "campaign_live_approved", True)
    monkeypatch.setattr(settings, "campaign_destination_allowlist", "")
    monkeypatch.setattr(settings, "campaign_establishment_allowlist", "")
    campaign_id = "cmp_unknown_rollback"
    failing = _FailingAfterCommandEngine()
    retry_engine = _GatedEngine()
    retry_engine.release_first.set()
    async with _campaign_database("campaign-unknown-rollback") as sessions:
        await _seed_running_campaign(
            sessions,
            campaign_id=campaign_id,
            source="postgres-unknown-rollback",
            pace={"max_concurrent": 1, "calls_per_minute": 3},
            lead_count=2,
        )

        async with sessions() as worker_session:
            campaign = await worker_session.get(Campaign, campaign_id)
            assert campaign is not None
            result = await CampaignService().dispatch_due_campaign(
                worker_session,
                campaign,
                worker_id="unknown-worker",
                now=datetime(2026, 9, 5, 12, tzinfo=UTC),
                engine_client=cast(CallEngineClient, failing),
            )
            await worker_session.rollback()

        assert result.failed == 1
        assert len(failing.commands) == 1

        async with sessions() as retry_session:
            campaign = await retry_session.get(Campaign, campaign_id)
            assert campaign is not None
            retry = await CampaignService().dispatch_due_campaign(
                retry_session,
                campaign,
                worker_id="retry-worker",
                now=datetime(2026, 9, 5, 12, 0, 1, tzinfo=UTC),
                engine_client=cast(CallEngineClient, retry_engine),
            )
            await retry_session.commit()

        assert retry.dispatched == 0
        assert retry_engine.commands == []
        async with sessions() as session:
            call = await session.scalar(select(Call).where(Call.campaign_id == campaign_id))
            assert call is not None
            assert call.outbound_dispatch_status == "dispatch_failed"
            enrollment = await session.scalar(
                select(CampaignEnrollment).where(CampaignEnrollment.last_call_id == call.id)
            )
            assert enrollment is not None
            assert enrollment.status == "in_progress"
            attempt = await session.scalar(
                select(CampaignAttempt).where(CampaignAttempt.call_id == call.id)
            )
            assert attempt is not None
            assert attempt.status == "dispatch_failed"
            assert attempt.idempotency_key.startswith(f"campaign:{campaign_id}:")


@pytest.mark.integration
@pytest.mark.parametrize(
    "pace", [
        {"max_concurrent": 1, "calls_per_minute": 2},
        {"max_concurrent": 2, "calls_per_minute": 1},
    ], ids=["concurrency", "rate"],
)
async def test_independent_workers_share_campaign_capacity(
    monkeypatch: pytest.MonkeyPatch, pace: dict[str, int]
) -> None:
    """Enrollment SKIP LOCKED alone must not oversubscribe campaign-wide limits."""
    monkeypatch.setattr(settings, "campaign_dialer_enabled", True)
    monkeypatch.setattr(settings, "campaign_live_approved", True)
    monkeypatch.setattr(settings, "campaign_destination_allowlist", "")
    monkeypatch.setattr(settings, "campaign_establishment_allowlist", "")
    campaign_id = "cmp_capacity"
    dispatch_time = datetime(2026, 9, 5, 12, tzinfo=UTC)
    gated = _GatedEngine()
    async with _campaign_database("campaign-capacity") as sessions:
        await _seed_running_campaign(
            sessions,
            campaign_id=campaign_id,
            source="postgres-capacity",
            pace=pace,
            lead_count=3,
        )

        async def dispatch(worker_id: str) -> int:
            # Each service has its own session/transaction; no process-local wrapper lock.
            async with sessions() as worker_session:
                campaign = await worker_session.get(Campaign, campaign_id)
                assert campaign is not None
                result = await CampaignService().dispatch_due_campaign(
                    worker_session, campaign, worker_id=worker_id,
                    now=dispatch_time, engine_client=cast(CallEngineClient, gated),
                )
                await worker_session.commit()
                return result.dispatched

        first = asyncio.create_task(dispatch("worker-one"))
        second: asyncio.Task[int] | None = None
        entered: asyncio.Task[bool] | None = None
        try:
            await asyncio.wait_for(gated.first_entered.wait(), timeout=10)
            second = asyncio.create_task(dispatch("worker-two"))
            entered = asyncio.create_task(gated.second_entered.wait())
            await asyncio.wait([second, entered], timeout=3, return_when=asyncio.FIRST_COMPLETED)
        finally:
            gated.release_first.set()
            if entered is not None:
                entered.cancel()
                await asyncio.gather(entered, return_exceptions=True)
            tasks = [first] if second is None else [first, second]
            results = await asyncio.wait_for(asyncio.gather(*tasks), timeout=15)

        assert len(gated.commands) == 1, "independent workers exceeded campaign capacity"
        assert sum(results) == 1
        async with sessions() as session:
            assert await _call_count(session, campaign_id) == 1


@pytest.mark.integration
@pytest.mark.parametrize("transition", ["pause", "cancel"])
async def test_dispatch_refreshes_stale_running_campaign_before_leasing(
    monkeypatch: pytest.MonkeyPatch, transition: str
) -> None:
    """A preloaded campaign object must not dispatch after another transaction stops it."""
    monkeypatch.setattr(settings, "campaign_dialer_enabled", True)
    monkeypatch.setattr(settings, "campaign_live_approved", True)
    monkeypatch.setattr(settings, "campaign_destination_allowlist", "")
    monkeypatch.setattr(settings, "campaign_establishment_allowlist", "")
    campaign_id = f"cmp_stale_{transition}"
    gated = _GatedEngine()
    gated.release_first.set()
    async with _campaign_database(f"campaign-stale-{transition}") as sessions:
        await _seed_running_campaign(
            sessions,
            campaign_id=campaign_id,
            source=f"postgres-stale-{transition}",
            pace={"max_concurrent": 1, "calls_per_minute": 1},
            lead_count=2,
        )

        async with sessions() as dispatcher_session:
            campaign = await dispatcher_session.get(Campaign, campaign_id)
            assert campaign is not None
            assert campaign.status == "running"

            async with sessions() as controller_session:
                if transition == "pause":
                    stopped = await CampaignService().pause_campaign(
                        controller_session, campaign_id
                    )
                else:
                    stopped = await CampaignService().cancel_campaign(
                        controller_session, campaign_id
                    )
                assert stopped is not None
                await controller_session.commit()

            result = await CampaignService().dispatch_due_campaign(
                dispatcher_session,
                campaign,
                worker_id="stale-worker",
                now=datetime(2026, 9, 5, 12, tzinfo=UTC),
                engine_client=cast(CallEngineClient, gated),
            )
            await dispatcher_session.commit()

        assert result.dispatched == 0
        assert result.leased == 0
        assert gated.commands == []
        async with sessions() as session:
            assert await _call_count(session, campaign_id) == 0


@pytest.mark.integration
async def test_cancel_during_dispatch_skips_future_work_without_touching_active_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Concurrent cancellation must complete and leave an accepted in-flight call active."""
    monkeypatch.setattr(settings, "campaign_dialer_enabled", True)
    monkeypatch.setattr(settings, "campaign_live_approved", True)
    monkeypatch.setattr(settings, "campaign_destination_allowlist", "")
    monkeypatch.setattr(settings, "campaign_establishment_allowlist", "")
    campaign_id = "cmp_cancel_gate"
    gated = _GatedEngine()
    async with _campaign_database("campaign-cancel-gate") as sessions:
        await _seed_running_campaign(
            sessions,
            campaign_id=campaign_id,
            source="postgres-cancel-gate",
            pace={"max_concurrent": 1, "calls_per_minute": 1},
            lead_count=3,
        )

        async def dispatch() -> int:
            async with sessions() as worker_session:
                campaign = await worker_session.get(Campaign, campaign_id)
                assert campaign is not None
                result = await CampaignService().dispatch_due_campaign(
                    worker_session,
                    campaign,
                    worker_id="cancel-race-worker",
                    now=datetime(2026, 9, 5, 12, tzinfo=UTC),
                    engine_client=cast(CallEngineClient, gated),
                )
                await worker_session.commit()
                return result.dispatched

        async def cancel() -> bool:
            async with sessions() as controller_session:
                stopped = await CampaignService().cancel_campaign(controller_session, campaign_id)
                await controller_session.commit()
                return stopped is not None

        dispatch_task = asyncio.create_task(dispatch())
        cancel_task: asyncio.Task[bool] | None = None
        try:
            await asyncio.wait_for(gated.first_entered.wait(), timeout=10)
            cancel_task = asyncio.create_task(cancel())
            await asyncio.sleep(0.1)
        except BaseException:
            dispatch_task.cancel()
            await asyncio.gather(dispatch_task, return_exceptions=True)
            raise
        finally:
            gated.release_first.set()

        assert cancel_task is not None
        try:
            dispatched, cancelled = await asyncio.wait_for(
                asyncio.gather(dispatch_task, cancel_task),
                timeout=15,
            )
        except BaseException:
            dispatch_task.cancel()
            cancel_task.cancel()
            await asyncio.gather(dispatch_task, cancel_task, return_exceptions=True)
            raise

        assert dispatched == 1
        assert cancelled is True
        assert len(gated.commands) == 1
        async with sessions() as session:
            campaign = await session.get(Campaign, campaign_id)
            assert campaign is not None
            assert campaign.status == "cancelled"

            calls = list((await session.execute(
                select(Call).where(Call.campaign_id == campaign_id)
            )).scalars().all())
            assert len(calls) == 1
            active_call = calls[0]
            assert active_call.status == "queued"
            assert active_call.outbound_dispatch_status == "dispatched"

            active_enrollment = await session.scalar(
                select(CampaignEnrollment).where(
                    CampaignEnrollment.campaign_id == campaign_id,
                    CampaignEnrollment.last_call_id == active_call.id,
                )
            )
            assert active_enrollment is not None
            assert active_enrollment.status == "in_progress"

            future_statuses = list((await session.execute(
                select(CampaignEnrollment.status, CampaignEnrollment.last_error).where(
                    CampaignEnrollment.campaign_id == campaign_id,
                    CampaignEnrollment.last_call_id.is_(None),
                )
            )).all())
            assert future_statuses == [("skipped", "campaign_cancelled")] * 2


async def _call_count(session: AsyncSession, campaign_id: str) -> int:
    return int(await session.scalar(
        select(func.count()).select_from(Call).where(Call.campaign_id == campaign_id)
    ) or 0)
