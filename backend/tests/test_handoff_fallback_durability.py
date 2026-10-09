"""Fallback reservations and outcomes survive independent transactions and worker loss."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Mapping
from datetime import UTC, datetime, timedelta
from typing import Any, cast
from uuid import uuid4

import pytest
import pytest_asyncio
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from control_plane.db.models.call import Call, CallEvent, HandoffRequest
from control_plane.db.models.establishment import Establishment
from control_plane.db.models.integration import EstablishmentCrmBinding
from control_plane.db.session import ControlPlaneSession
from control_plane.services.call_engine import (
    CallEngineClient,
    HandoffCallCommand,
    HandoffCommandResult,
)
from control_plane.services.handoff_fallback_service import HandoffFallbackService
from tests.test_handoff_fallback import FakeCrm, FakeEngine, _crm
from tests.test_tool_gateway_postgres import _tool_gateway_database


@pytest_asyncio.fixture(params=["sqlite", "postgres"])
async def fallback_sessions(
    request: pytest.FixtureRequest, test_engine: AsyncEngine,
) -> AsyncIterator[async_sessionmaker[ControlPlaneSession]]:
    if request.param == "postgres":
        async with _tool_gateway_database("handoff-durability") as sessions:
            yield async_sessionmaker(
                sessions.kw["bind"], class_=ControlPlaneSession, expire_on_commit=False,
            )
    else:
        yield async_sessionmaker(test_engine, class_=ControlPlaneSession, expire_on_commit=False)


async def _seed(
    sessions: async_sessionmaker[ControlPlaneSession], *, count: int = 1,
) -> list[str]:
    handoff_ids = []
    async with sessions() as session:
        tenant_id = str(uuid4())
        session.add(Establishment(id=tenant_id, name="Fallback durability"))
        await session.flush()
        for index in range(count):
            call_id, handoff_id = str(uuid4()), str(uuid4())
            session.add(Call(
                id=call_id, establishment_id=tenant_id, product_call_id=str(uuid4()),
                engine_call_id=str(uuid4()), provider="fake", channel="pstn",
                direction="inbound", from_e164="+15550001001", to_e164="+15550001002",
                status="in_progress",
            ))
            await session.flush()
            session.add(HandoffRequest(
                id=handoff_id, establishment_id=tenant_id, call_id=call_id,
                idempotency_key=f"request:{handoff_id}", status="queued", mode="warm_browser",
                fallback_mode="pstn_cold_transfer", handoff_e164="+15550009999",
                trace_id=f"trace:{handoff_id}",
                expires_at=datetime.now(UTC) - timedelta(seconds=100 - index),
                fallback_status="pending", fallback_next_attempt_at=datetime.now(UTC),
            ))
            handoff_ids.append(handoff_id)
        await session.commit()
    return handoff_ids


class ObservingEngine(FakeEngine):
    def __init__(
        self, sessions: async_sessionmaker[ControlPlaneSession], handoff_id: str,
    ) -> None:
        super().__init__()
        self.sessions = sessions
        self.handoff_id = handoff_id
        self.reservation: tuple[str, int, str | None] | None = None
        self.keys: list[str] = []

    async def handoff_call(
        self, command: HandoffCallCommand, *, idempotency_key: str,
    ) -> HandoffCommandResult:
        async with self.sessions() as observer:
            handoff = await observer.get(HandoffRequest, self.handoff_id)
            assert handoff is not None
            self.reservation = (
                handoff.fallback_status, handoff.fallback_attempts, handoff.lease_owner,
            )
        self.keys.append(idempotency_key)
        return await super().handoff_call(command, idempotency_key=idempotency_key)


async def test_reservation_and_result_are_durable_without_callers_commit(
    fallback_sessions: async_sessionmaker[ControlPlaneSession],
) -> None:
    handoff_id, = await _seed(fallback_sessions)
    engine = ObservingEngine(fallback_sessions, handoff_id)
    async with fallback_sessions() as session:
        assert await HandoffFallbackService().process_due_fallbacks(
            session, worker_id="worker-a", engine_client=cast(CallEngineClient, engine),
        ) == 1
        await session.rollback()

    assert engine.reservation == ("running", 1, "worker-a")
    assert engine.keys == [f"handoff-fallback:{handoff_id}"]
    async with fallback_sessions() as observer:
        handoff = await observer.get(HandoffRequest, handoff_id)
        assert handoff is not None and handoff.fallback_status == "succeeded"
        assert await observer.scalar(select(CallEvent.id).where(
            CallEvent.idempotency_key == f"{handoff_id}:fallback:succeeded",
        )) is not None


@pytest.mark.parametrize("failed_commit", [1, 2])
async def test_commit_failure_preserves_reservation_without_blind_redispatch(
    fallback_sessions: async_sessionmaker[ControlPlaneSession], failed_commit: int,
) -> None:
    class FailingSession(ControlPlaneSession):
        commit_count = 0

        async def commit(self) -> None:
            self.commit_count += 1
            if self.commit_count == failed_commit:
                raise RuntimeError("synthetic commit failure")
            await super().commit()

    handoff_id, = await _seed(fallback_sessions)
    failing_sessions = async_sessionmaker(
        fallback_sessions.kw["bind"], class_=FailingSession, expire_on_commit=False,
    )
    engine = FakeEngine()
    service = HandoffFallbackService()
    async with failing_sessions() as session:
        with pytest.raises(RuntimeError, match="synthetic commit failure"):
            await service.process_due_fallbacks(
                session, worker_id="worker-a", engine_client=cast(CallEngineClient, engine),
            )
        await session.rollback()

    assert len(engine.commands) == failed_commit - 1
    async with fallback_sessions() as observer:
        handoff = await observer.get(HandoffRequest, handoff_id)
        assert handoff is not None
        if failed_commit == 1:
            assert (handoff.fallback_status, handoff.fallback_attempts) == ("pending", 0)
            return
        assert (handoff.fallback_status, handoff.fallback_attempts) == ("running", 1)
        handoff.locked_until = datetime.now(UTC) - timedelta(seconds=1)
        await observer.commit()

    async with fallback_sessions() as recovered:
        assert await service.process_due_fallbacks(
            recovered, worker_id="worker-b", engine_client=cast(CallEngineClient, engine),
        ) == 1
    assert len(engine.commands) == 1
    async with fallback_sessions() as observer:
        handoff = await observer.get(HandoffRequest, handoff_id)
        assert handoff is not None
        assert (handoff.fallback_status, handoff.fallback_attempts) == ("failed", 1)
        assert handoff.fallback_result is not None
        assert handoff.fallback_result["uncertain"] is True
        assert handoff.fallback_result["retry"] is False


async def test_later_batch_failure_does_not_rollback_previous_success(
    fallback_sessions: async_sessionmaker[ControlPlaneSession], monkeypatch: pytest.MonkeyPatch,
) -> None:
    first_id, second_id = await _seed(fallback_sessions, count=2)
    service = HandoffFallbackService()
    original = service._mark_success

    async def fail_second(
        session: AsyncSession, handoff: HandoffRequest, call: Call, result: dict[str, Any],
    ) -> None:
        if handoff.id == second_id:
            raise RuntimeError("second result persistence failed")
        await original(session, handoff, call, result)

    monkeypatch.setattr(service, "_mark_success", fail_second)
    engine = FakeEngine()
    async with fallback_sessions() as session:
        with pytest.raises(RuntimeError, match="second result persistence failed"):
            await service.process_due_fallbacks(
                session, worker_id="worker-a", engine_client=cast(CallEngineClient, engine),
            )
        await session.rollback()
    assert len(engine.commands) == 2
    async with fallback_sessions() as observer:
        first = await observer.get(HandoffRequest, first_id)
        second = await observer.get(HandoffRequest, second_id)
        assert first is not None and first.fallback_status == "succeeded"
        assert second is not None and second.fallback_status == "running"


async def test_cancelled_dispatch_leaves_durable_reservation(
    fallback_sessions: async_sessionmaker[ControlPlaneSession],
) -> None:
    class CancelledEngine(FakeEngine):
        async def handoff_call(
            self, command: HandoffCallCommand, *, idempotency_key: str,
        ) -> HandoffCommandResult:
            raise asyncio.CancelledError

    handoff_id, = await _seed(fallback_sessions)
    async with fallback_sessions() as session:
        with pytest.raises(asyncio.CancelledError):
            await HandoffFallbackService().process_due_fallbacks(
                session, worker_id="worker-a", engine_client=cast(CallEngineClient, CancelledEngine()),
            )
        await session.rollback()
    async with fallback_sessions() as observer:
        handoff = await observer.get(HandoffRequest, handoff_id)
        assert handoff is not None
        assert (handoff.fallback_status, handoff.fallback_attempts) == ("running", 1)


async def test_unexpired_running_is_not_recovered_or_redispatched(
    fallback_sessions: async_sessionmaker[ControlPlaneSession],
) -> None:
    handoff_id, = await _seed(fallback_sessions)
    async with fallback_sessions() as session:
        handoff = await session.get(HandoffRequest, handoff_id)
        assert handoff is not None
        handoff.fallback_status = "running"
        handoff.fallback_attempts = 2
        handoff.locked_until = datetime.now(UTC) + timedelta(seconds=60)
        await session.commit()
    engine = FakeEngine()
    async with fallback_sessions() as session:
        assert await HandoffFallbackService().process_due_fallbacks(
            session, worker_id="worker-b", engine_client=cast(CallEngineClient, engine),
        ) == 0
    assert not engine.commands


@pytest.mark.parametrize("missing_lease", [False, True])
async def test_expired_running_at_attempt_limit_becomes_uncertain_without_dispatch(
    fallback_sessions: async_sessionmaker[ControlPlaneSession], missing_lease: bool,
) -> None:
    handoff_id, = await _seed(fallback_sessions)
    async with fallback_sessions() as session:
        handoff = await session.get(HandoffRequest, handoff_id)
        assert handoff is not None
        handoff.fallback_status = "running"
        handoff.fallback_attempts = 3
        handoff.locked_until = None if missing_lease else datetime.now(UTC) - timedelta(seconds=1)
        await session.commit()
    engine = FakeEngine()
    async with fallback_sessions() as session:
        assert await HandoffFallbackService().process_due_fallbacks(
            session, worker_id="worker-b", engine_client=cast(CallEngineClient, engine),
        ) == 1
    assert not engine.commands
    async with fallback_sessions() as observer:
        handoff = await observer.get(HandoffRequest, handoff_id)
        assert handoff is not None
        assert (handoff.fallback_status, handoff.fallback_attempts) == ("failed", 3)
        assert handoff.fallback_result is not None and handoff.fallback_result["uncertain"] is True


@pytest.mark.parametrize("engine_fails", [False, True])
async def test_late_result_cannot_overwrite_expired_attempt_recovery(
    fallback_sessions: async_sessionmaker[ControlPlaneSession],
    engine_fails: bool,
) -> None:
    entered, release = asyncio.Event(), asyncio.Event()

    class DelayedEngine(FakeEngine):
        async def handoff_call(
            self, command: HandoffCallCommand, *, idempotency_key: str,
        ) -> HandoffCommandResult:
            entered.set()
            await asyncio.wait_for(release.wait(), timeout=5)
            return await super().handoff_call(command, idempotency_key=idempotency_key)

    handoff_id, = await _seed(fallback_sessions)
    service = HandoffFallbackService()
    engine = DelayedEngine(fail=engine_fails)
    replacement_engine = FakeEngine()

    async def original_worker() -> int:
        async with fallback_sessions() as session:
            return await service.process_due_fallbacks(
                session, worker_id="worker-a", engine_client=cast(CallEngineClient, engine),
            )

    task = asyncio.create_task(original_worker())
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        async with fallback_sessions() as clock_advance:
            handoff = await clock_advance.get(HandoffRequest, handoff_id)
            assert handoff is not None
            handoff.locked_until = datetime.now(UTC) - timedelta(seconds=1)
            await clock_advance.commit()
        async with fallback_sessions() as recovery:
            assert await service.process_due_fallbacks(
                recovery, worker_id="worker-b",
                engine_client=cast(CallEngineClient, replacement_engine),
            ) == 1
        release.set()
        await asyncio.wait_for(task, timeout=5)
    finally:
        release.set()
        if not task.done():
            task.cancel()
        await asyncio.gather(task, return_exceptions=True)

    assert not replacement_engine.commands
    async with fallback_sessions() as observer:
        handoff = await observer.get(HandoffRequest, handoff_id)
        assert handoff is not None and handoff.fallback_status == "failed"
        assert handoff.fallback_result is not None and handoff.fallback_result["uncertain"] is True
        call = await observer.get(Call, handoff.call_id)
        assert call is not None and call.status == "in_progress"
        assert await observer.scalar(select(CallEvent.id).where(
            CallEvent.idempotency_key == f"{handoff_id}:fallback:succeeded",
        )) is None


async def test_crm_recovery_does_not_repeat_old_operation_under_changed_binding(
    fallback_sessions: async_sessionmaker[ControlPlaneSession],
) -> None:
    class FailResultCommit(ControlPlaneSession):
        commits = 0

        async def commit(self) -> None:
            self.commits += 1
            if self.commits == 2:
                raise RuntimeError("lost result commit")
            await super().commit()

    handoff_id, = await _seed(fallback_sessions)
    binding_id = str(uuid4())
    async with fallback_sessions() as setup:
        handoff = await setup.get(HandoffRequest, handoff_id)
        assert handoff is not None
        call = await setup.get(Call, handoff.call_id)
        assert call is not None
        call.channel = "whatsapp"
        handoff.fallback_mode = "crm_callback_task"
        setup.add(EstablishmentCrmBinding(
            id=binding_id, establishment_id=handoff.establishment_id,
            provider="supabase", external_account_id="original-org",
            selection_source="manual", is_active=True,
        ))
        await setup.commit()

    sessions = async_sessionmaker(
        fallback_sessions.kw["bind"], class_=FailResultCommit, expire_on_commit=False,
    )
    crm = FakeCrm()
    service = HandoffFallbackService()
    async with sessions() as first:
        with pytest.raises(RuntimeError, match="lost result commit"):
            await service.process_due_fallbacks(
                first, worker_id="worker-a", crm_adapter=_crm(crm),
            )
        await first.rollback()
    assert len(crm.tasks) == 1 and crm.tasks[0][0] == "original-org"
    assert crm.tasks[0][2]["idempotency_key"] == f"handoff-fallback:{handoff_id}:attempt:1"

    async with fallback_sessions() as changed:
        binding = await changed.get(EstablishmentCrmBinding, binding_id)
        handoff = await changed.get(HandoffRequest, handoff_id)
        assert binding is not None and handoff is not None
        binding.external_account_id = "replacement-org"
        handoff.locked_until = datetime.now(UTC) - timedelta(seconds=1)
        await changed.commit()

    async with fallback_sessions() as recovery:
        assert await service.process_due_fallbacks(
            recovery, worker_id="worker-b", crm_adapter=_crm(crm),
        ) == 1
    assert len(crm.tasks) == 1
    assert not any(org_id == "replacement-org" for org_id, _ in crm.customers)


@pytest.mark.parametrize("terminal_status", ["completed", "failed", "busy", "no_answer", "cancelled"])
async def test_external_result_does_not_regress_concurrent_terminal_call(
    fallback_sessions: async_sessionmaker[ControlPlaneSession],
    terminal_status: str,
) -> None:
    handoff_id, = await _seed(fallback_sessions)

    class TerminalDuringDispatch(FakeEngine):
        async def handoff_call(
            self, command: HandoffCallCommand, *, idempotency_key: str,
        ) -> HandoffCommandResult:
            async with fallback_sessions() as ingester:
                call = await ingester.scalar(select(Call).where(
                    Call.engine_call_id == command.engine_call_id,
                ))
                assert call is not None
                call.status = terminal_status
                call.ended_at = datetime.now(UTC)
                call.final_status = terminal_status
                await ingester.commit()
            return await super().handoff_call(command, idempotency_key=idempotency_key)

    async with fallback_sessions() as session:
        assert await HandoffFallbackService().process_due_fallbacks(
            session, worker_id="worker-a",
            engine_client=cast(CallEngineClient, TerminalDuringDispatch()),
        ) == 1
    async with fallback_sessions() as observer:
        handoff = await observer.get(HandoffRequest, handoff_id)
        assert handoff is not None
        call = await observer.get(Call, handoff.call_id)
        assert call is not None
        assert (call.status, call.final_status) == (terminal_status, terminal_status)
        assert call.ended_at is not None


@pytest.mark.parametrize("control", ["schedule", "skip"])
async def test_stale_control_does_not_reset_running_or_uncertain_fallback(
    fallback_sessions: async_sessionmaker[ControlPlaneSession], control: str,
) -> None:
    handoff_id, = await _seed(fallback_sessions)
    service = HandoffFallbackService()
    async with fallback_sessions() as stale:
        handoff = await stale.get(HandoffRequest, handoff_id)
        assert handoff is not None and handoff.fallback_status == "pending"
        # End the read transaction without expiring its deliberately stale identity map.
        await stale.commit()
        async with fallback_sessions() as worker:
            current = await worker.get(HandoffRequest, handoff_id)
            assert current is not None
            current.fallback_status = "running"
            current.fallback_attempts = 1
            current.lease_owner = "worker-a"
            current.locked_until = datetime.now(UTC) + timedelta(minutes=1)
            await worker.commit()
        action = service.schedule_fallback if control == "schedule" else service.skip_fallback
        await action(stale, handoff, reason="concurrent_operator_decision")
        await stale.commit()
        async with fallback_sessions() as observer:
            current = await observer.get(HandoffRequest, handoff_id)
            assert current is not None and current.fallback_status == "running"
            current.locked_until = None
            await observer.commit()
        async with fallback_sessions() as recovery:
            assert await service.process_due_fallbacks(
                recovery, worker_id="recovery", engine_client=cast(CallEngineClient, FakeEngine()),
            ) == 1
        await action(stale, handoff, reason="later_operator_decision")
        await stale.commit()
    async with fallback_sessions() as observer:
        current = await observer.get(HandoffRequest, handoff_id)
        assert current is not None and current.fallback_status == "failed"
        assert current.fallback_result is not None and current.fallback_result["uncertain"] is True


async def test_crm_dispatch_has_committed_destination_audit_and_no_open_transaction(
    fallback_sessions: async_sessionmaker[ControlPlaneSession],
) -> None:
    handoff_id, = await _seed(fallback_sessions)
    async with fallback_sessions() as setup:
        handoff = await setup.get(HandoffRequest, handoff_id)
        assert handoff is not None
        call = await setup.get(Call, handoff.call_id)
        assert call is not None
        call.channel = "whatsapp"
        handoff.fallback_mode = "crm_callback_task"
        setup.add(EstablishmentCrmBinding(
            id=str(uuid4()), establishment_id=handoff.establishment_id, provider="supabase",
            external_account_id="original-org", selection_source="manual", is_active=True,
        ))
        await setup.commit()

    async with fallback_sessions() as dispatch:
        class ObservingCrm(FakeCrm):
            async def get_customer_by_phone(
                self, *, org_id: str, phone: str,
            ) -> dict[str, object] | None:
                assert not dispatch.in_transaction()
                async with fallback_sessions() as observer:
                    event = await observer.scalar(select(CallEvent).where(
                        CallEvent.idempotency_key == f"{handoff_id}:fallback:1:started",
                    ))
                    assert event is not None and event.payload is not None
                    assert event.payload["external_account_id"] == "original-org"
                    assert event.payload["idempotency_key"] == (
                        f"handoff-fallback:{handoff_id}:attempt:1"
                    )
                    binding = await observer.scalar(select(EstablishmentCrmBinding))
                    assert binding is not None
                    binding.external_account_id = "replacement-org"
                    await observer.commit()
                return await super().get_customer_by_phone(org_id=org_id, phone=phone)

            async def create_task(
                self, *, org_id: str, customer_id: str, payload: Mapping[str, object],
            ) -> dict[str, object]:
                assert not dispatch.in_transaction()
                assert org_id == "original-org"
                return await super().create_task(
                    org_id=org_id, customer_id=customer_id, payload=payload,
                )

        assert await HandoffFallbackService().process_due_fallbacks(
            dispatch, worker_id="worker-a", crm_adapter=_crm(ObservingCrm()),
        ) == 1
        current = await dispatch.get(HandoffRequest, handoff_id)
        assert current is not None and current.fallback_status == "succeeded"


@pytest.mark.parametrize("changed_field", ["status", "lease_owner", "locked_until", "attempt"])
async def test_finalization_requires_unchanged_attempt_and_handoff_ownership(
    fallback_sessions: async_sessionmaker[ControlPlaneSession], changed_field: str,
) -> None:
    handoff_id, = await _seed(fallback_sessions)

    class SupersededEngine(FakeEngine):
        async def handoff_call(
            self, command: HandoffCallCommand, *, idempotency_key: str,
        ) -> HandoffCommandResult:
            async with fallback_sessions() as other:
                handoff = await other.get(HandoffRequest, handoff_id)
                assert handoff is not None
                if changed_field == "status":
                    handoff.status = "cancelled"
                elif changed_field == "lease_owner":
                    handoff.lease_owner = "new-owner"
                elif changed_field == "locked_until":
                    handoff.locked_until = datetime.now(UTC) + timedelta(minutes=2)
                else:
                    handoff.fallback_attempts += 1
                await other.commit()
            return await super().handoff_call(command, idempotency_key=idempotency_key)

    service = HandoffFallbackService()
    async with fallback_sessions() as dispatch:
        assert await service.process_one(
            dispatch, handoff_id=handoff_id, worker_id="worker-a",
            engine_client=cast(CallEngineClient, SupersededEngine()),
        ) == 1
    async with fallback_sessions() as observer:
        handoff = await observer.get(HandoffRequest, handoff_id)
        assert handoff is not None and handoff.fallback_status == "running"
        call = await observer.get(Call, handoff.call_id)
        assert call is not None and call.status == "in_progress"
        assert await observer.scalar(select(CallEvent.id).where(
            CallEvent.idempotency_key == f"{handoff_id}:fallback:succeeded",
        )) is None
        handoff.locked_until = None
        await observer.commit()
    async with fallback_sessions() as recovery:
        assert await service.process_one(
            recovery, handoff_id=handoff_id, worker_id="recovery",
            engine_client=cast(CallEngineClient, FakeEngine()),
        ) == 1
        current = await recovery.get(HandoffRequest, handoff_id)
        assert current is not None and current.fallback_status == "failed"
        if changed_field == "status":
            assert current.status == "cancelled"


async def test_concurrent_recovery_finalizes_once_without_dispatch(
    fallback_sessions: async_sessionmaker[ControlPlaneSession],
) -> None:
    handoff_id, = await _seed(fallback_sessions)
    async with fallback_sessions() as setup:
        handoff = await setup.get(HandoffRequest, handoff_id)
        assert handoff is not None
        handoff.fallback_status = "running"
        handoff.fallback_attempts = 1
        handoff.locked_until = None
        await setup.commit()
    engine = FakeEngine()

    async def recover(worker_id: str) -> int:
        async with fallback_sessions() as session:
            return await HandoffFallbackService().process_one(
                session, handoff_id=handoff_id, worker_id=worker_id,
                engine_client=cast(CallEngineClient, engine),
            )

    assert sum(await asyncio.gather(recover("worker-a"), recover("worker-b"))) == 1
    assert not engine.commands
    async with fallback_sessions() as observer:
        events = (await observer.scalars(select(CallEvent).where(
            CallEvent.idempotency_key == f"{handoff_id}:fallback:1:failed",
        ))).all()
        assert len(events) == 1


async def test_process_one_does_not_dispatch_before_expiry(
    fallback_sessions: async_sessionmaker[ControlPlaneSession],
) -> None:
    handoff_id, = await _seed(fallback_sessions)
    async with fallback_sessions() as setup:
        handoff = await setup.get(HandoffRequest, handoff_id)
        assert handoff is not None
        handoff.expires_at = datetime.now(UTC) + timedelta(minutes=1)
        await setup.commit()
    engine = FakeEngine()
    async with fallback_sessions() as session:
        assert await HandoffFallbackService().process_one(
            session, handoff_id=handoff_id, worker_id="worker-a",
            engine_client=cast(CallEngineClient, engine),
        ) == 0
    assert not engine.commands
