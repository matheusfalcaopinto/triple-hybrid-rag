"""Tool gateway durability guarantees across independent PostgreSQL transactions."""

from __future__ import annotations

import json
import subprocess
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from control_plane.config import settings
from control_plane.db.models.call import CallToolLog
from control_plane.services.tool_gateway import ToolGateway
from tests import test_migrations
from tests.test_internal_tools import FakeCrmAdapter, _seed_call, _tool_request
from tests.test_migrations import (
    _alembic,
    _docker,
    _require_postgres_migration_integration,
    _start_postgres,
)


@pytest.fixture(autouse=True)
def gateway_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "crm_tools_read_enabled", True)
    monkeypatch.setattr(settings, "crm_tools_write_enabled", True)
    monkeypatch.setattr(settings, "operator_handoff_enabled", False)


@pytest.mark.parametrize("failure_phase", ["run", "port"])
def test_postgres_startup_failure_removes_only_its_owned_container_and_volumes(
    monkeypatch: pytest.MonkeyPatch, failure_phase: str,
) -> None:
    calls: list[tuple[str, ...]] = []
    cleanup_checks: list[bool] = []

    def fake_docker(*args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        calls.append(args)
        if args[0] == failure_phase:
            raise RuntimeError("synthetic startup failure")
        if args[0] == "rm":
            cleanup_checks.append(check)
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setattr(test_migrations, "_docker", fake_docker)
    with pytest.raises(RuntimeError, match="synthetic startup failure"):
        _start_postgres("cleanup-regression")
    created_name = calls[0][calls[0].index("--name") + 1]
    assert created_name.startswith("voice-agent-v5-cleanup-regression-pg-")
    assert calls[-1] == ("rm", "-f", "--volumes", created_name)
    assert cleanup_checks == [False]


@asynccontextmanager
async def _tool_gateway_database(
    name_prefix: str,
) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    _require_postgres_migration_integration()
    container_name, port = _start_postgres(name_prefix)
    database_url = f"postgresql+asyncpg://postgres:postgres@127.0.0.1:{port}/control_plane"
    db_engine = create_async_engine(database_url)
    owned_volumes: list[str] = []
    try:
        # This newly created test container has only disposable anonymous mounts.
        container = json.loads(_docker("inspect", container_name).stdout)[0]
        owned_volumes = [
            mount["Name"] for mount in container["Mounts"] if mount["Type"] == "volume"
        ]
        _alembic("upgrade", "head", database_url=database_url)
        yield async_sessionmaker(db_engine, expire_on_commit=False)
    finally:
        await db_engine.dispose()
        _docker("rm", "-f", "--volumes", container_name)
        for volume in owned_volumes:
            removed = _docker("volume", "inspect", volume, check=False)
            assert removed.returncode != 0 and "no such volume" in removed.stderr.lower(), (
                "disposable PostgreSQL data volume was not removed", volume, removed.stderr
            )


class _VisibilityAdapter(FakeCrmAdapter):
    def __init__(self, sessions: async_sessionmaker[AsyncSession]) -> None:
        super().__init__()
        self.sessions = sessions
        self.visible_reserved = False

    async def get_customer_by_phone(self, *, org_id: str, phone: str) -> dict[str, object] | None:
        async with self.sessions() as session:
            log = await session.scalar(
                select(CallToolLog).where(
                    CallToolLog.idempotency_key
                    == "call-tools:tool:get_customer_by_phone:inv-visible"
                )
            )
            self.visible_reserved = log is not None and log.outcome == "reserved"
        return await super().get_customer_by_phone(org_id=org_id, phone=phone)


@pytest.mark.integration
async def test_postgres_commits_tool_audit_before_external_crm_call() -> None:
    async with _tool_gateway_database("tool-gateway-visible") as sessions:
        async with sessions() as seed_session:
            await _seed_call(seed_session)
            await seed_session.commit()

        adapter = _VisibilityAdapter(sessions)
        adapter.add_customer("org-a", {"id": "cust-a", "phone": "+15551234567", "name": "Ada"})
        gateway = ToolGateway(crm_adapter=adapter)
        async with sessions() as session:
            response = await gateway.execute(
                session,
                _tool_request(invocation_id="inv-visible"),
            )
            await session.commit()

        assert response.outcome == "success"
        assert adapter.visible_reserved is True


@pytest.mark.integration
async def test_postgres_uncertain_replay_does_not_repeat_write_after_crash_window() -> None:
    class FailFinalCommitSession(AsyncSession):
        async def commit(self) -> None:
            commit_count = getattr(self, "_commit_count", 0) + 1
            self._commit_count = commit_count
            if commit_count == 2:
                raise RuntimeError("final audit commit failed")
            await super().commit()

    async with _tool_gateway_database("tool-gateway-uncertain") as sessions:
        async with sessions() as seed_session:
            await _seed_call(seed_session, writes_enabled=True)
            await seed_session.commit()

        adapter = FakeCrmAdapter()
        adapter.add_customer("org-a", {"id": "cust-a", "phone": "+15551234567", "name": "Ada"})
        gateway = ToolGateway(crm_adapter=adapter)
        request = _tool_request(
            tool_name="create_task",
            invocation_id="inv-crash-window",
            arguments={"title": "Follow up"},
        )
        failing_sessions = async_sessionmaker(
            sessions.kw["bind"], class_=FailFinalCommitSession, expire_on_commit=False
        )

        async with failing_sessions() as first_session:
            first = await gateway.execute(first_session, request)

        async with sessions() as second_session:
            second = await gateway.execute(second_session, request)
            await second_session.commit()

        assert first.outcome == "failure"
        assert first.error == "tool_execution_uncertain"
        assert second.outcome == "failure"
        assert second.error == "tool_execution_uncertain"
        assert second.idempotent_replay is True
        assert adapter.created_tasks == 1
        async with sessions() as check_session:
            log = await check_session.scalar(
                select(CallToolLog).where(
                    CallToolLog.idempotency_key
                    == "call-tools:tool:create_task:inv-crash-window"
                )
            )
            assert log is not None
            assert log.outcome == "reserved"


@pytest.mark.integration
async def test_postgres_reserved_local_handoff_is_rolled_back_with_failed_commit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from control_plane.config import settings
    from control_plane.db.models.call import HandoffRequest

    monkeypatch.setattr(settings, "operator_handoff_enabled", True)
    async with _tool_gateway_database("tool-gateway-handoff-rollback") as sessions:
        async with sessions() as seed_session:
            await _seed_call(seed_session, writes_enabled=True, allowlist=["request_handoff"])
            await seed_session.commit()

        gateway = ToolGateway()
        async with sessions() as session:
            await gateway.execute(
                session,
                _tool_request(
                    tool_name="request_handoff",
                    invocation_id="inv-local-handoff",
                    arguments={"reason": "customer_requested"},
                ),
            )
            await session.rollback()

        async with sessions() as check_session:
            logs = (
                (
                    await check_session.execute(
                        select(CallToolLog).where(
                            CallToolLog.idempotency_key
                            == "call-tools:tool:request_handoff:inv-local-handoff"
                        )
                    )
                )
                .scalars()
                .all()
            )
            handoffs = (
                (
                    await check_session.execute(
                        select(HandoffRequest).where(HandoffRequest.call_id == "call-tools")
                    )
                )
                .scalars()
                .all()
            )
            assert logs == []
            assert handoffs == []


async def test_reservation_commit_failure_does_not_call_adapter(
    test_engine: AsyncEngine,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = FakeCrmAdapter()
    adapter.add_customer("org-a", {"id": "cust-a", "phone": "+15551234567", "name": "Ada"})
    gateway = ToolGateway(crm_adapter=adapter)
    seed_factory = async_sessionmaker(test_engine, class_=AsyncSession, expire_on_commit=False)
    async with seed_factory() as seed_session:
        await _seed_call(seed_session)
        await seed_session.commit()

    fail_factory = async_sessionmaker(test_engine, class_=AsyncSession, expire_on_commit=False)
    with pytest.raises(RuntimeError, match="commit failed before crm"):
        async with fail_factory() as session:
            async def fail_commit() -> None:
                raise RuntimeError("commit failed before crm")

            monkeypatch.setattr(session, "commit", fail_commit)
            await gateway.execute(
                session,
                _tool_request(invocation_id="inv-reservation-fails"),
            )

    assert adapter.phone_calls == []


async def test_local_handoff_stays_in_caller_transaction(
    db_session: AsyncSession,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from control_plane.config import settings
    from control_plane.db.models.call import HandoffRequest

    monkeypatch.setattr(settings, "operator_handoff_enabled", True)
    monkeypatch.setattr(settings, "crm_tools_write_enabled", True)
    await _seed_call(db_session, writes_enabled=True, allowlist=["request_handoff"])

    response = await ToolGateway().execute(
        db_session,
        _tool_request(
            tool_name="request_handoff",
            invocation_id="inv-local-rollback",
            arguments={"reason": "customer_requested"},
        ),
    )
    await db_session.rollback()

    assert response.outcome == "success"
    assert await db_session.get(CallToolLog, response.audit_id) is None
    assert (
        await db_session.scalar(select(HandoffRequest).where(HandoffRequest.call_id == "call-tools"))
    ) is None
