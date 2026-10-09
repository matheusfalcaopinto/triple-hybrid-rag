"""PostgreSQL reconciliation coverage for stale outbound call identities."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from uuid import uuid4

import pytest
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from control_plane.db.models.call import Call
from control_plane.db.models.establishment import Establishment
from control_plane.services.call_service import call_service
from tests.test_migrations import (
    _alembic,
    _cleanup_postgres_container,
    _require_postgres_migration_integration,
    _start_postgres,
)


@asynccontextmanager
async def _call_database(name_prefix: str) -> AsyncIterator[async_sessionmaker[AsyncSession]]:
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
async def test_stale_session_acceptance_does_not_regress_terminal_projection_postgresql() -> None:
    """Late command acceptance must re-read state already advanced by event projection."""
    tenant_id = str(uuid4())
    call_id = f"call_{uuid4().hex[:12]}"
    engine_call_id = str(uuid4())
    provider_call_sid = "CApostgresreconcile"
    async with _call_database("outbound-reconcile") as sessions:
        async with sessions() as setup_session:
            setup_session.add(Establishment(id=tenant_id, name="Postgres Reconcile Tenant"))
            await setup_session.flush()
            setup_session.add(
                Call(
                    id=call_id,
                    establishment_id=tenant_id,
                    product_call_id=str(uuid4()),
                    engine_call_id=engine_call_id,
                    provider="fake",
                    provider_call_sid=provider_call_sid,
                    outbound_idempotency_key=f"idem_{uuid4().hex}",
                    outbound_request_fingerprint="b" * 64,
                    outbound_dispatch_status="dispatching",
                    direction="outbound",
                    from_e164="+15550000001",
                    to_e164="+15550000002",
                    status="queued",
                )
            )
            await setup_session.commit()

        async with sessions() as stale_session:
            stale_call = await stale_session.get(Call, call_id)
            assert stale_call is not None
            assert stale_call.status == "queued"

            async with sessions() as projector_session:
                projected_call = await projector_session.get(Call, call_id)
                assert projected_call is not None
                projected_call.status = "completed"
                projected_call.final_status = "completed"
                projected_call.ended_at = datetime.now(UTC)
                await projector_session.commit()

            reconciled = await call_service.mark_outbound_dispatch_accepted(
                stale_session,
                stale_call,
                engine_call_id=engine_call_id,
                provider="fake",
                provider_call_sid=provider_call_sid,
                engine_status="dialing",
                dispatched_at=datetime.now(UTC),
            )
            await stale_session.commit()

            assert reconciled.status == "completed"
            assert stale_call.status == "completed"

        async with sessions() as reader_session:
            persisted = await reader_session.get(Call, call_id)
            assert persisted is not None
            assert persisted.status == "completed"
            assert persisted.outbound_dispatch_status == "dispatched"
