"""Canonical SQLite sessions must honor the same outer transaction boundary."""

from uuid import uuid4

import pytest
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from control_plane.db.models.establishment import Establishment
from control_plane.db.session import ControlPlaneSession, session_context


@pytest.mark.asyncio
@pytest.mark.parametrize("commit", [False, True])
@pytest.mark.parametrize("read_first", [False, True])
async def test_nested_first_write_follows_outer_commit_or_rollback(
    test_engine: AsyncEngine,
    db_session: AsyncSession,
    commit: bool,
    read_first: bool,
) -> None:
    tenant_id = str(uuid4())
    callbacks = []
    assert isinstance(db_session, ControlPlaneSession)

    async def after_commit() -> None:
        callbacks.append(tenant_id)

    if read_first:
        await db_session.execute(text("SELECT 1"))
    async with db_session.begin_nested():
        db_session.add(Establishment(id=tenant_id, name="Nested transaction"))
        await db_session.flush()
    db_session.add_post_commit_callback(after_commit)
    if commit:
        await db_session.commit()
    else:
        await db_session.rollback()

    async with async_sessionmaker(test_engine)() as observer:
        persisted = await observer.scalar(
            select(Establishment.id).where(
                Establishment.id == tenant_id,
            )
        )
    assert persisted == (tenant_id if commit else None)
    assert callbacks == ([tenant_id] if commit else [])


@pytest.mark.asyncio
async def test_context_rollback_discards_nested_write_and_callback(
    test_engine: AsyncEngine,
) -> None:
    tenant_id = str(uuid4())
    callbacks = []

    async def after_commit() -> None:
        callbacks.append(tenant_id)

    with pytest.raises(RuntimeError, match="reject outer operation"):
        async with session_context() as session:
            assert isinstance(session, ControlPlaneSession)
            async with session.begin_nested():
                session.add(Establishment(id=tenant_id, name="Rejected nested context"))
                await session.flush()
            session.add_post_commit_callback(after_commit)
            raise RuntimeError("reject outer operation")

    async with async_sessionmaker(test_engine)() as observer:
        persisted = await observer.scalar(
            select(Establishment.id).where(Establishment.id == tenant_id)
        )
    assert persisted is None
    assert callbacks == []
