"""Agent version publication guarantees across independent PostgreSQL transactions."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import pytest
from sqlalchemy import select
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import selectinload

from control_plane.api.routers.agents import publish_agent_version, rollback_agent_version
from control_plane.db.models.agent import Agent, AgentVersion
from control_plane.db.models.establishment import Establishment
from control_plane.db.models.user import EstablishmentUser, User
from control_plane.schemas.agent import AgentVersionPublish
from tests.test_migrations import (
    _alembic,
    _cleanup_postgres_container,
    _require_postgres_migration_integration,
    _start_postgres,
)


@asynccontextmanager
async def _agent_version_database(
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


async def _seed_agent_versions(
    sessions: async_sessionmaker[AsyncSession],
) -> User:
    async with sessions() as session:
        session.add(Establishment(id="est_versions", name="Version race"))
        user = User(
            id="user_versions_admin",
            email="versions-admin@example.com",
            hashed_password="unused",
            display_name="Versions admin",
            is_active=True,
        )
        session.add(user)
        await session.flush()
        session.add(
            EstablishmentUser(
                id="membership_versions_admin",
                user_id=user.id,
                establishment_id="est_versions",
                role="admin",
            )
        )
        agent = Agent(id="agent_versions", establishment_id="est_versions", name="Versioned")
        session.add(agent)
        await session.flush()
        session.add_all(
            [
                AgentVersion(
                    id="version_current",
                    agent_id=agent.id,
                    name="current",
                    status="published",
                    prompt="Current prompt",
                    model_config={},
                    tools_config={},
                ),
                AgentVersion(
                    id="version_old",
                    agent_id=agent.id,
                    name="old",
                    status="archived",
                    prompt="Old prompt",
                    model_config={},
                    tools_config={},
                ),
                AgentVersion(
                    id="version_draft_one",
                    agent_id=agent.id,
                    name="draft one",
                    status="draft",
                    prompt="Draft one prompt",
                    model_config={},
                    tools_config={},
                ),
                AgentVersion(
                    id="version_draft_two",
                    agent_id=agent.id,
                    name="draft two",
                    status="draft",
                    prompt="Draft two prompt",
                    model_config={},
                    tools_config={},
                ),
            ]
        )
        await session.flush()
        agent.active_version_id = "version_current"
        await session.commit()

    return await _load_admin_user(sessions)


async def _load_admin_user(sessions: async_sessionmaker[AsyncSession]) -> User:
    async with sessions() as session:
        user = await session.scalar(
            select(User)
            .options(selectinload(User.memberships))
            .where(User.id == "user_versions_admin")
        )
        assert user is not None
        session.expunge(user)
        return user


async def _published_state(
    sessions: async_sessionmaker[AsyncSession],
) -> tuple[str | None, list[str], dict[str, str]]:
    async with sessions() as session:
        active_version_id = await session.scalar(
            select(Agent.active_version_id).where(Agent.id == "agent_versions")
        )
        rows = await session.execute(
            select(AgentVersion.id, AgentVersion.status)
            .where(AgentVersion.agent_id == "agent_versions")
            .order_by(AgentVersion.id)
        )
    statuses = {row.id: row.status for row in rows}
    published = [version_id for version_id, status in statuses.items() if status == "published"]
    return active_version_id, published, statuses


@pytest.mark.integration
async def test_concurrent_publish_serializes_active_agent_version() -> None:
    async with _agent_version_database("agent-version-publish") as sessions:
        user = await _seed_agent_versions(sessions)

        second_task: asyncio.Task[AgentVersionPublish] | None = None
        try:
            async with sessions() as first_session:
                first_result = await publish_agent_version(
                    "agent_versions",
                    "version_draft_one",
                    first_session,
                    user,
                )
                second_task = asyncio.create_task(
                    _publish_and_commit(sessions, "version_draft_two", user, preload_agent=True)
                )
                try:
                    await asyncio.wait_for(asyncio.shield(second_task), timeout=0.5)
                except TimeoutError:
                    pass
                await first_session.commit()
                second_result = await asyncio.wait_for(second_task, timeout=10)
        finally:
            if second_task is not None and not second_task.done():
                second_task.cancel()
                await asyncio.gather(second_task, return_exceptions=True)

        active_version_id, published, statuses = await _published_state(sessions)
        assert first_result.previous_version_id == "version_current"
        assert second_result.previous_version_id == "version_draft_one"
        assert active_version_id == "version_draft_two"
        assert published == ["version_draft_two"]
        assert statuses["version_draft_one"] == "archived"
        assert statuses["version_current"] == "archived"


@pytest.mark.integration
async def test_publish_and_rollback_serialize_active_agent_version() -> None:
    async with _agent_version_database("agent-version-rollback") as sessions:
        user = await _seed_agent_versions(sessions)

        second_task: asyncio.Task[AgentVersionPublish] | None = None
        try:
            async with sessions() as first_session:
                first_result = await publish_agent_version(
                    "agent_versions",
                    "version_draft_one",
                    first_session,
                    user,
                )
                second_task = asyncio.create_task(
                    _rollback_and_commit(sessions, "version_old", user)
                )
                try:
                    await asyncio.wait_for(asyncio.shield(second_task), timeout=0.5)
                except TimeoutError:
                    pass
                await first_session.commit()
                second_result = await asyncio.wait_for(second_task, timeout=10)
        finally:
            if second_task is not None and not second_task.done():
                second_task.cancel()
                await asyncio.gather(second_task, return_exceptions=True)

        active_version_id, published, statuses = await _published_state(sessions)
        assert first_result.previous_version_id == "version_current"
        assert second_result.previous_version_id == "version_draft_one"
        assert active_version_id == "version_old"
        assert published == ["version_old"]
        assert statuses["version_draft_one"] == "archived"
        assert statuses["version_current"] == "archived"


async def _publish_and_commit(
    sessions: async_sessionmaker[AsyncSession],
    version_id: str,
    user: User,
    *,
    preload_agent: bool = False,
) -> AgentVersionPublish:
    async with sessions() as session:
        if preload_agent:
            preloaded_agent = await session.get(Agent, "agent_versions")
            assert preloaded_agent is not None
            assert preloaded_agent.active_version_id == "version_current"
        result = await publish_agent_version("agent_versions", version_id, session, user)
        await session.commit()
        return result


async def _rollback_and_commit(
    sessions: async_sessionmaker[AsyncSession],
    version_id: str,
    user: User,
) -> AgentVersionPublish:
    async with sessions() as session:
        result = await rollback_agent_version("agent_versions", version_id, session, user)
        await session.commit()
        return result
