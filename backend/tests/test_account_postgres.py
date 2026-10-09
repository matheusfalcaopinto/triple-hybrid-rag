"""PostgreSQL-only account concurrency regressions."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import pytest
from fastapi import HTTPException
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import selectinload

from control_plane.api.routers.users import (
    invite_user,
    remove_establishment_user,
    update_establishment_user,
)
from control_plane.db.models.establishment import Establishment
from control_plane.db.models.user import EstablishmentUser, User
from control_plane.schemas.auth import UserInviteRequest, UserMembershipUpdate
from tests.test_migrations import (
    _alembic,
    _cleanup_postgres_container,
    _require_postgres_migration_integration,
    _start_postgres,
)


@asynccontextmanager
async def _account_database(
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


async def _seed_two_admins(sessions: async_sessionmaker[AsyncSession]) -> None:
    async with sessions() as session:
        session.add(Establishment(id="est_account_pg", name="Account PG"))
        session.add_all(
            [
                User(
                    id="pg_admin_one",
                    email="pg-admin-one@example.com",
                    hashed_password="unused",
                    display_name="PG Admin One",
                    is_active=True,
                    default_establishment_id="est_account_pg",
                ),
                User(
                    id="pg_admin_two",
                    email="pg-admin-two@example.com",
                    hashed_password="unused",
                    display_name="PG Admin Two",
                    is_active=True,
                    default_establishment_id="est_account_pg",
                ),
            ]
        )
        await session.flush()
        session.add_all(
            [
                EstablishmentUser(
                    id="member_pg_admin_one",
                    user_id="pg_admin_one",
                    establishment_id="est_account_pg",
                    role="admin",
                ),
                EstablishmentUser(
                    id="member_pg_admin_two",
                    user_id="pg_admin_two",
                    establishment_id="est_account_pg",
                    role="admin",
                ),
            ]
        )
        await session.commit()


async def _load_actor(sessions: async_sessionmaker[AsyncSession], user_id: str) -> User:
    async with sessions() as session:
        user = await session.get(User, user_id)
        assert user is not None
        session.expunge(user)
        return user


async def _demote_self(
    sessions: async_sessionmaker[AsyncSession],
    user: User,
) -> int:
    async with sessions() as session:
        try:
            await update_establishment_user(
                establishment_id="est_account_pg",
                user_id=user.id,
                request=UserMembershipUpdate(role="viewer"),
                session=session,
                user=user,
            )
            await session.commit()
            return 200
        except HTTPException as exc:
            await session.rollback()
            return exc.status_code


async def _admin_count(sessions: async_sessionmaker[AsyncSession]) -> int:
    async with sessions() as session:
        count = await session.scalar(
            select(func.count(EstablishmentUser.id)).where(
                EstablishmentUser.establishment_id == "est_account_pg",
                EstablishmentUser.role == "admin",
            )
        )
        assert count is not None
        return count


async def _membership_count(
    sessions: async_sessionmaker[AsyncSession],
    *,
    user_id: str,
    establishment_id: str = "est_account_pg",
) -> int:
    async with sessions() as session:
        count = await session.scalar(
            select(func.count(EstablishmentUser.id)).where(
                EstablishmentUser.establishment_id == establishment_id,
                EstablishmentUser.user_id == user_id,
            )
        )
        assert count is not None
        return count


async def _add_existing_member(
    sessions: async_sessionmaker[AsyncSession],
    actor: User,
    *,
    email: str,
) -> int:
    async with sessions() as session:
        try:
            await invite_user(
                establishment_id="est_account_pg",
                request=UserInviteRequest(email=email, role="viewer"),
                session=session,
                user=actor,
            )
            await session.commit()
            return 201
        except HTTPException as exc:
            await session.rollback()
            return exc.status_code


async def _remove_member(
    sessions: async_sessionmaker[AsyncSession],
    actor: User,
    *,
    user_id: str,
) -> int:
    async with sessions() as session:
        try:
            await remove_establishment_user(
                establishment_id="est_account_pg",
                user_id=user_id,
                session=session,
                user=actor,
            )
            await session.commit()
            return 200
        except HTTPException as exc:
            await session.rollback()
            return exc.status_code


@pytest.mark.asyncio
@pytest.mark.integration
async def test_concurrent_admin_demotions_leave_one_admin_postgresql() -> None:
    async with _account_database("account-demotion") as sessions:
        await _seed_two_admins(sessions)
        admin_one, admin_two = await asyncio.gather(
            _load_actor(sessions, "pg_admin_one"),
            _load_actor(sessions, "pg_admin_two"),
        )

        statuses = await asyncio.gather(
            _demote_self(sessions, admin_one),
            _demote_self(sessions, admin_two),
        )

        assert sorted(statuses) == [200, 409]
        assert await _admin_count(sessions) == 1


@pytest.mark.asyncio
@pytest.mark.integration
async def test_concurrent_admin_removal_and_demotion_leave_one_admin_postgresql() -> None:
    async with _account_database("account-remove-demote") as sessions:
        await _seed_two_admins(sessions)
        admin_one, admin_two = await asyncio.gather(
            _load_actor(sessions, "pg_admin_one"),
            _load_actor(sessions, "pg_admin_two"),
        )

        statuses = await asyncio.gather(
            _remove_member(sessions, admin_one, user_id=admin_one.id),
            _demote_self(sessions, admin_two),
        )

        assert sorted(statuses) == [200, 409]
        assert await _admin_count(sessions) == 1


@pytest.mark.asyncio
@pytest.mark.integration
async def test_preloaded_actor_role_is_rechecked_after_concurrent_demotion() -> None:
    async with _account_database("account-stale-role") as sessions:
        await _seed_two_admins(sessions)
        async with sessions() as request_session:
            # Authentication has already populated this request's identity map.
            actor = await request_session.scalar(
                select(User).where(User.id == "pg_admin_one")
                .options(selectinload(User.memberships))
            )
            assert actor is not None
            assert actor.memberships[0].role == "admin"
            async with sessions() as concurrent_session:
                other_admin = await concurrent_session.get(User, "pg_admin_two")
                assert other_admin is not None
                await update_establishment_user(
                    establishment_id="est_account_pg",
                    user_id=actor.id,
                    request=UserMembershipUpdate(role="viewer"),
                    session=concurrent_session,
                    user=other_admin,
                )
                await concurrent_session.commit()

            # The dependency's former admin authorization is no longer valid.
            with pytest.raises(HTTPException) as denied:
                await update_establishment_user(
                    establishment_id="est_account_pg",
                    user_id=actor.id,
                    request=UserMembershipUpdate(role="admin"),
                    session=request_session,
                    user=actor,
                )
            assert denied.value.status_code == 403
            await request_session.rollback()


@pytest.mark.asyncio
@pytest.mark.integration
async def test_concurrent_existing_user_adds_create_one_membership_postgresql() -> None:
    async with _account_database("account-add") as sessions:
        await _seed_two_admins(sessions)
        async with sessions() as session:
            session.add(
                User(
                    id="pg_existing_member",
                    email="pg-existing-member@example.com",
                    hashed_password="unused",
                    display_name="PG Existing Member",
                    is_active=True,
                    default_establishment_id=None,
                )
            )
            await session.commit()
        admin_one, admin_two = await asyncio.gather(
            _load_actor(sessions, "pg_admin_one"),
            _load_actor(sessions, "pg_admin_two"),
        )

        statuses = await asyncio.gather(
            _add_existing_member(
                sessions,
                admin_one,
                email="pg-existing-member@example.com",
            ),
            _add_existing_member(
                sessions,
                admin_two,
                email="pg-existing-member@example.com",
            ),
        )

        assert sorted(statuses) == [201, 409]
        assert await _membership_count(sessions, user_id="pg_existing_member") == 1


@pytest.mark.asyncio
@pytest.mark.integration
async def test_preloaded_actor_role_is_rechecked_after_concurrent_demotion_before_add() -> None:
    async with _account_database("account-stale-add") as sessions:
        await _seed_two_admins(sessions)
        async with sessions() as request_session:
            actor = await request_session.scalar(
                select(User).where(User.id == "pg_admin_one")
                .options(selectinload(User.memberships))
            )
            assert actor is not None
            async with sessions() as setup_session:
                setup_session.add(
                    User(
                        id="pg_stale_add_target",
                        email="pg-stale-add-target@example.com",
                        hashed_password="unused",
                        display_name="PG Stale Add Target",
                        is_active=True,
                        default_establishment_id=None,
                    )
                )
                other_admin = await setup_session.get(User, "pg_admin_two")
                assert other_admin is not None
                await update_establishment_user(
                    establishment_id="est_account_pg",
                    user_id=actor.id,
                    request=UserMembershipUpdate(role="viewer"),
                    session=setup_session,
                    user=other_admin,
                )
                await setup_session.commit()

            with pytest.raises(HTTPException) as denied:
                await invite_user(
                    establishment_id="est_account_pg",
                    request=UserInviteRequest(
                        email="pg-stale-add-target@example.com",
                        role="viewer",
                    ),
                    session=request_session,
                    user=actor,
                )
            assert denied.value.status_code == 403
            await request_session.rollback()
        assert await _membership_count(sessions, user_id="pg_stale_add_target") == 0


@pytest.mark.asyncio
@pytest.mark.integration
async def test_preloaded_actor_role_is_rechecked_after_concurrent_removal_before_delete() -> None:
    async with _account_database("account-stale-remove") as sessions:
        await _seed_two_admins(sessions)
        async with sessions() as setup_session:
            target = User(
                id="pg_remove_target",
                email="pg-remove-target@example.com",
                hashed_password="unused",
                display_name="PG Remove Target",
                is_active=True,
                default_establishment_id="est_account_pg",
            )
            setup_session.add(target)
            await setup_session.flush()
            setup_session.add(
                EstablishmentUser(
                    id="member_pg_remove_target",
                    user_id=target.id,
                    establishment_id="est_account_pg",
                    role="viewer",
                )
            )
            await setup_session.commit()

        async with sessions() as request_session:
            actor = await request_session.scalar(
                select(User).where(User.id == "pg_admin_one")
                .options(selectinload(User.memberships))
            )
            assert actor is not None
            async with sessions() as concurrent_session:
                other_admin = await concurrent_session.get(User, "pg_admin_two")
                assert other_admin is not None
                await remove_establishment_user(
                    establishment_id="est_account_pg",
                    user_id=actor.id,
                    session=concurrent_session,
                    user=other_admin,
                )
                await concurrent_session.commit()

            with pytest.raises(HTTPException) as denied:
                await remove_establishment_user(
                    establishment_id="est_account_pg",
                    user_id="pg_remove_target",
                    session=request_session,
                    user=actor,
                )
            assert denied.value.status_code == 403
            await request_session.rollback()
        assert await _membership_count(sessions, user_id="pg_remove_target") == 1
