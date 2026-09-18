"""Live isolated PostgreSQL validation for first-admin bootstrap."""

from __future__ import annotations

import asyncio
import os
from collections.abc import AsyncIterator, Awaitable, Callable
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4

import asyncpg
import pytest
import pytest_asyncio

from triple_hybrid_rag.auth.bootstrap import (
    AdminBootstrapRequest,
    bootstrap_admin_user_from_dsn,
)
from triple_hybrid_rag.auth.hashing import verify_password
from triple_hybrid_rag.migrations import apply_migrations, discover_migrations

pytestmark = [pytest.mark.integration, pytest.mark.requires_docker]


@pytest_asyncio.fixture
async def migrated_database_factory() -> AsyncIterator[Callable[[], Awaitable[str]]]:
    dsn = os.environ.get("THR_MIGRATION_TEST_DSN")
    if not dsn:
        pytest.skip("THR_MIGRATION_TEST_DSN must identify an isolated PostgreSQL test service")
    admin = await asyncpg.connect(dsn)
    databases: list[str] = []

    async def create() -> str:
        name = "thr_test_" + uuid4().hex
        try:
            await admin.execute(f"CREATE DATABASE {name}")
        except asyncpg.InsufficientPrivilegeError:
            pytest.skip(
                "THR_MIGRATION_TEST_DSN role must have CREATEDB for isolated live bootstrap tests"
            )
        databases.append(name)
        uri = urlsplit(dsn)
        test_dsn = urlunsplit(uri._replace(path="/" + name))
        conn = await asyncpg.connect(test_dsn)
        try:
            await apply_migrations(conn, discover_migrations())
        finally:
            await conn.close()
        return test_dsn

    yield create

    for name in databases:
        await admin.execute(f"DROP DATABASE {name} WITH (FORCE)")
    await admin.close()


def _dsn_for_role(dsn: str, role: str, password: str) -> str:
    uri = urlsplit(dsn)
    return urlunsplit(uri._replace(netloc=f"{role}:{password}@{uri.hostname}:{uri.port}"))


async def _create_login_role(conn: asyncpg.Connection, grant_role: str) -> tuple[str, str]:
    role = "thr_bootstrap_" + uuid4().hex
    password = "synthetic-only-" + uuid4().hex
    await conn.execute(f"CREATE ROLE {role} LOGIN PASSWORD '{password}' NOSUPERUSER NOBYPASSRLS")
    await conn.execute(f"GRANT {grant_role} TO {role}")
    return role, password


async def _drop_role(admin_dsn: str, role: str) -> None:
    conn = await asyncpg.connect(admin_dsn)
    try:
        await conn.execute(f"DROP ROLE IF EXISTS {role}")
    finally:
        await conn.close()


@pytest.mark.asyncio
async def test_admin_bootstrap_creates_real_first_admin_and_runtime_cannot_mutate_identity(
    migrated_database_factory: Callable[[], Awaitable[str]],
) -> None:
    dsn = await migrated_database_factory()
    admin = await asyncpg.connect(dsn)
    identity_role, identity_password = await _create_login_role(admin, "thr_identity_admin")
    runtime_role, runtime_password = await _create_login_role(admin, "thr_runtime")
    await admin.close()
    try:
        identity_dsn = _dsn_for_role(dsn, identity_role, identity_password)
        result = await bootstrap_admin_user_from_dsn(
            identity_dsn,
            AdminBootstrapRequest(
                email="Admin@Example.invalid",
                password="synthetic-password-123",
                display_name="Synthetic Admin",
                tenant_id="tenant-bootstrap",
                tenant_display_name="Bootstrap Tenant",
            ),
        )
        assert result.created is True
        assert result.reason == "created_first_admin"
        assert result.email == "admin@example.invalid"
        assert result.user_id is not None

        admin = await asyncpg.connect(dsn)
        try:
            user = await admin.fetchrow(
                "SELECT id, email, password_hash, display_name, is_admin FROM rag_users"
            )
            assert user is not None
            assert user["email"] == "admin@example.invalid"
            assert user["display_name"] == "Synthetic Admin"
            assert user["is_admin"] is True
            assert user["password_hash"].startswith("$2b$12$")
            assert verify_password("synthetic-password-123", user["password_hash"])
            assert (
                await admin.fetchval(
                    "SELECT display_name FROM rag_tenants WHERE id='tenant-bootstrap'"
                )
                == "Bootstrap Tenant"
            )
            assert (
                await admin.fetchval(
                    "SELECT role FROM rag_user_tenant_memberships "
                    "WHERE user_id=$1 AND tenant_id='tenant-bootstrap'",
                    user["id"],
                )
                == "owner"
            )
        finally:
            await admin.close()

        second = await bootstrap_admin_user_from_dsn(
            identity_dsn,
            AdminBootstrapRequest(
                email="other@example.invalid",
                password="synthetic-password-123",
                tenant_id="tenant-other",
            ),
        )
        assert second.created is False
        assert second.reason == "users_exist"
        assert second.existing_user_count == 1
        assert second.existing_admin_count == 1

        runtime = await asyncpg.connect(_dsn_for_role(dsn, runtime_role, runtime_password))
        try:
            for statement in (
                "INSERT INTO rag_users (email, password_hash, is_admin) VALUES ('x@example.invalid', 'x', false)",
                "UPDATE rag_users SET is_admin = false WHERE email = 'admin@example.invalid'",
                "DELETE FROM rag_users WHERE email = 'admin@example.invalid'",
            ):
                with pytest.raises(asyncpg.InsufficientPrivilegeError):
                    await runtime.execute(statement)
        finally:
            await runtime.close()
    finally:
        await _drop_role(dsn, identity_role)
        await _drop_role(dsn, runtime_role)


@pytest.mark.asyncio
async def test_concurrent_admin_bootstrap_serializes_to_one_admin(
    migrated_database_factory: Callable[[], Awaitable[str]],
) -> None:
    dsn = await migrated_database_factory()
    admin = await asyncpg.connect(dsn)
    identity_role, identity_password = await _create_login_role(admin, "thr_identity_admin")
    await admin.close()
    try:
        identity_dsn = _dsn_for_role(dsn, identity_role, identity_password)
        results = await asyncio.gather(
            bootstrap_admin_user_from_dsn(
                identity_dsn,
                AdminBootstrapRequest(
                    email="first@example.invalid",
                    password="synthetic-password-123",
                    tenant_id="tenant-first",
                ),
            ),
            bootstrap_admin_user_from_dsn(
                identity_dsn,
                AdminBootstrapRequest(
                    email="second@example.invalid",
                    password="synthetic-password-123",
                    tenant_id="tenant-second",
                ),
            ),
        )

        assert sorted(result.reason for result in results) == [
            "created_first_admin",
            "users_exist",
        ]
        conn = await asyncpg.connect(dsn)
        try:
            assert await conn.fetchval("SELECT COUNT(*) FROM rag_users") == 1
            assert await conn.fetchval("SELECT COUNT(*) FROM rag_users WHERE is_admin = TRUE") == 1
            assert await conn.fetchval("SELECT COUNT(*) FROM rag_user_tenant_memberships") == 1
        finally:
            await conn.close()
    finally:
        await _drop_role(dsn, identity_role)
