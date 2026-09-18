"""Explicit first-admin bootstrap for installed identity databases.

This module intentionally does not create tables or run at application startup.
Callers must provide a separately provisioned identity-admin DSN or connection.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from inspect import isawaitable
from typing import Any

import asyncpg

from triple_hybrid_rag.auth.hashing import hash_password, validate_password_strength

_IDENTITY_DSN_ENV_KEYS = (
    "THR_AUTH_DATABASE_URL",
    "THR_IDENTITY_DATABASE_URL",
    "RAG_AUTH_DATABASE_URL",
    "AUTH_DATABASE_URL",
)
_BOOTSTRAP_LOCK_KEY = 746872601
_MAX_BOOTSTRAP_ATTEMPTS = 3


@dataclass(frozen=True)
class AdminBootstrapRequest:
    """Inputs for explicit first-admin creation."""

    email: str
    password: str
    display_name: str | None = None
    tenant_id: str = "default"
    tenant_display_name: str | None = None


@dataclass(frozen=True)
class AdminBootstrapResult:
    """Outcome of an admin bootstrap attempt."""

    created: bool
    reason: str
    email: str
    user_id: str | None
    tenant_id: str
    existing_user_count: int
    existing_admin_count: int


def resolve_identity_database_url(config: Any | None = None) -> str:
    """Return the explicit identity-admin DSN, never the content database DSN."""

    import os

    for key in _IDENTITY_DSN_ENV_KEYS:
        value = os.getenv(key, "").strip()
        if value:
            return value
    if config is None:
        from triple_hybrid_rag.config import RAGConfig

        config = RAGConfig()
    return str(getattr(config, "auth_database_url", "") or "").strip()


async def bootstrap_admin_user(
    connection: asyncpg.Connection | Any,
    request: AdminBootstrapRequest,
) -> AdminBootstrapResult:
    """Create the first admin user and owner membership if no users exist.

    The operation is idempotent and conservative: any existing user row blocks
    creation or promotion, preserving installed identity state exactly as found.
    """

    email = request.email.strip().lower()
    if not email or "@" not in email:
        raise ValueError("admin email must be a valid email address")
    tenant_id = request.tenant_id.strip()
    if not tenant_id:
        raise ValueError("tenant_id must be non-empty")
    issues = validate_password_strength(request.password)
    if issues:
        raise ValueError("; ".join(issues))

    transaction = connection.transaction(isolation="serializable")
    if isawaitable(transaction):
        transaction = await transaction
    async with transaction:
        await connection.execute("SELECT pg_advisory_xact_lock($1)", _BOOTSTRAP_LOCK_KEY)
        existing_user_count = int(await connection.fetchval("SELECT COUNT(*) FROM rag_users"))
        existing_admin_count = int(
            await connection.fetchval("SELECT COUNT(*) FROM rag_users WHERE is_admin = TRUE")
        )
        existing_row = await connection.fetchrow(
            "SELECT id, email FROM rag_users WHERE lower(email) = lower($1) LIMIT 1",
            email,
        )
        if existing_user_count > 0:
            return AdminBootstrapResult(
                created=False,
                reason="users_exist",
                email=str(existing_row["email"] if existing_row is not None else email),
                user_id=str(existing_row["id"]) if existing_row is not None else None,
                tenant_id=tenant_id,
                existing_user_count=existing_user_count,
                existing_admin_count=existing_admin_count,
            )

        password_hash = hash_password(request.password)
        user_row = await connection.fetchrow(
            "INSERT INTO rag_users (email, password_hash, display_name, is_admin) "
            "VALUES ($1, $2, $3, TRUE) "
            "ON CONFLICT (email) DO NOTHING "
            "RETURNING id, email",
            email,
            password_hash,
            request.display_name,
        )
        if user_row is None:
            existing_row = await connection.fetchrow(
                "SELECT id, email FROM rag_users WHERE lower(email) = lower($1) LIMIT 1",
                email,
            )
            return AdminBootstrapResult(
                created=False,
                reason="users_exist",
                email=str(existing_row["email"] if existing_row is not None else email),
                user_id=str(existing_row["id"]) if existing_row is not None else None,
                tenant_id=tenant_id,
                existing_user_count=1,
                existing_admin_count=0,
            )

        tenant_display_name = request.tenant_display_name or tenant_id
        await connection.execute(
            "INSERT INTO rag_tenants (id, display_name, created_by_user_id) "
            "VALUES ($1, $2, $3::uuid) "
            "ON CONFLICT (id) DO NOTHING",
            tenant_id,
            tenant_display_name,
            str(user_row["id"]),
        )
        await connection.execute(
            "INSERT INTO rag_user_tenant_memberships (user_id, tenant_id, role) "
            "VALUES ($1::uuid, $2, 'owner') "
            "ON CONFLICT (user_id, tenant_id) DO UPDATE SET role = 'owner'",
            str(user_row["id"]),
            tenant_id,
        )

    return AdminBootstrapResult(
        created=True,
        reason="created_first_admin",
        email=str(user_row["email"]),
        user_id=str(user_row["id"]),
        tenant_id=tenant_id,
        existing_user_count=0,
        existing_admin_count=0,
    )


async def bootstrap_admin_user_from_dsn(
    dsn: str,
    request: AdminBootstrapRequest,
) -> AdminBootstrapResult:
    """Connect with an identity-admin DSN and run first-admin bootstrap."""

    dsn = dsn.strip()
    if not dsn:
        raise ValueError(
            "identity admin DSN is required; set auth_database_url or THR_AUTH_DATABASE_URL"
        )
    last_error: BaseException | None = None
    for attempt in range(_MAX_BOOTSTRAP_ATTEMPTS):
        connection = await asyncpg.connect(dsn)
        try:
            return await bootstrap_admin_user(connection, request)
        except (
            asyncpg.SerializationError,
            asyncpg.DeadlockDetectedError,
        ) as exc:
            last_error = exc
            if attempt + 1 >= _MAX_BOOTSTRAP_ATTEMPTS:
                raise
            await asyncio.sleep(0.05 * (attempt + 1))
        finally:
            await connection.close()
    raise RuntimeError("identity admin bootstrap retry loop exited unexpectedly") from last_error


def bootstrap_result_to_dict(result: AdminBootstrapResult) -> dict[str, Any]:
    """Render a password-free bootstrap result."""

    return {
        "created": result.created,
        "reason": result.reason,
        "email": result.email,
        "user_id": result.user_id,
        "tenant_id": result.tenant_id,
        "existing_user_count": result.existing_user_count,
        "existing_admin_count": result.existing_admin_count,
    }
