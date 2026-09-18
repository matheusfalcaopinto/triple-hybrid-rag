"""
Auth middleware — FastAPI dependency functions for verified user context.

Provides dependency-injectable guards that validate session cookies, enforce
admin/tenant-owner roles, and gate tenant-scoped access.  All database access
uses asyncpg directly (service layer comes in Wave 2).
"""

from __future__ import annotations

import inspect
import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import UTC, datetime

import asyncpg
from fastapi import Depends, Header, HTTPException, Request

from dashboard.backend.session_store import SessionRecord, _record_from_row
from triple_hybrid_rag.auth.models import AuthSession
from triple_hybrid_rag.config import get_settings

logger = logging.getLogger(__name__)

# ── helpers ──────────────────────────────────────────────────────────────────


def _redact(value: str) -> str:
    """Return a safe fingerprint for log messages."""
    if len(value) <= 4:
        return "[REDACTED]"
    return f"[REDACTED:{len(value)}]"


# Module-level pool reference — set by main.py during startup via set_pool().
_pool: asyncpg.Pool | None = None


def set_pool(pool: asyncpg.Pool | None) -> None:
    """Register the application database pool for reuse across auth middleware."""
    global _pool  # noqa: PLW0603
    _pool = pool


def _resolve_pool() -> asyncpg.Pool | None:
    """Best-effort pool resolution: module-level pool, then lazy import from main."""
    global _pool  # noqa: PLW0603
    if _pool is not None:
        return _pool
    try:
        from dashboard.backend.main import _db_pool as _main_pool  # noqa: PLC0415

        _pool = _main_pool
        return _pool
    except ImportError:
        return None


async def _connect(pool: asyncpg.Pool | None = None) -> asyncpg.Connection:
    """Acquire an auth connection without bypassing a configured pool failure."""
    resolved = pool or _resolve_pool()
    if resolved is not None:
        try:
            return await resolved.acquire()
        except Exception as exc:
            logger.error("auth_middleware pooled db acquire failed: %s", exc)
            raise HTTPException(status_code=503, detail="Database unavailable") from None
    try:
        return await asyncpg.connect(str(get_settings().database_url))
    except Exception as exc:
        logger.error("auth_middleware db connect failed: %s", exc)
        raise HTTPException(status_code=503, detail="Database unavailable") from None


async def _yield_auth_connection(
    conn: asyncpg.Connection, auth_session_id: str | None
) -> AsyncIterator[asyncpg.Connection]:
    if auth_session_id is None:
        yield conn
        return
    transaction = conn.transaction()
    if inspect.isawaitable(transaction):
        transaction = await transaction
    if hasattr(transaction, "__aenter__") and hasattr(transaction, "__aexit__"):
        async with transaction:
            await conn.execute(
                "SELECT set_config('app.auth_session_id', $1, true)", auth_session_id
            )
            yield conn
        return
    await conn.execute("SELECT set_config('app.auth_session_id', $1, true)", auth_session_id)
    yield conn


@asynccontextmanager
async def _connection(
    pool: asyncpg.Pool | None = None, *, auth_session_id: str | None = None
) -> AsyncIterator[asyncpg.Connection]:
    """Yield an auth connection and release pooled connections correctly."""

    resolved = pool or _resolve_pool()
    if resolved is not None:
        try:
            conn = await resolved.acquire()
        except Exception as exc:
            logger.error("auth_middleware pooled db acquire failed: %s", exc)
            raise HTTPException(status_code=503, detail="Database unavailable") from None
        try:
            async for scoped_conn in _yield_auth_connection(conn, auth_session_id):
                yield scoped_conn
        finally:
            await resolved.release(conn)
        return

    conn = await _connect(None)
    try:
        async for scoped_conn in _yield_auth_connection(conn, auth_session_id):
            yield scoped_conn
    finally:
        await conn.close()


# ── dependency functions ─────────────────────────────────────────────────────


async def get_current_user(request: Request) -> AuthSession:
    """Validate the ``thr_session_id`` cookie and return an :class:`AuthSession`.

    Raises ``HTTPException(401)`` when the cookie is missing, the session is
    expired or unknown, or the user's password was changed after the session
    was created.  Raises ``HTTPException(503)`` when the database is
    unreachable.
    """
    session_id = request.cookies.get("thr_session_id")
    if not session_id:
        raise HTTPException(status_code=401, detail="Not authenticated — missing session cookie")

    try:
        async with _connection(auth_session_id=session_id) as conn:
            # 1. Look up the session row.
            row = await conn.fetchrow(
                "SELECT session_id, tenant_id, user_id, expires_at, created_at FROM rag_session_state WHERE session_id = $1",
                session_id,
            )
            if row is None:
                logger.warning("auth_middleware session not found: %s", _redact(session_id))
                raise HTTPException(status_code=401, detail="Session not found or expired")

            expires_at: datetime | None = row["expires_at"]
            created_at: datetime | None = row["created_at"]

            if expires_at is not None and expires_at < datetime.now(UTC):
                logger.warning("auth_middleware session expired: %s", _redact(session_id))
                raise HTTPException(status_code=401, detail="Session expired")

            auth = AuthSession(
                session_id=session_id,
                user_id="",  # populated below if user row exists
                tenant_id=row["tenant_id"],
                expires_at=expires_at,
            )

            # 2. If the session is linked to a user, fetch user details.
            user_id = row["user_id"]
            if user_id is not None:
                user_row = await conn.fetchrow(
                    "SELECT id, email, display_name, is_admin, password_changed_at FROM rag_users WHERE id = $1",
                    user_id,
                )
                if user_row is None:
                    logger.warning(
                        "auth_middleware user not found for session %s (user_id=%s)",
                        _redact(session_id),
                        _redact(str(user_id)),
                    )
                    raise HTTPException(status_code=401, detail="Session references unknown user")

                # 3. If the user's password was changed *after* this session was
                #    created, the session is no longer valid.
                pw_changed: datetime | None = user_row["password_changed_at"]
                if pw_changed is not None and created_at is not None and pw_changed > created_at:
                    logger.warning(
                        "auth_middleware session predates password change: %s",
                        _redact(session_id),
                    )
                    raise HTTPException(
                        status_code=401, detail="Session invalidated by password change"
                    )

                user_id_str = str(user_row["id"])
                auth.user_id = user_id_str
                auth.email = user_row["email"] or ""
                auth.is_admin = bool(user_row["is_admin"])

        return auth

    except HTTPException:
        raise
    except Exception as exc:
        logger.error(
            "auth_middleware get_current_user failed for session %s: %s",
            _redact(session_id),
            exc,
        )
        raise HTTPException(status_code=503, detail="Database unavailable") from None


def _dashboard_session_with_effective_selection(
    row: object,
    *,
    selected_tenant: str,
    subject_id: str,
) -> SessionRecord:
    record = _record_from_row(row)
    state = dict(record.state)
    state["current_tenant"] = selected_tenant
    metadata = dict(record.metadata)
    metadata["persistence"] = "database"
    metadata["persistence_degraded"] = False
    return replace(record, subject_id=subject_id, state=state, metadata=metadata)


async def invalidate_dashboard_session(user: AuthSession) -> None:
    """Delete the durable dashboard auth session row for a verified user."""

    user_id = user.user_id.strip()
    physical_tenant = (user.tenant_id or "").strip()
    if not user_id or not physical_tenant:
        raise HTTPException(status_code=401, detail="Not authenticated — invalid session user")

    try:
        async with _connection(auth_session_id=user.session_id) as conn:
            await conn.execute("SELECT set_config('app.tenant_id', $1, true)", physical_tenant)
            await conn.execute(
                """
                DELETE FROM rag_session_state
                WHERE session_id = $1 AND tenant_id = $2 AND user_id = $3::uuid
                """,
                user.session_id,
                physical_tenant,
                user_id,
            )
    except HTTPException:
        raise
    except Exception:
        logger.error("auth_middleware dashboard session invalidation failed")
        raise HTTPException(status_code=503, detail="Database unavailable") from None


async def current_dashboard_session(
    user: AuthSession, *, selected_tenant: str | None = None
) -> SessionRecord | None:
    """Return or update the durable dashboard selection for an authenticated user."""

    user_id = user.user_id.strip()
    if not user_id:
        raise HTTPException(status_code=401, detail="Not authenticated — invalid session user")
    physical_tenant = (user.tenant_id or "").strip()
    requested_tenant = selected_tenant.strip() if selected_tenant is not None else None
    if requested_tenant == "":
        raise HTTPException(status_code=403, detail="Access denied to this tenant")

    try:
        async with _connection(auth_session_id=user.session_id) as conn:
            lock_clause = " FOR UPDATE" if requested_tenant is not None else ""
            if requested_tenant is not None:
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", physical_tenant)
            row = await conn.fetchrow(
                f"""
                SELECT session_id, tenant_id, subject_id, state, metadata, last_trace_id,
                    expires_at, created_at, updated_at, user_id
                FROM rag_session_state
                WHERE session_id = $1 AND tenant_id = $2 AND user_id = $3::uuid{lock_clause}
                """,
                user.session_id,
                physical_tenant,
                user_id,
            )
            if row is None:
                raise HTTPException(status_code=401, detail="Session not found or expired")

            expires_at: datetime | None = row["expires_at"]
            if expires_at is not None and expires_at < datetime.now(UTC):
                raise HTTPException(status_code=401, detail="Session not found or expired")

            membership_rows = await conn.fetch(
                """
                SELECT t.id AS tenant_id, m.role
                FROM rag_user_tenant_memberships m
                JOIN rag_tenants t ON t.id = m.tenant_id
                WHERE m.user_id = $1::uuid AND t.is_active = TRUE
                ORDER BY t.id
                """,
                user_id,
            )
            allowed_tenants = [str(member["tenant_id"]) for member in membership_rows]
            if not allowed_tenants:
                if requested_tenant is not None:
                    raise HTTPException(status_code=403, detail="Access denied to this tenant")
                return None

            if requested_tenant is not None:
                if requested_tenant not in allowed_tenants:
                    raise HTTPException(status_code=403, detail="Access denied to this tenant")
                effective_tenant = requested_tenant
                row = await conn.fetchrow(
                    """
                    UPDATE rag_session_state
                    SET state = COALESCE(state, '{}'::JSONB) || $4::JSONB,
                        updated_at = CURRENT_TIMESTAMP
                    WHERE session_id = $1 AND tenant_id = $2 AND user_id = $3::uuid
                    RETURNING session_id, tenant_id, subject_id, state, metadata,
                        last_trace_id, expires_at, created_at, updated_at, user_id
                    """,
                    user.session_id,
                    physical_tenant,
                    user_id,
                    json.dumps({"current_tenant": effective_tenant}),
                )
                if row is None:
                    raise HTTPException(status_code=401, detail="Session not found or expired")
            else:
                persisted_tenant = _record_from_row(row).state.get("current_tenant")
                effective_tenant = (
                    persisted_tenant
                    if isinstance(persisted_tenant, str) and persisted_tenant in allowed_tenants
                    else allowed_tenants[0]
                )

            return _dashboard_session_with_effective_selection(
                row,
                selected_tenant=effective_tenant,
                subject_id=user_id,
            )
    except HTTPException:
        raise
    except Exception:
        logger.error("auth_middleware current dashboard session failed")
        raise HTTPException(status_code=503, detail="Database unavailable") from None


async def require_admin(
    user: AuthSession = Depends(get_current_user),  # noqa: B008
) -> AuthSession:
    """Gate — only users with the ``is_admin`` flag pass through.

    Raises ``HTTPException(403)`` for non-admin callers.
    """
    if not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    return user


async def verify_tenant_access(
    tenant_id: str = Header(None, alias="X-Tenant-ID"),
    user: AuthSession = Depends(get_current_user),  # noqa: B008
) -> AuthSession:
    """Validate that the authenticated user belongs to the requested tenant.

    Reads the ``X-Tenant-ID`` header and queries
    ``rag_user_tenant_memberships``.  Stores the membership role on
    ``user.roles`` so downstream guards (e.g. ``verify_tenant_owner``) can
    inspect it without re-querying.

    Raises:
        HTTPException(400) — header missing.
        HTTPException(403) — no membership row.
        HTTPException(503) — database unavailable.
    """
    if not tenant_id:
        raise HTTPException(status_code=400, detail="X-Tenant-ID header required")

    try:
        async with _connection() as conn:
            row = await conn.fetchrow(
                "SELECT role FROM rag_user_tenant_memberships WHERE user_id = $1::uuid AND tenant_id = $2",
                user.user_id,
                tenant_id,
            )
            if row is None:
                raise HTTPException(status_code=403, detail="Access denied to this tenant")

            role: str = row["role"]
            user.tenant_id = tenant_id
            user.roles = [role]
        return user

    except HTTPException:
        raise
    except Exception as exc:
        logger.error("auth_middleware verify_tenant_access failed: %s", exc)
        raise HTTPException(status_code=503, detail="Database unavailable") from None


async def verify_tenant_owner(
    tenant_id: str = Header(None, alias="X-Tenant-ID"),  # noqa: ARG001 — resolved by Depends chain
    user: AuthSession = Depends(verify_tenant_access),  # noqa: B008
) -> AuthSession:
    """Gate that requires the ``owner`` role inside the tenant.

    Must be chained *after* :func:`verify_tenant_access` (which populates
    ``user.roles``).  Raises ``HTTPException(403)`` if the role is not
    ``"owner"``.
    """
    if "owner" not in user.roles:
        raise HTTPException(status_code=403, detail="Owner access required")
    return user


async def deny_tenant_access(
    request: Request,
    user: AuthSession = Depends(get_current_user),  # noqa: B008
) -> AuthSession:
    """Admin-only guard that forbids passing an ``X-Tenant-ID`` header.

    Use this on admin-scoped metadata routes to ensure administrators do not
    accidentally operate in a tenant context.  Raises ``HTTPException(403)``
    when the header is present.
    """
    if request.headers.get("X-Tenant-ID"):
        raise HTTPException(status_code=403, detail="Admins cannot access tenant data")
    return user
