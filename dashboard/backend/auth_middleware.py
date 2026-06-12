"""
Auth middleware — FastAPI dependency functions for verified user context.

Provides dependency-injectable guards that validate session cookies, enforce
admin/tenant-owner roles, and gate tenant-scoped access.  All database access
uses asyncpg directly (service layer comes in Wave 2).
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime

import asyncpg
from fastapi import Depends, Header, HTTPException, Request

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
    """Acquire a connection from *pool* or fall back to direct connect."""
    resolved = pool or _resolve_pool()
    if resolved is not None:
        try:
            return await resolved.acquire()
        except Exception:
            pass  # fall through to direct connect
    try:
        return await asyncpg.connect(str(get_settings().database_url))
    except Exception as exc:
        logger.error("auth_middleware db connect failed: %s", exc)
        raise HTTPException(status_code=503, detail="Database unavailable")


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

    conn: asyncpg.Connection | None = None
    try:
        conn = await _connect()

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
                raise HTTPException(status_code=401, detail="Session invalidated by password change")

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
        raise HTTPException(status_code=503, detail="Database unavailable")
    finally:
        if conn is not None:
            try:
                await conn.close()
            except Exception:
                pass


async def require_admin(
    user: AuthSession = Depends(get_current_user),
) -> AuthSession:
    """Gate — only users with the ``is_admin`` flag pass through.

    Raises ``HTTPException(403)`` for non-admin callers.
    """
    if not user.is_admin:
        raise HTTPException(status_code=403, detail="Admin access required")
    return user


async def verify_tenant_access(
    tenant_id: str = Header(None, alias="X-Tenant-ID"),
    user: AuthSession = Depends(get_current_user),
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

    conn: asyncpg.Connection | None = None
    try:
        conn = await _connect()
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
        raise HTTPException(status_code=503, detail="Database unavailable")
    finally:
        if conn is not None:
            try:
                await conn.close()
            except Exception:
                pass


async def verify_tenant_owner(
    tenant_id: str = Header(None, alias="X-Tenant-ID"),  # noqa: ARG001 — resolved by Depends chain
    user: AuthSession = Depends(verify_tenant_access),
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
    user: AuthSession = Depends(get_current_user),
) -> AuthSession:
    """Admin-only guard that forbids passing an ``X-Tenant-ID`` header.

    Use this on admin-scoped metadata routes to ensure administrators do not
    accidentally operate in a tenant context.  Raises ``HTTPException(403)``
    when the header is present.
    """
    if request.headers.get("X-Tenant-ID"):
        raise HTTPException(status_code=403, detail="Admins cannot access tenant data")
    return user
