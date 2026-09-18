"""Session state management.

Manages expiring user sessions backed by the ``rag_session_state`` table with
in-memory dict fallback when the database is unavailable.

Features:
- Session IDs generated via ``uuid4().hex``
- Auto-expiry via ``expires_at`` timestamp check on every ``get_session``
- In-memory fallback when asyncpg pool is unavailable
- Gated behind ``rag_session_state_management_enabled`` config flag
- Graceful degradation: logs warning, operates in memory-only mode on DB failure
"""

from __future__ import annotations

import logging
import time
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import uuid4

from triple_hybrid_rag.config import RAGConfig, get_settings

logger = logging.getLogger(__name__)


class SessionManager:
    """Manage expiring user sessions with DB persistence and in-memory fallback.

    Args:
        config: Optional RAGConfig override. Defaults to ``get_settings()``.
        pool: Optional asyncpg connection pool. Created lazily when needed.
    """

    def __init__(
        self,
        config: RAGConfig | None = None,
        pool: Any = None,
    ) -> None:
        self.config: RAGConfig = config or get_settings()
        self._pool: Any = pool
        self._db_available: bool = True
        # In-memory fallback: session_token -> session dict
        self._memory: dict[str, dict[str, Any]] = {}

    async def _get_pool(self) -> Any:
        if self._pool is None and self._db_available:
            try:
                import asyncpg

                self._pool = await asyncpg.create_pool(
                    self.config.database_url,
                    min_size=1,
                    max_size=self.config.database_pool_size,
                )
            except Exception:
                logger.warning(
                    "SessionManager: Failed to create asyncpg pool, "
                    "falling back to in-memory session storage.",
                    exc_info=True,
                )
                self._db_available = False
                return None
        return self._pool

    async def close(self) -> None:
        """Close the underlying connection pool if owned."""
        if self._pool is not None:
            await self._pool.close()
            self._pool = None

    @staticmethod
    def _generate_session_id() -> str:
        return uuid4().hex

    @staticmethod
    def _expires_at(ttl_seconds: int) -> datetime:
        return datetime.now(UTC) + timedelta(seconds=ttl_seconds)

    def _is_expired(self, session: dict[str, Any]) -> bool:
        expires = session.get("expires_at")
        if isinstance(expires, (int, float)):
            return time.time() > expires
        if isinstance(expires, datetime):
            return datetime.now(UTC) > expires
        return True

    async def create_session(
        self,
        tenant_id: str,
        user_identity: str | None = None,
        ttl_seconds: int = 3600,
    ) -> str | None:
        """Create a new session and return its token.

        Returns None if the feature gate is disabled.
        """
        if not self.config.rag_session_state_management_enabled:
            logger.debug("SessionManager: feature gate disabled, skipping create_session")
            return None

        token = self._generate_session_id()
        pool = await self._get_pool()

        if pool is not None and self._db_available:
            try:
                expires = self._expires_at(ttl_seconds)
                async with pool.acquire() as conn:
                    await conn.execute(
                        """
                        INSERT INTO rag_session_state
                            (session_id, tenant_id, subject_id, expires_at)
                        VALUES ($1, $2, $3, $4)
                        """,
                        token,
                        tenant_id,
                        user_identity,
                        expires,
                    )
                logger.debug("SessionManager: created session token=%s...", token[:12])
                return token
            except Exception:
                logger.warning(
                    "SessionManager: DB write failed, using in-memory fallback.",
                    exc_info=True,
                )
                self._db_available = False

        # In-memory fallback
        self._memory[token] = {
            "tenant_id": tenant_id,
            "session_token": token,
            "user_identity": user_identity,
            "is_active": True,
            "created_at": time.time(),
            "expires_at": time.time() + ttl_seconds,
            "state_data": {},
        }
        logger.debug("SessionManager: created in-memory session token=%s...", token[:12])
        return token

    async def get_session(self, session_token: str) -> dict[str, Any] | None:
        """Retrieve a session by token. Returns None if not found or expired.

        Auto-expires sessions whose ``expires_at`` has passed.
        """
        if not self.config.rag_session_state_management_enabled:
            return None

        # Check in-memory first (always fast)
        mem_session = self._memory.get(session_token)
        if mem_session is not None:
            if self._is_expired(mem_session):
                del self._memory[session_token]
                return None
            if not mem_session.get("is_active", True):
                return None
            return dict(mem_session)

        pool = await self._get_pool()
        if pool is None or not self._db_available:
            return None

        try:
            async with pool.acquire() as conn:
                row = await conn.fetchrow(
                    """
                    SELECT tenant_id, session_id, subject_id,
                           expires_at, state,
                           created_at
                    FROM rag_session_state
                    WHERE session_id = $1
                    """,
                    session_token,
                )
            if row is None:
                return None

            session: dict[str, Any] = {
                "tenant_id": row["tenant_id"],
                "session_token": row["session_id"],
                "user_identity": row["subject_id"],
                "is_active": True,
                "expires_at": row["expires_at"],
                "state_data": row["state"] or {},
                "created_at": row["created_at"],
            }

            if self._is_expired(session):
                _ = await self.invalidate_session(session_token)
                return None

            return session
        except Exception:
            logger.warning(
                "SessionManager: DB read failed for token=%s...",
                session_token[:12],
                exc_info=True,
            )
            return None

    async def refresh_session(
        self,
        session_token: str,
        ttl_seconds: int = 3600,
    ) -> bool:
        """Extend a session's expiry by ``ttl_seconds``. Returns True on success."""
        if not self.config.rag_session_state_management_enabled:
            return False

        new_expiry = self._expires_at(ttl_seconds)

        # Check in-memory
        if session_token in self._memory:
            if not self._memory[session_token].get("is_active", True):
                return False
            self._memory[session_token]["expires_at"] = time.time() + ttl_seconds
            logger.debug(
                "SessionManager: refreshed in-memory session token=%s...", session_token[:12]
            )
            return True

        pool = await self._get_pool()
        if pool is None or not self._db_available:
            return False

        try:
            async with pool.acquire() as conn:
                result = await conn.execute(
                    """
                    UPDATE rag_session_state
                    SET expires_at = $1
                    WHERE session_id = $2
                    """,
                    new_expiry,
                    session_token,
                )
            updated = str(result) != "UPDATE 0"
            if updated:
                logger.debug("SessionManager: refreshed DB session token=%s...", session_token[:12])
            return updated
        except Exception:
            logger.warning(
                "SessionManager: Failed to refresh session token=%s...",
                session_token[:12],
                exc_info=True,
            )
            return False

    async def invalidate_session(self, session_token: str) -> bool:
        """Mark a session as inactive (soft-delete). Returns True on success."""
        if not self.config.rag_session_state_management_enabled:
            return False

        # In-memory
        if session_token in self._memory:
            self._memory[session_token]["is_active"] = False
            logger.debug(
                "SessionManager: invalidated in-memory session token=%s...", session_token[:12]
            )
            return True

        pool = await self._get_pool()
        if pool is None or not self._db_available:
            return False

        try:
            async with pool.acquire() as conn:
                result = await conn.execute(
                    """
                    UPDATE rag_session_state
                    SET expires_at = NOW()
                    WHERE session_id = $1
                    """,
                    session_token,
                )
            updated = str(result) != "UPDATE 0"
            if updated:
                logger.debug(
                    "SessionManager: invalidated DB session token=%s...", session_token[:12]
                )
            return updated
        except Exception:
            logger.warning(
                "SessionManager: Failed to invalidate session token=%s...",
                session_token[:12],
                exc_info=True,
            )
            return False
