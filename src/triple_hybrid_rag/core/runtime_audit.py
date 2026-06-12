"""Runtime config overlay audit trail.

Records config changes to the ``rag_runtime_audit_trail`` table with
deduplication and graceful degradation when the database is unavailable.

Features:
- Dedup key: SHA-256 hash of (tenant_id, config_key, new_value)
- Lazy asyncpg pool init via ``_get_pool()`` pattern
- Gated behind ``rag_runtime_audit_trail_enabled`` config flag
- Graceful degradation: logs warning, returns silently on DB failure
"""

from __future__ import annotations

import hashlib
import logging
from typing import Any

from triple_hybrid_rag.config import RAGConfig, get_settings

logger = logging.getLogger(__name__)


class RuntimeAuditTrail:
    """Record runtime config changes with deduplication to ``rag_runtime_audit_trail``.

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

    async def _get_pool(self) -> Any:
        if self._pool is None:
            try:
                import asyncpg

                self._pool = await asyncpg.create_pool(
                    self.config.database_url,
                    min_size=1,
                    max_size=self.config.database_pool_size,
                )
            except Exception:
                logger.warning(
                    "RuntimeAuditTrail: Failed to create asyncpg pool, "
                    "audit records will be skipped.",
                    exc_info=True,
                )
                return None
        return self._pool

    async def close(self) -> None:
        """Close the underlying connection pool if owned."""
        if self._pool is not None:
            await self._pool.close()
            self._pool = None

    def _make_dedup_key(self, tenant_id: str, config_key: str, new_value: str) -> str:
        """Produce a deterministic dedup key for duplicate detection."""
        raw = f"{tenant_id}:{config_key}:{new_value}"
        return hashlib.sha256(raw.encode()).hexdigest()

    async def record_change(
        self,
        tenant_id: str,
        config_key: str,
        old_value: str | None,
        new_value: str | None,
        changed_by: str | None = None,
        change_reason: str | None = None,
    ) -> bool:
        """Persist a config change record.

        Returns True if the record was written, False if skipped (DB unavailable
        or feature gate disabled).
        """
        if not self.config.rag_runtime_audit_trail_enabled:
            return False

        pool = await self._get_pool()
        if pool is None:
            return False

        dedup_key = self._make_dedup_key(tenant_id, config_key, new_value or "")

        try:
            async with pool.acquire() as conn:
                await conn.execute(
                    """
                    INSERT INTO rag_runtime_audit_trail
                        (tenant_id, config_key, old_value, new_value,
                         changed_by, change_reason, dedup_key)
                    VALUES ($1, $2, $3, $4, $5, $6, $7)
                    """,
                    tenant_id,
                    config_key,
                    old_value,
                    new_value,
                    changed_by,
                    change_reason,
                    dedup_key,
                )
            logger.debug(
                "RuntimeAuditTrail: recorded change key=%s tenant=%s dedup=%s",
                config_key,
                tenant_id,
                dedup_key[:12],
            )
            return True
        except Exception:
            logger.warning(
                "RuntimeAuditTrail: Failed to record change key=%s tenant=%s",
                config_key,
                tenant_id,
                exc_info=True,
            )
            return False
