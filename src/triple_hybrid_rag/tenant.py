"""
Multi-Tenant Service

Provides CRUD operations for tenants and per-tenant configuration merging.
Each tenant is stored in the ``rag_tenants`` table with an optional JSONB
``config`` column whose keys override the base ``RAGConfig`` settings.

Features:
- Create / read / update / delete / list tenants
- Merge base RAGConfig with per-tenant JSONB overrides
- Validate tenant existence and active status
- LRU caching of effective configs (invalidated on update/delete)
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator, Iterator, Mapping
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from datetime import datetime
from importlib import import_module
from typing import Any, cast

import asyncpg

from triple_hybrid_rag.config import RAGConfig, get_settings

try:
    _tenacity = import_module("tenacity")
except ModuleNotFoundError:

    def _retry(*args: Any, **kwargs: Any) -> Any:
        def decorator(func: Any) -> Any:
            return func

        return decorator

    def _stop_after_attempt(attempts: int) -> None:
        return None

    def _wait_exponential(*, multiplier: float, min: float, max: float) -> None:
        return None
else:
    _retry = _tenacity.retry
    _stop_after_attempt = _tenacity.stop_after_attempt
    _wait_exponential = _tenacity.wait_exponential

retry = _retry
stop_after_attempt = _stop_after_attempt
wait_exponential = _wait_exponential

logger = logging.getLogger(__name__)

_CURRENT_TENANT_ID: ContextVar[str | None] = ContextVar("thr_current_tenant_id", default=None)


class TenantScopeError(PermissionError):
    """Raised when a request-scoped tenant attempts to access another tenant."""

    def __init__(self, current_tenant_id: str, requested_tenant_id: str) -> None:
        super().__init__(
            f"Tenant '{current_tenant_id}' cannot access tenant '{requested_tenant_id}'"
        )
        self.current_tenant_id = current_tenant_id
        self.requested_tenant_id = requested_tenant_id


@dataclass(frozen=True)
class TenantContext:
    """Request-scoped tenant context for app and database seams."""

    tenant_id: str
    user_id: str = "system"
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "tenant_id", _normalize_tenant_id(self.tenant_id))

    @contextmanager
    def use(self) -> Iterator[TenantContext]:
        """Bind this tenant as the current request scope until the context exits."""

        token = set_current_tenant_id(self.tenant_id)
        try:
            yield self
        finally:
            reset_current_tenant_id(token)

    async def set_app_tenant_id(self, connection: Any, *, local: bool = True) -> None:
        """Set PostgreSQL ``app.tenant_id`` on a connection or connection-like fake."""

        await connection.execute(
            "SELECT set_config('app.tenant_id', $1, $2)",
            self.tenant_id,
            local,
        )

    @asynccontextmanager
    async def bind_connection(self, connection: Any, *, local: bool = True) -> AsyncIterator[Any]:
        """Set ``app.tenant_id`` and bind request scope for connection work."""

        token = set_current_tenant_id(self.tenant_id)
        try:
            if not local:
                raise ValueError("Tenant context must be transaction-local")
            if not hasattr(connection, "transaction"):
                yield connection
                return
            async with connection.transaction():
                await self.set_app_tenant_id(connection)
                yield connection
        finally:
            reset_current_tenant_id(token)


def set_current_tenant_id(tenant_id: str) -> Token[str | None]:
    """Set the current tenant scope and return a reset token."""

    return _CURRENT_TENANT_ID.set(_normalize_tenant_id(tenant_id))


def reset_current_tenant_id(token: Token[str | None]) -> None:
    """Reset the current tenant scope with a token from ``set_current_tenant_id``."""

    _CURRENT_TENANT_ID.reset(token)


def get_current_tenant_id() -> str | None:
    """Return the active request-scoped tenant id, if one has been bound."""

    return _CURRENT_TENANT_ID.get()


def assert_tenant_scope(tenant_id: str, *, current_tenant_id: str | None = None) -> str:
    """Return ``tenant_id`` unless it conflicts with the active request scope."""

    requested = _normalize_tenant_id(tenant_id)
    current = (
        _normalize_tenant_id(current_tenant_id) if current_tenant_id else get_current_tenant_id()
    )
    if current is not None and requested != current:
        raise TenantScopeError(current, requested)
    return requested


def _normalize_tenant_id(tenant_id: str) -> str:
    normalized = tenant_id.strip()
    if not normalized:
        raise ValueError("tenant_id must be non-empty")
    return normalized


async def validate_content_role(connection: Any) -> None:
    """Reject credentials that can bypass the content isolation policy."""
    unsafe = await connection.fetchval("""
        SELECT r.rolsuper OR r.rolbypassrls
        OR has_table_privilege(current_user,'rag_users','INSERT,UPDATE,DELETE')
        OR has_table_privilege(current_user,'rag_tenants','INSERT,UPDATE,DELETE')
        OR has_table_privilege(current_user,'rag_user_tenant_memberships','INSERT,UPDATE,DELETE')
        OR EXISTS (
            SELECT 1 FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace
            WHERE n.nspname IN ('public','thr_langgraph') AND c.relrowsecurity
            AND pg_has_role(current_user,c.relowner,'MEMBER')
        ) FROM pg_roles r WHERE r.rolname=current_user
    """)
    if unsafe:
        raise PermissionError(
            "Content database role must not own tables, bypass row-level security, or administer identities"
        )


class ConnectionBoundPool:
    """Reuse an acquired connection without taking ownership of its transaction.

    Nested tenant-scoped stores can share one outer graph mutation transaction.
    Acquiring this facade never commits, releases, or closes the connection.
    """

    def __init__(self, connection: Any) -> None:
        self.connection = connection

    @asynccontextmanager
    async def acquire(self, **_kwargs: Any) -> AsyncIterator[Any]:
        yield self.connection


class TenantScopedPool:
    """Pool facade binding every content operation to one tenant transaction.

    Authentication and membership discovery use the original pool. A scoped
    pool neither owns nor closes it; the application retains its lifecycle.
    """

    tenant_id: str | None

    def __init__(self, pool: Any, tenant_id: str | None = None) -> None:
        if isinstance(pool, TenantScopedPool) and pool.tenant_id is not None:
            if tenant_id is not None and _normalize_tenant_id(tenant_id) != pool.tenant_id:
                raise TenantScopeError(pool.tenant_id, tenant_id)
            tenant_id = pool.tenant_id
        self.raw_pool: Any = pool.raw_pool if isinstance(pool, TenantScopedPool) else pool
        self.tenant_id = _normalize_tenant_id(tenant_id) if tenant_id is not None else None

    def for_tenant(self, tenant_id: str) -> TenantScopedPool:
        tenant_id = assert_tenant_scope(tenant_id)
        if self.tenant_id and self.tenant_id != tenant_id:
            raise TenantScopeError(self.tenant_id, tenant_id)
        return TenantScopedPool(self.raw_pool, tenant_id)

    @asynccontextmanager
    async def acquire(self, **kwargs: Any) -> AsyncIterator[Any]:
        tenant_id = self.tenant_id or get_current_tenant_id()
        if tenant_id is None:
            raise PermissionError("Content database access requires a tenant context")
        assert_tenant_scope(tenant_id)
        async with self.raw_pool.acquire(**kwargs) as connection:
            async with TenantContext(tenant_id).bind_connection(connection):
                if hasattr(connection, "fetchval"):
                    await validate_content_role(connection)
                yield connection

    async def execute(self, query: str, *args: Any, **kwargs: Any) -> Any:
        async with self.acquire() as connection:
            return await connection.execute(query, *args, **kwargs)

    async def executemany(self, query: str, args: Any, **kwargs: Any) -> Any:
        async with self.acquire() as connection:
            return await connection.executemany(query, args, **kwargs)

    async def fetch(self, query: str, *args: Any, **kwargs: Any) -> Any:
        async with self.acquire() as connection:
            return await connection.fetch(query, *args, **kwargs)

    async def fetchrow(self, query: str, *args: Any, **kwargs: Any) -> Any:
        async with self.acquire() as connection:
            return await connection.fetchrow(query, *args, **kwargs)

    async def fetchval(self, query: str, *args: Any, **kwargs: Any) -> Any:
        async with self.acquire() as connection:
            return await connection.fetchval(query, *args, **kwargs)


# ═══════════════════════════════════════════════════════════════════════════════
# DATA MODEL
# ═══════════════════════════════════════════════════════════════════════════════


@dataclass
class Tenant:
    """Represents a row in the ``rag_tenants`` table."""

    id: str
    display_name: str
    config: dict[str, Any] = field(default_factory=dict)
    is_active: bool = True
    created_at: datetime | None = None
    updated_at: datetime | None = None


# ═══════════════════════════════════════════════════════════════════════════════
# SERVICE
# ═══════════════════════════════════════════════════════════════════════════════


class TenantService:
    """CRUD operations and per-tenant configuration for multi-tenancy.

    Args:
        pool: asyncpg connection pool.
        config: Base RAGConfig instance. Defaults to ``get_settings()``.
    """

    def __init__(
        self,
        pool: asyncpg.Pool,
        config: RAGConfig | None = None,
    ) -> None:
        self._pool = pool
        self._config = config or get_settings()
        # tenant_id -> effective RAGConfig (invalidated on update/delete)
        self._config_cache: dict[str, RAGConfig] = {}

    # ── helpers ──────────────────────────────────────────────────────────────

    @staticmethod
    def _row_to_tenant(row: asyncpg.Record) -> Tenant:
        """Convert an asyncpg Record to a Tenant dataclass."""
        config_raw = row["config"]
        if isinstance(config_raw, str):
            config_raw = json.loads(config_raw)
        return Tenant(
            id=row["id"],
            display_name=row["display_name"],
            config=config_raw or {},
            is_active=row["is_active"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def _invalidate_cache(self, tenant_id: str) -> None:
        """Remove a tenant's cached effective config."""
        self._config_cache.pop(tenant_id, None)

    # ── CRUD ─────────────────────────────────────────────────────────────────

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=0.5, min=0.5, max=5),
        reraise=True,
    )
    async def get_tenant(self, tenant_id: str) -> Tenant | None:
        """Fetch a single tenant by ID.

        Args:
            tenant_id: The tenant identifier.

        Returns:
            Tenant dataclass or None if not found.
        """
        tenant_id = assert_tenant_scope(tenant_id)
        row = await self._pool.fetchrow(
            "SELECT id, display_name, config, is_active, created_at, updated_at "
            "FROM rag_tenants WHERE id = $1",
            tenant_id,
        )
        if row is None:
            return None
        return self._row_to_tenant(row)

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=0.5, min=0.5, max=5),
        reraise=True,
    )
    async def create_tenant(
        self,
        tenant_id: str,
        display_name: str,
        config_overrides: dict[str, Any] | None = None,
    ) -> Tenant:
        """Create a new tenant.

        Args:
            tenant_id: Unique tenant identifier (e.g. ``"acme"``).
            display_name: Human-readable name.
            config_overrides: Optional JSONB config overrides.

        Returns:
            The newly created Tenant.

        Raises:
            asyncpg.UniqueViolationError: If tenant_id already exists.
        """
        tenant_id = assert_tenant_scope(tenant_id)
        config_json = json.dumps(config_overrides or {})
        row = await self._pool.fetchrow(
            "INSERT INTO rag_tenants (id, display_name, config) "
            "VALUES ($1, $2, $3::jsonb) "
            "RETURNING id, display_name, config, is_active, created_at, updated_at",
            tenant_id,
            display_name,
            config_json,
        )
        logger.info("Created tenant %s (%s)", tenant_id, display_name)
        return self._row_to_tenant(row)

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=0.5, min=0.5, max=5),
        reraise=True,
    )
    async def update_tenant(
        self,
        tenant_id: str,
        display_name: str | None = None,
        config_overrides: dict[str, Any] | None = None,
        is_active: bool | None = None,
    ) -> Tenant | None:
        """Update an existing tenant.

        Only non-None arguments are applied. The ``config`` column is
        fully replaced (not merged) when ``config_overrides`` is given.

        Args:
            tenant_id: The tenant to update.
            display_name: New display name, or None to keep current.
            config_overrides: New config dict, or None to keep current.
            is_active: New active flag, or None to keep current.

        Returns:
            Updated Tenant, or None if tenant not found.
        """
        tenant_id = assert_tenant_scope(tenant_id)
        sets: list[str] = []
        args: list[object] = []
        idx = 1

        if display_name is not None:
            sets.append(f"display_name = ${idx}")
            args.append(display_name)
            idx += 1
        if config_overrides is not None:
            sets.append(f"config = ${idx}::jsonb")
            args.append(json.dumps(config_overrides))
            idx += 1
        if is_active is not None:
            sets.append(f"is_active = ${idx}")
            args.append(is_active)
            idx += 1

        if not sets:
            return cast(Tenant | None, await self.get_tenant(tenant_id))

        args.append(tenant_id)
        query = (
            f"UPDATE rag_tenants SET {', '.join(sets)} "
            f"WHERE id = ${idx} "
            "RETURNING id, display_name, config, is_active, created_at, updated_at"
        )
        row = await self._pool.fetchrow(query, *args)
        if row is None:
            return None

        self._invalidate_cache(tenant_id)
        logger.info("Updated tenant %s", tenant_id)
        return self._row_to_tenant(row)

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=0.5, min=0.5, max=5),
        reraise=True,
    )
    async def delete_tenant(self, tenant_id: str) -> bool:
        """Delete a tenant by ID.

        Args:
            tenant_id: The tenant to delete.

        Returns:
            True if deleted, False if tenant was not found.

        Raises:
            ValueError: If attempting to delete the default tenant.
        """
        tenant_id = assert_tenant_scope(tenant_id)
        if tenant_id == self._config.default_tenant_id:
            raise ValueError(f"Cannot delete the default tenant '{tenant_id}'")

        result = await self._pool.execute("DELETE FROM rag_tenants WHERE id = $1", tenant_id)
        deleted = result == "DELETE 1"
        if deleted:
            self._invalidate_cache(tenant_id)
            logger.info("Deleted tenant %s", tenant_id)
        return bool(deleted)

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=0.5, min=0.5, max=5),
        reraise=True,
    )
    async def list_tenants(self, active_only: bool = True) -> list[Tenant]:
        """List all tenants.

        Args:
            active_only: If True, only return active tenants.

        Returns:
            List of Tenant dataclasses ordered by creation date.
        """
        if active_only:
            rows = await self._pool.fetch(
                "SELECT id, display_name, config, is_active, created_at, updated_at "
                "FROM rag_tenants WHERE is_active = TRUE ORDER BY created_at"
            )
        else:
            rows = await self._pool.fetch(
                "SELECT id, display_name, config, is_active, created_at, updated_at "
                "FROM rag_tenants ORDER BY created_at"
            )
        return [self._row_to_tenant(r) for r in rows]

    # ── Config merging ───────────────────────────────────────────────────────

    async def get_effective_config(self, tenant_id: str) -> RAGConfig:
        """Return a RAGConfig with per-tenant JSONB overrides applied.

        The base config (``self._config``) is copied and any keys present in
        the tenant's ``config`` JSONB column are overlaid. Results are cached
        until ``update_tenant`` or ``delete_tenant`` invalidates them.

        Args:
            tenant_id: The tenant whose effective config is needed.

        Returns:
            A RAGConfig instance with tenant overrides applied.

        Raises:
            ValueError: If the tenant does not exist or is inactive.
        """
        tenant_id = assert_tenant_scope(tenant_id)
        # fast path: cached
        if tenant_id in self._config_cache:
            return self._config_cache[tenant_id]

        tenant = await self.get_tenant(tenant_id)
        if tenant is None:
            raise ValueError(f"Tenant '{tenant_id}' not found")
        if not tenant.is_active:
            raise ValueError(f"Tenant '{tenant_id}' is inactive")

        if not tenant.config:
            # no overrides → use base config as-is
            self._config_cache[tenant_id] = self._config
            return self._config

        # merge: dump base config, overlay tenant keys, reconstruct
        base = self._config.model_dump()
        for key, value in tenant.config.items():
            if key in base:
                base[key] = value
            else:
                logger.warning(
                    "Tenant '%s' config has unknown key '%s' — ignoring",
                    tenant_id,
                    key,
                )

        effective = RAGConfig(**base)
        self._config_cache[tenant_id] = effective
        return effective

    async def validate_tenant(self, tenant_id: str) -> Tenant:
        """Ensure a tenant exists and is active.

        Args:
            tenant_id: The tenant to validate.

        Returns:
            The validated Tenant.

        Raises:
            ValueError: If tenant is not found or inactive.
        """
        tenant_id = assert_tenant_scope(tenant_id)
        tenant = await self.get_tenant(tenant_id)
        if tenant is None:
            raise ValueError(f"Tenant '{tenant_id}' not found")
        if not tenant.is_active:
            raise ValueError(f"Tenant '{tenant_id}' is inactive")
        return cast(Tenant, tenant)


__all__ = [
    "Tenant",
    "TenantContext",
    "TenantScopeError",
    "TenantService",
    "assert_tenant_scope",
    "get_current_tenant_id",
    "reset_current_tenant_id",
    "set_current_tenant_id",
]
