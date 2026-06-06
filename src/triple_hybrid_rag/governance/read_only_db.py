"""Read-only database helpers for governance checks."""

from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable, Callable, Coroutine
from typing import Any, TypeVar

from triple_hybrid_rag.config import RAGConfig

_MUTATING_SQL_PATTERN = re.compile(
    r"\b(ALTER|CREATE|DELETE|DROP|GRANT|INSERT|MERGE|REINDEX|REVOKE|TRUNCATE|UPDATE|VACUUM)\b",
    re.IGNORECASE,
)

T = TypeVar("T")


class GovernanceDependencyUnavailableError(RuntimeError):
    """Raised when a required read dependency cannot be reached."""

    def __init__(self, dependency: dict[str, Any]) -> None:
        super().__init__("governance dependency unavailable")
        self.dependency: dict[str, Any] = dependency


def run_async_check[T](check: Callable[[], Coroutine[Any, Any, T]]) -> T:
    """Run an async governance check from a synchronous CLI command."""

    try:
        return asyncio.run(check())
    except RuntimeError:
        loop = asyncio.new_event_loop()
        try:
            return loop.run_until_complete(check())
        finally:
            loop.close()


async def run_read_only_transaction[T](
    operation: Callable[[Any], Awaitable[T]],
    *,
    dependency_name: str,
    tenant: str,
) -> tuple[T, dict[str, Any]]:
    """Open a short read-only transaction and run a governance query operation."""

    try:
        import asyncpg
    except Exception as exc:
        raise GovernanceDependencyUnavailableError(
            _dependency_unavailable(dependency_name, "asyncpg", exc)
        ) from exc

    config = RAGConfig()
    connection: Any | None = None
    try:
        connection = await asyncpg.connect(config.database_url, timeout=2)
        assert connection is not None
        transaction_factory = connection.transaction
        try:
            transaction = transaction_factory(readonly=True)
        except TypeError:
            transaction = transaction_factory()
        async with transaction:
            await _set_tenant_context(connection, tenant)
            result = await operation(connection)
        return result, {
            "name": dependency_name,
            "type": "database",
            "available": True,
            "read_only": True,
            "transaction": "readonly",
            "tenant_context_set": True,
            "tenant_context_statement": "SELECT set_config('app.tenant_id', $1, true)",
        }
    except GovernanceDependencyUnavailableError:
        raise
    except Exception as exc:
        raise GovernanceDependencyUnavailableError(
            _dependency_unavailable(dependency_name, "database", exc)
        ) from exc
    finally:
        if connection is not None:
            await connection.close()


async def fetch_read_only(connection: Any, query: str, *args: Any) -> list[Any]:
    """Fetch rows after rejecting mutating SQL verbs."""

    _assert_read_only_sql(query)
    rows = await connection.fetch(query, *args)
    return list(rows)


async def fetchrow_read_only(connection: Any, query: str, *args: Any) -> Any | None:
    """Fetch one row after rejecting mutating SQL verbs."""

    _assert_read_only_sql(query)
    return await connection.fetchrow(query, *args)


async def _set_tenant_context(connection: Any, tenant: str) -> None:
    await fetchrow_read_only(
        connection,
        "SELECT set_config('app.tenant_id', $1, true) AS tenant_context",
        tenant,
    )


def row_value(row: Any, key: str, default: Any = None) -> Any:
    """Read a value from asyncpg records or dict-like test rows."""

    try:
        return row[key]
    except (KeyError, TypeError, IndexError):
        getter = getattr(row, "get", None)
        if getter is not None:
            return getter(key, default)
        return default


def safe_dependency_error(exc: Exception) -> dict[str, str]:
    """Return a redaction-safe dependency error payload."""

    return {
        "type": type(exc).__name__,
        "message": "dependency check failed without exposing raw provider or corpus details",
    }


def _assert_read_only_sql(query: str) -> None:
    if _MUTATING_SQL_PATTERN.search(query):
        raise ValueError("governance checks may only execute read-only SQL")


def _dependency_unavailable(name: str, dependency_type: str, exc: Exception) -> dict[str, Any]:
    return {
        "name": name,
        "type": dependency_type,
        "available": False,
        "read_only": True,
        "error": safe_dependency_error(exc),
    }


__all__ = [
    "GovernanceDependencyUnavailableError",
    "fetch_read_only",
    "fetchrow_read_only",
    "row_value",
    "run_async_check",
    "run_read_only_transaction",
    "safe_dependency_error",
]
