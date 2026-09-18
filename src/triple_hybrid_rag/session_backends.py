"""Persistent tenant-scoped session state backends.

The adapters in this module persist dashboard/user session state. They are
separate from temporal memory providers and never fall back to process memory
when persistent storage is explicitly required.
"""

from __future__ import annotations

import asyncio
import builtins
import importlib
import json
import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol, cast, runtime_checkable

from triple_hybrid_rag.config import RAGConfig, get_settings

DEFAULT_SESSION_TABLE = "rag_session_state"


class SessionBackendConfigurationError(ValueError):
    """Raised when a persistent session backend cannot be configured."""


@dataclass(frozen=True)
class SessionRecord:
    """Tenant-scoped persisted session state."""

    session_id: str
    tenant_id: str
    subject_id: str
    state: dict[str, Any] = field(default_factory=dict)
    last_trace_id: str | None = None
    expires_at: datetime | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def is_expired(self) -> bool:
        return self.expires_at is not None and self.expires_at <= datetime.now(UTC)

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "tenant_id": self.tenant_id,
            "subject_id": self.subject_id,
            "state": dict(self.state),
            "metadata": dict(self.metadata),
            "last_trace_id": self.last_trace_id,
            "expires_at": _format_datetime(self.expires_at),
            "created_at": _format_datetime(self.created_at),
            "updated_at": _format_datetime(self.updated_at),
        }


@runtime_checkable
class SessionStoreProtocol(Protocol):
    """CRUD contract shared by persistent session stores."""

    async def create(self, record: SessionRecord) -> SessionRecord: ...

    async def get(self, tenant_id: str, session_id: str) -> SessionRecord | None: ...

    async def update(
        self, tenant_id: str, session_id: str, **updates: Any
    ) -> SessionRecord | None: ...

    async def delete(self, tenant_id: str, session_id: str) -> bool: ...

    async def list(
        self, tenant_id: str, filters: Mapping[str, Any] | None = None
    ) -> list[SessionRecord]: ...

    async def expire_due(self, *, now: datetime | None = None) -> int: ...

    async def close(self) -> None: ...


class SQLiteSessionStore:
    """SQLite-backed session store using the Python standard library."""

    def __init__(
        self,
        database_path: str | Path,
        *,
        table_name: str = DEFAULT_SESSION_TABLE,
        timeout_seconds: float = 5.0,
    ) -> None:
        self.database_path = Path(database_path)
        self.table_name = _validate_identifier(table_name, field_name="table_name")
        self.timeout_seconds = timeout_seconds
        self._initialized = False
        self._lock = asyncio.Lock()

    async def create(self, record: SessionRecord) -> SessionRecord:
        _validate_record(record)
        await self._execute_write(
            f"""
            INSERT INTO {self.table_name} (
                session_id, tenant_id, subject_id, state, last_trace_id,
                expires_at, created_at, updated_at, metadata
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            _record_to_sqlite_params(record),
        )
        return record

    async def get(self, tenant_id: str, session_id: str) -> SessionRecord | None:
        _require_scope(tenant_id=tenant_id, session_id=session_id)
        row = await self._fetch_one(
            f"""
            SELECT session_id, tenant_id, subject_id, state, last_trace_id,
                expires_at, created_at, updated_at, metadata
            FROM {self.table_name}
            WHERE tenant_id = ? AND session_id = ?
            """,
            (tenant_id, session_id),
        )
        return _sqlite_row_to_record(row) if row is not None else None

    async def update(
        self,
        tenant_id: str,
        session_id: str,
        **updates: Any,
    ) -> SessionRecord | None:
        current = await self.get(tenant_id, session_id)
        if current is None:
            return None
        _validate_update_fields(updates)
        updated = replace(current, updated_at=datetime.now(UTC), **updates)
        await self._execute_write(
            f"""
            UPDATE {self.table_name}
            SET subject_id = ?, state = ?, last_trace_id = ?, expires_at = ?,
                created_at = ?, updated_at = ?, metadata = ?
            WHERE tenant_id = ? AND session_id = ?
            """,
            (
                updated.subject_id,
                json.dumps(updated.state),
                updated.last_trace_id,
                _format_datetime(updated.expires_at),
                _format_datetime(updated.created_at),
                _format_datetime(updated.updated_at),
                json.dumps(updated.metadata),
                tenant_id,
                session_id,
            ),
        )
        return updated

    async def delete(self, tenant_id: str, session_id: str) -> bool:
        _require_scope(tenant_id=tenant_id, session_id=session_id)
        changed = await self._execute_write(
            f"DELETE FROM {self.table_name} WHERE tenant_id = ? AND session_id = ?",
            (tenant_id, session_id),
        )
        return changed > 0

    async def list(
        self,
        tenant_id: str,
        filters: Mapping[str, Any] | None = None,
    ) -> list[SessionRecord]:
        if not tenant_id:
            msg = "tenant_id is required"
            raise ValueError(msg)
        rows = await self._fetch_all(
            f"""
            SELECT session_id, tenant_id, subject_id, state, last_trace_id,
                expires_at, created_at, updated_at, metadata
            FROM {self.table_name}
            WHERE tenant_id = ?
            ORDER BY created_at, session_id
            """,
            (tenant_id,),
        )
        records = [_sqlite_row_to_record(row) for row in rows]
        return [record for record in records if _matches_filters(record, filters)]

    async def expire_due(self, *, now: datetime | None = None) -> int:
        cutoff = now or datetime.now(UTC)
        changed = await self._execute_write(
            f"DELETE FROM {self.table_name} WHERE expires_at IS NOT NULL AND expires_at <= ?",
            (_format_datetime(cutoff),),
        )
        return changed

    async def close(self) -> None:
        return None

    async def _ensure_initialized(self) -> None:
        async with self._lock:
            if self._initialized:
                return
            await asyncio.to_thread(self._initialize_sync)
            self._initialized = True

    def _initialize_sync(self) -> None:
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self.table_name} (
                    session_id TEXT NOT NULL,
                    tenant_id TEXT NOT NULL,
                    subject_id TEXT NOT NULL,
                    state TEXT NOT NULL DEFAULT '{{}}',
                    last_trace_id TEXT,
                    expires_at TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    metadata TEXT NOT NULL DEFAULT '{{}}',
                    PRIMARY KEY (tenant_id, session_id)
                )
                """
            )
            conn.execute(
                f"""
                CREATE INDEX IF NOT EXISTS idx_{self.table_name}_tenant_subject
                ON {self.table_name}(tenant_id, subject_id)
                """
            )

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            self.database_path,
            timeout=self.timeout_seconds,
            isolation_level=None,
        )
        conn.row_factory = sqlite3.Row
        return conn

    async def _execute_write(self, query: str, params: tuple[Any, ...]) -> int:
        await self._ensure_initialized()
        return await asyncio.to_thread(self._execute_write_sync, query, params)

    def _execute_write_sync(self, query: str, params: tuple[Any, ...]) -> int:
        with self._connect() as conn:
            cursor = conn.execute(query, params)
            return int(cursor.rowcount)

    async def _fetch_one(self, query: str, params: tuple[Any, ...]) -> sqlite3.Row | None:
        await self._ensure_initialized()
        return await asyncio.to_thread(self._fetch_one_sync, query, params)

    def _fetch_one_sync(self, query: str, params: tuple[Any, ...]) -> sqlite3.Row | None:
        with self._connect() as conn:
            return cast(sqlite3.Row | None, conn.execute(query, params).fetchone())

    async def _fetch_all(self, query: str, params: tuple[Any, ...]) -> builtins.list[sqlite3.Row]:
        await self._ensure_initialized()
        return await asyncio.to_thread(self._fetch_all_sync, query, params)

    def _fetch_all_sync(self, query: str, params: tuple[Any, ...]) -> builtins.list[sqlite3.Row]:
        with self._connect() as conn:
            return builtins.list(conn.execute(query, params).fetchall())


class SupabaseSessionStore:
    """Supabase Python SDK-backed session store."""

    def __init__(
        self,
        *,
        url: str | None = None,
        key: str | None = None,
        table_name: str = DEFAULT_SESSION_TABLE,
        client: Any | None = None,
        client_factory: Any | None = None,
    ) -> None:
        self.url = url
        self.key = key
        self.table_name = _validate_identifier(table_name, field_name="table_name")
        self._client = client
        self._client_factory = client_factory

    async def create(self, record: SessionRecord) -> SessionRecord:
        _validate_record(record)
        await self._execute(
            lambda client: client.table(self.table_name)
            .insert(_record_to_supabase(record))
            .execute()
        )
        return record

    async def get(self, tenant_id: str, session_id: str) -> SessionRecord | None:
        _require_scope(tenant_id=tenant_id, session_id=session_id)
        data = await self._execute(
            lambda client: client.table(self.table_name)
            .select("*")
            .eq("tenant_id", tenant_id)
            .eq("session_id", session_id)
            .limit(1)
            .execute()
        )
        rows = _response_rows(data)
        return _supabase_row_to_record(rows[0]) if rows else None

    async def update(
        self,
        tenant_id: str,
        session_id: str,
        **updates: Any,
    ) -> SessionRecord | None:
        current = await self.get(tenant_id, session_id)
        if current is None:
            return None
        _validate_update_fields(updates)
        updated = replace(current, updated_at=datetime.now(UTC), **updates)
        data = await self._execute(
            lambda client: client.table(self.table_name)
            .update(_record_to_supabase(updated))
            .eq("tenant_id", tenant_id)
            .eq("session_id", session_id)
            .select("*")
            .execute()
        )
        rows = _response_rows(data)
        return _supabase_row_to_record(rows[0]) if rows else updated

    async def delete(self, tenant_id: str, session_id: str) -> bool:
        _require_scope(tenant_id=tenant_id, session_id=session_id)
        data = await self._execute(
            lambda client: client.table(self.table_name)
            .delete()
            .eq("tenant_id", tenant_id)
            .eq("session_id", session_id)
            .execute()
        )
        return bool(_response_rows(data))

    async def list(
        self,
        tenant_id: str,
        filters: Mapping[str, Any] | None = None,
    ) -> list[SessionRecord]:
        if not tenant_id:
            msg = "tenant_id is required"
            raise ValueError(msg)
        data = await self._execute(
            lambda client: client.table(self.table_name)
            .select("*")
            .eq("tenant_id", tenant_id)
            .execute()
        )
        records = [_supabase_row_to_record(row) for row in _response_rows(data)]
        return [record for record in records if _matches_filters(record, filters)]

    async def expire_due(self, *, now: datetime | None = None) -> int:
        cutoff = now or datetime.now(UTC)
        data = await self._execute(
            lambda client: client.table(self.table_name)
            .delete()
            .lte("expires_at", _format_datetime(cutoff))
            .execute()
        )
        return len(_response_rows(data))

    async def close(self) -> None:
        client = self._client
        close = getattr(client, "close", None)
        if close is None:
            return
        result = close()
        if hasattr(result, "__await__"):
            await result

    async def _execute(self, operation: Any) -> Any:
        client = self._get_client()
        return await asyncio.to_thread(operation, client)

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if self._client_factory is not None:
            self._client = self._client_factory(self.url, self.key)
            return self._client
        if not self.url or not self.key:
            msg = (
                "Supabase session backend requires rag_session_state_supabase_url "
                "and rag_session_state_supabase_key"
            )
            raise SessionBackendConfigurationError(msg)
        try:
            supabase = importlib.import_module("supabase")
        except ImportError as exc:
            msg = "Supabase session backend requires the optional 'supabase' package"
            raise SessionBackendConfigurationError(msg) from exc
        self._client = supabase.create_client(self.url, self.key)
        return self._client


def create_session_store(
    config: RAGConfig | None = None,
    *,
    backend: str | None = None,
    persist_required: bool = True,
    client: Any | None = None,
    client_factory: Any | None = None,
) -> SessionStoreProtocol | None:
    """Create a configured persistent session store.

    Returns ``None`` only when persistence is not required and the selected
    backend is disabled/memory. Persistent requests fail closed instead of
    silently using process memory.
    """

    settings = config or get_settings()
    selected = (backend or settings.rag_session_state_backend).strip().lower()
    table_name = settings.rag_session_state_table_name

    if selected == "sqlite":
        if not settings.rag_session_state_sqlite_path:
            msg = "SQLite session backend requires rag_session_state_sqlite_path"
            raise SessionBackendConfigurationError(msg)
        return SQLiteSessionStore(settings.rag_session_state_sqlite_path, table_name=table_name)

    if selected == "supabase":
        return SupabaseSessionStore(
            url=settings.rag_session_state_supabase_url,
            key=settings.rag_session_state_supabase_key,
            table_name=table_name,
            client=client,
            client_factory=client_factory,
        )

    if selected in {"", "none", "disabled", "memory"}:
        if persist_required:
            msg = (
                "Persistent session storage is required, but no persistent "
                "rag_session_state_backend is configured"
            )
            raise SessionBackendConfigurationError(msg)
        return None

    msg = f"Unsupported session backend: {selected!r}"
    raise SessionBackendConfigurationError(msg)


def _validate_identifier(value: str, *, field_name: str) -> str:
    if not value or not value.replace("_", "").isalnum() or value[0].isdigit():
        msg = f"{field_name} must be a simple SQL identifier"
        raise ValueError(msg)
    return value


def _validate_record(record: SessionRecord) -> None:
    _require_scope(tenant_id=record.tenant_id, session_id=record.session_id)
    if not record.subject_id:
        msg = "subject_id is required"
        raise ValueError(msg)


def _validate_update_fields(updates: Mapping[str, Any]) -> None:
    allowed = {
        "subject_id",
        "state",
        "metadata",
        "last_trace_id",
        "expires_at",
        "created_at",
        "updated_at",
    }
    unknown = set(updates) - allowed
    if unknown:
        msg = f"Unsupported session update fields: {', '.join(sorted(unknown))}"
        raise ValueError(msg)


def _require_scope(*, tenant_id: str, session_id: str) -> None:
    if not tenant_id:
        msg = "tenant_id is required"
        raise ValueError(msg)
    if not session_id:
        msg = "session_id is required"
        raise ValueError(msg)


def _format_datetime(value: datetime | None) -> str | None:
    if value is None:
        return None
    normalized = value if value.tzinfo is not None else value.replace(tzinfo=UTC)
    return normalized.astimezone(UTC).isoformat()


def _parse_datetime(value: Any) -> datetime | None:
    if value in {None, ""}:
        return None
    if isinstance(value, datetime):
        return value if value.tzinfo is not None else value.replace(tzinfo=UTC)
    return datetime.fromisoformat(str(value).replace("Z", "+00:00"))


def _json_object(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return dict(value)
    if isinstance(value, str) and value:
        decoded = json.loads(value)
        if isinstance(decoded, dict):
            return decoded
    return {}


def _matches_filters(record: SessionRecord, filters: Mapping[str, Any] | None) -> bool:
    if not filters:
        return True
    return all(getattr(record, key, None) == value for key, value in filters.items())


def _record_to_sqlite_params(record: SessionRecord) -> tuple[Any, ...]:
    return (
        record.session_id,
        record.tenant_id,
        record.subject_id,
        json.dumps(record.state),
        record.last_trace_id,
        _format_datetime(record.expires_at),
        _format_datetime(record.created_at),
        _format_datetime(record.updated_at),
        json.dumps(record.metadata),
    )


def _sqlite_row_to_record(row: sqlite3.Row) -> SessionRecord:
    return SessionRecord(
        session_id=str(row["session_id"]),
        tenant_id=str(row["tenant_id"]),
        subject_id=str(row["subject_id"]),
        state=_json_object(row["state"]),
        last_trace_id=row["last_trace_id"],
        expires_at=_parse_datetime(row["expires_at"]),
        created_at=_parse_datetime(row["created_at"]) or datetime.now(UTC),
        updated_at=_parse_datetime(row["updated_at"]) or datetime.now(UTC),
        metadata=_json_object(row["metadata"]),
    )


def _record_to_supabase(record: SessionRecord) -> dict[str, Any]:
    return {
        "session_id": record.session_id,
        "tenant_id": record.tenant_id,
        "subject_id": record.subject_id,
        "state": dict(record.state),
        "last_trace_id": record.last_trace_id,
        "expires_at": _format_datetime(record.expires_at),
        "created_at": _format_datetime(record.created_at),
        "updated_at": _format_datetime(record.updated_at),
        "metadata": dict(record.metadata),
    }


def _supabase_row_to_record(row: Mapping[str, Any]) -> SessionRecord:
    return SessionRecord(
        session_id=str(row["session_id"]),
        tenant_id=str(row["tenant_id"]),
        subject_id=str(row["subject_id"]),
        state=_json_object(row.get("state")),
        last_trace_id=row.get("last_trace_id"),
        expires_at=_parse_datetime(row.get("expires_at")),
        created_at=_parse_datetime(row.get("created_at")) or datetime.now(UTC),
        updated_at=_parse_datetime(row.get("updated_at")) or datetime.now(UTC),
        metadata=_json_object(row.get("metadata")),
    )


def _response_rows(response: Any) -> list[Mapping[str, Any]]:
    data = getattr(response, "data", response)
    if isinstance(data, Mapping):
        nested = data.get("data")
        data = nested if nested is not None else data
    if isinstance(data, list):
        return [row for row in data if isinstance(row, Mapping)]
    if isinstance(data, Mapping):
        return [data]
    return []


__all__ = [
    "DEFAULT_SESSION_TABLE",
    "SessionBackendConfigurationError",
    "SessionRecord",
    "SessionStoreProtocol",
    "SQLiteSessionStore",
    "SupabaseSessionStore",
    "create_session_store",
]
