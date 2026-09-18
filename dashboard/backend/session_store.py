"""Session state persistence for the dashboard backend."""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any

DEFAULT_SESSION_TTL_SECONDS = 60 * 60 * 24

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SessionRecord:
    """Tenant-scoped dashboard session state."""

    session_id: str
    tenant_id: str
    subject_id: str
    state: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    last_trace_id: str | None = None
    expires_at: datetime | None = None
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    @property
    def is_expired(self) -> bool:
        """Return whether this session has reached its expiry instant."""

        return self.expires_at is not None and self.expires_at <= datetime.now(UTC)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the record for API responses."""

        return {
            "session_id": self.session_id,
            "tenant_id": self.tenant_id,
            "subject_id": self.subject_id,
            "state": self.state,
            "metadata": self.metadata,
            "last_trace_id": self.last_trace_id,
            "expires_at": self.expires_at.isoformat() if self.expires_at else None,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
        }


class SessionStore:
    """Async session store backed by PostgreSQL with in-memory fallback."""

    def __init__(
        self,
        pool: Any | None = None,
        *,
        allow_memory_fallback: bool | None = None,
        persistent_backend: Any | None = None,
        persistence_name: str | None = None,
    ) -> None:
        self.pool: Any | None = pool
        self.persistent_backend: Any | None = persistent_backend
        self.persistence_name = persistence_name or (
            "external" if persistent_backend is not None else "postgres"
        )
        self.allow_memory_fallback = (
            pool is None and persistent_backend is None
            if allow_memory_fallback is None
            else allow_memory_fallback
        )
        self._records: dict[str, SessionRecord] = {}
        self._lock: asyncio.Lock = asyncio.Lock()

    @property
    def uses_configured_backend(self) -> bool:
        """Return whether this store delegates to a configured non-Postgres backend."""

        return self.persistent_backend is not None

    @property
    def has_persistent_storage(self) -> bool:
        """Return whether writes are expected to survive process restart."""

        return self.pool is not None or self.persistent_backend is not None

    def _handle_db_failure(self, operation: str, exc: Exception) -> None:
        logger.warning("Session DB %s failed: %s", operation, exc)
        if not self.allow_memory_fallback:
            raise

    def _to_persistent_record(self, record: SessionRecord) -> Any:
        from triple_hybrid_rag import session_backends  # noqa: PLC0415

        return session_backends.SessionRecord(
            session_id=record.session_id,
            tenant_id=record.tenant_id,
            subject_id=record.subject_id,
            state=dict(record.state),
            last_trace_id=record.last_trace_id,
            expires_at=record.expires_at,
            created_at=record.created_at,
            updated_at=record.updated_at,
            metadata=dict(record.metadata),
        )

    @staticmethod
    def _from_persistent_record(record: Any) -> SessionRecord:
        return SessionRecord(
            session_id=str(record.session_id),
            tenant_id=str(record.tenant_id),
            subject_id=str(record.subject_id),
            state=dict(record.state),
            metadata=dict(record.metadata),
            last_trace_id=record.last_trace_id,
            expires_at=record.expires_at,
            created_at=record.created_at,
            updated_at=record.updated_at,
        )

    async def create(
        self,
        *,
        tenant_id: str,
        subject_id: str,
        state: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        session_id: str | None = None,
        ttl_seconds: int = DEFAULT_SESSION_TTL_SECONDS,
        last_trace_id: str | None = None,
    ) -> SessionRecord:
        """Create a new session record."""

        now = datetime.now(UTC)
        record = SessionRecord(
            session_id=session_id or uuid.uuid4().hex,
            tenant_id=tenant_id,
            subject_id=subject_id,
            state=dict(state or {}),
            metadata=dict(metadata or {}),
            last_trace_id=last_trace_id,
            expires_at=now + timedelta(seconds=ttl_seconds),
            created_at=now,
            updated_at=now,
        )
        if self.persistent_backend is not None:
            try:
                created = self._from_persistent_record(
                    await self.persistent_backend.create(self._to_persistent_record(record))
                )
                await self._cache_record(created)
                return created
            except Exception as exc:
                self._handle_db_failure("create", exc)
                record = _with_degraded_persistence(record)

        if self.pool is not None:
            try:
                created = await self._create_db(record)
                await self._cache_record(created)
                return created
            except Exception as exc:
                self._handle_db_failure("create", exc)
                record = _with_degraded_persistence(record)

        await self._cache_record(record)
        return record

    async def get(
        self,
        session_id: str,
        *,
        tenant_id: str | None = None,
        include_expired: bool = False,
    ) -> SessionRecord | None:
        """Read a session by id, optionally enforcing tenant ownership."""

        if self.persistent_backend is not None:
            if tenant_id is None:
                record = await self._get_memory(session_id, tenant_id=tenant_id)
            else:
                try:
                    backend_record = await self.persistent_backend.get(tenant_id, session_id)
                    record = (
                        self._from_persistent_record(backend_record)
                        if backend_record is not None
                        else None
                    )
                    if record is not None:
                        await self._cache_record(record)
                except Exception as exc:
                    self._handle_db_failure("read", exc)
                    record = await self._get_memory(session_id, tenant_id=tenant_id)
        elif self.pool is not None:
            try:
                record = await self._get_db(session_id=session_id, tenant_id=tenant_id)
                if record is not None:
                    await self._cache_record(record)
            except Exception as exc:
                self._handle_db_failure("read", exc)
                record = await self._get_memory(session_id, tenant_id=tenant_id)
        else:
            record = await self._get_memory(session_id, tenant_id=tenant_id)

        if record is None:
            return None
        if record.is_expired and not include_expired:
            await self.delete(record.session_id, tenant_id=record.tenant_id)
            return None
        return record

    async def update(
        self,
        session_id: str,
        *,
        tenant_id: str,
        state: dict[str, Any] | None = None,
        metadata: dict[str, Any] | None = None,
        subject_id: str | None = None,
        ttl_seconds: int | None = None,
        last_trace_id: str | None = None,
    ) -> SessionRecord | None:
        """Patch mutable session fields for the owning tenant."""

        if self.persistent_backend is not None:
            try:
                updates: dict[str, Any] = {}
                if state is not None:
                    current = await self.persistent_backend.get(tenant_id, session_id)
                    current_state = dict(getattr(current, "state", {}) or {}) if current else {}
                    current_state.update(state)
                    updates["state"] = current_state
                if metadata is not None:
                    current = await self.persistent_backend.get(tenant_id, session_id)
                    current_metadata = (
                        dict(getattr(current, "metadata", {}) or {}) if current else {}
                    )
                    current_metadata.update(metadata)
                    updates["metadata"] = current_metadata
                if subject_id is not None:
                    updates["subject_id"] = subject_id
                if last_trace_id is not None:
                    updates["last_trace_id"] = last_trace_id
                if ttl_seconds is not None:
                    updates["expires_at"] = datetime.now(UTC) + timedelta(seconds=ttl_seconds)
                backend_record = await self.persistent_backend.update(
                    tenant_id, session_id, **updates
                )
                updated = (
                    self._from_persistent_record(backend_record)
                    if backend_record is not None
                    else None
                )
                if updated is not None:
                    await self._cache_record(updated)
                return updated
            except Exception as exc:
                self._handle_db_failure("update", exc)

        if self.pool is not None:
            try:
                updated = await self._update_db(
                    session_id=session_id,
                    tenant_id=tenant_id,
                    state=state,
                    metadata=metadata,
                    subject_id=subject_id,
                    ttl_seconds=ttl_seconds,
                    last_trace_id=last_trace_id,
                )
                if updated is not None:
                    await self._cache_record(updated)
                return updated
            except Exception as exc:
                self._handle_db_failure("update", exc)

        async with self._lock:
            current = self._records.get(session_id)
            if current is None or current.tenant_id != tenant_id:
                return None
            now = datetime.now(UTC)
            next_state = dict(current.state)
            next_state.update(state or {})
            next_metadata = dict(current.metadata)
            next_metadata.update(metadata or {})
            updated = SessionRecord(
                session_id=current.session_id,
                tenant_id=current.tenant_id,
                subject_id=subject_id or current.subject_id,
                state=next_state,
                metadata=next_metadata,
                last_trace_id=last_trace_id if last_trace_id is not None else current.last_trace_id,
                expires_at=now + timedelta(seconds=ttl_seconds)
                if ttl_seconds is not None
                else current.expires_at,
                created_at=current.created_at,
                updated_at=now,
            )
            self._records[session_id] = updated
        return None if updated.is_expired else updated

    async def delete(self, session_id: str, *, tenant_id: str) -> bool:
        """Delete a session for the owning tenant."""

        if self.persistent_backend is not None:
            try:
                deleted = await self.persistent_backend.delete(tenant_id, session_id)
                if deleted:
                    async with self._lock:
                        self._records.pop(session_id, None)
                return bool(deleted)
            except Exception as exc:
                self._handle_db_failure("delete", exc)

        if self.pool is not None:
            try:
                deleted = await self._delete_db(session_id=session_id, tenant_id=tenant_id)
                if deleted:
                    async with self._lock:
                        self._records.pop(session_id, None)
                return deleted
            except Exception as exc:
                self._handle_db_failure("delete", exc)

        async with self._lock:
            record = self._records.get(session_id)
            if record is None or record.tenant_id != tenant_id:
                return False
            del self._records[session_id]
        return True

    async def expire(self, session_id: str, *, tenant_id: str) -> SessionRecord | None:
        """Mark a session as expired immediately."""

        if self.persistent_backend is not None:
            try:
                now = datetime.now(UTC)
                backend_record = await self.persistent_backend.update(
                    tenant_id, session_id, expires_at=now
                )
                expired = (
                    self._from_persistent_record(backend_record)
                    if backend_record is not None
                    else None
                )
                if expired is not None:
                    await self._cache_record(expired)
                return expired
            except Exception as exc:
                self._handle_db_failure("expire", exc)

        if self.pool is not None:
            try:
                expired = await self._expire_db(session_id=session_id, tenant_id=tenant_id)
                if expired is not None:
                    await self._cache_record(expired)
                return expired
            except Exception as exc:
                self._handle_db_failure("expire", exc)

        async with self._lock:
            current = self._records.get(session_id)
            if current is None or current.tenant_id != tenant_id:
                return None
            now = datetime.now(UTC)
            expired = SessionRecord(
                session_id=current.session_id,
                tenant_id=current.tenant_id,
                subject_id=current.subject_id,
                state=dict(current.state),
                metadata=dict(current.metadata),
                last_trace_id=current.last_trace_id,
                expires_at=now,
                created_at=current.created_at,
                updated_at=now,
            )
            self._records[session_id] = expired
        return expired

    async def expire_due(self, *, now: datetime | None = None) -> int:
        """Remove sessions whose expiry time has passed."""

        cutoff = now or datetime.now(UTC)
        if self.persistent_backend is not None:
            try:
                backend_expired = await self.persistent_backend.expire_due(now=cutoff)
            except Exception as exc:
                self._handle_db_failure("expiry sweep", exc)
            else:
                memory_expired = await self._expire_due_memory(cutoff)
                return int(backend_expired) + memory_expired

        if self.pool is not None:
            try:
                db_expired = await self._expire_due_db(cutoff)
            except Exception as exc:
                self._handle_db_failure("expiry sweep", exc)
            else:
                memory_expired = await self._expire_due_memory(cutoff)
                return db_expired + memory_expired

        return await self._expire_due_memory(cutoff)

    async def _cache_record(self, record: SessionRecord) -> None:
        async with self._lock:
            self._records[record.session_id] = record

    async def _get_memory(
        self, session_id: str, *, tenant_id: str | None = None
    ) -> SessionRecord | None:
        async with self._lock:
            record = self._records.get(session_id)
            if record is not None and tenant_id is not None and record.tenant_id != tenant_id:
                return None
            return record

    async def _expire_due_memory(self, cutoff: datetime) -> int:
        async with self._lock:
            expired_ids = [
                session_id
                for session_id, record in self._records.items()
                if record.expires_at is not None and record.expires_at <= cutoff
            ]
            for session_id in expired_ids:
                del self._records[session_id]
        return len(expired_ids)

    async def _create_db(self, record: SessionRecord) -> SessionRecord:
        pool = self._require_pool()
        query = """
            INSERT INTO rag_session_state (
                session_id, tenant_id, subject_id, state, last_trace_id,
                expires_at, created_at, updated_at, metadata
            )
            VALUES ($1, $2, $3, $4::JSONB, $5, $6, $7, $8, $9::JSONB)
            RETURNING session_id, tenant_id, subject_id, state, last_trace_id,
                expires_at, created_at, updated_at, metadata
        """
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", record.tenant_id)
                row = await conn.fetchrow(
                    query,
                    record.session_id,
                    record.tenant_id,
                    record.subject_id,
                    json.dumps(record.state),
                    record.last_trace_id,
                    record.expires_at,
                    record.created_at,
                    record.updated_at,
                    json.dumps(record.metadata),
                )
        return _record_from_row(row)

    async def _get_db(self, *, session_id: str, tenant_id: str | None) -> SessionRecord | None:
        pool = self._require_pool()
        filters = "session_id = $1"
        args: list[Any] = [session_id]
        if tenant_id is not None:
            filters += " AND tenant_id = $2"
            args.append(tenant_id)
        query = f"""
            SELECT session_id, tenant_id, subject_id, state, last_trace_id,
                expires_at, created_at, updated_at, metadata
            FROM rag_session_state
            WHERE {filters}
        """
        async with pool.acquire() as conn:
            if tenant_id is None:
                row = await conn.fetchrow(query, *args)
            else:
                async with conn.transaction():
                    await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                    row = await conn.fetchrow(query, *args)
        return _record_from_row(row) if row is not None else None

    async def _update_db(
        self,
        *,
        session_id: str,
        tenant_id: str,
        state: dict[str, Any] | None,
        metadata: dict[str, Any] | None,
        subject_id: str | None,
        ttl_seconds: int | None,
        last_trace_id: str | None,
    ) -> SessionRecord | None:
        pool = self._require_pool()
        now = datetime.now(UTC)
        expires_at = now + timedelta(seconds=ttl_seconds) if ttl_seconds is not None else None
        query = """
            UPDATE rag_session_state
            SET state = state || COALESCE($3::JSONB, '{}'::JSONB),
                metadata = metadata || COALESCE($4::JSONB, '{}'::JSONB),
                subject_id = COALESCE($5, subject_id),
                last_trace_id = COALESCE($6, last_trace_id),
                expires_at = COALESCE($7, expires_at),
                updated_at = $8
            WHERE session_id = $1 AND tenant_id = $2
            RETURNING session_id, tenant_id, subject_id, state, last_trace_id,
                expires_at, created_at, updated_at, metadata
        """
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                row = await conn.fetchrow(
                    query,
                    session_id,
                    tenant_id,
                    json.dumps(state) if state is not None else None,
                    json.dumps(metadata) if metadata is not None else None,
                    subject_id,
                    last_trace_id,
                    expires_at,
                    now,
                )
        return _record_from_row(row) if row is not None else None

    async def _delete_db(self, *, session_id: str, tenant_id: str) -> bool:
        pool = self._require_pool()
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                status = str(
                    await conn.execute(
                        "DELETE FROM rag_session_state WHERE session_id = $1 AND tenant_id = $2",
                        session_id,
                        tenant_id,
                    )
                )
        return status.endswith(" 1")

    async def _expire_db(self, *, session_id: str, tenant_id: str) -> SessionRecord | None:
        pool = self._require_pool()
        now = datetime.now(UTC)
        query = """
            UPDATE rag_session_state
            SET expires_at = $3, updated_at = $3
            WHERE session_id = $1 AND tenant_id = $2
            RETURNING session_id, tenant_id, subject_id, state, last_trace_id,
                expires_at, created_at, updated_at, metadata
        """
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                row = await conn.fetchrow(query, session_id, tenant_id, now)
        return _record_from_row(row) if row is not None else None

    async def _expire_due_db(self, cutoff: datetime) -> int:
        pool = self._require_pool()
        async with pool.acquire() as conn:
            status = await conn.execute(
                "DELETE FROM rag_session_state WHERE expires_at IS NOT NULL AND expires_at <= $1",
                cutoff,
            )
        return _parse_command_count(status)

    def _require_pool(self) -> Any:
        if self.pool is None:
            raise RuntimeError("Session store database pool is not configured")
        return self.pool


def _with_degraded_persistence(record: SessionRecord) -> SessionRecord:
    metadata = dict(record.metadata)
    metadata["persistence"] = "memory"
    metadata["persistence_degraded"] = True
    return SessionRecord(
        session_id=record.session_id,
        tenant_id=record.tenant_id,
        subject_id=record.subject_id,
        state=dict(record.state),
        metadata=metadata,
        last_trace_id=record.last_trace_id,
        expires_at=record.expires_at,
        created_at=record.created_at,
        updated_at=record.updated_at,
    )


def _record_from_row(row: Any) -> SessionRecord:
    return SessionRecord(
        session_id=str(row["session_id"]),
        tenant_id=str(row["tenant_id"]),
        subject_id=str(row["subject_id"]),
        state=_json_object(row["state"]),
        metadata=_json_object(row["metadata"]),
        last_trace_id=row["last_trace_id"],
        expires_at=row["expires_at"],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


def _json_object(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return dict(value)
    if isinstance(value, str):
        decoded = json.loads(value)
        if isinstance(decoded, dict):
            return decoded
    return {}


def _parse_command_count(status: str) -> int:
    try:
        return int(status.rsplit(" ", maxsplit=1)[-1])
    except (TypeError, ValueError):
        return 0
