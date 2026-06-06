"""Temporal memory boundary separate from corpus graph stores.

This module owns user/session/agent facts, retrieval-trace reuse metadata,
compression metadata, contradiction state, and retention/deletion behavior. It
does not write to canonical corpus graph tables or graph adapters.
"""

from __future__ import annotations

import inspect
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from enum import Enum
from typing import Any

import asyncpg

from triple_hybrid_rag.contracts import MemoryRecord, MemoryScope, MemoryStatus


class MemoryStoreError(ValueError):
    """Raised when a memory store cannot satisfy a scoped request safely."""


class MemoryResolutionPolicy(str, Enum):
    """Conflict visibility policies for memory retrieval."""

    TRUSTED_ONLY = "trusted_only"
    INCLUDE_CONFLICTS = "include_conflicts"


@dataclass(frozen=True)
class MemoryProviderHealth:
    """Sanitized readiness summary for an external memory provider."""

    provider_name: str
    ready: bool
    status: str
    conditions: dict[str, bool]
    message: str = ""


class InMemoryTemporalMemoryStore:
    """Deterministic in-process memory adapter for contract tests."""

    def __init__(self) -> None:
        self.records: list[MemoryRecord] = []

    async def put_memory(self, memory: MemoryRecord) -> MemoryRecord:
        """Persist a record, marking contradictions as pending conflicts."""

        prepared = self._prepare_for_write(memory)
        self.records.append(prepared)
        return prepared

    async def search_memory(
        self,
        query: str,
        *,
        tenant_id: str,
        top_k: int,
        subject_id: str | None = None,
        scopes: Sequence[MemoryScope | str] | None = None,
        include_pending: bool = False,
        include_expired: bool = False,
        filters: Mapping[str, Any] | None = None,
    ) -> list[MemoryRecord]:
        """Return scoped memories, excluding conflicts unless policy allows them."""

        _require_tenant(tenant_id)
        normalized_scopes = _normalize_scopes(scopes)
        query_terms = _terms(query)
        resolution_policy = _resolution_policy(filters)
        allow_pending = (
            include_pending or resolution_policy == MemoryResolutionPolicy.INCLUDE_CONFLICTS
        )
        matches = []
        for record in self.records:
            if not _record_visible(
                record,
                tenant_id=tenant_id,
                subject_id=subject_id,
                scopes=normalized_scopes,
                include_pending=allow_pending,
                include_expired=include_expired,
            ):
                continue
            if query_terms and not _record_matches_query(record, query_terms):
                continue
            matches.append(record)
        return sorted(matches, key=_search_sort_key)[:top_k]

    async def export_memory(
        self,
        *,
        tenant_id: str,
        subject_id: str,
        include_deleted: bool = False,
    ) -> list[MemoryRecord]:
        """Export memories for one tenant subject."""

        _require_scope(tenant_id=tenant_id, subject_id=subject_id)
        matches = [
            record
            for record in self.records
            if record.tenant_id == tenant_id
            and record.subject_id == subject_id
            and (
                include_deleted or record.status not in {MemoryStatus.DELETED, MemoryStatus.EXPIRED}
            )
        ]
        return sorted(matches, key=lambda record: (record.created_at, record.memory_id))

    async def delete_memory(
        self,
        *,
        tenant_id: str,
        subject_id: str,
        memory_ids: Sequence[str] | None = None,
        scopes: Sequence[MemoryScope | str] | None = None,
        before: datetime | None = None,
    ) -> int:
        """Soft-delete memories for one tenant subject."""

        _require_scope(tenant_id=tenant_id, subject_id=subject_id)
        normalized_ids = set(memory_ids or ())
        normalized_scopes = _normalize_scopes(scopes)
        deleted_at = datetime.utcnow()
        changed = 0
        updated_records: list[MemoryRecord] = []
        for record in self.records:
            if _delete_matches(
                record,
                tenant_id=tenant_id,
                subject_id=subject_id,
                memory_ids=normalized_ids,
                scopes=normalized_scopes,
                before=before,
            ):
                updated_records.append(
                    replace(
                        record,
                        status=MemoryStatus.DELETED,
                        deleted_at=deleted_at,
                        updated_at=deleted_at,
                    )
                )
                changed += 1
            else:
                updated_records.append(record)
        self.records = updated_records
        return changed

    async def apply_retention(
        self,
        *,
        tenant_id: str,
        subject_id: str,
        now: datetime | None = None,
    ) -> int:
        """Mark expired memories for one tenant subject."""

        _require_scope(tenant_id=tenant_id, subject_id=subject_id)
        cutoff = now or datetime.utcnow()
        changed = 0
        updated_records: list[MemoryRecord] = []
        for record in self.records:
            if (
                record.tenant_id == tenant_id
                and record.subject_id == subject_id
                and record.expires_at is not None
                and record.expires_at <= cutoff
                and record.status not in {MemoryStatus.DELETED, MemoryStatus.EXPIRED}
            ):
                updated_records.append(
                    replace(
                        record, status=MemoryStatus.EXPIRED, deleted_at=cutoff, updated_at=cutoff
                    )
                )
                changed += 1
            else:
                updated_records.append(record)
        self.records = updated_records
        return changed

    async def close(self) -> None:
        """Release adapter resources."""

        return None

    def _prepare_for_write(self, memory: MemoryRecord) -> MemoryRecord:
        subject_id = memory.subject_id or str(
            memory.metadata.get("subject_id") or "default-subject"
        )
        candidate = replace(memory, subject_id=subject_id, updated_at=datetime.utcnow())
        conflicts = _conflicts_for(candidate, self.records)
        if not conflicts:
            return candidate
        conflict_metadata = {
            "conflicts_with": [record.memory_id for record in conflicts],
            "existing_values": [record.fact_value for record in conflicts],
            "candidate_value": candidate.fact_value,
            "resolution_required": True,
        }
        return replace(
            candidate,
            status=MemoryStatus.PENDING_CONFLICT,
            contradiction={**candidate.contradiction, **conflict_metadata},
        )


class PostgresMemoryStore:
    """PostgreSQL baseline using memory-only tables, not corpus graph tables."""

    def __init__(self, pool: asyncpg.Pool | Any) -> None:
        self.pool: asyncpg.Pool | Any = pool

    async def put_memory(self, memory: MemoryRecord) -> MemoryRecord:
        """Persist a memory record into rag_temporal_memory."""

        prepared = replace(memory, subject_id=memory.subject_id or "default-subject")
        async with self.pool.acquire() as connection:
            await connection.execute(
                """
                INSERT INTO rag_temporal_memory (
                    memory_id, tenant_id, subject_id, scope, status, text, fact_key, fact_value,
                    session_id, agent_id, source_trace_id, confidence, evidence_links,
                    compression, contradiction, retention, metadata, created_at, updated_at,
                    expires_at, deleted_at
                ) VALUES (
                    $1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13, $14, $15, $16,
                    $17, $18, $19, $20, $21
                )
                ON CONFLICT (memory_id) DO UPDATE SET
                    status = EXCLUDED.status,
                    text = EXCLUDED.text,
                    fact_value = EXCLUDED.fact_value,
                    confidence = EXCLUDED.confidence,
                    evidence_links = EXCLUDED.evidence_links,
                    compression = EXCLUDED.compression,
                    contradiction = EXCLUDED.contradiction,
                    retention = EXCLUDED.retention,
                    metadata = EXCLUDED.metadata,
                    updated_at = EXCLUDED.updated_at,
                    expires_at = EXCLUDED.expires_at,
                    deleted_at = EXCLUDED.deleted_at
                """,
                prepared.memory_id,
                prepared.tenant_id,
                prepared.subject_id,
                prepared.scope.value,
                prepared.status.value,
                prepared.text,
                prepared.fact_key,
                prepared.fact_value,
                prepared.session_id,
                prepared.agent_id,
                prepared.source_trace_id,
                prepared.confidence,
                _jsonish(prepared.evidence_links),
                prepared.compression,
                prepared.contradiction,
                prepared.retention,
                prepared.metadata,
                prepared.created_at,
                prepared.updated_at,
                prepared.expires_at,
                prepared.deleted_at,
            )
        return prepared

    async def search_memory(
        self,
        query: str,
        *,
        tenant_id: str,
        top_k: int,
        subject_id: str | None = None,
        scopes: Sequence[MemoryScope | str] | None = None,
        include_pending: bool = False,
        include_expired: bool = False,
        filters: Mapping[str, Any] | None = None,
    ) -> list[MemoryRecord]:
        """Search memory-only rows with tenant and optional subject filters."""

        _require_tenant(tenant_id)
        normalized_scopes = [scope.value for scope in _normalize_scopes(scopes)]
        allowed_statuses = _allowed_statuses(include_pending, include_expired, filters)
        pattern = f"%{query}%" if query else "%"
        async with self.pool.acquire() as connection:
            rows = await connection.fetch(
                """
                SELECT *
                FROM rag_temporal_memory
                WHERE tenant_id = $1
                  AND ($2::text IS NULL OR subject_id = $2)
                  AND ($3::text[] IS NULL OR scope = ANY($3::text[]))
                  AND status = ANY($4::text[])
                  AND text ILIKE $5
                ORDER BY confidence DESC, updated_at DESC, memory_id ASC
                LIMIT $6
                """,
                tenant_id,
                subject_id,
                normalized_scopes or None,
                [status.value for status in allowed_statuses],
                pattern,
                top_k,
            )
        return [_row_to_memory(row) for row in rows]

    async def export_memory(
        self,
        *,
        tenant_id: str,
        subject_id: str,
        include_deleted: bool = False,
    ) -> list[MemoryRecord]:
        """Export memory-only rows for one tenant subject."""

        _require_scope(tenant_id=tenant_id, subject_id=subject_id)
        statuses = (
            [status.value for status in MemoryStatus]
            if include_deleted
            else [
                MemoryStatus.ACTIVE.value,
                MemoryStatus.TRUSTED.value,
                MemoryStatus.PENDING_CONFLICT.value,
            ]
        )
        async with self.pool.acquire() as connection:
            rows = await connection.fetch(
                """
                SELECT *
                FROM rag_temporal_memory
                WHERE tenant_id = $1 AND subject_id = $2 AND status = ANY($3::text[])
                ORDER BY created_at ASC, memory_id ASC
                """,
                tenant_id,
                subject_id,
                statuses,
            )
        return [_row_to_memory(row) for row in rows]

    async def delete_memory(
        self,
        *,
        tenant_id: str,
        subject_id: str,
        memory_ids: Sequence[str] | None = None,
        scopes: Sequence[MemoryScope | str] | None = None,
        before: datetime | None = None,
    ) -> int:
        """Soft-delete memory-only rows for one tenant subject."""

        _require_scope(tenant_id=tenant_id, subject_id=subject_id)
        normalized_scopes = [scope.value for scope in _normalize_scopes(scopes)]
        async with self.pool.acquire() as connection:
            result = await connection.execute(
                """
                UPDATE rag_temporal_memory
                SET status = 'deleted', deleted_at = NOW(), updated_at = NOW()
                WHERE tenant_id = $1
                  AND subject_id = $2
                  AND ($3::text[] IS NULL OR memory_id = ANY($3::text[]))
                  AND ($4::text[] IS NULL OR scope = ANY($4::text[]))
                  AND ($5::timestamp IS NULL OR created_at < $5)
                  AND status <> 'deleted'
                """,
                tenant_id,
                subject_id,
                list(memory_ids or ()) or None,
                normalized_scopes or None,
                before,
            )
        return _rows_changed(result)

    async def apply_retention(
        self,
        *,
        tenant_id: str,
        subject_id: str,
        now: datetime | None = None,
    ) -> int:
        """Expire memory-only rows for one tenant subject."""

        _require_scope(tenant_id=tenant_id, subject_id=subject_id)
        async with self.pool.acquire() as connection:
            result = await connection.execute(
                """
                UPDATE rag_temporal_memory
                SET status = 'expired', deleted_at = $3, updated_at = $3
                WHERE tenant_id = $1
                  AND subject_id = $2
                  AND expires_at IS NOT NULL
                  AND expires_at <= $3
                  AND status NOT IN ('deleted', 'expired')
                """,
                tenant_id,
                subject_id,
                now or datetime.utcnow(),
            )
        return _rows_changed(result)

    async def close(self) -> None:
        """Postgres memory store does not own the shared pool."""

        return None


class ExternalMemoryStoreScaffold:
    """SDK-lazy memory backend with tenant/subject scoped client and HTTP seams."""

    def __init__(
        self,
        *,
        provider_name: str,
        client: Any | None = None,
        base_url: str = "",
        api_key: str = "",
        timeout: float = 10.0,
    ) -> None:
        self.provider_name = provider_name
        self.client = client
        self.base_url = base_url.rstrip("/") or os.getenv(
            f"{provider_name.upper()}_BASE_URL", ""
        ).rstrip("/")
        self.api_key = api_key or os.getenv(f"{provider_name.upper()}_API_KEY", "")
        self.timeout = timeout

    async def health(self) -> MemoryProviderHealth:
        """Validate config/auth/reachability without exposing raw secrets."""

        configured = bool(self.client or (self.base_url and self.api_key))
        conditions = {
            "Configured": configured,
            "Reachable": False,
            "Authenticated": False,
            "Ready": False,
        }
        if not configured:
            return MemoryProviderHealth(
                provider_name=self.provider_name,
                ready=False,
                status="not_ready",
                conditions=conditions,
                message=f"{self.provider_name} memory provider requires endpoint/auth config or an injected client",
            )
        try:
            client = self._client()
            health = getattr(client, "health", None) or getattr(client, "ready", None)
            if health is not None:
                raw = await _maybe_await(health())
            else:
                raw = await self._request("GET", "/health")
        except Exception as exc:
            return MemoryProviderHealth(
                provider_name=self.provider_name,
                ready=False,
                status="not_ready",
                conditions=conditions,
                message=f"{self.provider_name} readiness failed: {self._safe_error(exc)}",
            )
        ready = _health_ready(raw)
        conditions.update({"Reachable": True, "Authenticated": True, "Ready": ready})
        return MemoryProviderHealth(
            provider_name=self.provider_name,
            ready=ready,
            status="ready" if ready else "not_ready",
            conditions=conditions,
            message="" if ready else f"{self.provider_name} health response was not ready",
        )

    async def put_memory(self, memory: MemoryRecord) -> MemoryRecord:
        prepared = replace(memory, subject_id=memory.subject_id or "default-subject")
        client = self._client()
        method = getattr(client, "put_memory", None) or getattr(client, "add", None)
        try:
            if method is not None:
                raw = await _maybe_await(method(prepared))
            else:
                raw = await self._request("POST", "/memories", json=_memory_to_dict(prepared))
        except Exception as exc:
            raise MemoryStoreError(
                f"{self.provider_name} put_memory failed: {self._safe_error(exc)}"
            ) from exc
        return _coerce_memory(raw, fallback=prepared)

    async def search_memory(
        self,
        query: str,
        *,
        tenant_id: str,
        top_k: int,
        subject_id: str | None = None,
        scopes: Sequence[MemoryScope | str] | None = None,
        include_pending: bool = False,
        include_expired: bool = False,
        filters: Mapping[str, Any] | None = None,
    ) -> list[MemoryRecord]:
        _require_tenant(tenant_id)
        if subject_id is not None and not subject_id.strip():
            raise MemoryStoreError("subject_id must be non-empty when provided")
        client = self._client()
        method = getattr(client, "search_memory", None) or getattr(client, "search", None)
        payload = {
            "query": query,
            "tenant_id": tenant_id,
            "subject_id": subject_id,
            "scopes": [scope.value for scope in _normalize_scopes(scopes)],
            "top_k": top_k,
            "include_pending": include_pending,
            "include_expired": include_expired,
            "filters": dict(filters or {}),
        }
        try:
            if method is not None:
                raw = await _maybe_await(method(**payload))
            else:
                raw = await self._request("POST", "/memories/search", json=payload)
        except Exception as exc:
            raise MemoryStoreError(
                f"{self.provider_name} search_memory failed: {self._safe_error(exc)}"
            ) from exc
        records = [_coerce_memory(item) for item in _result_items(raw)]
        return [
            record
            for record in records
            if _record_visible(
                record,
                tenant_id=tenant_id,
                subject_id=subject_id,
                scopes=_normalize_scopes(scopes),
                include_pending=include_pending
                or _resolution_policy(filters) == MemoryResolutionPolicy.INCLUDE_CONFLICTS,
                include_expired=include_expired,
            )
        ][:top_k]

    async def export_memory(
        self,
        *,
        tenant_id: str,
        subject_id: str,
        include_deleted: bool = False,
    ) -> list[MemoryRecord]:
        _require_scope(tenant_id=tenant_id, subject_id=subject_id)
        client = self._client()
        method = getattr(client, "export_memory", None) or getattr(client, "export", None)
        payload = {
            "tenant_id": tenant_id,
            "subject_id": subject_id,
            "include_deleted": include_deleted,
        }
        try:
            if method is not None:
                raw = await _maybe_await(method(**payload))
            else:
                raw = await self._request("GET", "/memories", params=payload)
        except Exception as exc:
            raise MemoryStoreError(
                f"{self.provider_name} export_memory failed: {self._safe_error(exc)}"
            ) from exc
        records = [_coerce_memory(item) for item in _result_items(raw)]
        return [
            record
            for record in records
            if record.tenant_id == tenant_id
            and record.subject_id == subject_id
            and (
                include_deleted or record.status not in {MemoryStatus.DELETED, MemoryStatus.EXPIRED}
            )
        ]

    async def delete_memory(
        self,
        *,
        tenant_id: str,
        subject_id: str,
        memory_ids: Sequence[str] | None = None,
        scopes: Sequence[MemoryScope | str] | None = None,
        before: datetime | None = None,
    ) -> int:
        _require_scope(tenant_id=tenant_id, subject_id=subject_id)
        client = self._client()
        method = getattr(client, "delete_memory", None) or getattr(client, "delete", None)
        payload = {
            "tenant_id": tenant_id,
            "subject_id": subject_id,
            "memory_ids": list(memory_ids or ()),
            "scopes": [scope.value for scope in _normalize_scopes(scopes)],
            "before": before.isoformat() if before else None,
        }
        try:
            if method is not None:
                raw = await _maybe_await(method(**payload))
            else:
                raw = await self._request("DELETE", "/memories", json=payload)
        except Exception as exc:
            raise MemoryStoreError(
                f"{self.provider_name} delete_memory failed: {self._safe_error(exc)}"
            ) from exc
        return _change_count(raw)

    async def apply_retention(
        self,
        *,
        tenant_id: str,
        subject_id: str,
        now: datetime | None = None,
    ) -> int:
        _require_scope(tenant_id=tenant_id, subject_id=subject_id)
        client = self._client()
        method = getattr(client, "apply_retention", None)
        payload = {
            "tenant_id": tenant_id,
            "subject_id": subject_id,
            "now": (now or datetime.utcnow()).isoformat(),
        }
        try:
            if method is not None:
                raw = await _maybe_await(method(**payload))
            else:
                raw = await self._request("POST", "/memories/retention", json=payload)
        except Exception as exc:
            raise MemoryStoreError(
                f"{self.provider_name} apply_retention failed: {self._safe_error(exc)}"
            ) from exc
        return _change_count(raw)

    async def close(self) -> None:
        close = getattr(self.client, "close", None)
        if close is not None:
            await _maybe_await(close())
        aclose = getattr(self.client, "aclose", None)
        if aclose is not None:
            await _maybe_await(aclose())

    def _client(self) -> Any:
        if self.client is None and self.base_url and self.api_key:
            self.client = _HttpMemoryClient(
                base_url=self.base_url,
                api_key=self.api_key,
                timeout=self.timeout,
            )
        if self.client is None:
            raise MemoryStoreError(
                f"{self.provider_name} memory store requires an injected SDK client or endpoint/auth config"
            )
        return self.client

    async def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        client = self._client()
        request = getattr(client, "request", None)
        if request is None:
            raise MemoryStoreError(f"{self.provider_name} client does not expose request")
        return await _maybe_await(request(method, path, **kwargs))

    def _safe_error(self, exc: Exception) -> str:
        return _safe_error(exc, secrets=(self.api_key,))


class GraphitiMemoryStore(ExternalMemoryStoreScaffold):
    """Graphiti memory provider kept separate from corpus graph stores."""

    def __init__(
        self,
        *,
        client: Any | None = None,
        base_url: str = "",
        api_key: str = "",
        timeout: float = 10.0,
    ) -> None:
        super().__init__(
            provider_name="graphiti",
            client=client,
            base_url=base_url,
            api_key=api_key,
            timeout=timeout,
        )


class Mem0MemoryStore(ExternalMemoryStoreScaffold):
    """Mem0 memory provider kept separate from corpus graph stores."""

    def __init__(
        self,
        *,
        client: Any | None = None,
        base_url: str = "",
        api_key: str = "",
        timeout: float = 10.0,
    ) -> None:
        super().__init__(
            provider_name="mem0",
            client=client,
            base_url=base_url,
            api_key=api_key,
            timeout=timeout,
        )


class _HttpMemoryClient:
    def __init__(self, *, base_url: str, api_key: str, timeout: float) -> None:
        import httpx

        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            timeout=timeout,
            headers={"Accept": "application/json", "Authorization": f"Bearer {api_key}"},
            follow_redirects=False,
        )

    async def request(self, method: str, path: str, **kwargs: Any) -> Any:
        response = await self._client.request(method, path, **kwargs)
        response.raise_for_status()
        return response.json() if response.content else {}

    async def aclose(self) -> None:
        await self._client.aclose()


def _conflicts_for(candidate: MemoryRecord, records: Sequence[MemoryRecord]) -> list[MemoryRecord]:
    if not candidate.fact_key or candidate.fact_value is None:
        return []
    return [
        record
        for record in records
        if record.tenant_id == candidate.tenant_id
        and record.subject_id == candidate.subject_id
        and record.scope == candidate.scope
        and record.fact_key == candidate.fact_key
        and record.fact_value is not None
        and _normalize_fact_value(record.fact_value) != _normalize_fact_value(candidate.fact_value)
        and record.status in {MemoryStatus.ACTIVE, MemoryStatus.TRUSTED}
    ]


def _record_visible(
    record: MemoryRecord,
    *,
    tenant_id: str,
    subject_id: str | None,
    scopes: set[MemoryScope],
    include_pending: bool,
    include_expired: bool,
) -> bool:
    if record.tenant_id != tenant_id:
        return False
    if subject_id is not None and record.subject_id != subject_id:
        return False
    if scopes and record.scope not in scopes:
        return False
    if record.status == MemoryStatus.DELETED:
        return False
    if record.status == MemoryStatus.EXPIRED and not include_expired:
        return False
    if record.status == MemoryStatus.PENDING_CONFLICT and not include_pending:
        return False
    return True


def _delete_matches(
    record: MemoryRecord,
    *,
    tenant_id: str,
    subject_id: str,
    memory_ids: set[str],
    scopes: set[MemoryScope],
    before: datetime | None,
) -> bool:
    if record.tenant_id != tenant_id or record.subject_id != subject_id:
        return False
    if record.status == MemoryStatus.DELETED:
        return False
    if memory_ids and record.memory_id not in memory_ids:
        return False
    if scopes and record.scope not in scopes:
        return False
    return before is None or record.created_at < before


def _record_matches_query(record: MemoryRecord, query_terms: set[str]) -> bool:
    searchable = " ".join(
        part
        for part in (
            record.text,
            record.fact_key or "",
            record.fact_value or "",
            str(record.metadata.get("keywords", "")),
        )
        if part
    )
    return bool(query_terms & _terms(searchable))


def _terms(text: str) -> set[str]:
    return {term.strip(".,:;!?()[]{}\"'").lower() for term in text.split() if term.strip()}


def _search_sort_key(record: MemoryRecord) -> tuple[float, datetime, str]:
    return (-record.confidence, record.updated_at, record.memory_id)


def _normalize_scopes(scopes: Sequence[MemoryScope | str] | None) -> set[MemoryScope]:
    if not scopes:
        return set()
    return {
        scope if isinstance(scope, MemoryScope) else MemoryScope(str(scope)) for scope in scopes
    }


def _resolution_policy(filters: Mapping[str, Any] | None) -> MemoryResolutionPolicy:
    raw_policy = str(
        (filters or {}).get("resolution_policy") or MemoryResolutionPolicy.TRUSTED_ONLY
    )
    if raw_policy in {MemoryResolutionPolicy.INCLUDE_CONFLICTS.value, "allow_conflicts"}:
        return MemoryResolutionPolicy.INCLUDE_CONFLICTS
    return MemoryResolutionPolicy.TRUSTED_ONLY


def _allowed_statuses(
    include_pending: bool,
    include_expired: bool,
    filters: Mapping[str, Any] | None,
) -> list[MemoryStatus]:
    statuses = [MemoryStatus.ACTIVE, MemoryStatus.TRUSTED]
    if include_pending or _resolution_policy(filters) == MemoryResolutionPolicy.INCLUDE_CONFLICTS:
        statuses.append(MemoryStatus.PENDING_CONFLICT)
    if include_expired:
        statuses.append(MemoryStatus.EXPIRED)
    return statuses


def _require_tenant(tenant_id: str) -> None:
    if not tenant_id.strip():
        raise MemoryStoreError("tenant_id is required for memory store calls")


def _require_scope(*, tenant_id: str, subject_id: str) -> None:
    _require_tenant(tenant_id)
    if not subject_id.strip():
        raise MemoryStoreError("subject_id is required for memory export/delete/retention")


def _normalize_fact_value(value: str) -> str:
    return " ".join(value.lower().split())


def _row_to_memory(row: Mapping[str, Any]) -> MemoryRecord:
    data = dict(row)
    return MemoryRecord(
        memory_id=str(data["memory_id"]),
        tenant_id=str(data["tenant_id"]),
        text=str(data["text"]),
        evidence_links=list(data.get("evidence_links") or []),
        created_at=_datetime_value(data.get("created_at")) or datetime.utcnow(),
        metadata=dict(data.get("metadata") or {}),
        subject_id=str(data.get("subject_id") or ""),
        scope=MemoryScope(str(data.get("scope") or MemoryScope.USER.value)),
        status=MemoryStatus(str(data.get("status") or MemoryStatus.ACTIVE.value)),
        fact_key=data.get("fact_key"),
        fact_value=data.get("fact_value"),
        session_id=data.get("session_id"),
        agent_id=data.get("agent_id"),
        source_trace_id=data.get("source_trace_id"),
        confidence=float(data.get("confidence") or 0.0),
        updated_at=_datetime_value(data.get("updated_at")) or datetime.utcnow(),
        expires_at=_datetime_value(data.get("expires_at")),
        deleted_at=_datetime_value(data.get("deleted_at")),
        compression=dict(data.get("compression") or {}),
        contradiction=dict(data.get("contradiction") or {}),
        retention=dict(data.get("retention") or {}),
    )


def _coerce_memory(raw: Any, fallback: MemoryRecord | None = None) -> MemoryRecord:
    if isinstance(raw, MemoryRecord):
        return raw
    if raw is None and fallback is not None:
        return fallback
    if isinstance(raw, Mapping):
        return _row_to_memory(raw)
    if fallback is not None:
        return fallback
    raise MemoryStoreError(f"Cannot coerce memory result from {type(raw).__name__}")


def _jsonish(value: Any) -> Any:
    if isinstance(value, list):
        return [item.to_dict() if hasattr(item, "to_dict") else item for item in value]
    return value


def _memory_to_dict(memory: MemoryRecord) -> dict[str, Any]:
    return {
        "memory_id": memory.memory_id,
        "tenant_id": memory.tenant_id,
        "subject_id": memory.subject_id,
        "scope": memory.scope.value,
        "status": memory.status.value,
        "text": memory.text,
        "fact_key": memory.fact_key,
        "fact_value": memory.fact_value,
        "session_id": memory.session_id,
        "agent_id": memory.agent_id,
        "source_trace_id": memory.source_trace_id,
        "confidence": memory.confidence,
        "evidence_links": _jsonish(memory.evidence_links),
        "compression": memory.compression,
        "contradiction": memory.contradiction,
        "retention": memory.retention,
        "metadata": memory.metadata,
        "created_at": memory.created_at.isoformat(),
        "updated_at": memory.updated_at.isoformat(),
        "expires_at": memory.expires_at.isoformat() if memory.expires_at else None,
        "deleted_at": memory.deleted_at.isoformat() if memory.deleted_at else None,
    }


def _result_items(raw: Any) -> list[Any]:
    if raw is None:
        return []
    if isinstance(raw, list):
        return raw
    if isinstance(raw, Mapping):
        for key in ("memories", "results", "items", "data"):
            value = raw.get(key)
            if isinstance(value, list):
                return value
        if "memory_id" in raw:
            return [raw]
    raise MemoryStoreError(f"Cannot coerce memory result list from {type(raw).__name__}")


def _change_count(raw: Any) -> int:
    if isinstance(raw, int):
        return raw
    if isinstance(raw, Mapping):
        for key in ("deleted", "expired", "changed", "count"):
            if key in raw:
                value = raw[key]
                return int(value) if isinstance(value, int | float | str) else 0
    return int(raw) if isinstance(raw, int | float | str) else 0


def _health_ready(raw: Any) -> bool:
    if raw is True:
        return True
    if raw is None:
        return True
    if isinstance(raw, Mapping):
        if "ready" in raw:
            return bool(raw["ready"])
        if "status" in raw:
            return str(raw["status"]).lower() in {"ok", "ready", "healthy"}
    return False


def _datetime_value(value: Any) -> datetime | None:
    if value is None or isinstance(value, datetime):
        return value
    if isinstance(value, str):
        normalized = value.replace("Z", "+00:00")
        try:
            return datetime.fromisoformat(normalized)
        except ValueError:
            return None
    return None


def _safe_error(exc: Exception, *, secrets: Sequence[str] = ()) -> str:
    text = str(exc) or type(exc).__name__
    for secret in secrets:
        if secret:
            text = text.replace(secret, "<redacted>")
    for marker in ("api_key", "apikey", "authorization", "bearer", "password", "secret", "token"):
        text = text.replace(marker, "credential")
    if len(text) > 180:
        return f"{text[:177]}..."
    return text


def _rows_changed(result: str) -> int:
    try:
        return int(result.split()[-1])
    except (IndexError, ValueError):
        return 0


async def _maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


__all__ = [
    "ExternalMemoryStoreScaffold",
    "GraphitiMemoryStore",
    "InMemoryTemporalMemoryStore",
    "Mem0MemoryStore",
    "MemoryProviderHealth",
    "MemoryResolutionPolicy",
    "MemoryStoreError",
    "PostgresMemoryStore",
]
