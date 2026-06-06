"""Optional Graphiti episodic memory adapter.

Graphiti memory stores user/session/agent episodes only. It is intentionally
separate from corpus graph adapters such as SQL, PuppyGraph, and Neo4j.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from triple_hybrid_rag.contracts import MemoryRecord, MemoryScope, MemoryStatus
from triple_hybrid_rag.memory import (
    ExternalMemoryStoreScaffold,
    MemoryProviderHealth,
    MemoryResolutionPolicy,
    MemoryStoreError,
    _coerce_memory,
    _datetime_value,
    _maybe_await,
    _memory_to_dict,
    _normalize_scopes,
    _record_visible,
    _require_scope,
    _require_tenant,
    _resolution_policy,
    _result_items,
)


class GraphitiMemoryStore(ExternalMemoryStoreScaffold):
    """Tenant-scoped Graphiti adapter for episodic memory records.

    The adapter is safe to import without Graphiti SDK packages. Tests and
    managed deployments may inject a client; HTTP mode is created lazily only
    when endpoint and API-key configuration are present.
    """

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

    async def health(self) -> MemoryProviderHealth:
        """Return redacted readiness while keeping Graphiti optional."""

        return await super().health()

    async def put_memory(self, memory: MemoryRecord) -> MemoryRecord:
        """Create one tenant-scoped episodic memory."""

        _require_tenant(memory.tenant_id)
        prepared = _mark_graphiti_memory(memory)
        client = self._client()
        method = getattr(client, "put_memory", None) or getattr(client, "add_episode", None)
        try:
            if method is not None:
                raw = await _maybe_await(method(prepared))
            else:
                raw = await self._request("POST", "/memories", json=_memory_to_dict(prepared))
        except Exception as exc:
            raise MemoryStoreError(f"graphiti put_memory failed: {self._safe_error(exc)}") from exc
        return _assert_graphiti_scope(_coerce_memory(raw, fallback=prepared), prepared.tenant_id)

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
        """Search Graphiti memories with local tenant and temporal safeguards."""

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
            raise MemoryStoreError(f"graphiti search_memory failed: {self._safe_error(exc)}") from exc
        return _filter_graphiti_records(
            [_coerce_memory(item) for item in _result_items(raw)],
            tenant_id=tenant_id,
            subject_id=subject_id,
            scopes=scopes,
            include_pending=include_pending,
            include_expired=include_expired,
            filters=filters,
        )[:top_k]

    async def export_memory(
        self,
        *,
        tenant_id: str,
        subject_id: str,
        include_deleted: bool = False,
        filters: Mapping[str, Any] | None = None,
    ) -> list[MemoryRecord]:
        """List Graphiti memories for one tenant subject."""

        _require_scope(tenant_id=tenant_id, subject_id=subject_id)
        client = self._client()
        method = getattr(client, "export_memory", None) or getattr(client, "list_memories", None)
        payload = {
            "tenant_id": tenant_id,
            "subject_id": subject_id,
            "include_deleted": include_deleted,
            "filters": dict(filters or {}),
        }
        try:
            if method is not None:
                raw = await _maybe_await(method(**payload))
            else:
                raw = await self._request("GET", "/memories", params=payload)
        except Exception as exc:
            raise MemoryStoreError(f"graphiti export_memory failed: {self._safe_error(exc)}") from exc
        records = _filter_graphiti_records(
            [_coerce_memory(item) for item in _result_items(raw)],
            tenant_id=tenant_id,
            subject_id=subject_id,
            scopes=None,
            include_pending=True,
            include_expired=include_deleted,
            filters=filters,
        )
        if include_deleted:
            return records
        return [record for record in records if record.status != MemoryStatus.DELETED]

    async def list_memory(
        self,
        *,
        tenant_id: str,
        subject_id: str,
        include_deleted: bool = False,
        filters: Mapping[str, Any] | None = None,
    ) -> list[MemoryRecord]:
        """Alias for Graphiti callers that use list terminology."""

        return await self.export_memory(
            tenant_id=tenant_id,
            subject_id=subject_id,
            include_deleted=include_deleted,
            filters=filters,
        )

    async def update_memory(
        self,
        *,
        tenant_id: str,
        subject_id: str,
        memory_id: str,
        updates: Mapping[str, Any],
    ) -> MemoryRecord | None:
        """Patch mutable fields on one Graphiti memory within a tenant subject."""

        _require_scope(tenant_id=tenant_id, subject_id=subject_id)
        if not memory_id.strip():
            raise MemoryStoreError("memory_id is required for Graphiti memory updates")
        safe_updates = _safe_update_fields(updates)
        if not safe_updates:
            existing = await self.export_memory(tenant_id=tenant_id, subject_id=subject_id)
            return next((record for record in existing if record.memory_id == memory_id), None)
        client = self._client()
        method = getattr(client, "update_memory", None) or getattr(client, "update_episode", None)
        payload = {
            "tenant_id": tenant_id,
            "subject_id": subject_id,
            "memory_id": memory_id,
            "updates": dict(safe_updates),
        }
        try:
            if method is not None:
                raw = await _maybe_await(method(**payload))
            else:
                raw = await self._request("PATCH", f"/memories/{memory_id}", json=payload)
        except Exception as exc:
            raise MemoryStoreError(f"graphiti update_memory failed: {self._safe_error(exc)}") from exc
        if raw is None:
            return None
        record = _assert_graphiti_scope(_coerce_memory(raw), tenant_id)
        if record.subject_id != subject_id or record.memory_id != memory_id:
            raise MemoryStoreError("graphiti update returned a memory outside the requested scope")
        return record


def _mark_graphiti_memory(memory: MemoryRecord) -> MemoryRecord:
    metadata = {
        **memory.metadata,
        "memory_provider": "graphiti",
        "graph_namespace": "graphiti_memory",
        "corpus_graph_backend": "none",
    }
    return MemoryRecord(
        memory_id=memory.memory_id,
        tenant_id=memory.tenant_id,
        text=memory.text,
        evidence_links=memory.evidence_links,
        created_at=memory.created_at,
        metadata=metadata,
        subject_id=memory.subject_id or "default-subject",
        scope=memory.scope,
        status=memory.status,
        fact_key=memory.fact_key,
        fact_value=memory.fact_value,
        session_id=memory.session_id,
        agent_id=memory.agent_id,
        source_trace_id=memory.source_trace_id,
        confidence=memory.confidence,
        updated_at=memory.updated_at,
        expires_at=memory.expires_at,
        deleted_at=memory.deleted_at,
        compression=memory.compression,
        contradiction=memory.contradiction,
        retention=memory.retention,
    )


def _filter_graphiti_records(
    records: Sequence[MemoryRecord],
    *,
    tenant_id: str,
    subject_id: str | None,
    scopes: Sequence[MemoryScope | str] | None,
    include_pending: bool,
    include_expired: bool,
    filters: Mapping[str, Any] | None,
) -> list[MemoryRecord]:
    normalized_scopes = _normalize_scopes(scopes)
    allow_pending = (
        include_pending or _resolution_policy(filters) == MemoryResolutionPolicy.INCLUDE_CONFLICTS
    )
    return [
        record
        for record in records
        if _record_visible(
            record,
            tenant_id=tenant_id,
            subject_id=subject_id,
            scopes=normalized_scopes,
            include_pending=allow_pending,
            include_expired=include_expired,
        )
        and _within_temporal_filters(record, filters)
    ]


def _within_temporal_filters(record: MemoryRecord, filters: Mapping[str, Any] | None) -> bool:
    filters = filters or {}
    created_after = _datetime_value(filters.get("created_after") or filters.get("since"))
    created_before = _datetime_value(filters.get("created_before") or filters.get("until"))
    updated_after = _datetime_value(filters.get("updated_after"))
    updated_before = _datetime_value(filters.get("updated_before"))
    as_of = _datetime_value(filters.get("as_of"))
    if created_after is not None and record.created_at < created_after:
        return False
    if created_before is not None and record.created_at > created_before:
        return False
    if updated_after is not None and record.updated_at < updated_after:
        return False
    if updated_before is not None and record.updated_at > updated_before:
        return False
    if as_of is not None:
        if record.created_at > as_of:
            return False
        if record.deleted_at is not None and record.deleted_at <= as_of:
            return False
        if record.expires_at is not None and record.expires_at <= as_of:
            return False
    return True


def _safe_update_fields(updates: Mapping[str, Any]) -> dict[str, Any]:
    allowed = {
        "text",
        "fact_key",
        "fact_value",
        "confidence",
        "metadata",
        "evidence_links",
        "status",
        "expires_at",
        "compression",
        "contradiction",
        "retention",
    }
    return {key: value for key, value in updates.items() if key in allowed}


def _assert_graphiti_scope(record: MemoryRecord, tenant_id: str) -> MemoryRecord:
    if record.tenant_id != tenant_id:
        raise MemoryStoreError("graphiti returned a memory outside the requested tenant")
    return record


__all__ = ["GraphitiMemoryStore"]
