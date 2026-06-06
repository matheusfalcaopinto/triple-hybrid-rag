"""Optional Mem0 user and agent memory adapter.

Mem0 stores user/session/agent memories only. It is intentionally separate
from corpus graph adapters and canonical corpus graph tables.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import datetime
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


class Mem0MemoryStore(ExternalMemoryStoreScaffold):
    """Tenant-scoped Mem0 adapter for user and agent memories.

    The adapter is safe to import without Mem0 SDK packages. Tests and managed
    deployments may inject a client; HTTP mode is created lazily only when
    endpoint and API-key configuration are present.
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
            provider_name="mem0",
            client=client,
            base_url=base_url,
            api_key=api_key,
            timeout=timeout,
        )

    async def health(self) -> MemoryProviderHealth:
        """Return redacted readiness while keeping Mem0 optional."""

        return await super().health()

    async def put_memory(self, memory: MemoryRecord) -> MemoryRecord:
        """Create one tenant-scoped user or agent memory."""

        _require_tenant(memory.tenant_id)
        prepared = _mark_mem0_memory(memory)
        client = self._client()
        put_memory = getattr(client, "put_memory", None)
        add_memory = getattr(client, "add_memory", None)
        add = getattr(client, "add", None)
        try:
            if put_memory is not None:
                raw = await _maybe_await(put_memory(prepared))
            elif add_memory is not None:
                raw = await _maybe_await(add_memory(prepared))
            elif add is not None:
                raw = await _maybe_await(add(**_mem0_add_payload(prepared)))
            else:
                raw = await self._request("POST", "/memories", json=_memory_to_dict(prepared))
        except Exception as exc:
            raise MemoryStoreError(f"mem0 put_memory failed: {self._safe_error(exc)}") from exc
        return _assert_mem0_scope(_coerce_mem0_memory(raw, fallback=prepared), prepared.tenant_id)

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
        """Search Mem0 memories with local tenant and status safeguards."""

        _require_tenant(tenant_id)
        if subject_id is not None and not subject_id.strip():
            raise MemoryStoreError("subject_id must be non-empty when provided")
        client = self._client()
        search_memory = getattr(client, "search_memory", None)
        search = getattr(client, "search", None)
        payload = {
            "query": query,
            "tenant_id": tenant_id,
            "subject_id": subject_id,
            "user_id": subject_id,
            "scopes": [scope.value for scope in _normalize_scopes(scopes)],
            "top_k": top_k,
            "limit": top_k,
            "include_pending": include_pending,
            "include_expired": include_expired,
            "filters": _mem0_filters(tenant_id=tenant_id, subject_id=subject_id, filters=filters),
        }
        try:
            if search_memory is not None:
                raw = await _maybe_await(search_memory(**payload))
            elif search is not None:
                raw = await _maybe_await(search(**_mem0_search_payload(payload)))
            else:
                raw = await self._request("POST", "/memories/search", json=payload)
        except Exception as exc:
            raise MemoryStoreError(f"mem0 search_memory failed: {self._safe_error(exc)}") from exc
        return _filter_mem0_records(
            [_coerce_mem0_memory(item) for item in _result_items(raw)],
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
        """List Mem0 memories for one tenant subject."""

        _require_scope(tenant_id=tenant_id, subject_id=subject_id)
        client = self._client()
        export_memory = getattr(client, "export_memory", None)
        list_memories = getattr(client, "list_memories", None)
        get_all = getattr(client, "get_all", None)
        payload = {
            "tenant_id": tenant_id,
            "subject_id": subject_id,
            "user_id": subject_id,
            "include_deleted": include_deleted,
            "filters": _mem0_filters(tenant_id=tenant_id, subject_id=subject_id, filters=filters),
        }
        try:
            if export_memory is not None:
                raw = await _maybe_await(export_memory(**payload))
            elif list_memories is not None:
                raw = await _maybe_await(list_memories(**payload))
            elif get_all is not None:
                raw = await _maybe_await(get_all(**_mem0_list_payload(payload)))
            else:
                raw = await self._request("GET", "/memories", params=payload)
        except Exception as exc:
            raise MemoryStoreError(f"mem0 export_memory failed: {self._safe_error(exc)}") from exc
        records = _filter_mem0_records(
            [_coerce_mem0_memory(item) for item in _result_items(raw)],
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
        """Alias for Mem0 callers that use list terminology."""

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
        """Patch mutable fields on one Mem0 memory within a tenant subject."""

        _require_scope(tenant_id=tenant_id, subject_id=subject_id)
        if not memory_id.strip():
            raise MemoryStoreError("memory_id is required for Mem0 memory updates")
        safe_updates = _safe_update_fields(updates)
        if not safe_updates:
            existing = await self.export_memory(tenant_id=tenant_id, subject_id=subject_id)
            return next((record for record in existing if record.memory_id == memory_id), None)
        client = self._client()
        update_memory = getattr(client, "update_memory", None)
        update = getattr(client, "update", None)
        payload = {
            "tenant_id": tenant_id,
            "subject_id": subject_id,
            "user_id": subject_id,
            "memory_id": memory_id,
            "updates": dict(safe_updates),
            "filters": _mem0_filters(tenant_id=tenant_id, subject_id=subject_id, filters=None),
        }
        try:
            if update_memory is not None:
                raw = await _maybe_await(update_memory(**payload))
            elif update is not None:
                raw = await _maybe_await(update(memory_id=memory_id, data=dict(safe_updates)))
            else:
                raw = await self._request("PATCH", f"/memories/{memory_id}", json=payload)
        except Exception as exc:
            raise MemoryStoreError(f"mem0 update_memory failed: {self._safe_error(exc)}") from exc
        if raw is None:
            return None
        record = _assert_mem0_scope(_coerce_mem0_memory(raw), tenant_id)
        if record.subject_id != subject_id or record.memory_id != memory_id:
            raise MemoryStoreError("mem0 update returned a memory outside the requested scope")
        return record

    async def delete_memory(
        self,
        *,
        tenant_id: str,
        subject_id: str,
        memory_ids: Sequence[str] | None = None,
        scopes: Sequence[MemoryScope | str] | None = None,
        before: datetime | None = None,
    ) -> int:
        """Delete Mem0 memories without leaking outside tenant and subject scope."""

        _require_scope(tenant_id=tenant_id, subject_id=subject_id)
        client = self._client()
        delete_memory = getattr(client, "delete_memory", None)
        delete = getattr(client, "delete", None)
        payload = {
            "tenant_id": tenant_id,
            "subject_id": subject_id,
            "memory_ids": list(memory_ids or ()),
            "scopes": [scope.value for scope in _normalize_scopes(scopes)],
            "before": before.isoformat() if before else None,
            "filters": _mem0_filters(tenant_id=tenant_id, subject_id=subject_id, filters=None),
        }
        try:
            if delete_memory is not None:
                raw = await _maybe_await(delete_memory(**payload))
                return _change_count(raw)
            if delete is not None:
                target_ids = list(memory_ids or ())
                if not target_ids:
                    target_ids = [
                        record.memory_id
                        for record in await self.export_memory(
                            tenant_id=tenant_id,
                            subject_id=subject_id,
                            include_deleted=False,
                        )
                        if not scopes or record.scope in _normalize_scopes(scopes)
                    ]
                deleted = 0
                for memory_id in target_ids:
                    await _maybe_await(delete(memory_id=memory_id))
                    deleted += 1
                return deleted
            raw = await self._request("DELETE", "/memories", json=payload)
        except Exception as exc:
            raise MemoryStoreError(f"mem0 delete_memory failed: {self._safe_error(exc)}") from exc
        return _change_count(raw)


def _mark_mem0_memory(memory: MemoryRecord) -> MemoryRecord:
    metadata = {
        **memory.metadata,
        "memory_provider": "mem0",
        "memory_namespace": "mem0_memory",
        "corpus_graph_backend": "none",
    }
    return replace(memory, metadata=metadata, subject_id=memory.subject_id or "default-subject")


def _filter_mem0_records(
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


def _coerce_mem0_memory(raw: Any, fallback: MemoryRecord | None = None) -> MemoryRecord:
    if isinstance(raw, Mapping):
        normalized = _normalize_mem0_raw(raw)
        return _coerce_memory(normalized, fallback=fallback)
    return _coerce_memory(raw, fallback=fallback)


def _change_count(raw: Any) -> int:
    if isinstance(raw, int):
        return raw
    if isinstance(raw, Mapping):
        for key in ("deleted", "expired", "changed", "count"):
            if key in raw:
                value = raw[key]
                return int(value) if isinstance(value, int | float | str) else 0
    return int(raw) if isinstance(raw, int | float | str) else 0


def _normalize_mem0_raw(raw: Mapping[str, Any]) -> Mapping[str, Any]:
    if "memory_id" in raw and "text" in raw:
        return raw
    metadata = dict(raw.get("metadata") or {})
    tenant_id = str(raw.get("tenant_id") or metadata.get("tenant_id") or "")
    subject_id = str(raw.get("subject_id") or raw.get("user_id") or metadata.get("subject_id") or "")
    return {
        "memory_id": str(raw.get("memory_id") or raw.get("id") or raw.get("uuid") or ""),
        "tenant_id": tenant_id,
        "subject_id": subject_id,
        "scope": str(raw.get("scope") or metadata.get("scope") or MemoryScope.USER.value),
        "status": str(raw.get("status") or metadata.get("status") or MemoryStatus.ACTIVE.value),
        "text": str(raw.get("text") or raw.get("memory") or raw.get("content") or ""),
        "fact_key": raw.get("fact_key") or metadata.get("fact_key"),
        "fact_value": raw.get("fact_value") or metadata.get("fact_value") or raw.get("memory"),
        "session_id": raw.get("session_id") or metadata.get("session_id"),
        "agent_id": raw.get("agent_id") or metadata.get("agent_id"),
        "source_trace_id": raw.get("source_trace_id") or metadata.get("source_trace_id"),
        "confidence": raw.get("confidence") or raw.get("score") or metadata.get("confidence") or 0.0,
        "evidence_links": raw.get("evidence_links") or metadata.get("evidence_links") or [],
        "metadata": metadata,
        "created_at": raw.get("created_at") or raw.get("created") or metadata.get("created_at"),
        "updated_at": raw.get("updated_at") or raw.get("updated") or metadata.get("updated_at"),
        "expires_at": raw.get("expires_at") or metadata.get("expires_at"),
        "deleted_at": raw.get("deleted_at") or metadata.get("deleted_at"),
        "compression": raw.get("compression") or metadata.get("compression") or {},
        "contradiction": raw.get("contradiction") or metadata.get("contradiction") or {},
        "retention": raw.get("retention") or metadata.get("retention") or {},
    }


def _mem0_filters(
    *,
    tenant_id: str,
    subject_id: str | None,
    filters: Mapping[str, Any] | None,
) -> dict[str, Any]:
    scoped_filters = dict(filters or {})
    scoped_filters["tenant_id"] = tenant_id
    if subject_id is not None:
        scoped_filters["subject_id"] = subject_id
    scoped_filters["corpus_graph_backend"] = "none"
    scoped_filters["memory_provider"] = "mem0"
    return scoped_filters


def _mem0_add_payload(memory: MemoryRecord) -> dict[str, Any]:
    metadata = {
        **memory.metadata,
        "memory_id": memory.memory_id,
        "tenant_id": memory.tenant_id,
        "subject_id": memory.subject_id,
        "scope": memory.scope.value,
        "status": memory.status.value,
        "fact_key": memory.fact_key,
        "fact_value": memory.fact_value,
        "session_id": memory.session_id,
        "source_trace_id": memory.source_trace_id,
        "created_at": memory.created_at.isoformat(),
        "updated_at": memory.updated_at.isoformat(),
    }
    payload = {
        "messages": memory.text,
        "user_id": memory.subject_id,
        "metadata": metadata,
    }
    if memory.agent_id:
        payload["agent_id"] = memory.agent_id
    return payload


def _mem0_search_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    search_payload = {
        "query": payload["query"],
        "user_id": payload.get("subject_id"),
        "limit": payload.get("top_k"),
        "filters": payload.get("filters") or {},
    }
    filters = payload.get("filters")
    if isinstance(filters, Mapping) and filters.get("agent_id"):
        search_payload["agent_id"] = filters["agent_id"]
    return search_payload


def _mem0_list_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    list_payload = {
        "user_id": payload.get("subject_id"),
        "filters": payload.get("filters") or {},
    }
    filters = payload.get("filters")
    if isinstance(filters, Mapping) and filters.get("agent_id"):
        list_payload["agent_id"] = filters["agent_id"]
    return list_payload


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


def _assert_mem0_scope(record: MemoryRecord, tenant_id: str) -> MemoryRecord:
    if record.tenant_id != tenant_id:
        raise MemoryStoreError("mem0 returned a memory outside the requested tenant")
    return record


__all__ = ["Mem0MemoryStore"]
