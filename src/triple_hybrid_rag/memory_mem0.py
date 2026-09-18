"""Optional Mem0 user and agent memory adapter.

Mem0 stores user/session/agent memories only. It is intentionally separate
from corpus graph adapters and canonical corpus graph tables.
"""

from __future__ import annotations

import asyncio
import inspect
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime
from typing import Any, cast

from triple_hybrid_rag.contracts import MemoryRecord, MemoryScope, MemoryStatus
from triple_hybrid_rag.memory import (
    MemoryProviderHealth,
    MemoryResolutionPolicy,
    MemoryStoreError,
    _coerce_memory,
    _datetime_value,
    _maybe_await,
    _Mem0MemoryStoreBase,
    _memory_to_dict,
    _normalize_scopes,
    _record_visible,
    _require_scope,
    _require_tenant,
    _resolution_policy,
    _result_items,
)


class Mem0MemoryStore(_Mem0MemoryStoreBase):
    """Tenant-scoped Mem0 adapter for user and agent memories.

    The adapter is safe to import without Mem0 SDK packages. Tests and managed
    deployments may inject a client; HTTP mode is created lazily only when
    endpoint and API-key configuration are present.
    """

    def __init__(
        self,
        *,
        client: Any | None = None,
        client_factory: Callable[[], Any] | None = None,
        base_url: str = "",
        api_key: str = "",
        timeout: float = 10.0,
        use_sdk: bool = False,
        sdk_config: Mapping[str, Any] | None = None,
        allow_cloud_sdk: bool = False,
    ) -> None:
        self._owns_native_sdk = use_sdk and client is None and client_factory is None
        super().__init__(
            client=client,
            client_factory=client_factory,
            base_url=base_url,
            api_key=api_key,
            timeout=timeout,
            use_sdk=use_sdk,
            sdk_config=sdk_config,
            allow_cloud_sdk=allow_cloud_sdk,
        )

    async def health(self) -> MemoryProviderHealth:
        """Return redacted readiness while keeping Mem0 optional."""
        if self.use_sdk:
            conditions = {
                "Configured": bool(self.sdk_config),
                "Reachable": False,
                "Authenticated": False,
                "Ready": False,
            }
            try:
                client = self._client()
                await _invoke_sdk(
                    client.get_all,
                    filters={"user_id": "thr-readiness-probe", "tenant_id": "thr-readiness-probe"},
                    top_k=1,
                )
                conditions.update(Reachable=True, Authenticated=True)
                vector = await _invoke_sdk(
                    client.embedding_model.embed, "synthetic memory readiness", "search"
                )
                conditions["Ready"] = (
                    bool(vector)
                    and all(math.isfinite(float(value)) for value in vector)
                    and any(float(value) != 0.0 for value in vector)
                )
                message = (
                    ""
                    if conditions["Ready"]
                    else "mem0 embedding readiness returned an invalid vector"
                )
            except Exception as exc:
                message = f"mem0 readiness failed: {self._safe_error(exc)}"
            return MemoryProviderHealth(
                provider_name="mem0",
                ready=conditions["Ready"],
                status="ready" if conditions["Ready"] else "not_ready",
                conditions=conditions,
                message=message,
            )
        return cast(MemoryProviderHealth, await super().health())

    async def close(self) -> None:
        if not self._owns_native_sdk:
            await super().close()
            return
        client: Any = getattr(self, "client", None)
        if client is None:
            return
        resources = [
            getattr(getattr(client, "vector_store", None), "client", None),
            getattr(client, "db", None),
            getattr(getattr(client, "embedding_model", None), "client", None),
            getattr(getattr(client, "llm", None), "client", None),
        ]
        closed: set[int] = set()
        try:
            for resource in resources:
                close = getattr(resource, "close", None) or getattr(resource, "aclose", None)
                if close is not None and id(resource) not in closed:
                    await _invoke_sdk(close)
                    closed.add(id(resource))
        finally:
            self.client = None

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
                raw = await _invoke_sdk(add, **_mem0_add_payload(prepared))
                items = _result_items(raw)
                provider_id = (
                    str(items[0].get("id") or "")
                    if len(items) == 1 and isinstance(items[0], Mapping)
                    else ""
                )
                if not provider_id:
                    raise MemoryStoreError("mem0 SDK did not acknowledge the stored memory ID")
                raw = replace(
                    prepared, metadata={**prepared.metadata, "provider_memory_id": provider_id}
                )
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
            "include_pending": include_pending,
            "include_expired": include_expired,
            "filters": _mem0_filters(tenant_id=tenant_id, subject_id=subject_id, filters=filters),
        }
        try:
            if search_memory is not None:
                raw = await _maybe_await(
                    search_memory(
                        query=query,
                        tenant_id=tenant_id,
                        subject_id=subject_id,
                        scopes=payload["scopes"],
                        top_k=top_k,
                        include_pending=include_pending,
                        include_expired=include_expired,
                        filters=payload["filters"],
                    )
                )
            elif search is not None:
                raw = await _invoke_sdk(search, **_mem0_search_payload(payload))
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
                raw = await _maybe_await(
                    export_memory(
                        tenant_id=tenant_id,
                        subject_id=subject_id,
                        include_deleted=include_deleted,
                    )
                )
            elif list_memories is not None:
                raw = await _maybe_await(list_memories(**payload))
            elif get_all is not None:
                # The SDK defaults to only 20 records and has no public cursor.
                # Grow the bounded window until the response proves exhaustion;
                # never present a silently truncated export as complete.
                window = 100
                while True:
                    raw = await _invoke_sdk(
                        get_all, **_mem0_list_payload(dict(payload, top_k=window))
                    )
                    if len(_result_items(raw)) < window:
                        break
                    if window >= 1_000_000:
                        raise MemoryStoreError("mem0 export exceeds the bounded SDK window")
                    window *= 10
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
            include_deleted=include_deleted,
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
        existing_records = await self.export_memory(
            tenant_id=tenant_id,
            subject_id=subject_id,
            include_deleted=True,
            filters={"memory_id": memory_id},
        )
        existing = next(
            (record for record in existing_records if record.memory_id == memory_id), None
        )
        if existing is None or not safe_updates:
            return existing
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
                updated = replace(existing, **safe_updates, updated_at=datetime.utcnow())
                provider_id = str(existing.metadata.get("provider_memory_id") or existing.memory_id)
                # Preserve identity and provenance metadata across SDK updates.
                await _invoke_sdk(update, provider_id, **_mem0_update_payload(updated))
                records = await self.export_memory(
                    tenant_id=tenant_id,
                    subject_id=subject_id,
                    include_deleted=True,
                    filters={"memory_id": memory_id},
                )
                raw = next((record for record in records if record.memory_id == memory_id), None)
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
        candidates = await self.export_memory(
            tenant_id=tenant_id, subject_id=subject_id, include_deleted=False
        )
        requested = set(memory_ids or ())
        allowed_scopes = _normalize_scopes(scopes)
        candidates = [
            record
            for record in candidates
            if (not requested or record.memory_id in requested)
            and (not allowed_scopes or record.scope in allowed_scopes)
            and (before is None or _utc_time(record.created_at) < _utc_time(before))
        ]
        if not candidates:
            return 0
        client = self._client()
        delete_memory = getattr(client, "delete_memory", None)
        delete = getattr(client, "delete", None)
        payload = {
            "tenant_id": tenant_id,
            "subject_id": subject_id,
            "memory_ids": [record.memory_id for record in candidates],
            "scopes": [scope.value for scope in _normalize_scopes(scopes)],
            "before": before.isoformat() if before else None,
            "filters": _mem0_filters(tenant_id=tenant_id, subject_id=subject_id, filters=None),
        }
        try:
            if delete_memory is not None:
                raw = await _maybe_await(
                    delete_memory(
                        tenant_id=tenant_id,
                        subject_id=subject_id,
                        memory_ids=payload["memory_ids"],
                        scopes=payload["scopes"],
                        before=payload["before"],
                    )
                )
                return _change_count(raw)
            if delete is not None:
                deleted = 0
                for record in candidates:
                    provider_id = str(record.metadata.get("provider_memory_id") or record.memory_id)
                    await _invoke_sdk(delete, memory_id=provider_id)
                    deleted += 1
                return deleted
            raw = await self._request("DELETE", "/memories", json=payload)
        except Exception as exc:
            raise MemoryStoreError(f"mem0 delete_memory failed: {self._safe_error(exc)}") from exc
        return _change_count(raw)

    async def apply_retention(
        self, *, tenant_id: str, subject_id: str, now: datetime | None = None
    ) -> int:
        """Persist expiry as a tombstone so evidence remains exportable for audit."""
        _require_scope(tenant_id=tenant_id, subject_id=subject_id)
        client = self._client()
        apply_retention = getattr(client, "apply_retention", None)
        if apply_retention is not None:
            raw = await _invoke_sdk(
                apply_retention,
                tenant_id=tenant_id,
                subject_id=subject_id,
                now=(now or datetime.now(UTC)).isoformat(),
            )
            return _change_count(raw)
        cutoff = _utc_time(now or datetime.now(UTC))
        records = await self.export_memory(
            tenant_id=tenant_id, subject_id=subject_id, include_deleted=True
        )
        changed = 0
        for record in records:
            if record.expires_at is None or _utc_time(record.expires_at) > cutoff:
                continue
            if record.status in {MemoryStatus.DELETED, MemoryStatus.EXPIRED}:
                continue
            updated = await self.update_memory(
                tenant_id=tenant_id,
                subject_id=subject_id,
                memory_id=record.memory_id,
                updates={
                    "status": MemoryStatus.EXPIRED,
                    "retention": {**record.retention, "expired_at": cutoff.isoformat()},
                },
            )
            changed += int(updated is not None)
        return changed


def _mark_mem0_memory(memory: MemoryRecord) -> MemoryRecord:
    metadata = {
        **memory.metadata,
        "memory_provider": "mem0",
        "memory_namespace": "mem0_memory",
        "corpus_graph_backend": "none",
    }
    return replace(memory, metadata=metadata, subject_id=memory.subject_id or "default-subject")


async def _invoke_sdk(method: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    if inspect.iscoroutinefunction(method):
        return await method(*args, **kwargs)
    result = await asyncio.to_thread(method, *args, **kwargs)
    return await result if inspect.isawaitable(result) else result


def _filter_mem0_records(
    records: Sequence[MemoryRecord],
    *,
    tenant_id: str,
    subject_id: str | None,
    scopes: Sequence[MemoryScope | str] | None,
    include_pending: bool,
    include_expired: bool,
    filters: Mapping[str, Any] | None,
    include_deleted: bool = False,
) -> list[MemoryRecord]:
    normalized_scopes = _normalize_scopes(scopes)
    allow_pending = (
        include_pending or _resolution_policy(filters) == MemoryResolutionPolicy.INCLUDE_CONFLICTS
    )
    return [
        record
        for record in records
        if (
            _record_visible(
                record,
                tenant_id=tenant_id,
                subject_id=subject_id,
                scopes=normalized_scopes,
                include_pending=allow_pending,
                include_expired=include_expired,
            )
            or (
                include_deleted
                and record.status == MemoryStatus.DELETED
                and record.tenant_id == tenant_id
                and (subject_id is None or record.subject_id == subject_id)
                and (not normalized_scopes or record.scope in normalized_scopes)
            )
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
    if created_after is not None and _utc_time(record.created_at) < _utc_time(created_after):
        return False
    if created_before is not None and _utc_time(record.created_at) > _utc_time(created_before):
        return False
    if updated_after is not None and _utc_time(record.updated_at) < _utc_time(updated_after):
        return False
    if updated_before is not None and _utc_time(record.updated_at) > _utc_time(updated_before):
        return False
    if as_of is not None:
        if _utc_time(record.created_at) > _utc_time(as_of):
            return False
        if record.deleted_at is not None and _utc_time(record.deleted_at) <= _utc_time(as_of):
            return False
        if record.expires_at is not None and _utc_time(record.expires_at) <= _utc_time(as_of):
            return False
    return True


def _utc_time(value: datetime) -> datetime:
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def _coerce_mem0_memory(raw: Any, fallback: MemoryRecord | None = None) -> MemoryRecord:
    if isinstance(raw, Mapping) and fallback is not None:
        for item in _result_items(raw):
            try:
                return _coerce_mem0_memory(item, fallback=fallback)
            except MemoryStoreError:
                continue
        normalized = _normalize_mem0_raw(raw)
        if not normalized.get("memory_id") or not normalized.get("text"):
            return fallback
        return cast(MemoryRecord, _coerce_memory(normalized, fallback=fallback))
    if isinstance(raw, Mapping):
        normalized = _normalize_mem0_raw(raw)
        return cast(MemoryRecord, _coerce_memory(normalized, fallback=fallback))
    return cast(MemoryRecord, _coerce_memory(raw, fallback=fallback))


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
    subject_id = str(
        raw.get("subject_id") or metadata.get("subject_id") or raw.get("user_id") or ""
    )
    return {
        "memory_id": str(
            raw.get("memory_id")
            or metadata.get("memory_id")
            or raw.get("id")
            or raw.get("uuid")
            or ""
        ),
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
        "confidence": raw.get("confidence")
        or raw.get("score")
        or metadata.get("confidence")
        or 0.0,
        "evidence_links": raw.get("evidence_links") or metadata.get("evidence_links") or [],
        "created_at": metadata.get("thr_created_at")
        or raw.get("created_at")
        or raw.get("created")
        or metadata.get("created_at"),
        "updated_at": metadata.get("thr_updated_at")
        or raw.get("updated_at")
        or raw.get("updated")
        or metadata.get("updated_at"),
        "expires_at": raw.get("expires_at") or metadata.get("expires_at"),
        "deleted_at": raw.get("deleted_at") or metadata.get("deleted_at"),
        "compression": raw.get("compression") or metadata.get("compression") or {},
        "contradiction": raw.get("contradiction") or metadata.get("contradiction") or {},
        "retention": raw.get("retention") or metadata.get("retention") or {},
        "metadata": {
            **metadata,
            "provider_memory_id": str(
                raw.get("id") or raw.get("uuid") or raw.get("memory_id") or ""
            ),
        },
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
        scoped_filters["user_id"] = subject_id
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
        "thr_created_at": memory.created_at.isoformat(),
        "thr_updated_at": memory.updated_at.isoformat(),
        "deleted_at": memory.deleted_at.isoformat() if memory.deleted_at else None,
        "evidence_links": _memory_to_dict(memory)["evidence_links"],
        "confidence": memory.confidence,
        "expires_at": memory.expires_at.isoformat() if memory.expires_at else None,
        "compression": dict(memory.compression),
        "contradiction": dict(memory.contradiction),
        "retention": dict(memory.retention),
    }
    payload = {
        "messages": [{"role": "user", "content": memory.text}],
        "user_id": memory.subject_id,
        "metadata": metadata,
        "expiration_date": memory.expires_at,
        # This operation stores an already formed MemoryRecord. SDK inference
        # may split, merge or rewrite it and lose the public identity/evidence.
        "infer": False,
    }
    if memory.agent_id:
        payload["agent_id"] = memory.agent_id
    return payload


def _mem0_search_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    if not payload.get("subject_id"):
        raise MemoryStoreError("mem0 SDK search requires an explicit subject_id")
    search_payload = {
        "query": payload["query"],
        "top_k": payload.get("top_k"),
        "filters": payload.get("filters") or {},
        "show_expired": payload.get("include_expired", False),
    }
    return search_payload


def _mem0_list_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    list_payload = {
        "filters": payload.get("filters") or {},
        "top_k": payload.get("top_k", 20),
        "show_expired": payload.get("include_deleted", False),
    }
    return list_payload


def _mem0_update_payload(memory: MemoryRecord) -> dict[str, Any]:
    return {
        "text": memory.text,
        "expiration_date": memory.expires_at,
        "metadata": _mem0_add_payload(memory)["metadata"],
    }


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
