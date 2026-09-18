"""Optional Graphiti episodic memory adapter.

Graphiti memory stores user/session/agent episodes only. It is intentionally
separate from corpus graph adapters such as SQL, PuppyGraph, and Neo4j.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from typing import Any, cast
from uuid import NAMESPACE_URL, uuid5

from triple_hybrid_rag.contracts import MemoryRecord, MemoryScope, MemoryStatus
from triple_hybrid_rag.memory import (
    MemoryProviderHealth,
    MemoryResolutionPolicy,
    MemoryStoreError,
    _change_count,
    _coerce_memory,
    _datetime_value,
    _GraphitiMemoryStoreBase,
    _maybe_await,
    _memory_to_dict,
    _normalize_scopes,
    _record_visible,
    _require_scope,
    _require_tenant,
    _resolution_policy,
    _result_items,
)


class GraphitiMemoryStore(_GraphitiMemoryStoreBase):
    """Tenant-scoped Graphiti adapter for episodic memory records.

    The adapter is safe to import without Graphiti SDK packages. Tests and
    managed deployments may inject a client; HTTP mode is created lazily only
    when endpoint and API-key configuration are present.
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

    async def health(self) -> Any:
        """Return redacted readiness while keeping Graphiti optional."""

        configured = bool(
            self.client
            or self.client_factory
            or (self.base_url and self.api_key)
            or (self.use_sdk and bool(self.sdk_config))
        )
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
                message="graphiti memory provider requires endpoint/auth config or an injected client",
            )
        try:
            client = self._client()
            if _looks_like_native_graphiti_client(client):
                await _graphiti_native_readiness(client)
                raw = True
            else:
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
                message=f"graphiti readiness failed: {self._safe_error(exc)}",
            )
        ready = raw is True or (isinstance(raw, Mapping) and bool(raw.get("ready")))
        conditions.update({"Reachable": True, "Authenticated": True, "Ready": ready})
        return MemoryProviderHealth(
            provider_name=self.provider_name,
            ready=ready,
            status="ready" if ready else "not_ready",
            conditions=conditions,
            message="" if ready else "graphiti health response was not ready",
        )

    async def put_memory(self, memory: MemoryRecord) -> MemoryRecord:
        """Create one tenant-scoped episodic memory."""

        _require_tenant(memory.tenant_id)
        prepared = _mark_graphiti_memory(memory)
        client = self._client()
        put_memory = getattr(client, "put_memory", None)
        add_episode = getattr(client, "add_episode", None)
        try:
            if put_memory is not None:
                raw = await _maybe_await(put_memory(prepared))
            elif add_episode is not None:
                if _looks_like_graphiti_core_client(client):
                    raw = await _graphiti_native_add_episode(client, prepared)
                else:
                    raw = await _maybe_await(add_episode(**_graphiti_add_episode_payload(prepared)))
            else:
                raw = await self._request("POST", "/memories", json=_memory_to_dict(prepared))
        except Exception as exc:
            raise MemoryStoreError(f"graphiti put_memory failed: {self._safe_error(exc)}") from exc
        if add_episode is not None and put_memory is None:
            if isinstance(raw, MemoryRecord):
                return _assert_graphiti_scope(
                    raw, prepared.tenant_id, subject_id=prepared.subject_id
                )
            return prepared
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
        search_memory = getattr(client, "search_memory", None)
        search = getattr(client, "search", None)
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
        native_search = False
        try:
            if search_memory is not None:
                raw = await _maybe_await(search_memory(**payload))
            elif search is not None:
                native_search = _looks_like_graphiti_core_client(client)
                native_raw = await _maybe_await(
                    search(
                        query,
                        group_ids=_graphiti_search_group_ids(client, tenant_id, subject_id),
                        num_results=top_k,
                    )
                )
                raw = await _graphiti_native_hydrate_search_results(
                    client, _result_items(native_raw), tenant_id=tenant_id, subject_id=subject_id
                )
            else:
                raw = await self._request("POST", "/memories/search", json=payload)
        except Exception as exc:
            raise MemoryStoreError(
                f"graphiti search_memory failed: {self._safe_error(exc)}"
            ) from exc
        records = _coerce_graphiti_search_results(
            _result_items(raw), tenant_id=tenant_id, subject_id=subject_id
        )
        if native_search and not records:
            records = await _graphiti_native_episode_text_search(
                client,
                query,
                tenant_id=tenant_id,
                subject_id=subject_id,
            )
        return _filter_graphiti_records(
            records,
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
                # ``export_memory`` is the canonical MemoryStoreProtocol
                # surface and does not accept provider-specific filters.
                # Richer Graphiti clients expose ``list_memories`` instead.
                method_payload = (
                    {
                        "tenant_id": tenant_id,
                        "subject_id": subject_id,
                        "include_deleted": include_deleted,
                    }
                    if getattr(client, "export_memory", None) is not None
                    else payload
                )
                raw = await _maybe_await(method(**method_payload))
            else:
                if _looks_like_native_graphiti_client(client):
                    raw = await _graphiti_native_export(client, tenant_id, subject_id)
                else:
                    raw = await self._request("GET", "/memories", params=payload)
        except Exception as exc:
            raise MemoryStoreError(
                f"graphiti export_memory failed: {self._safe_error(exc)}"
            ) from exc
        records = _filter_graphiti_records(
            [_coerce_memory(item) for item in _result_items(raw)],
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
                if _looks_like_native_graphiti_client(client):
                    raw = await _graphiti_native_update(
                        client, tenant_id, subject_id, memory_id, safe_updates
                    )
                else:
                    raw = await self._request("PATCH", f"/memories/{memory_id}", json=payload)
        except Exception as exc:
            raise MemoryStoreError(
                f"graphiti update_memory failed: {self._safe_error(exc)}"
            ) from exc
        if raw is None:
            return None
        record = _assert_graphiti_scope(_coerce_memory(raw), tenant_id)
        if record.subject_id != subject_id or record.memory_id != memory_id:
            raise MemoryStoreError("graphiti update returned a memory outside the requested scope")
        return record

    async def apply_retention(
        self,
        *,
        tenant_id: str,
        subject_id: str,
        now: datetime | None = None,
    ) -> int:
        """Mark expired native Graphiti memories with an auditable tombstone."""

        _require_scope(tenant_id=tenant_id, subject_id=subject_id)
        cutoff = now or datetime.utcnow()
        client = self._client()
        method = getattr(client, "apply_retention", None)
        payload = {"tenant_id": tenant_id, "subject_id": subject_id, "now": cutoff.isoformat()}
        try:
            if method is not None:
                raw = await _maybe_await(method(**payload))
                return cast(int, _change_count(raw))
            if _looks_like_native_graphiti_client(client):
                changed = 0
                records = await _graphiti_native_export(client, tenant_id, subject_id)
                for record in records:
                    if (
                        record.status not in {MemoryStatus.DELETED, MemoryStatus.EXPIRED}
                        and record.expires_at is not None
                        and record.expires_at <= cutoff
                    ):
                        retention = {
                            **record.retention,
                            "last_retention_action": "expired",
                            "retention_applied_at": cutoff.isoformat(),
                        }
                        await _graphiti_native_update(
                            client,
                            tenant_id,
                            subject_id,
                            record.memory_id,
                            {
                                "status": MemoryStatus.EXPIRED,
                                "deleted_at": cutoff,
                                "retention": retention,
                            },
                        )
                        changed += 1
                return changed
            raw = await self._request("POST", "/memories/retention", json=payload)
            return cast(int, _change_count(raw))
        except Exception as exc:
            raise MemoryStoreError(
                f"graphiti apply_retention failed: {self._safe_error(exc)}"
            ) from exc

    async def delete_memory(
        self,
        *,
        tenant_id: str,
        subject_id: str,
        memory_ids: Sequence[str] | None = None,
        scopes: Sequence[MemoryScope | str] | None = None,
        before: datetime | None = None,
    ) -> int:
        """Soft-delete Graphiti memory through supported adapter APIs only."""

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
                if _looks_like_native_graphiti_client(client):
                    return await _graphiti_native_delete(
                        client,
                        tenant_id,
                        subject_id,
                        memory_ids=memory_ids,
                        scopes=scopes,
                        before=before,
                    )
                raw = await self._request("DELETE", "/memories", json=payload)
        except Exception as exc:
            raise MemoryStoreError(
                f"graphiti delete_memory failed: {self._safe_error(exc)}"
            ) from exc
        return cast(int, _change_count(raw))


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


def _graphiti_group_id(tenant_id: str, subject_id: str | None = None) -> str:
    _require_tenant(tenant_id)
    if subject_id is not None and not subject_id.strip():
        raise MemoryStoreError("subject_id must be non-empty when provided")
    scope = subject_id or "__tenant__"
    digest = uuid5(
        NAMESPACE_URL,
        f"triple-hybrid-rag:graphiti-memory-group:{tenant_id}:{scope}",
    ).hex
    return f"thr_memory_v1_{digest}"


def _graphiti_legacy_group_id(tenant_id: str, subject_id: str | None = None) -> str:
    _require_tenant(tenant_id)
    if subject_id is not None and not subject_id.strip():
        raise MemoryStoreError("subject_id must be non-empty when provided")
    if subject_id is None:
        return f"thr-memory:v1:tenant:{tenant_id}"
    return f"thr-memory:v1:tenant:{tenant_id}:subject:{subject_id}"


def _graphiti_group_ids(tenant_id: str, subject_id: str | None = None) -> list[str]:
    current = _graphiti_group_id(tenant_id, subject_id)
    legacy = _graphiti_legacy_group_id(tenant_id, subject_id)
    return [current] if current == legacy else [current, legacy]


def _graphiti_episode_uuid(memory: MemoryRecord) -> str:
    return str(
        uuid5(
            NAMESPACE_URL,
            f"triple-hybrid-rag:graphiti-memory:{memory.tenant_id}:{memory.subject_id}:{memory.memory_id}",
        )
    )


def _graphiti_add_episode_payload(
    memory: MemoryRecord, *, include_uuid: bool = True
) -> dict[str, Any]:
    payload = {
        "name": _graphiti_episode_uuid(memory),
        "episode_body": _graphiti_episode_body(memory),
        "source": _graphiti_episode_type(),
        "source_description": (
            f"triple-hybrid-rag memory subject={memory.subject_id} scope={memory.scope.value}"
        ),
        "reference_time": memory.created_at,
        "group_id": _graphiti_group_id(memory.tenant_id, memory.subject_id),
    }
    if include_uuid:
        # graphiti-core 0.30.x treats a non-empty ``uuid`` as an existing
        # episode lookup, not as a requested id for creates. Keep the legacy
        # field for injected clients that already implement this repository's
        # compatibility contract; native graphiti-core creates omit it.
        payload["uuid"] = _graphiti_episode_uuid(memory)
    return payload


_GRAPHITI_NATIVE_GROUP_ID_RE = re.compile(r"^[A-Za-z0-9_-]+$")


async def _graphiti_native_add_episode(client: Any, memory: MemoryRecord) -> MemoryRecord:
    payload = _graphiti_add_episode_payload(memory, include_uuid=False)
    _validate_graphiti_core_add_episode_contract(client, payload)
    raw = await _maybe_await(client.add_episode(**payload))
    episode = getattr(raw, "episode", None)
    if episode is None:
        raise MemoryStoreError("graphiti native add_episode did not return an episode to verify")
    record = _coerce_graphiti_memory(
        episode, tenant_id=memory.tenant_id, subject_id=memory.subject_id
    )
    if record.memory_id != memory.memory_id:
        raise MemoryStoreError("graphiti native add_episode returned a different public memory id")
    return record


def _validate_graphiti_core_add_episode_contract(client: Any, payload: Mapping[str, Any]) -> None:
    group_id = str(payload.get("group_id") or "")
    if not _GRAPHITI_NATIVE_GROUP_ID_RE.fullmatch(group_id):
        raise MemoryStoreError(
            "graphiti native add_episode cannot preserve the configured tenant/subject group: "
            "graphiti-core 0.30.x validates group_id as ASCII letters, digits, '_' or '-'."
        )
    driver = getattr(client, "driver", None)
    provider = str(
        getattr(getattr(driver, "provider", None), "value", getattr(driver, "provider", ""))
    )
    if provider and "neo4j" not in provider.lower():
        raise MemoryStoreError(
            "graphiti native add_episode is enabled only for Neo4j drivers in this adapter; "
            "other graphiti-core drivers need an explicit isolation review."
        )


def _graphiti_episode_body(memory: MemoryRecord) -> str:
    payload = _memory_to_dict(memory)
    payload["graphiti_memory_envelope"] = "triple-hybrid-rag.memory.v1"
    payload["public_memory_id"] = memory.memory_id
    payload["provider_episode_uuid"] = _graphiti_episode_uuid(memory)
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)


def _graphiti_episode_type() -> Any:
    try:
        from graphiti_core.nodes import EpisodeType  # type: ignore[import-untyped]
    except ImportError:
        return "text"
    return EpisodeType.text


def _coerce_graphiti_memory(
    raw: Any,
    *,
    tenant_id: str,
    subject_id: str | None,
) -> MemoryRecord:
    if isinstance(raw, MemoryRecord | Mapping):
        record = _coerce_memory(raw)
        return _assert_graphiti_scope(record, tenant_id, subject_id=subject_id)

    envelope_record = _memory_record_from_graphiti_envelope(raw)
    if envelope_record is not None:
        return _assert_graphiti_scope(envelope_record, tenant_id, subject_id=subject_id)

    group_id = str(getattr(raw, "group_id", "") or "")
    expected_group_ids = set(_graphiti_group_ids(tenant_id, subject_id))
    if group_id not in expected_group_ids:
        raise MemoryStoreError("graphiti result did not prove requested tenant/subject ownership")
    memory_id = str(
        getattr(raw, "uuid", None)
        or getattr(raw, "id", None)
        or getattr(raw, "source_node_uuid", None)
        or ""
    )
    text = str(
        getattr(raw, "fact", None)
        or getattr(raw, "name", None)
        or getattr(raw, "summary", None)
        or getattr(raw, "content", None)
        or ""
    )
    if not memory_id or not text:
        raise MemoryStoreError(f"Cannot coerce graphiti result from {type(raw).__name__}")
    now = datetime.utcnow()
    metadata: dict[str, Any] = {
        "memory_provider": "graphiti",
        "graph_namespace": "graphiti_memory",
        "corpus_graph_backend": "none",
        "source_type": type(raw).__name__,
        "graphiti_group_id": group_id,
    }
    episodes = getattr(raw, "episodes", None)
    if episodes:
        metadata["graphiti_episode_refs"] = list(episodes)
    return MemoryRecord(
        memory_id=memory_id,
        tenant_id=tenant_id,
        subject_id=subject_id or "default-subject",
        scope=MemoryScope.USER,
        status=MemoryStatus.ACTIVE,
        text=text,
        fact_value=text,
        confidence=float(getattr(raw, "score", None) or 0.0),
        created_at=_datetime_value(getattr(raw, "created_at", None)) or now,
        updated_at=_datetime_value(getattr(raw, "updated_at", None)) or now,
        metadata=metadata,
    )


def _memory_record_from_graphiti_envelope(raw: Any) -> MemoryRecord | None:
    candidates: list[Any] = []
    for attr in ("content", "episode_body", "body"):
        value = getattr(raw, attr, None)
        if value:
            candidates.append(value)
    attributes = getattr(raw, "attributes", None)
    if isinstance(attributes, Mapping):
        for key in ("memory_record", "graphiti_memory_record", "episode_body"):
            value = attributes.get(key)
            if value:
                candidates.append(value)
    for candidate in candidates:
        payload = _parse_graphiti_episode_payload(candidate)
        if payload is None:
            continue
        if payload.get("graphiti_memory_envelope") != "triple-hybrid-rag.memory.v1":
            continue
        payload.pop("graphiti_memory_envelope", None)
        public_memory_id = payload.pop("public_memory_id", None)
        provider_episode_uuid = str(payload.pop("provider_episode_uuid", "") or "")
        if public_memory_id:
            payload["memory_id"] = public_memory_id
        metadata = dict(payload.get("metadata") or {})
        raw_uuid = str(getattr(raw, "uuid", "") or "")
        if raw_uuid:
            metadata["graphiti_episode_uuid"] = raw_uuid
        if provider_episode_uuid:
            metadata["graphiti_provider_episode_uuid"] = provider_episode_uuid
        payload["metadata"] = metadata
        return cast(MemoryRecord, _coerce_memory(payload))
    return None


def _parse_graphiti_episode_payload(raw: Any) -> dict[str, Any] | None:
    if isinstance(raw, Mapping):
        return dict(raw)
    if not isinstance(raw, str):
        return None
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return None
    return dict(parsed) if isinstance(parsed, Mapping) else None


def _coerce_graphiti_search_results(
    items: Sequence[Any], *, tenant_id: str, subject_id: str | None
) -> list[MemoryRecord]:
    records: list[MemoryRecord] = []
    for item in items:
        try:
            records.append(
                _coerce_graphiti_memory(item, tenant_id=tenant_id, subject_id=subject_id)
            )
        except MemoryStoreError as exc:
            message = str(exc)
            if "outside the requested" in message or "did not prove requested" in message:
                continue
            raise
    return records


async def _graphiti_native_hydrate_search_results(
    client: Any,
    items: Sequence[Any],
    *,
    tenant_id: str,
    subject_id: str | None,
) -> list[MemoryRecord]:
    """Resolve native Graphiti edge hits back to canonical memory envelopes."""

    node_cls: Any | None = None
    driver: Any | None = None
    records: list[MemoryRecord] = []
    seen_memory_ids: set[str] = set()
    for item in items:
        episode_refs = _graphiti_search_episode_refs(item)
        if episode_refs:
            if node_cls is None:
                node_cls = _graphiti_episode_node_class()
                driver = _graphiti_native_driver(client)
            for episode_uuid in episode_refs:
                episode = await _maybe_await(node_cls.get_by_uuid(driver, episode_uuid))
                if episode is None:
                    continue
                try:
                    record = _coerce_graphiti_memory(
                        episode, tenant_id=tenant_id, subject_id=subject_id
                    )
                except MemoryStoreError as exc:
                    message = str(exc)
                    if "outside the requested" in message or "did not prove requested" in message:
                        continue
                    raise
                if record.memory_id not in seen_memory_ids:
                    records.append(record)
                    seen_memory_ids.add(record.memory_id)
            continue
        # Injected test clients may return EpisodicNode-like objects directly.
        # Native edge hits without episode references are intentionally skipped
        # because they cannot prove the public memory envelope/provenance.
        if _memory_record_from_graphiti_envelope(item) is None:
            continue
        for record in _coerce_graphiti_search_results(
            [item], tenant_id=tenant_id, subject_id=subject_id
        ):
            if record.memory_id not in seen_memory_ids:
                records.append(record)
                seen_memory_ids.add(record.memory_id)
    return records


async def _graphiti_native_episode_text_search(
    client: Any,
    query: str,
    *,
    tenant_id: str,
    subject_id: str | None,
) -> list[MemoryRecord]:
    """Fallback to scoped episodic envelopes when Graphiti returns no hydratable edges."""

    if subject_id is None:
        return []
    records = await _graphiti_native_export(client, tenant_id, subject_id)
    terms = _graphiti_query_terms(query)
    if not terms:
        return records
    return [record for record in records if _graphiti_record_matches_terms(record, terms)]


def _graphiti_query_terms(query: str) -> set[str]:
    return {term for term in re.findall(r"\w+", query.lower()) if term}


def _graphiti_record_matches_terms(record: MemoryRecord, terms: set[str]) -> bool:
    searchable = " ".join(
        value
        for value in (
            record.text,
            record.fact_key or "",
            record.fact_value or "",
            json.dumps(record.metadata, sort_keys=True, default=str),
        )
        if value
    ).lower()
    return bool(terms.intersection(_graphiti_query_terms(searchable)))


def _graphiti_search_group_ids(client: Any, tenant_id: str, subject_id: str | None) -> list[str]:
    if _looks_like_graphiti_core_client(client):
        # graphiti-core validates search group_ids with the same ASCII-only
        # helper used by add_episode, so legacy ':' groups remain readable via
        # direct EpisodicNode export/update/delete but cannot be passed through
        # Graphiti.search.
        return [_graphiti_group_id(tenant_id, subject_id)]
    return _graphiti_group_ids(tenant_id, subject_id)


def _graphiti_search_episode_refs(item: Any) -> list[str]:
    if isinstance(item, Mapping):
        raw_refs = item.get("episodes") or item.get("episode_uuids") or []
    else:
        raw_refs = getattr(item, "episodes", None) or getattr(item, "episode_uuids", None) or []
    if isinstance(raw_refs, str):
        return [raw_refs]
    if isinstance(raw_refs, Sequence):
        return [str(ref) for ref in raw_refs if str(ref)]
    return []


def _graphiti_native_driver(client: Any) -> Any:
    driver = getattr(client, "driver", None)
    if driver is None:
        raise MemoryStoreError(
            "graphiti native SDK operation requires client.driver for scoped episode access"
        )
    return driver


async def _graphiti_native_readiness(client: Any) -> None:
    node_cls = _graphiti_episode_node_class()
    await _maybe_await(
        node_cls.get_by_group_ids(
            _graphiti_native_driver(client),
            [_graphiti_group_id("__health__", "__health__")],
            limit=1,
            uuid_cursor=None,
        )
    )


def _graphiti_episode_node_class() -> Any:
    try:
        from graphiti_core.nodes import EpisodicNode  # type: ignore[import-untyped]
    except ImportError as exc:
        raise MemoryStoreError(
            "graphiti native SDK operation requires graphiti_core.nodes.EpisodicNode"
        ) from exc
    return EpisodicNode


_GRAPHITI_EXPORT_PAGE_SIZE = 100


async def _graphiti_native_export(
    client: Any, tenant_id: str, subject_id: str
) -> list[MemoryRecord]:
    node_cls = _graphiti_episode_node_class()
    driver = _graphiti_native_driver(client)
    raw_items: list[Any] = []
    for group_id in _graphiti_group_ids(tenant_id, subject_id):
        cursor: str | None = None
        seen_cursors: set[str] = set()
        while True:
            raw = await _maybe_await(
                node_cls.get_by_group_ids(
                    driver,
                    [group_id],
                    limit=_GRAPHITI_EXPORT_PAGE_SIZE,
                    uuid_cursor=cursor,
                )
            )
            page = _result_items(raw)
            if not page:
                break
            raw_items.extend(page)
            if len(page) < _GRAPHITI_EXPORT_PAGE_SIZE:
                break
            next_cursor = getattr(page[-1], "uuid", None)
            if not isinstance(next_cursor, str) or next_cursor in seen_cursors:
                break
            seen_cursors.add(next_cursor)
            cursor = next_cursor
    return _coerce_graphiti_search_results(raw_items, tenant_id=tenant_id, subject_id=subject_id)


async def _graphiti_native_get_owned_episode(
    client: Any, tenant_id: str, subject_id: str, memory_id: str
) -> tuple[Any, MemoryRecord]:
    node_cls = _graphiti_episode_node_class()
    episode_uuid = _graphiti_episode_uuid(
        MemoryRecord(memory_id=memory_id, tenant_id=tenant_id, subject_id=subject_id, text="")
    )
    driver = _graphiti_native_driver(client)
    try:
        raw = await _maybe_await(node_cls.get_by_uuid(driver, episode_uuid))
    except Exception as exc:
        if type(exc).__name__ != "NodeNotFoundError":
            raise
        raw = None
    if raw is not None:
        record = _coerce_graphiti_memory(raw, tenant_id=tenant_id, subject_id=subject_id)
        if record.memory_id != memory_id:
            raise MemoryStoreError("graphiti episode public memory id mismatch")
        return raw, record
    for group_id in _graphiti_group_ids(tenant_id, subject_id):
        page = _result_items(
            await _maybe_await(
                node_cls.get_by_group_ids(
                    driver,
                    [group_id],
                    limit=_GRAPHITI_EXPORT_PAGE_SIZE,
                    uuid_cursor=None,
                )
            )
        )
        for item in page:
            try:
                record = _coerce_graphiti_memory(item, tenant_id=tenant_id, subject_id=subject_id)
            except MemoryStoreError as exc:
                message = str(exc)
                if "outside the requested" in message or "did not prove requested" in message:
                    continue
                raise
            if record.memory_id == memory_id:
                return item, record
    raise MemoryStoreError("graphiti memory episode was not found in requested scope")


async def _graphiti_native_update(
    client: Any,
    tenant_id: str,
    subject_id: str,
    memory_id: str,
    safe_updates: Mapping[str, Any],
) -> MemoryRecord:
    episode, existing = await _graphiti_native_get_owned_episode(
        client, tenant_id, subject_id, memory_id
    )
    updated = MemoryRecord(
        memory_id=existing.memory_id,
        tenant_id=existing.tenant_id,
        subject_id=existing.subject_id,
        scope=existing.scope,
        status=_memory_status_value(safe_updates.get("status", existing.status)),
        text=str(safe_updates.get("text", existing.text)),
        fact_key=cast(str | None, safe_updates.get("fact_key", existing.fact_key)),
        fact_value=cast(str | None, safe_updates.get("fact_value", existing.fact_value)),
        session_id=existing.session_id,
        agent_id=existing.agent_id,
        source_trace_id=existing.source_trace_id,
        confidence=float(safe_updates.get("confidence", existing.confidence)),
        evidence_links=cast(list[Any], safe_updates.get("evidence_links", existing.evidence_links)),
        metadata=cast(dict[str, Any], safe_updates.get("metadata", existing.metadata)),
        compression=cast(dict[str, Any], safe_updates.get("compression", existing.compression)),
        contradiction=cast(
            dict[str, Any], safe_updates.get("contradiction", existing.contradiction)
        ),
        retention=cast(dict[str, Any], safe_updates.get("retention", existing.retention)),
        created_at=existing.created_at,
        updated_at=datetime.utcnow(),
        expires_at=_datetime_value(safe_updates.get("expires_at"))
        if "expires_at" in safe_updates
        else existing.expires_at,
        deleted_at=_datetime_value(safe_updates.get("deleted_at"))
        if "deleted_at" in safe_updates
        else existing.deleted_at,
    )
    prepared = _mark_graphiti_memory(updated)
    episode.content = _graphiti_episode_body(prepared)
    episode.source_description = (
        f"triple-hybrid-rag memory subject={prepared.subject_id} scope={prepared.scope.value}"
    )
    episode.valid_at = prepared.created_at
    episode.name = _graphiti_episode_uuid(prepared)
    episode.group_id = _graphiti_group_id(prepared.tenant_id, prepared.subject_id)
    save = getattr(episode, "save", None)
    if save is None:
        raise MemoryStoreError("graphiti episodic node does not expose save for update")
    await _maybe_await(save(_graphiti_native_driver(client)))
    saved = _coerce_graphiti_memory(
        episode, tenant_id=prepared.tenant_id, subject_id=prepared.subject_id
    )
    if saved.memory_id != prepared.memory_id:
        raise MemoryStoreError("graphiti native update returned a different public memory id")
    return saved


async def _graphiti_native_delete(
    client: Any,
    tenant_id: str,
    subject_id: str,
    *,
    memory_ids: Sequence[str] | None,
    scopes: Sequence[MemoryScope | str] | None,
    before: datetime | None,
) -> int:
    if not memory_ids:
        candidates = await _graphiti_native_export(client, tenant_id, subject_id)
    else:
        candidates = []
        for memory_id in memory_ids:
            _episode, record = await _graphiti_native_get_owned_episode(
                client, tenant_id, subject_id, memory_id
            )
            candidates.append(record)
    filtered = _filter_graphiti_records(
        candidates,
        tenant_id=tenant_id,
        subject_id=subject_id,
        scopes=scopes,
        include_pending=True,
        include_expired=True,
        filters={"created_before": before.isoformat()} if before else None,
        include_deleted=False,
    )
    removed = 0
    remover = getattr(client, "remove_episode", None)
    node_cls = _graphiti_episode_node_class()
    driver = _graphiti_native_driver(client)
    for record in filtered:
        episode_uuid = str(
            record.metadata.get("graphiti_episode_uuid") or _graphiti_episode_uuid(record)
        )
        if remover is not None:
            await _maybe_await(remover(episode_uuid))
        else:
            try:
                episode = await _maybe_await(node_cls.get_by_uuid(driver, episode_uuid))
            except Exception as exc:
                if type(exc).__name__ != "NodeNotFoundError":
                    raise
                episode = None
            if episode is None:
                continue
            delete = getattr(episode, "delete", None)
            if delete is None:
                raise MemoryStoreError("graphiti episodic node does not expose delete")
            await _maybe_await(delete(driver))
        removed += 1
    return removed


def _filter_graphiti_records(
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


def _memory_status_value(value: Any) -> MemoryStatus:
    if isinstance(value, MemoryStatus):
        return value
    return MemoryStatus(str(value))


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
        "deleted_at",
        "compression",
        "contradiction",
        "retention",
    }
    return {key: value for key, value in updates.items() if key in allowed}


def _assert_graphiti_scope(
    record: MemoryRecord, tenant_id: str, *, subject_id: str | None = None
) -> MemoryRecord:
    if record.tenant_id != tenant_id:
        raise MemoryStoreError("graphiti returned a memory outside the requested tenant")
    if subject_id is not None and record.subject_id != subject_id:
        raise MemoryStoreError("graphiti returned a memory outside the requested subject")
    return record


def _looks_like_native_graphiti_client(client: Any) -> bool:
    return callable(getattr(client, "add_episode", None)) and callable(
        getattr(client, "search", None)
    )


def _looks_like_graphiti_core_client(client: Any) -> bool:
    return type(client).__module__.startswith("graphiti_core.")


__all__ = ["GraphitiMemoryStore"]
