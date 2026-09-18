"""Zep Cloud episodic memory adapter.

Provides a ZepAdapter that wraps the Zep Cloud Python SDK for storing,
searching, and deleting episodic memories (sessions/threads). The adapter
is disabled by default and uses optional dependency detection via
``importlib.util.find_spec("zep_cloud")``.

Requirements (optional):
    - zep-cloud (https://pypi.org/project/zep-cloud/)
"""

from __future__ import annotations

import hashlib
import importlib.util
import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from datetime import datetime
from typing import Any

import httpx

from triple_hybrid_rag.config import RAGConfig, get_settings
from triple_hybrid_rag.contracts import EvidenceLink, MemoryRecord, MemoryScope, MemoryStatus
from triple_hybrid_rag.memory import MemoryProviderHealth, MemoryStoreError

logger = logging.getLogger(__name__)

_ZEP_CLOUD_AVAILABLE: bool = importlib.util.find_spec("zep_cloud") is not None
_PROVIDER_NAMESPACE_VERSION = "thr-zep-v1"
_MAX_SEARCH_LIMIT = 50


class ZepAdapter:
    """Episodic memory adapter backed by Zep Cloud.

    Public ``session_id`` and ``user_id`` values remain part of the local API,
    but provider IDs are tenant/subject scoped so two tenants cannot share a
    Zep user or thread by choosing the same public IDs.

    Args:
        config: Optional RAG configuration. Defaults to ``get_settings()``.
        client: Optional externally owned SDK client for tests or lifecycle-managed callers.
        client_factory: Optional factory for an externally owned SDK client.
        tenant_id: Tenant namespace for all provider IDs. Defaults to config.default_tenant_id.
        subject_id: Default subject/user namespace for calls that do not pass user_id.
    """

    def __init__(
        self,
        config: RAGConfig | None = None,
        *,
        client: Any | None = None,
        client_factory: Callable[[], Any] | None = None,
        tenant_id: str | None = None,
        subject_id: str | None = None,
    ) -> None:
        self.config = config or get_settings()
        self.tenant_id = _validate_identifier(
            tenant_id or self.config.default_tenant_id,
            field_name="tenant_id",
        )
        self.subject_id = _validate_optional_identifier(subject_id, field_name="subject_id")
        self._client: Any = client
        self._client_factory = client_factory
        self._owned_httpx_client: httpx.AsyncClient | None = None
        self._owns_client = client is None and client_factory is None

    async def _ensure_client(self) -> Any:
        """Lazy-initialize the Zep Cloud async client."""
        if not self.config.rag_zep_enabled:
            raise RuntimeError(
                "Zep Cloud adapter is disabled via configuration (rag_zep_enabled=False)"
            )

        if self._client is not None:
            return self._client

        if self._client_factory is not None:
            self._client = self._client_factory()
            return self._client

        if not _ZEP_CLOUD_AVAILABLE:
            raise ImportError(
                "The zep_cloud package is not installed. Install it with: pip install zep-cloud"
            )

        if not self.config.rag_zep_api_key:
            raise ValueError("rag_zep_api_key is not configured")

        import zep_cloud  # type: ignore[import-untyped]

        self._owned_httpx_client = httpx.AsyncClient()
        self._client = zep_cloud.AsyncZep(
            api_key=self.config.rag_zep_api_key,
            base_url=self.config.rag_zep_api_url or None,
            httpx_client=self._owned_httpx_client,
        )
        return self._client

    async def store_episode(
        self,
        session_id: str,
        messages: list[dict[str, str]],
        *,
        user_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Store conversation messages as an episodic memory in Zep Cloud.

        Creates the tenant/subject-scoped Zep user and thread before appending
        messages. Existing-user/thread conflicts are tolerated only when the
        SDK reports HTTP 409; other create failures stop before append.
        """
        public_session_id = _validate_identifier(session_id, field_name="session_id")
        validated_messages = _validate_messages(messages)
        public_subject_id = self._effective_subject_id(user_id)
        provider_user_id = self.provider_user_id(public_subject_id)
        provider_thread_id = self.provider_thread_id(public_session_id, public_subject_id)
        client = await self._ensure_client()

        scoped_metadata = self._metadata(
            public_subject_id=public_subject_id,
            public_session_id=public_session_id,
            provider_user_id=provider_user_id,
            provider_thread_id=provider_thread_id,
            extra_metadata=metadata,
        )

        await self._create_user_if_needed(client, provider_user_id, scoped_metadata)
        await self._create_thread_if_needed(client, provider_thread_id, provider_user_id)

        zep_messages = [_zep_message(msg, metadata=scoped_metadata) for msg in validated_messages]

        await client.thread.add_messages(
            thread_id=provider_thread_id,
            messages=zep_messages,
        )
        return {
            "session_id": public_session_id,
            "user_id": public_subject_id,
            "provider_thread_id": provider_thread_id,
            "provider_user_id": provider_user_id,
            "messages_count": len(messages),
        }

    async def search_episodes(
        self,
        query: str,
        limit: int = 10,
        *,
        user_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Search tenant/subject-scoped episodic memories.

        Uses the Zep v3 graph search endpoint with ``scope="episodes"`` and a
        provider ``user_id``. Returned episodes are accepted only when their
        provider thread and metadata match this adapter's tenant and subject.
        """
        clean_query = _validate_query(query)
        clean_limit = _validate_limit(limit)
        public_subject_id = self._effective_subject_id(user_id)
        provider_user_id = self.provider_user_id(public_subject_id)
        client = await self._ensure_client()

        response = await client.graph.search(
            query=clean_query,
            user_id=provider_user_id,
            scope="episodes",
            limit=clean_limit,
        )

        results: list[dict[str, Any]] = []
        for episode in _iter_response_items(response, "episodes"):
            mapped = self._map_episode(episode, public_subject_id=public_subject_id)
            if mapped is not None:
                results.append(mapped)
        return results

    async def delete_session(self, session_id: str, *, user_id: str | None = None) -> None:
        """Delete only the tenant/subject-scoped provider thread for a public session.

        Legacy raw Zep thread IDs are intentionally not searched for or deleted;
        migration of old provider data needs a verified migration path.
        """
        public_session_id = _validate_identifier(session_id, field_name="session_id")
        public_subject_id = self._effective_subject_id(user_id)
        provider_thread_id = self.provider_thread_id(public_session_id, public_subject_id)
        client = await self._ensure_client()
        await client.thread.delete(thread_id=provider_thread_id)

    async def close(self) -> None:
        """Close only resources owned by this adapter."""
        if self._owned_httpx_client is not None:
            await self._owned_httpx_client.aclose()
            self._owned_httpx_client = None
        if self._owns_client:
            self._client = None

    def provider_user_id(self, public_subject_id: str | None = None) -> str:
        subject = self._effective_subject_id(public_subject_id)
        return _provider_id("user", self.tenant_id, subject)

    def provider_thread_id(
        self, public_session_id: str, public_subject_id: str | None = None
    ) -> str:
        session = _validate_identifier(public_session_id, field_name="session_id")
        subject = self._effective_subject_id(public_subject_id)
        return _provider_id("thread", self.tenant_id, subject, session)

    def _effective_subject_id(self, public_subject_id: str | None) -> str:
        subject = _validate_optional_identifier(public_subject_id, field_name="user_id")
        if subject is None:
            subject = self.subject_id
        if subject is None:
            raise ValueError(
                "ZepAdapter requires user_id or constructor subject_id for scoped memory"
            )
        return subject

    def _metadata(
        self,
        *,
        public_subject_id: str,
        public_session_id: str,
        provider_user_id: str,
        provider_thread_id: str,
        extra_metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        metadata = dict(extra_metadata or {})
        metadata.update(
            {
                "provider_namespace_version": _PROVIDER_NAMESPACE_VERSION,
                "tenant_id": self.tenant_id,
                "subject_id": public_subject_id,
                "user_id": public_subject_id,
                "session_id": public_session_id,
                "provider_user_id": provider_user_id,
                "provider_thread_id": provider_thread_id,
            }
        )
        return metadata

    async def _create_user_if_needed(
        self,
        client: Any,
        provider_user_id: str,
        metadata: Mapping[str, Any],
    ) -> None:
        try:
            await client.user.add(user_id=provider_user_id, metadata=dict(metadata))
        except Exception as exc:
            if _is_conflict(exc):
                logger.debug("Zep user %s already exists", provider_user_id)
                return
            raise

    async def _create_thread_if_needed(
        self,
        client: Any,
        provider_thread_id: str,
        provider_user_id: str,
    ) -> None:
        try:
            await client.thread.create(thread_id=provider_thread_id, user_id=provider_user_id)
        except Exception as exc:
            if _is_conflict(exc):
                logger.debug("Zep thread %s already exists", provider_thread_id)
                return
            raise

    def _map_episode(
        self,
        episode: Any,
        *,
        public_subject_id: str,
    ) -> dict[str, Any] | None:
        metadata = _get_value(episode, "metadata") or {}
        if not isinstance(metadata, Mapping):
            return None
        if metadata.get("provider_namespace_version") != _PROVIDER_NAMESPACE_VERSION:
            return None
        if metadata.get("tenant_id") != self.tenant_id:
            return None
        if metadata.get("subject_id") != public_subject_id:
            return None

        public_session_id = metadata.get("session_id")
        if not isinstance(public_session_id, str) or not public_session_id.strip():
            return None

        expected_thread_id = self.provider_thread_id(public_session_id, public_subject_id)
        episode_thread_id = _get_value(episode, "thread_id")
        provider_thread_id = metadata.get("provider_thread_id")
        if episode_thread_id != expected_thread_id or provider_thread_id != expected_thread_id:
            return None

        content = _get_value(episode, "content") or _get_value(episode, "fact") or ""
        score = _get_value(episode, "score")
        if score is None:
            score = _get_value(episode, "relevance")
        episode_uuid = _get_value(episode, "uuid") or _get_value(episode, "uuid_")
        mapped_metadata = dict(metadata)
        if episode_uuid:
            mapped_metadata["zep_episode_uuid"] = str(episode_uuid)
        return {
            "session_id": public_session_id,
            "user_id": public_subject_id,
            "content": str(content),
            "score": float(score or 0.0),
            "provider_thread_id": expected_thread_id,
            "metadata": mapped_metadata,
        }


class ZepMemoryStore:
    """MemoryStoreProtocol adapter backed by tenant/subject-scoped Zep threads."""

    provider_name = "zep"

    def __init__(
        self,
        *,
        config: RAGConfig | None = None,
        client: Any | None = None,
        client_factory: Callable[[], Any] | None = None,
        tenant_id: str | None = None,
        subject_id: str | None = None,
    ) -> None:
        self.config = config or get_settings()
        self.client = client
        self.client_factory = client_factory
        self.tenant_id = _validate_optional_identifier(tenant_id, field_name="tenant_id")
        self.subject_id = _validate_optional_identifier(subject_id, field_name="subject_id")
        self._adapters: dict[tuple[str, str], ZepAdapter] = {}

    async def health(self) -> MemoryProviderHealth:
        configured = bool(self.client or self.client_factory or self.config.rag_zep_api_key)
        return MemoryProviderHealth(
            provider_name=self.provider_name,
            ready=configured and self.config.rag_zep_enabled,
            status="ready" if configured and self.config.rag_zep_enabled else "not_ready",
            conditions={
                "Configured": configured,
                "Authenticated": bool(
                    self.client or self.client_factory or self.config.rag_zep_api_key
                ),
                "Ready": configured and self.config.rag_zep_enabled,
            },
            message=""
            if configured and self.config.rag_zep_enabled
            else "zep memory provider requires rag_zep_enabled and API key or injected client",
        )

    async def put_memory(self, memory: MemoryRecord) -> MemoryRecord:
        tenant_id = _validate_identifier(memory.tenant_id, field_name="tenant_id")
        subject_id = _validate_identifier(memory.subject_id, field_name="subject_id")
        prepared = replace(
            memory,
            tenant_id=tenant_id,
            subject_id=subject_id,
            session_id=memory.session_id or memory.memory_id,
            metadata={
                **memory.metadata,
                "memory_provider": "zep",
                "memory_namespace": "zep_thread",
                "memory_id": memory.memory_id,
                "scope": memory.scope.value,
                "status": memory.status.value,
                "fact_key": memory.fact_key,
                "fact_value": memory.fact_value,
                "agent_id": memory.agent_id,
                "source_trace_id": memory.source_trace_id,
                "confidence": memory.confidence,
                "evidence_links": _json_compatible(memory.evidence_links),
                "compression": _json_compatible(memory.compression),
                "contradiction": _json_compatible(memory.contradiction),
                "retention": _json_compatible(memory.retention),
                "created_at": memory.created_at.isoformat(),
                "updated_at": memory.updated_at.isoformat(),
                "expires_at": memory.expires_at.isoformat() if memory.expires_at else None,
                "deleted_at": memory.deleted_at.isoformat() if memory.deleted_at else None,
            },
        )
        adapter = self._adapter_for(tenant_id, subject_id)
        try:
            await adapter.store_episode(
                prepared.session_id or prepared.memory_id,
                [{"role": "user", "content": prepared.text}],
                user_id=subject_id,
                metadata=prepared.metadata,
            )
        except Exception as exc:
            raise MemoryStoreError(f"zep put_memory failed: {_safe_error(exc)}") from exc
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
        del filters
        tenant = _validate_identifier(tenant_id, field_name="tenant_id")
        subject = _validate_identifier(subject_id or self.subject_id, field_name="subject_id")
        if top_k < 1:
            raise MemoryStoreError("top_k must be a positive integer")
        allowed_scopes = _normalize_memory_scopes(scopes)
        adapter = self._adapter_for(tenant, subject)
        try:
            raw_results = await adapter.search_episodes(query, limit=top_k, user_id=subject)
        except Exception as exc:
            raise MemoryStoreError(f"zep search_memory failed: {_safe_error(exc)}") from exc
        records = [
            _record_from_zep_result(result, tenant_id=tenant, subject_id=subject)
            for result in raw_results
        ]
        return [
            record
            for record in records
            if _memory_visible(
                record,
                scopes=allowed_scopes,
                include_pending=include_pending,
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
        tenant = _validate_identifier(tenant_id, field_name="tenant_id")
        subject = _validate_identifier(subject_id, field_name="subject_id")
        records = await self._list_records(tenant_id=tenant, subject_id=subject)
        return [
            record
            for record in records
            if include_deleted or record.status not in {MemoryStatus.DELETED, MemoryStatus.EXPIRED}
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
        del before
        tenant = _validate_identifier(tenant_id, field_name="tenant_id")
        subject = _validate_identifier(subject_id, field_name="subject_id")
        ids = {
            _validate_identifier(memory_id, field_name="memory_id")
            for memory_id in (memory_ids or ())
        }
        if not ids:
            raise MemoryStoreError("zep delete_memory requires explicit memory_ids")
        allowed_scopes = _normalize_memory_scopes(scopes)
        adapter = self._adapter_for(tenant, subject)
        records = await self._list_records(tenant_id=tenant, subject_id=subject)
        deleted = 0
        try:
            client = await adapter._ensure_client()  # noqa: SLF001
            for record in records:
                episode_uuid = _optional_str(record.metadata.get("zep_episode_uuid"))
                if (
                    record.memory_id not in ids
                    or record.scope not in allowed_scopes
                    or not episode_uuid
                ):
                    continue
                await client.graph.episode.delete(episode_uuid)
                deleted += 1
        except Exception as exc:
            raise MemoryStoreError(f"zep delete_memory failed: {_safe_error(exc)}") from exc
        return deleted

    async def apply_retention(
        self,
        *,
        tenant_id: str,
        subject_id: str,
        now: datetime | None = None,
    ) -> int:
        tenant = _validate_identifier(tenant_id, field_name="tenant_id")
        subject = _validate_identifier(subject_id, field_name="subject_id")
        cutoff = now or datetime.utcnow()
        adapter = self._adapter_for(tenant, subject)
        records = await self._list_records(tenant_id=tenant, subject_id=subject)
        changed = 0
        try:
            client = await adapter._ensure_client()  # noqa: SLF001
            for record in records:
                episode_uuid = _optional_str(record.metadata.get("zep_episode_uuid"))
                if (
                    episode_uuid is None
                    or record.expires_at is None
                    or not _retention_expired(record.expires_at, cutoff)
                    or record.status in {MemoryStatus.DELETED, MemoryStatus.EXPIRED}
                ):
                    continue
                metadata = {
                    **record.metadata,
                    "status": MemoryStatus.EXPIRED.value,
                    "deleted_at": cutoff.isoformat(),
                    "updated_at": cutoff.isoformat(),
                    "retention_applied_at": cutoff.isoformat(),
                    "retention_reason": "expires_at_elapsed",
                }
                await client.graph.episode.update(episode_uuid, metadata=metadata)
                changed += 1
        except Exception as exc:
            raise MemoryStoreError(f"zep apply_retention failed: {_safe_error(exc)}") from exc
        return changed

    async def close(self) -> None:
        for adapter in self._adapters.values():
            await adapter.close()
        self._adapters.clear()

    async def _list_records(self, *, tenant_id: str, subject_id: str) -> list[MemoryRecord]:
        adapter = self._adapter_for(tenant_id, subject_id)
        try:
            episodes = await _list_scoped_episodes(adapter, subject_id=subject_id)
        except Exception as exc:
            raise MemoryStoreError(f"zep export_memory failed: {_safe_error(exc)}") from exc
        records: list[MemoryRecord] = []
        for episode in episodes:
            mapped = adapter._map_episode(episode, public_subject_id=subject_id)  # noqa: SLF001
            if mapped is None:
                continue
            records.append(
                _record_from_zep_result(mapped, tenant_id=tenant_id, subject_id=subject_id)
            )
        return sorted(records, key=lambda record: (record.created_at.isoformat(), record.memory_id))

    def _adapter_for(self, tenant_id: str, subject_id: str) -> ZepAdapter:
        if self.tenant_id is not None and tenant_id != self.tenant_id:
            raise MemoryStoreError("tenant_id does not match configured zep memory store tenant")
        key = (tenant_id, subject_id)
        adapter = self._adapters.get(key)
        if adapter is None:
            adapter = ZepAdapter(
                config=self.config,
                client=self.client,
                client_factory=self.client_factory,
                tenant_id=tenant_id,
                subject_id=subject_id,
            )
            self._adapters[key] = adapter
        return adapter


async def _list_scoped_episodes(
    adapter: ZepAdapter,
    *,
    subject_id: str,
    page_size: int = 50,
    max_pages: int = 1000,
) -> list[Any]:
    client = await adapter._ensure_client()  # noqa: SLF001
    provider_user_id = adapter.provider_user_id(subject_id)
    episodes: list[Any] = []
    cursor: str | None = None
    seen_cursors: set[str] = set()
    for _ in range(max_pages):
        page = await client.graph.episode.list_by_user_id(
            provider_user_id,
            limit=page_size,
            cursor=cursor,
            direction="desc",
            order_by="created_at",
        )
        page_items = list(page or [])
        if not page_items:
            break
        episodes.extend(page_items)
        next_cursor = _episode_cursor(page_items[-1])
        if len(page_items) < page_size or next_cursor is None or next_cursor in seen_cursors:
            break
        seen_cursors.add(next_cursor)
        cursor = next_cursor
    return episodes


def _episode_cursor(episode: Any) -> str | None:
    value = _get_value(episode, "uuid") or _get_value(episode, "uuid_")
    if value is None:
        return None
    return str(value)


def _zep_message(message: Mapping[str, str], *, metadata: Mapping[str, Any]) -> Any:
    payload = {
        "content": message["content"],
        "role": message.get("role", "user"),
        "metadata": dict(metadata),
    }
    try:
        import zep_cloud as zep  # type: ignore[import-untyped]
    except ImportError:
        return payload
    message_cls = getattr(zep, "Message", None)
    if message_cls is None:
        return payload
    return message_cls(**payload)


def _provider_id(kind: str, *parts: str) -> str:
    digest = hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()
    return f"{_PROVIDER_NAMESPACE_VERSION}:{kind}:{digest[:48]}"


def _validate_identifier(value: str | None, *, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value.strip()


def _validate_optional_identifier(value: str | None, *, field_name: str) -> str | None:
    if value is None:
        return None
    return _validate_identifier(value, field_name=field_name)


def _validate_messages(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    if not isinstance(messages, list) or not messages:
        raise ValueError("messages must be a non-empty list")
    validated: list[dict[str, str]] = []
    for index, message in enumerate(messages):
        if not isinstance(message, Mapping):
            raise ValueError(f"messages[{index}] must be a mapping")
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"messages[{index}].content must be a non-empty string")
        role = message.get("role", "user")
        if not isinstance(role, str) or not role.strip():
            raise ValueError(f"messages[{index}].role must be a non-empty string")
        validated.append({"role": role.strip(), "content": content})
    return validated


def _validate_query(query: str) -> str:
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    clean = query.strip()
    if len(clean) > 400:
        raise ValueError("query must be 400 characters or fewer")
    return clean


def _validate_limit(limit: int) -> int:
    if not isinstance(limit, int) or limit < 1:
        raise ValueError("limit must be a positive integer")
    return min(limit, _MAX_SEARCH_LIMIT)


def _iter_response_items(response: Any, name: str) -> list[Any]:
    if response is None:
        return []
    if isinstance(response, Mapping):
        value = response.get(name)
    else:
        value = getattr(response, name, None)
    if value is None:
        return []
    return list(value)


def _get_value(obj: Any, name: str) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name)
    return getattr(obj, name, None)


def _is_conflict(exc: Exception) -> bool:
    for candidate in (
        getattr(exc, "status_code", None),
        getattr(getattr(exc, "response", None), "status_code", None),
        getattr(exc, "code", None),
    ):
        if candidate == 409 or candidate == "409":
            return True
    return False


def _record_from_zep_result(
    result: Mapping[str, Any],
    *,
    tenant_id: str,
    subject_id: str,
) -> MemoryRecord:
    metadata = dict(result.get("metadata") or {})
    status = _memory_status(metadata.get("status"))
    scope = _memory_scope(metadata.get("scope"))
    memory_id = str(metadata.get("memory_id") or result.get("session_id") or "")
    if not memory_id.strip():
        raise MemoryStoreError("zep search result missing memory_id/session_id")
    return MemoryRecord(
        memory_id=memory_id,
        tenant_id=tenant_id,
        subject_id=subject_id,
        text=str(result.get("content") or ""),
        evidence_links=_evidence_links_from_metadata(metadata),
        metadata=metadata,
        scope=scope,
        status=status,
        fact_key=_optional_str(metadata.get("fact_key")),
        fact_value=_optional_str(metadata.get("fact_value")),
        session_id=str(result.get("session_id") or memory_id),
        agent_id=_optional_str(metadata.get("agent_id")),
        source_trace_id=_optional_str(metadata.get("source_trace_id")),
        confidence=float(metadata.get("confidence") or result.get("score") or 0.0),
        created_at=_datetime_or_now(metadata.get("created_at")),
        updated_at=_datetime_or_now(metadata.get("updated_at")),
        expires_at=_optional_datetime(metadata.get("expires_at")),
        deleted_at=_optional_datetime(metadata.get("deleted_at")),
        compression=dict(metadata.get("compression") or {}),
        contradiction=dict(metadata.get("contradiction") or {}),
        retention=dict(metadata.get("retention") or {}),
    )


def _evidence_links_from_metadata(metadata: Mapping[str, Any]) -> list[EvidenceLink]:
    raw_links = metadata.get("evidence_links")
    if not isinstance(raw_links, list):
        return []
    links: list[EvidenceLink] = []
    for item in raw_links:
        if not isinstance(item, Mapping):
            continue
        try:
            links.append(EvidenceLink.from_dict(item))
        except (KeyError, TypeError, ValueError):
            continue
    return links


def _retention_expired(expires_at: datetime | None, cutoff: datetime) -> bool:
    if expires_at is None:
        return False
    if expires_at.tzinfo is None and cutoff.tzinfo is not None:
        cutoff = cutoff.replace(tzinfo=None)
    elif expires_at.tzinfo is not None and cutoff.tzinfo is None:
        expires_at = expires_at.replace(tzinfo=None)
    return expires_at <= cutoff


def _normalize_memory_scopes(scopes: Sequence[MemoryScope | str] | None) -> set[MemoryScope]:
    if scopes is None:
        return set(MemoryScope)
    return {_memory_scope(scope) for scope in scopes}


def _memory_visible(
    record: MemoryRecord,
    *,
    scopes: set[MemoryScope],
    include_pending: bool,
    include_expired: bool,
) -> bool:
    if record.scope not in scopes:
        return False
    if record.status == MemoryStatus.PENDING_CONFLICT and not include_pending:
        return False
    if record.status in {MemoryStatus.DELETED, MemoryStatus.EXPIRED} and not include_expired:
        return False
    return True


def _memory_scope(value: object) -> MemoryScope:
    if isinstance(value, MemoryScope):
        return value
    try:
        return MemoryScope(str(value or MemoryScope.USER.value))
    except ValueError:
        return MemoryScope.USER


def _memory_status(value: object) -> MemoryStatus:
    if isinstance(value, MemoryStatus):
        return value
    try:
        return MemoryStatus(str(value or MemoryStatus.ACTIVE.value))
    except ValueError:
        return MemoryStatus.ACTIVE


def _optional_str(value: object) -> str | None:
    if value is None:
        return None
    text = str(value)
    return text if text else None


def _datetime_or_now(value: object) -> datetime:
    parsed = _optional_datetime(value)
    return parsed or datetime.utcnow()


def _optional_datetime(value: object) -> datetime | None:
    if isinstance(value, datetime):
        return value
    if isinstance(value, str) and value:
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
    return None


def _json_compatible(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_compatible(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_json_compatible(item) for item in value]
    if hasattr(value, "to_dict"):
        return _json_compatible(value.to_dict())
    if hasattr(value, "__dict__") and not isinstance(value, type):
        return _json_compatible(vars(value))
    if isinstance(value, datetime):
        return value.isoformat()
    return value


def _safe_error(exc: Exception) -> str:
    text = str(exc) or type(exc).__name__
    return text[:200]


__all__ = [
    "ZepAdapter",
    "ZepMemoryStore",
]
