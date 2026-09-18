"""Authenticated public memory API router.

The router is intentionally dependency-injected. Dashboard/backend code mounts it
with an authorization callback that resolves tenant, subject, effective config,
and an optional tenant-scoped pool. Request bodies never decide tenant or
subject ownership.
"""

from __future__ import annotations

import inspect
import uuid
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime
from typing import Any, Protocol, cast

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.contracts import MemoryRecord, MemoryScope, MemoryStatus
from triple_hybrid_rag.memory import MemoryStoreError
from triple_hybrid_rag.memory.selective_forgetting import SelectiveForgettingManager
from triple_hybrid_rag.memory.types import MemoryOwnershipConflictError
from triple_hybrid_rag.providers import ProviderConfigurationError, create_memory_store


class MemoryStoreProtocol(Protocol):
    """Store methods used by the HTTP router."""

    async def put_memory(self, memory: MemoryRecord) -> MemoryRecord: ...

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
    ) -> list[MemoryRecord]: ...

    async def export_memory(
        self,
        *,
        tenant_id: str,
        subject_id: str,
        include_deleted: bool = False,
    ) -> list[MemoryRecord]: ...

    async def delete_memory(
        self,
        *,
        tenant_id: str,
        subject_id: str,
        memory_ids: Sequence[str] | None = None,
        scopes: Sequence[MemoryScope | str] | None = None,
        before: datetime | None = None,
    ) -> int: ...

    async def apply_retention(
        self,
        *,
        tenant_id: str,
        subject_id: str,
        now: datetime | None = None,
    ) -> int: ...


@dataclass(frozen=True)
class AuthorizedMemoryContext:
    """Server-resolved memory request context.

    Backend auth must construct this after validating the caller's session,
    tenant membership, effective tenant config, and subject identity. The body
    cannot override these fields.
    """

    config: RAGConfig
    tenant_id: str
    subject_id: str
    pool: Any | None = None
    provider_name: str | None = None
    provider_metadata: Mapping[str, Any] | None = None
    store: MemoryStoreProtocol | None = None
    context_id: str = "memory-api"
    no_network: bool | None = None


AuthorizeMemoryRequest = Callable[
    [Request], AuthorizedMemoryContext | Awaitable[AuthorizedMemoryContext]
]
MemoryStoreFactory = Callable[..., object]


class MemoryCreateRequest(BaseModel):
    """Create/update request without tenant or subject authority fields."""

    model_config = ConfigDict(extra="forbid")

    memory_id: str | None = None
    text: str = Field(min_length=1)
    evidence_links: list[dict[str, Any]] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    scope: MemoryScope = MemoryScope.USER
    status: MemoryStatus = MemoryStatus.ACTIVE
    fact_key: str | None = None
    fact_value: str | None = None
    session_id: str | None = None
    agent_id: str | None = None
    source_trace_id: str | None = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    expires_at: datetime | None = None
    compression: dict[str, Any] = Field(default_factory=dict)
    contradiction: dict[str, Any] = Field(default_factory=dict)
    retention: dict[str, Any] = Field(default_factory=dict)

    @field_validator("memory_id")
    @classmethod
    def _non_empty_memory_id(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("memory_id must be non-empty when provided")
        return value


class MemoryPatchRequest(BaseModel):
    """Partial update request without tenant or subject authority fields."""

    model_config = ConfigDict(extra="forbid")

    text: str | None = Field(default=None, min_length=1)
    evidence_links: list[dict[str, Any]] | None = None
    metadata: dict[str, Any] | None = None
    scope: MemoryScope | None = None
    status: MemoryStatus | None = None
    fact_key: str | None = None
    fact_value: str | None = None
    session_id: str | None = None
    agent_id: str | None = None
    source_trace_id: str | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    expires_at: datetime | None = None
    compression: dict[str, Any] | None = None
    contradiction: dict[str, Any] | None = None
    retention: dict[str, Any] | None = None

    @model_validator(mode="after")
    def _reject_null_required_record_fields(self) -> MemoryPatchRequest:
        for field_name in (
            "text",
            "evidence_links",
            "metadata",
            "scope",
            "status",
            "confidence",
            "compression",
            "contradiction",
            "retention",
        ):
            if field_name in self.model_fields_set and getattr(self, field_name) is None:
                raise ValueError(f"{field_name} cannot be null")
        return self


class MemorySearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = ""
    top_k: int = Field(default=10, ge=1, le=100)
    scopes: list[MemoryScope] = Field(default_factory=list)
    include_pending: bool = False
    include_expired: bool = False
    filters: dict[str, Any] = Field(default_factory=dict)


class MemoryDeleteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    memory_ids: list[str] = Field(default_factory=list)
    scopes: list[MemoryScope] = Field(default_factory=list)
    before: datetime | None = None


class MemoryRetentionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    now: datetime | None = None


def build_memory_router(
    authorize_request: AuthorizeMemoryRequest | None = None,
    *,
    store_factory: MemoryStoreFactory = create_memory_store,
) -> APIRouter:
    """Build the public ``/v1/memory`` router with injected authorization."""

    api = APIRouter(prefix="/v1/memory", tags=["memory"])

    async def context_dependency(request: Request) -> AuthorizedMemoryContext:
        callback = authorize_request or getattr(request.app.state, "memory_authorize_request", None)
        if callback is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Memory API is not mounted with an authorization dependency",
            )
        raw = callback(request)
        context = await raw if inspect.isawaitable(raw) else raw
        if not isinstance(context, AuthorizedMemoryContext):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Memory authorization dependency returned an invalid context",
            )
        _validate_context(context)
        return context

    @api.post("", status_code=status.HTTP_201_CREATED)
    async def create_memory_endpoint(body: MemoryCreateRequest, request: Request) -> dict[str, Any]:
        context = await context_dependency(request)
        _ensure_memory_enabled(context)
        _ensure_compression_allowed(context, body.compression)
        store, should_close = _store_for_context(context, store_factory)
        try:
            memory = _record_from_create(body, context)
            stored = await store.put_memory(memory)
            return _response(context, memory=stored)
        except (MemoryStoreError, ProviderConfigurationError) as exc:
            raise _dependency_error(exc) from exc
        finally:
            if should_close:
                await _close_store(store)

    @api.post("/search")
    async def search_memory_endpoint(body: MemorySearchRequest, request: Request) -> dict[str, Any]:
        context = await context_dependency(request)
        _ensure_memory_enabled(context)
        store, should_close = _store_for_context(context, store_factory)
        try:
            memories = await store.search_memory(
                body.query,
                tenant_id=context.tenant_id,
                subject_id=context.subject_id,
                top_k=body.top_k,
                scopes=body.scopes,
                include_pending=body.include_pending,
                include_expired=body.include_expired,
                filters=body.filters,
            )
            return _response(context, memories=memories)
        except (MemoryStoreError, ProviderConfigurationError) as exc:
            raise _dependency_error(exc) from exc
        finally:
            if should_close:
                await _close_store(store)

    @api.get("/export")
    async def export_memory_endpoint(
        request: Request, include_deleted: bool = False
    ) -> dict[str, Any]:
        context = await context_dependency(request)
        _ensure_memory_enabled(context)
        store, should_close = _store_for_context(context, store_factory)
        try:
            memories = await store.export_memory(
                tenant_id=context.tenant_id,
                subject_id=context.subject_id,
                include_deleted=include_deleted,
            )
            return _response(context, memories=memories)
        except (MemoryStoreError, ProviderConfigurationError) as exc:
            raise _dependency_error(exc) from exc
        finally:
            if should_close:
                await _close_store(store)

    @api.post("/retention")
    async def retention_endpoint(body: MemoryRetentionRequest, request: Request) -> dict[str, Any]:
        context = await context_dependency(request)
        _ensure_memory_enabled(context)
        store, should_close = _store_for_context(context, store_factory)
        try:
            memories = await store.export_memory(
                tenant_id=context.tenant_id,
                subject_id=context.subject_id,
                include_deleted=False,
            )
            result = await SelectiveForgettingManager(
                config=context.config,
                archive_store=store,
            ).prune_expired(
                memories,
                now=body.now,
                tenant_id=context.tenant_id,
                subject_id=context.subject_id,
                enabled=True,
            )
            return _response(context, expired=result.stats.expired_pruned)
        except (MemoryStoreError, ProviderConfigurationError) as exc:
            raise _dependency_error(exc) from exc
        finally:
            if should_close:
                await _close_store(store)

    @api.delete("")
    async def delete_memory_endpoint(body: MemoryDeleteRequest, request: Request) -> dict[str, Any]:
        context = await context_dependency(request)
        _ensure_memory_enabled(context)
        store, should_close = _store_for_context(context, store_factory)
        try:
            deleted = await store.delete_memory(
                tenant_id=context.tenant_id,
                subject_id=context.subject_id,
                memory_ids=body.memory_ids,
                scopes=body.scopes,
                before=body.before,
            )
            return _response(context, deleted=deleted)
        except (MemoryStoreError, ProviderConfigurationError) as exc:
            raise _dependency_error(exc) from exc
        finally:
            if should_close:
                await _close_store(store)

    @api.get("/{memory_id}")
    async def get_memory_endpoint(memory_id: str, request: Request) -> dict[str, Any]:
        context = await context_dependency(request)
        _ensure_memory_enabled(context)
        memory = await _get_scoped_memory(context, store_factory, memory_id)
        return _response(context, memory=memory)

    @api.patch("/{memory_id}")
    async def update_memory_endpoint(
        memory_id: str, body: MemoryPatchRequest, request: Request
    ) -> dict[str, Any]:
        context = await context_dependency(request)
        _ensure_memory_enabled(context)
        current = await _get_scoped_memory(context, store_factory, memory_id, include_deleted=True)
        update_values = body.model_dump(exclude_unset=True)
        _ensure_compression_allowed(context, update_values.get("compression"))
        updated = replace(current, **update_values, updated_at=datetime.utcnow())
        store, should_close = _store_for_context(context, store_factory)
        try:
            stored = await store.put_memory(updated)
            return _response(context, memory=stored)
        except (MemoryStoreError, ProviderConfigurationError) as exc:
            raise _dependency_error(exc) from exc
        finally:
            if should_close:
                await _close_store(store)

    @api.delete("/{memory_id}")
    async def delete_single_memory_endpoint(memory_id: str, request: Request) -> dict[str, Any]:
        context = await context_dependency(request)
        _ensure_memory_enabled(context)
        store, should_close = _store_for_context(context, store_factory)
        try:
            deleted = await store.delete_memory(
                tenant_id=context.tenant_id,
                subject_id=context.subject_id,
                memory_ids=[memory_id],
            )
            return _response(context, deleted=deleted)
        except (MemoryStoreError, ProviderConfigurationError) as exc:
            raise _dependency_error(exc) from exc
        finally:
            if should_close:
                await _close_store(store)

    return api


router = build_memory_router()


def _validate_context(context: AuthorizedMemoryContext) -> None:
    if not context.tenant_id.strip():
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Tenant is required")
    if not context.subject_id.strip():
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Subject is required")


def _ensure_memory_enabled(context: AuthorizedMemoryContext) -> None:
    enabled = getattr(context.config, "rag_temporal_memory_enabled", False)
    if enabled is False:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Memory API is disabled")


def _ensure_compression_allowed(context: AuthorizedMemoryContext, compression: Any) -> None:
    if compression and not bool(getattr(context.config, "rag_memory_compression_enabled", False)):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Memory compression is disabled for this tenant",
        )


_NETWORK_BOUND_MEMORY_PROVIDERS = frozenset({"graphiti", "mem0", "zep"})


def _effective_provider_name(context: AuthorizedMemoryContext) -> str:
    provider = context.provider_name or getattr(
        context.config, "rag_memory_store_provider", "postgres"
    )
    normalized = str(provider or "postgres").strip().lower()
    return normalized or "postgres"


def _ensure_provider_policy(context: AuthorizedMemoryContext, provider_name: str) -> None:
    if context.store is not None:
        return
    if bool(context.no_network) and provider_name in _NETWORK_BOUND_MEMORY_PROVIDERS:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail={
                "reason": "memory_provider_network_disabled",
                "provider": provider_name,
            },
        )


def _store_for_context(
    context: AuthorizedMemoryContext,
    store_factory: MemoryStoreFactory,
) -> tuple[MemoryStoreProtocol, bool]:
    if context.store is not None:
        return context.store, False
    provider_name = _effective_provider_name(context)
    _ensure_provider_policy(context, provider_name)
    metadata = dict(context.provider_metadata or {})
    if context.pool is not None:
        metadata.setdefault("pool", context.pool)
    try:
        store = store_factory(
            provider_name=provider_name,
            config=context.config,
            tenant_id=context.tenant_id,
            context_id=context.context_id,
            no_network=context.no_network,
            metadata=metadata,
        )
    except (ProviderConfigurationError, MemoryStoreError) as exc:
        raise _dependency_error(exc) from exc
    except Exception as exc:
        raise _dependency_error(
            MemoryStoreError(f"Memory provider could not be created: {exc}")
        ) from exc
    return store, True  # type: ignore[return-value]


async def _get_scoped_memory(
    context: AuthorizedMemoryContext,
    store_factory: MemoryStoreFactory,
    memory_id: str,
    *,
    include_deleted: bool = False,
) -> MemoryRecord:
    store, should_close = _store_for_context(context, store_factory)
    try:
        memories = await store.export_memory(
            tenant_id=context.tenant_id,
            subject_id=context.subject_id,
            include_deleted=include_deleted,
        )
    except (MemoryStoreError, ProviderConfigurationError) as exc:
        raise _dependency_error(exc) from exc
    finally:
        if should_close:
            await _close_store(store)
    for memory in memories:
        if memory.memory_id == memory_id:
            return memory
    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Memory not found")


def _record_from_create(
    body: MemoryCreateRequest, context: AuthorizedMemoryContext
) -> MemoryRecord:
    return MemoryRecord(
        memory_id=body.memory_id or f"mem_{uuid.uuid4().hex}",
        tenant_id=context.tenant_id,
        subject_id=context.subject_id,
        text=body.text,
        evidence_links=cast(Any, list(body.evidence_links)),
        metadata=dict(body.metadata),
        scope=body.scope,
        status=body.status,
        fact_key=body.fact_key,
        fact_value=body.fact_value,
        session_id=body.session_id,
        agent_id=body.agent_id,
        source_trace_id=body.source_trace_id,
        confidence=body.confidence,
        expires_at=body.expires_at,
        compression=dict(body.compression),
        contradiction=dict(body.contradiction),
        retention=dict(body.retention),
    )


def _response(context: AuthorizedMemoryContext, **payload: Any) -> dict[str, Any]:
    response: dict[str, Any] = {
        "provider": _effective_provider_name(context),
        "tenant_id": context.tenant_id,
        "subject_id": context.subject_id,
        "no_network": bool(context.no_network),
        "compression_enabled": bool(
            getattr(context.config, "rag_memory_compression_enabled", False)
        ),
    }
    for key, value in payload.items():
        if isinstance(value, MemoryRecord):
            response[key] = _memory_to_payload(value)
        elif isinstance(value, list):
            response[key] = [
                _memory_to_payload(item) if isinstance(item, MemoryRecord) else item
                for item in value
            ]
        else:
            response[key] = value
    return response


def _memory_to_payload(memory: MemoryRecord) -> dict[str, Any]:
    return {
        "memory_id": memory.memory_id,
        "tenant_id": memory.tenant_id,
        "subject_id": memory.subject_id,
        "text": memory.text,
        "evidence_links": [
            item.to_dict() if hasattr(item, "to_dict") else item for item in memory.evidence_links
        ],
        "metadata": dict(memory.metadata),
        "scope": memory.scope.value,
        "status": memory.status.value,
        "fact_key": memory.fact_key,
        "fact_value": memory.fact_value,
        "session_id": memory.session_id,
        "agent_id": memory.agent_id,
        "source_trace_id": memory.source_trace_id,
        "confidence": memory.confidence,
        "created_at": memory.created_at.isoformat(),
        "updated_at": memory.updated_at.isoformat(),
        "expires_at": memory.expires_at.isoformat() if memory.expires_at else None,
        "deleted_at": memory.deleted_at.isoformat() if memory.deleted_at else None,
        "compression": dict(memory.compression),
        "contradiction": dict(memory.contradiction),
        "retention": dict(memory.retention),
    }


async def _close_store(store: MemoryStoreProtocol) -> None:
    close = getattr(store, "close", None)
    if close is None:
        return
    result = close()
    if inspect.isawaitable(result):
        await result


def _dependency_error(exc: Exception) -> HTTPException:
    if isinstance(exc, MemoryOwnershipConflictError):
        return HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc))
    return HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))
