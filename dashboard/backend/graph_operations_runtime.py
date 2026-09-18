"""Dashboard runtime bridge for authenticated graph maintenance operations."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

from fastapi import HTTPException, Request

from triple_hybrid_rag.api.graph_operations import AuthorizedGraphOperationsContext

_WRITE_ROLES = frozenset({"owner", "admin", "member", "editor"})


async def build_graph_operations_context(
    request: Request,
    *,
    db_pool: Any,
    authorize_tenant: Callable[..., Any],
    effective_config_for_tenant: Callable[..., Any],
    content_pool_for_tenant: Callable[..., Any],
    graph_store_factory: Callable[..., object] | None = None,
    allow_http_url_checks: bool | None = None,
    allow_external_graph_provider_checks: bool | None = None,
) -> AuthorizedGraphOperationsContext:
    """Resolve tenant, subject, role, effective config, and tenant-scoped pool."""

    tenant_id = await authorize_tenant(request, pool=db_pool)
    user = getattr(getattr(request, "state", None), "auth_user", None)
    if user is None:
        raise HTTPException(status_code=401, detail="Not authenticated")
    roles = tuple(
        str(role).strip().lower() for role in getattr(user, "roles", ()) if str(role).strip()
    )
    subject_id = str(getattr(user, "user_id", "") or "").strip()
    if not subject_id:
        raise HTTPException(status_code=401, detail="Not authenticated")
    effective_config = await effective_config_for_tenant(db_pool, tenant_id)
    scoped_pool = content_pool_for_tenant(db_pool, tenant_id)
    if scoped_pool is None:
        raise HTTPException(status_code=503, detail="Database unavailable")
    http_checks_enabled = (
        bool(getattr(effective_config, "rag_provenance_http_checks_enabled", False))
        if allow_http_url_checks is None
        else bool(allow_http_url_checks)
    )
    provider_probes_enabled = (
        bool(getattr(effective_config, "rag_graph_provider_probes_enabled", False))
        if allow_external_graph_provider_checks is None
        else bool(allow_external_graph_provider_checks)
    )
    kwargs: dict[str, Any] = {
        "config": effective_config,
        "tenant_id": tenant_id,
        "subject_id": subject_id,
        "pool": scoped_pool,
        "roles": roles,
        "can_write": bool(set(roles).intersection(_WRITE_ROLES)),
        "allow_http_url_checks": http_checks_enabled,
        "allow_external_graph_provider_checks": provider_probes_enabled,
    }
    if graph_store_factory is not None:
        kwargs["graph_store_factory"] = graph_store_factory
    return AuthorizedGraphOperationsContext(**cast(Any, kwargs))
