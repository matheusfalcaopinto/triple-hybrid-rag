"""Dashboard adapter for the workflow controls API."""

from __future__ import annotations

from typing import Any

from triple_hybrid_rag.api.workflows import AuthorizedWorkflowControlContext


def build_dashboard_workflow_control_context(
    *,
    config: Any,
    tenant_id: str,
    subject_id: str,
    pool: Any,
    roles: tuple[str, ...] = (),
    is_admin: bool = False,
) -> AuthorizedWorkflowControlContext:
    """Return the server-resolved workflow-control context used by dashboard routes."""

    return AuthorizedWorkflowControlContext(
        config=config,
        tenant_id=tenant_id,
        subject_id=subject_id,
        pool=pool,
        roles=roles,
        is_admin=is_admin,
    )
