"""Authenticated governance report API backed by the existing v1 runners."""

from __future__ import annotations

import inspect
import json
import uuid
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, replace
from typing import Any, Literal, cast

from fastapi import APIRouter, HTTPException, Query, Request, status
from pydantic import BaseModel, ConfigDict, Field, field_validator

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.governance.doctor import DoctorOptions, run_doctor
from triple_hybrid_rag.governance.framework import GOVERNANCE_COMMANDS, run_governance_command
from triple_hybrid_rag.governance.redaction import redact_governance_value
from triple_hybrid_rag.governance.schema import GovernanceReport
from triple_hybrid_rag.policy import SubjectContext, TenantPolicyError, TenantPolicyService

GovernanceAPICommand = Literal["doctor", "lint", "graph-check", "provenance-check"]

_ALLOWED_API_COMMANDS: frozenset[str] = frozenset(
    {"doctor", "lint", "graph-check", "provenance-check"}
)
_OPERATIONAL_COMMANDS: frozenset[str] = frozenset({"doctor"})
_RUN_ROLES: frozenset[str] = frozenset({"admin", "owner", "governance"})
_READ_ROLES: frozenset[str] = _RUN_ROLES | frozenset({"auditor", "reviewer"})
_REPORT_CONTRACT = "governance.api.report.v1"
_REPORT_ACTION_VERSION = "governance-api.v1"


@dataclass(frozen=True)
class AuthorizedGovernanceContext:
    """Server-resolved context for governance API requests."""

    config: RAGConfig
    tenant_id: str
    subject_id: str
    pool: Any
    roles: tuple[str, ...] = ()
    is_admin: bool = False
    collection: str = "general"
    policy_service: TenantPolicyService | None = None
    allowed_tenant_ids: tuple[str, ...] = ()


AuthorizeGovernanceRequest = Callable[
    [Request], AuthorizedGovernanceContext | Awaitable[AuthorizedGovernanceContext]
]


class GovernanceReportRequest(BaseModel):
    """Whitelisted governance command request."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    command: GovernanceAPICommand
    collection: str | None = Field(default=None, min_length=1, max_length=120)
    no_db: bool = False
    probe: bool = False

    @field_validator("collection")
    @classmethod
    def _collection_safe(cls, value: str | None) -> str | None:
        if value is None:
            return None
        stripped = value.strip()
        if not stripped:
            return None
        if any(char in stripped for char in ("/", "\\", "\x00")):
            raise ValueError("collection must be a collection name, not a path")
        return stripped


class GovernanceHistoryResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reports: list[dict[str, Any]]


def build_governance_router(
    authorize_request: AuthorizeGovernanceRequest | None = None,
) -> APIRouter:
    """Build the public ``/v1/governance`` router."""

    router = APIRouter(prefix="/v1/governance", tags=["governance"])

    async def context_dependency(request: Request) -> AuthorizedGovernanceContext:
        callback = authorize_request or getattr(
            request.app.state, "governance_authorize_request", None
        )
        if callback is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Governance API is not mounted with an authorization dependency",
            )
        raw = callback(request)
        context = await raw if inspect.isawaitable(raw) else raw
        if not isinstance(context, AuthorizedGovernanceContext):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Governance authorization dependency returned an invalid context",
            )
        return await _validate_context(context)

    @router.get("/commands")
    async def commands(request: Request) -> dict[str, Any]:
        context = await context_dependency(request)
        _require_read_role(context)
        return {
            "commands": sorted(_ALLOWED_API_COMMANDS),
            "framework_commands": list(GOVERNANCE_COMMANDS),
            "tenant_id": context.tenant_id,
            "subject_id": context.subject_id,
            "action_version": _REPORT_ACTION_VERSION,
            "read_only_checks": True,
            "shell_subprocess_invoked": False,
        }

    @router.post("/reports", status_code=status.HTTP_201_CREATED)
    async def run_report(body: GovernanceReportRequest, request: Request) -> dict[str, Any]:
        context = await context_dependency(request)
        _require_run_role(context, body.command)
        collection = body.collection or context.collection
        report = await _run_pooled_governance_report(context, body, collection=collection)
        report_id = _report_id(context, report, body)
        await _persist_report(context, report_id=report_id, report=report)
        return _report_response(context, report_id=report_id, report=report, persisted=True)

    @router.get("/reports", response_model=GovernanceHistoryResponse)
    async def history(
        request: Request,
        command: GovernanceAPICommand | None = None,
        limit: int = Query(default=20, ge=1, le=100),
    ) -> GovernanceHistoryResponse:
        context = await context_dependency(request)
        _require_read_role(context)
        reports = await _load_reports(context, report_id=None, command=command, limit=limit)
        return GovernanceHistoryResponse(reports=reports)

    @router.get("/reports/{report_id}")
    async def reload_report(report_id: str, request: Request) -> dict[str, Any]:
        context = await context_dependency(request)
        _require_read_role(context)
        reports = await _load_reports(context, report_id=report_id, command=None, limit=1)
        if not reports:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND, detail="Governance report not found"
            )
        return {"report": reports[0], "reloaded": True}

    return router


async def _validate_context(context: AuthorizedGovernanceContext) -> AuthorizedGovernanceContext:
    tenant_id = context.tenant_id.strip()
    subject_id = context.subject_id.strip()
    if not tenant_id:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Tenant is required")
    if not subject_id:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Subject is required")
    if context.pool is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Governance API requires a durable audit store",
        )
    subject = SubjectContext(
        subject_id=subject_id,
        allowed_tenant_ids=context.allowed_tenant_ids or (tenant_id,),
        roles=context.roles,
    )
    policy_service = context.policy_service or TenantPolicyService(
        config=context.config, tenant_configs={tenant_id: {}}
    )
    try:
        resolved = await policy_service.resolve_context(
            requested_tenant_id=tenant_id,
            subject=subject,
            collection=context.collection,
        )
    except TenantPolicyError as exc:
        raise HTTPException(
            status_code=exc.status_code,
            detail={"reason": exc.reason, "tenant_id": tenant_id},
        ) from exc
    return replace(context, tenant_id=resolved.tenant_id, subject_id=subject.subject_id)


def _require_read_role(context: AuthorizedGovernanceContext) -> None:
    roles = _normalized_roles(context)
    if not context.is_admin and roles.isdisjoint(_READ_ROLES):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Governance report access requires an authorized role",
        )


def _require_run_role(context: AuthorizedGovernanceContext, command: str) -> None:
    roles = _normalized_roles(context)
    if command in _OPERATIONAL_COMMANDS and not context.is_admin:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Operational governance reports require admin access",
        )
    if not context.is_admin and roles.isdisjoint(_RUN_ROLES):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Governance report execution requires an authorized role",
        )


def _normalized_roles(context: AuthorizedGovernanceContext) -> set[str]:
    roles = {role.strip().lower() for role in context.roles if role.strip()}
    if context.is_admin:
        roles.add("admin")
    return roles


async def _run_pooled_governance_report(
    context: AuthorizedGovernanceContext,
    body: GovernanceReportRequest,
    *,
    collection: str | None,
) -> GovernanceReport:
    if body.command not in _ALLOWED_API_COMMANDS:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Unknown governance command"
        )
    if body.command == "doctor":
        return run_doctor(
            tenant=context.tenant_id,
            collection=collection,
            options=DoctorOptions(no_db=body.no_db, probe=body.probe),
        )
    if body.command == "lint":
        return run_governance_command("lint", tenant=context.tenant_id, collection=collection)
    if body.command == "graph-check":
        return await _run_graph_check_with_pool(context, collection=collection)
    if body.command == "provenance-check":
        return await _run_provenance_check_with_pool(context, collection=collection)
    raise HTTPException(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail="Unknown governance command"
    )


async def _run_graph_check_with_pool(
    context: AuthorizedGovernanceContext, *, collection: str | None
) -> GovernanceReport:
    from triple_hybrid_rag.governance import graph_check

    async with context.pool.acquire() as connection:
        schema_findings = await graph_check._required_table_findings(connection)  # type: ignore[attr-defined]
        if schema_findings:
            counts = graph_check._empty_counts()  # type: ignore[attr-defined]
            findings = graph_check._sort_findings(schema_findings)  # type: ignore[attr-defined]
        else:
            counts = await graph_check._graph_counts(connection, context.tenant_id, collection)  # type: ignore[attr-defined]
            code_counts = await graph_check._code_graph_counts(connection, context.tenant_id)  # type: ignore[attr-defined]
            counts.update(code_counts)
            findings = []
            findings.extend(
                await graph_check._orphan_relation_findings(
                    connection, context.tenant_id, collection
                )  # type: ignore[attr-defined]
            )
            findings.extend(
                await graph_check._cross_tenant_relation_findings(
                    connection, context.tenant_id, collection
                )  # type: ignore[attr-defined]
            )
            findings.extend(
                await graph_check._orphan_mention_findings(
                    connection, context.tenant_id, collection
                )  # type: ignore[attr-defined]
            )
            findings.extend(
                await graph_check._confidence_findings(connection, context.tenant_id, collection)  # type: ignore[attr-defined]
            )
            findings.extend(
                await graph_check._code_edge_endpoint_findings(connection, context.tenant_id)  # type: ignore[attr-defined]
            )
            findings.extend(
                await graph_check._code_edge_cross_tenant_findings(connection, context.tenant_id)  # type: ignore[attr-defined]
            )
            findings.extend(
                await graph_check._code_edge_namespace_findings(connection, context.tenant_id)  # type: ignore[attr-defined]
            )
            findings.extend(
                await graph_check._code_edge_quality_findings(connection, context.tenant_id)  # type: ignore[attr-defined]
            )
            findings = graph_check._sort_findings(findings)  # type: ignore[attr-defined]
    error_count = sum(1 for finding in findings if finding.severity == "error")
    warning_count = sum(1 for finding in findings if finding.severity == "warning")
    return GovernanceReport(
        command="graph-check",
        status="fail" if findings else "pass",
        tenant=context.tenant_id,
        collection=collection,
        summary={
            "passed": not findings,
            "finding_count": len(findings),
            "error_count": error_count,
            "warning_count": warning_count,
            "entity_count": counts["entity_count"],
            "relation_count": counts["relation_count"],
            "mention_count": counts["mention_count"],
            "code_file_count": counts["code_file_count"],
            "code_module_count": counts["code_module_count"],
            "code_symbol_count": counts["code_symbol_count"],
            "code_edge_count": counts["code_edge_count"],
            "message": "graph integrity checks passed"
            if not findings
            else "graph integrity checks found findings",
        },
        findings=findings,
        dependencies=[_pooled_database_dependency()],
        metadata={
            "framework_version": "governance.v1",
            "api_contract": _REPORT_CONTRACT,
            "read_only": True,
            "read_only_enforced_by": "governance.fetch_read_only",
            "check_scope": "graph_integrity",
            "tenant_scoped": True,
            "tenant_scoped_pool": True,
            "collection_scoped": collection is not None,
        },
    )


async def _run_provenance_check_with_pool(
    context: AuthorizedGovernanceContext, *, collection: str | None
) -> GovernanceReport:
    from triple_hybrid_rag.governance import provenance_check

    async with context.pool.acquire() as connection:
        counts = await provenance_check._provenance_counts(
            connection, context.tenant_id, collection
        )  # type: ignore[attr-defined]
        findings = []
        findings.extend(
            await provenance_check._evidence_reference_findings(
                connection, context.tenant_id, collection
            )  # type: ignore[attr-defined]
        )
        findings.extend(
            await provenance_check._evidence_span_findings(
                connection, context.tenant_id, collection
            )  # type: ignore[attr-defined]
        )
        findings.extend(
            await provenance_check._citation_evidence_findings(
                connection, context.tenant_id, collection
            )  # type: ignore[attr-defined]
        )
        findings.extend(
            await provenance_check._claim_evidence_findings(
                connection, context.tenant_id, collection
            )  # type: ignore[attr-defined]
        )
        findings.extend(
            await provenance_check._claim_link_findings(connection, context.tenant_id)  # type: ignore[attr-defined]
        )
        findings = provenance_check._sort_findings(findings)  # type: ignore[attr-defined]
    error_count = sum(1 for finding in findings if finding.severity == "error")
    warning_count = sum(1 for finding in findings if finding.severity == "warning")
    return GovernanceReport(
        command="provenance-check",
        status="fail" if findings else "pass",
        tenant=context.tenant_id,
        collection=collection,
        summary={
            "passed": not findings,
            "finding_count": len(findings),
            "error_count": error_count,
            "warning_count": warning_count,
            "evidence_count": counts["evidence_count"],
            "citation_count": counts["citation_count"],
            "claim_count": counts["claim_count"],
            "claim_link_count": counts["claim_link_count"],
            "message": "provenance checks passed"
            if not findings
            else "provenance checks found findings",
        },
        findings=findings,
        dependencies=[_pooled_database_dependency()],
        metadata={
            "framework_version": "governance.v1",
            "api_contract": _REPORT_CONTRACT,
            "read_only": True,
            "read_only_enforced_by": "governance.fetch_read_only",
            "check_scope": "provenance_citation_evidence",
            "tenant_scoped": True,
            "tenant_scoped_pool": True,
            "collection_scoped": collection is not None,
        },
    )


def _pooled_database_dependency() -> dict[str, Any]:
    return {
        "name": "postgres",
        "type": "database",
        "available": True,
        "read_only": True,
        "read_only_enforced_by": "governance.fetch_read_only",
        "tenant_scoped_pool": True,
        "tenant_context_statement": "SELECT set_config('app.tenant_id', $1, true)",
    }


async def _persist_report(
    context: AuthorizedGovernanceContext,
    *,
    report_id: str,
    report: GovernanceReport,
) -> None:
    payload = _stored_report_payload(context, report_id=report_id, report=report)
    await context.pool.execute(
        """
        INSERT INTO rag_audit_events (
            tenant_id, event_id, action, event_type, resource_type,
            target_table, resource_id, actor, outcome, payload, metadata
        )
        VALUES ($1, $2, $3, $3, 'governance_report', 'rag_audit_events', $4, $5, $6, $7::jsonb, $7::jsonb)
        ON CONFLICT (tenant_id, event_id) DO UPDATE SET
            actor = EXCLUDED.actor,
            outcome = EXCLUDED.outcome,
            payload = EXCLUDED.payload,
            metadata = EXCLUDED.metadata
        """,
        context.tenant_id,
        report_id,
        "governance.report.run",
        report_id,
        context.subject_id,
        report.status,
        json.dumps(payload, sort_keys=True),
    )


async def _load_reports(
    context: AuthorizedGovernanceContext,
    *,
    report_id: str | None,
    command: str | None,
    limit: int,
) -> list[dict[str, Any]]:
    rows = await context.pool.fetch(
        """
        SELECT event_id, actor, outcome, metadata, created_at
        FROM rag_audit_events
        WHERE tenant_id = $1
          AND metadata->>'contract' = $2
          AND ($3::text IS NULL OR event_id = $3)
          AND ($4::text IS NULL OR metadata->'report'->>'command' = $4)
        ORDER BY created_at DESC, event_id DESC
        LIMIT $5
        """,
        context.tenant_id,
        _REPORT_CONTRACT,
        report_id,
        command,
        limit,
    )
    return [_row_to_stored_report(row) for row in rows]


def _stored_report_payload(
    context: AuthorizedGovernanceContext,
    *,
    report_id: str,
    report: GovernanceReport,
) -> dict[str, Any]:
    return cast(
        dict[str, Any],
        redact_governance_value(
            {
                "contract": _REPORT_CONTRACT,
                "action_version": _REPORT_ACTION_VERSION,
                "report_id": report_id,
                "tenant_id": context.tenant_id,
                "subject_id": context.subject_id,
                "roles": sorted(_normalized_roles(context)),
                "report": report.to_ordered_dict(),
            }
        ),
    )


def _row_to_stored_report(row: Any) -> dict[str, Any]:
    metadata = _row_get(row, "metadata", {}) or {}
    if isinstance(metadata, str):
        metadata = json.loads(metadata)
    payload = dict(metadata)
    payload.setdefault("report_id", _row_get(row, "event_id"))
    payload.setdefault("subject_id", _row_get(row, "actor"))
    payload.setdefault("outcome", _row_get(row, "outcome"))
    created_at = _row_get(row, "created_at")
    if created_at is not None:
        payload["created_at"] = (
            created_at.isoformat() if hasattr(created_at, "isoformat") else str(created_at)
        )
    return cast(dict[str, Any], redact_governance_value(payload))


def _report_response(
    context: AuthorizedGovernanceContext,
    *,
    report_id: str,
    report: GovernanceReport,
    persisted: bool,
) -> dict[str, Any]:
    return {
        "report_id": report_id,
        "tenant_id": context.tenant_id,
        "subject_id": context.subject_id,
        "action_version": _REPORT_ACTION_VERSION,
        "persisted": persisted,
        "report": redact_governance_value(report.to_ordered_dict()),
    }


def _report_id(
    _context: AuthorizedGovernanceContext,
    report: GovernanceReport,
    _body: GovernanceReportRequest,
) -> str:
    return f"governance-report:{report.command}:{uuid.uuid4()}"


def _row_get(row: Any, key: str, default: Any = None) -> Any:
    try:
        return row[key]
    except (KeyError, TypeError, IndexError):
        getter = getattr(row, "get", None)
        if getter is not None:
            return getter(key, default)
        return default


__all__ = ["AuthorizedGovernanceContext", "build_governance_router"]
