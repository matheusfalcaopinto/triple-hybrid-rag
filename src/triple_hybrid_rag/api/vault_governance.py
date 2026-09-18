"""Authenticated API for tenant-scoped vault governance."""

from __future__ import annotations

import inspect
import json
import uuid
from asyncio import to_thread
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Query, Request, status
from pydantic import BaseModel, ConfigDict, Field, field_validator

from triple_hybrid_rag.cli_vault import snapshot_documents
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.evaluation.gate_binding import build_eval_gate_binding
from triple_hybrid_rag.export.vault_export import VaultExporter, safe_vault_path
from triple_hybrid_rag.export.vault_governance import (
    AGENT_SCHEMA_CONTRACT_VERSION,
    VaultGovernance,
    load_agent_schema_policy,
)
from triple_hybrid_rag.export.wiki import (
    AsyncPGWikiExportSnapshotRepository,
    WikiExportSnapshotRepository,
)
from triple_hybrid_rag.governance.redaction import redact_governance_value
from triple_hybrid_rag.tenant import assert_tenant_scope

_RUN_ROLES = frozenset({"admin", "owner", "governance"})
_READ_ROLES = _RUN_ROLES | frozenset({"auditor", "reviewer"})
_SNAPSHOT_DOCUMENT_LIMIT = 1000
_SNAPSHOT_CHUNK_LIMIT = 10000
_REPORT_CONTRACT = "vault-governance.api.report.v1"
_REPORT_ACTION_VERSION = "vault-governance-api.v1"
_CAPABILITY_ID = "vault_governance_agent_schema_md"
_FEATURE_ID = 150


@dataclass(frozen=True)
class AuthorizedVaultGovernanceContext:
    """Server-resolved context for vault governance API requests."""

    config: RAGConfig
    tenant_id: str
    subject_id: str
    pool: Any | None = None
    roles: tuple[str, ...] = ()
    is_admin: bool = False
    collection: str = "general"
    repository: WikiExportSnapshotRepository | None = None


AuthorizeVaultGovernanceRequest = Callable[
    [Request], AuthorizedVaultGovernanceContext | Awaitable[AuthorizedVaultGovernanceContext]
]
VaultGovernanceSource = Literal["configured_vault", "snapshot_export"]


class VaultGovernanceRules(BaseModel):
    model_config = ConfigDict(extra="forbid")

    check_links: bool = True
    check_frontmatter: bool = True
    check_tags: bool = True
    required_frontmatter: list[str] | None = Field(default=None, max_length=20)
    forbidden_tags: list[str] = Field(default_factory=list, max_length=100)

    @field_validator("required_frontmatter")
    @classmethod
    def _required_frontmatter_safe(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        return [_safe_token(item, "required_frontmatter") for item in value]

    @field_validator("forbidden_tags")
    @classmethod
    def _forbidden_tags_safe(cls, value: list[str]) -> list[str]:
        return [_safe_token(item, "forbidden_tags") for item in value]


class VaultGovernanceRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: VaultGovernanceSource = "configured_vault"
    collection: str | None = Field(default=None, min_length=1, max_length=120)
    materialize: bool = False
    note_bundle: dict[str, str] | None = None
    rules: VaultGovernanceRules = Field(default_factory=lambda: VaultGovernanceRules())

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

    @field_validator("note_bundle")
    @classmethod
    def _note_bundle_bounded(cls, value: dict[str, str] | None) -> dict[str, str] | None:
        if value is None:
            return None
        if set(value) - {"note", "summary"}:
            raise ValueError("note_bundle supports only note and summary")
        if sum(len(item) for item in value.values()) > 4096:
            raise ValueError("note_bundle is limited to 4096 characters")
        return value


class VaultGovernanceHistoryResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    reports: list[dict[str, Any]]


def build_vault_governance_router(
    authorize_request: AuthorizeVaultGovernanceRequest | None = None,
) -> APIRouter:
    """Build the public ``/v1/vault-governance`` router."""

    router = APIRouter(prefix="/v1/vault-governance", tags=["vault-governance"])

    async def context_dependency(request: Request) -> AuthorizedVaultGovernanceContext:
        callback = authorize_request or getattr(
            request.app.state, "vault_governance_authorize_request", None
        )
        if callback is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Vault governance API is not mounted with an authorization dependency",
            )
        raw = callback(request)
        context = await raw if inspect.isawaitable(raw) else raw
        if not isinstance(context, AuthorizedVaultGovernanceContext):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Vault governance authorization dependency returned an invalid context",
            )
        return _validate_context(context)

    @router.get("/policy")
    async def policy(request: Request) -> dict[str, Any]:
        context = await context_dependency(request)
        _require_read_role(context)
        return {
            "tenant_id": context.tenant_id,
            "enabled": context.config.rag_vault_governance_enabled,
            "policy": load_agent_schema_policy(),
        }

    @router.post("/reports")
    async def report(body: VaultGovernanceRequest, request: Request) -> dict[str, Any]:
        context = await context_dependency(request)
        if body.materialize or body.source == "snapshot_export":
            _require_run_role(context)
        else:
            _require_read_role(context)
        if context.config.rag_vault_governance_enabled:
            _require_durable_store(context)
        try:
            payload = await _run_governance(context, body)
            if context.config.rag_vault_governance_enabled:
                _require_durable_store(context)
                report_id = _report_id(payload)
                try:
                    await _persist_report(context, report_id=report_id, body=body, payload=payload)
                except Exception as exc:
                    raise HTTPException(
                        status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                        detail="Vault governance audit store unavailable",
                    ) from exc
                payload = _report_response(context, report_id=report_id, payload=payload)
            return payload
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    @router.get("/reports", response_model=VaultGovernanceHistoryResponse)
    async def history(
        request: Request,
        limit: int = Query(default=20, ge=1, le=100),
    ) -> VaultGovernanceHistoryResponse:
        context = await context_dependency(request)
        _require_read_role(context)
        _require_durable_store(context)
        return VaultGovernanceHistoryResponse(
            reports=await _load_reports(context, report_id=None, limit=limit)
        )

    @router.get("/reports/{report_id}")
    async def reload_report(report_id: str, request: Request) -> dict[str, Any]:
        context = await context_dependency(request)
        _require_read_role(context)
        _require_durable_store(context)
        reports = await _load_reports(context, report_id=report_id, limit=1)
        if not reports:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Vault governance report not found",
            )
        return {"report": reports[0], "reloaded": True}

    return router


def _validate_context(
    context: AuthorizedVaultGovernanceContext,
) -> AuthorizedVaultGovernanceContext:
    tenant_id = assert_tenant_scope(context.tenant_id)
    if not context.subject_id.strip():
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Subject is required")
    return AuthorizedVaultGovernanceContext(
        config=context.config,
        tenant_id=tenant_id,
        subject_id=context.subject_id.strip(),
        pool=context.pool,
        roles=context.roles,
        is_admin=context.is_admin,
        collection=context.collection,
        repository=context.repository,
    )


def _normalized_roles(context: AuthorizedVaultGovernanceContext) -> set[str]:
    roles = {role.strip().lower() for role in context.roles if role.strip()}
    if context.is_admin:
        roles.add("admin")
    return roles


def _require_read_role(context: AuthorizedVaultGovernanceContext) -> None:
    if not context.is_admin and _normalized_roles(context).isdisjoint(_READ_ROLES):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Vault governance access requires an authorized role",
        )


def _require_run_role(context: AuthorizedVaultGovernanceContext) -> None:
    if not context.is_admin and _normalized_roles(context).isdisjoint(_RUN_ROLES):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Vault governance changes require an authorized role",
        )


def _require_durable_store(context: AuthorizedVaultGovernanceContext) -> Any:
    if context.pool is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Vault governance reports require a durable audit store",
        )
    return context.pool


async def _run_governance(
    context: AuthorizedVaultGovernanceContext, body: VaultGovernanceRequest
) -> dict[str, Any]:
    if not context.config.rag_vault_governance_enabled:
        return {
            "tenant_id": context.tenant_id,
            "enabled": False,
            "status": "disabled",
            "report": {
                "passed": None,
                "status": "disabled",
                "rules_applied": [],
                "violations": {},
                "summary": {"total_issues": 0, "issues_by_type": {}},
            },
        }

    tenant_vault = safe_vault_path(Path(context.config.rag_vault_export_dir), context.tenant_id)
    await to_thread(_ensure_tenant_vault_safe, tenant_vault)
    materialized: dict[str, Any] | None = None
    if body.source == "snapshot_export":
        if not context.config.rag_vault_export_enabled:
            raise ValueError("Snapshot vault governance requires rag_vault_export_enabled")
        repository = context.repository or AsyncPGWikiExportSnapshotRepository(
            context.config, pool=context.pool
        )
        snapshot = await repository.load_snapshot(
            context.tenant_id, body.collection or context.collection
        )
        if snapshot.tenant_id != context.tenant_id:
            raise ValueError("Vault snapshot contains data from another tenant")
        if (
            len(snapshot.documents) > _SNAPSHOT_DOCUMENT_LIMIT
            or len(snapshot.chunks) > _SNAPSHOT_CHUNK_LIMIT
        ):
            raise ValueError("Snapshot vault governance export exceeds API safety limits")
        await VaultExporter(context.config).export_vault(
            snapshot_documents(snapshot), context.config.rag_vault_export_dir
        )
        if body.materialize:
            materialized = VaultGovernance(context.config).materialize_agent_schema(
                tenant_vault,
                tenant_id=context.tenant_id,
                note_bundle=body.note_bundle,
            )
    elif body.materialize:
        materialized = VaultGovernance(context.config).materialize_agent_schema(
            tenant_vault,
            tenant_id=context.tenant_id,
            note_bundle=body.note_bundle,
        )

    report = VaultGovernance(context.config).enforce_policy(
        tenant_vault, _rules_payload(body.rules)
    )
    binding = build_eval_gate_binding(
        config=context.config,
        tenant_id=context.tenant_id,
        corpus_id=f"vault-governance:{context.tenant_id}:{body.collection or context.collection}",
        corpus_revision=_corpus_revision(body=body, report=report),
        corpus_dir=tenant_vault if tenant_vault.exists() else None,
    )
    return {
        "tenant_id": context.tenant_id,
        "subject_id": context.subject_id,
        "enabled": True,
        "status": "pass" if report.get("passed") is True else "fail",
        "source": body.source,
        "capability_id": _CAPABILITY_ID,
        "feature_id": _FEATURE_ID,
        "identities": {
            **binding.to_dict(),
            "agent_schema_contract_version": AGENT_SCHEMA_CONTRACT_VERSION,
        },
        "materialized": _sanitize_materialized(materialized),
        "vault": {"tenant_id": context.tenant_id},
        "report": report,
    }


def _rules_payload(rules: VaultGovernanceRules) -> dict[str, Any]:
    payload = rules.model_dump(exclude_none=True)
    payload.pop("forbidden_tag_patterns", None)
    return payload


def _safe_token(value: str, field: str) -> str:
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field} values must be non-empty")
    if len(stripped) > 80:
        raise ValueError(f"{field} values are limited to 80 characters")
    if any(char in stripped for char in ("/", "\\", "\x00", "\n", "\r")):
        raise ValueError(f"{field} values must be simple tokens")
    return stripped


def _ensure_tenant_vault_safe(path: Path) -> None:
    if path.exists() and not path.is_dir():
        raise ValueError("Configured tenant vault path must be a directory")
    if path.exists() and any(entry.is_symlink() for entry in path.rglob("*")):
        raise ValueError("Configured tenant vault path contains symbolic links")


def _sanitize_materialized(value: dict[str, Any] | None) -> dict[str, Any] | None:
    if value is None:
        return None
    sanitized = dict(value)
    sanitized.pop("path", None)
    return sanitized


async def _persist_report(
    context: AuthorizedVaultGovernanceContext,
    *,
    report_id: str,
    body: VaultGovernanceRequest,
    payload: dict[str, Any],
) -> None:
    pool = _require_durable_store(context)
    stored = _stored_report_payload(context, report_id=report_id, body=body, payload=payload)
    await pool.execute(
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
        "vault_governance.report.run",
        report_id,
        context.subject_id,
        payload["status"],
        json.dumps(stored, sort_keys=True),
    )


async def _load_reports(
    context: AuthorizedVaultGovernanceContext,
    *,
    report_id: str | None,
    limit: int,
) -> list[dict[str, Any]]:
    pool = _require_durable_store(context)
    try:
        rows = await pool.fetch(
            """
            SELECT event_id, actor, outcome, metadata, created_at
            FROM rag_audit_events
            WHERE tenant_id = $1
              AND metadata->>'contract' = $2
              AND ($3::text IS NULL OR event_id = $3)
            ORDER BY created_at DESC, event_id DESC
            LIMIT $4
            """,
            context.tenant_id,
            _REPORT_CONTRACT,
            report_id,
            limit,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Vault governance audit store unavailable",
        ) from exc
    return [_row_to_stored_report(row) for row in rows]


def _stored_report_payload(
    context: AuthorizedVaultGovernanceContext,
    *,
    report_id: str,
    body: VaultGovernanceRequest,
    payload: dict[str, Any],
) -> dict[str, Any]:
    return dict(
        redact_governance_value(
            {
                "contract": _REPORT_CONTRACT,
                "action_version": _REPORT_ACTION_VERSION,
                "report_id": report_id,
                "tenant_id": context.tenant_id,
                "subject_id": context.subject_id,
                "roles": sorted(_normalized_roles(context)),
                "capability_id": _CAPABILITY_ID,
                "feature_id": _FEATURE_ID,
                "request": {
                    "source": body.source,
                    "collection": body.collection or context.collection,
                    "materialize": body.materialize,
                    "rules": _rules_payload(body.rules),
                    "note_bundle_present": bool(body.note_bundle),
                },
                "report": payload,
            }
        )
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
    return dict(redact_governance_value(payload))


def _report_response(
    context: AuthorizedVaultGovernanceContext,
    *,
    report_id: str,
    payload: dict[str, Any],
) -> dict[str, Any]:
    response = dict(payload)
    response["report_id"] = report_id
    response["action_version"] = _REPORT_ACTION_VERSION
    response["persisted"] = True
    response["tenant_id"] = context.tenant_id
    response["subject_id"] = context.subject_id
    return dict(redact_governance_value(response))


def _report_id(payload: dict[str, Any]) -> str:
    return f"vault-governance-report:{payload['status']}:{uuid.uuid4()}"


def _corpus_revision(*, body: VaultGovernanceRequest, report: dict[str, Any]) -> str:
    summary = report.get("summary", {})
    return json.dumps(
        {
            "source": body.source,
            "summary": summary,
            "rules": _rules_payload(body.rules),
        },
        sort_keys=True,
        default=str,
    )


def _row_get(row: Any, key: str, default: Any = None) -> Any:
    try:
        return row[key]
    except (KeyError, TypeError, IndexError):
        getter = getattr(row, "get", None)
        if getter is not None:
            return getter(key, default)
        return default


router = build_vault_governance_router()


__all__ = ["AuthorizedVaultGovernanceContext", "build_vault_governance_router"]
