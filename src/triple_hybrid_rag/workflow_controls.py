"""Safe controls for durable workflow backends and job state."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any
from urllib.parse import urlsplit, urlunsplit
from uuid import UUID

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.tenant import TenantScopedPool
from triple_hybrid_rag.workflows import (
    AsyncDBWorkflowJobStore,
    LocalDBWorkflowRunner,
    WorkflowDefinition,
    WorkflowJobState,
    WorkflowStep,
    workflow_state_from_row,
)

_AGENT_DB_ENV_KEYS: tuple[str, ...] = ("THR_AGENT_DATABASE_URL", "THR_WORKFLOW_DATABASE_URL")
_AGENT_DB_CONFIG_KEYS: tuple[str, ...] = (
    "rag_agent_database_url",
    "agent_database_url",
    "rag_workflow_database_url",
    "workflow_database_url",
)
_TERMINAL_STATUSES = {"completed", "failed", "cancelled"}


@dataclass(frozen=True)
class WorkflowDatabaseResolution:
    """Resolved durable workflow database source without exposing credentials."""

    source: str
    configured: bool
    separate_database_configured: bool
    redacted_url: str
    fingerprint: str | None
    value: str

    def public_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "configured": self.configured,
            "separate_database_configured": self.separate_database_configured,
            "redacted_url": self.redacted_url,
            "fingerprint": self.fingerprint,
        }


@dataclass(frozen=True)
class WorkflowBackendStatus:
    """Public workflow backend status. Verification is explicit and non-credentialed."""

    provider: str
    workflow_database: WorkflowDatabaseResolution
    durable_store_configured: bool
    temporal_configured: bool
    temporal_sdk_available: bool
    temporal_namespace: str
    temporal_task_queue: str
    verified_connection: bool = False
    verified_isolation: bool = False
    verification_error_type: str | None = None
    job_count: int | None = None

    def public_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "workflow_database": self.workflow_database.public_dict(),
            "durable_store_configured": self.durable_store_configured,
            "temporal_configured": self.temporal_configured,
            "temporal_sdk_available": self.temporal_sdk_available,
            "temporal_namespace": self.temporal_namespace,
            "temporal_task_queue": self.temporal_task_queue,
            "verified_connection": self.verified_connection,
            "verified_isolation": self.verified_isolation,
            "verification_error_type": self.verification_error_type,
            "job_count": self.job_count,
            "note": (
                "configured status does not prove database isolation; verified_isolation remains false "
                "until an isolation-specific live check is run"
            ),
        }


def resolve_workflow_database(
    config: RAGConfig,
    *,
    environ: Mapping[str, str] | None = None,
) -> WorkflowDatabaseResolution:
    """Resolve the DB used for durable workflow controls without adding config fields."""

    env = environ if environ is not None else os.environ
    primary = str(getattr(config, "database_url", "") or "").strip()
    for key in _AGENT_DB_ENV_KEYS:
        value = str(env.get(key, "") or "").strip()
        if value:
            return _database_resolution(key, value, primary=primary)
    for key in _AGENT_DB_CONFIG_KEYS:
        value = str(getattr(config, key, "") or "").strip()
        if value:
            return _database_resolution(key, value, primary=primary)
    return _database_resolution("database_url", primary, primary=primary)


async def workflow_backend_status(
    config: RAGConfig,
    *,
    pool: Any | None = None,
    tenant_id: str | None = None,
    verify: bool = False,
    environ: Mapping[str, str] | None = None,
) -> WorkflowBackendStatus:
    """Return safe workflow backend status, optionally proving DB reachability."""

    resolution = resolve_workflow_database(config, environ=environ)
    provider = str(getattr(config, "rag_workflow_provider", "db") or "db").strip() or "db"
    temporal_address = str(getattr(config, "temporal_address", "") or "").strip()
    status = WorkflowBackendStatus(
        provider=provider,
        workflow_database=resolution,
        durable_store_configured=bool(pool is not None or resolution.configured),
        temporal_configured=provider == "temporal" and bool(temporal_address),
        temporal_sdk_available=_temporal_sdk_available(),
        temporal_namespace=str(getattr(config, "temporal_namespace", "default") or "default"),
        temporal_task_queue=str(
            getattr(config, "temporal_task_queue", "triple-hybrid-rag") or "triple-hybrid-rag"
        ),
    )
    if not verify:
        return status
    if pool is None:
        return WorkflowBackendStatus(
            **{
                **status.__dict__,
                "verified_connection": False,
                "verification_error_type": "MissingWorkflowPool",
            }
        )
    try:
        job_count = await count_workflow_jobs(pool, tenant_id=tenant_id)
    except Exception as exc:
        return WorkflowBackendStatus(
            **{
                **status.__dict__,
                "verified_connection": False,
                "verification_error_type": type(exc).__name__,
            }
        )
    return WorkflowBackendStatus(
        **{**status.__dict__, "verified_connection": True, "job_count": job_count}
    )


async def list_workflow_jobs(
    pool: Any,
    *,
    tenant_id: str,
    limit: int = 50,
) -> list[WorkflowJobState]:
    """List tenant-scoped durable workflow jobs from the canonical table."""

    limit = max(1, min(int(limit), 200))
    async with _acquire(pool, tenant_id=tenant_id) as conn:
        rows = await conn.fetch(
            """
            SELECT job_id, tenant_id, workflow_name, status, active_step,
                   completed_steps, payload, metadata, attempts, error, max_attempts,
                   idempotency_key, lease_owner, lease_expires_at,
                   last_heartbeat_at, checkpoint_version
            FROM rag_workflow_jobs
            WHERE tenant_id = $1
            ORDER BY updated_at DESC NULLS LAST, job_id DESC
            LIMIT $2
            """,
            tenant_id,
            limit,
        )
    return [workflow_state_from_row(row) for row in rows]


async def count_workflow_jobs(pool: Any | None, *, tenant_id: str | None = None) -> int | None:
    """Count workflow jobs only when a real pool/connection was supplied."""

    if pool is None:
        return None
    async with _acquire(pool, tenant_id=tenant_id) as conn:
        if tenant_id is None:
            value = await conn.fetchval("SELECT COUNT(*) FROM rag_workflow_jobs")
        else:
            value = await conn.fetchval(
                "SELECT COUNT(*) FROM rag_workflow_jobs WHERE tenant_id = $1", tenant_id
            )
    return int(value or 0)


def workflow_runner_for_pool(
    pool: Any, *, definitions: tuple[WorkflowDefinition, ...] = ()
) -> LocalDBWorkflowRunner:
    """Build a local DB runner over the canonical workflow job store."""

    return LocalDBWorkflowRunner(
        job_store=AsyncDBWorkflowJobStore(pool),
        definitions=list(definitions) if definitions else None,
    )


def adhoc_workflow_definition(workflow_name: str, steps: tuple[str, ...]) -> WorkflowDefinition:
    """Build a bounded ad-hoc workflow definition for submit/status controls."""

    safe_name = _safe_identifier(workflow_name, field="workflow_name")
    safe_steps = tuple(_safe_identifier(step, field="step") for step in steps)
    if not safe_steps:
        safe_steps = ("execute",)
    return WorkflowDefinition(
        name=safe_name,
        steps=tuple(WorkflowStep(step) for step in safe_steps),
        description="Operator-submitted durable workflow job.",
    )


def workflow_state_public(state: WorkflowJobState) -> dict[str, Any]:
    """Serialize workflow state for CLI/API without exposing secret-like metadata."""

    return {
        "job_id": state.job_id,
        "tenant_id": state.tenant_id,
        "workflow_name": state.workflow_name,
        "status": state.status,
        "active_step": state.active_step,
        "completed_steps": list(state.completed_steps),
        "attempts": dict(state.attempts),
        "error": state.error,
        "max_attempts": state.max_attempts,
        "lease_owner": state.lease_owner,
        "lease_expires_at": _iso(state.lease_expires_at),
        "last_heartbeat_at": _iso(state.last_heartbeat_at),
        "checkpoint_version": state.checkpoint_version,
        "payload": _redact_mapping(state.payload),
        "metadata": _redact_mapping(state.metadata),
        "terminal": state.status in _TERMINAL_STATUSES,
    }


async def submit_workflow_job(
    pool: Any,
    *,
    tenant_id: str,
    workflow_name: str,
    payload: Mapping[str, Any],
    metadata: Mapping[str, Any] | None = None,
    job_id: str | None = None,
    idempotency_key: str | None = None,
    steps: tuple[str, ...] = (),
) -> WorkflowJobState:
    """Persist a pending workflow job without executing effects."""

    definition = adhoc_workflow_definition(workflow_name, steps)
    runner = workflow_runner_for_pool(pool, definitions=(definition,))
    return await runner.submit_workflow(
        definition.name,
        _json_mapping(payload, field="payload"),
        tenant_id=_safe_identifier(tenant_id, field="tenant_id"),
        job_id=_safe_optional_identifier(job_id, field="job_id"),
        metadata=_json_mapping(metadata or {}, field="metadata"),
        idempotency_key=_safe_optional_identifier(idempotency_key, field="idempotency_key"),
    )


async def get_workflow_job(pool: Any, *, tenant_id: str, job_id: str) -> WorkflowJobState | None:
    runner = workflow_runner_for_pool(pool)
    return await runner.get_status(_safe_identifier(job_id, field="job_id"), tenant_id=tenant_id)


async def cancel_workflow_job(
    pool: Any, *, tenant_id: str, job_id: str, reason: str = "cancelled"
) -> WorkflowJobState:
    runner = workflow_runner_for_pool(pool)
    return await runner.cancel_workflow(
        _safe_identifier(job_id, field="job_id"),
        tenant_id=_safe_identifier(tenant_id, field="tenant_id"),
        reason=str(reason or "cancelled")[:500],
    )


async def retry_workflow_job(pool: Any, *, tenant_id: str, job_id: str) -> WorkflowJobState:
    runner = workflow_runner_for_pool(pool)
    return await runner.retry_workflow(
        _safe_identifier(job_id, field="job_id"),
        tenant_id=_safe_identifier(tenant_id, field="tenant_id"),
    )


def _database_resolution(source: str, value: str, *, primary: str) -> WorkflowDatabaseResolution:
    return WorkflowDatabaseResolution(
        source=source,
        configured=bool(value),
        separate_database_configured=bool(value and source != "database_url" and value != primary),
        redacted_url=_redact_database_url(value),
        fingerprint=_fingerprint(value) if value else None,
        value=value,
    )


def _temporal_sdk_available() -> bool:
    try:
        import temporalio.client  # noqa: F401
    except ImportError:
        return False
    return True


def _redact_database_url(value: str) -> str:
    if not value:
        return ""
    try:
        parts = urlsplit(value)
    except ValueError:
        return "<invalid-url>"
    if not parts.scheme or not parts.netloc:
        return "<configured>"
    hostname = parts.hostname or ""
    port = f":{parts.port}" if parts.port else ""
    username = "***" if parts.username else ""
    userinfo = f"{username}@" if username else ""
    return urlunsplit((parts.scheme, f"{userinfo}{hostname}{port}", parts.path, "", ""))


def _fingerprint(value: str) -> str:
    return "sha256:" + hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


def _safe_identifier(value: str, *, field: str) -> str:
    candidate = str(value or "").strip()
    if not candidate:
        raise ValueError(f"{field} is required")
    if not all(char.isalnum() or char in "_.:-" for char in candidate):
        raise ValueError(
            f"{field} may only contain letters, digits, underscore, dot, colon, or dash"
        )
    return candidate


def _safe_optional_identifier(value: str | None, *, field: str) -> str | None:
    if value is None:
        return None
    return _safe_identifier(value, field=field)


def _json_mapping(value: Mapping[str, Any], *, field: str) -> dict[str, Any]:
    try:
        json.dumps(value, default=_json_default)
    except TypeError as exc:
        raise ValueError(f"{field} must be JSON-serializable") from exc
    return dict(value)


def _json_default(value: object) -> object:
    if isinstance(value, datetime | date):
        return value.isoformat()
    if isinstance(value, UUID):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _redact_mapping(value: Mapping[str, Any]) -> dict[str, Any]:
    return {str(key): _redact_value(str(key), item) for key, item in value.items()}


def _redact_value(key: str, value: Any) -> Any:
    lowered = key.lower()
    if any(
        secret in lowered
        for secret in ("secret", "token", "api_key", "apikey", "password", "credential")
    ):
        return "<redacted>"
    if isinstance(value, Mapping):
        return _redact_mapping(value)
    if isinstance(value, list):
        return [_redact_value(key, item) for item in value]
    if isinstance(value, tuple):
        return [_redact_value(key, item) for item in value]
    return value


def _iso(value: datetime | None) -> str | None:
    return value.isoformat() if value is not None else None


class _ConnectionContext:
    def __init__(self, pool: Any, *, tenant_id: str | None) -> None:
        self._pool = pool
        self._tenant_id = tenant_id
        self._manager: Any | None = None
        self._conn: Any | None = None

    async def __aenter__(self) -> Any:
        pool = self._pool
        if hasattr(pool, "for_tenant") and self._tenant_id is not None:
            self._manager = pool.for_tenant(self._tenant_id).acquire()
            self._conn = await self._manager.__aenter__()
            return self._conn
        if isinstance(pool, TenantScopedPool):
            self._manager = pool.acquire()
            self._conn = await self._manager.__aenter__()
            return self._conn
        if hasattr(pool, "acquire"):
            self._manager = pool.acquire()
            self._conn = await self._manager.__aenter__()
            return self._conn
        return pool

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._manager is not None:
            await self._manager.__aexit__(exc_type, exc, tb)


def _acquire(pool: Any, *, tenant_id: str | None) -> _ConnectionContext:
    return _ConnectionContext(pool, tenant_id=tenant_id)
