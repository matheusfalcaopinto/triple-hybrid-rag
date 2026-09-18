"""Durable cold-path workflow contracts and local DB-backed runner.

The module defines a lightweight workflow seam for long-running ingestion and
maintenance jobs. The default runner persists all job state through an async DB
pool so tests and development can resume work without Temporal or an external
worker service.
"""

from __future__ import annotations

import asyncio
import importlib
import inspect
import json
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, timedelta
from typing import Any
from uuid import UUID, uuid4

from triple_hybrid_rag.policy import RuntimeBudget

COLD_PATH_JOB_STEPS: tuple[str, ...] = (
    "parse",
    "ocr",
    "chunk",
    "embed",
    "store",
    "extract",
    "resolve",
    "promote",
    "summarize",
    "reindex",
    "repair",
    "delete",
)

WORKFLOW_STATUS_PENDING = "pending"
WORKFLOW_STATUS_RUNNING = "running"
WORKFLOW_STATUS_COMPLETED = "completed"
WORKFLOW_STATUS_FAILED = "failed"
WORKFLOW_STATUS_CANCELLED = "cancelled"
_LEGACY_DASHBOARD_INGESTION_WORKFLOW_NAME = "dashboard_ingestion"
_LEGACY_DASHBOARD_PROCESSING_STATUS = "processing"
_CLAIMABLE_WORKFLOW_STATUSES = {
    WORKFLOW_STATUS_PENDING,
    WORKFLOW_STATUS_RUNNING,
    WORKFLOW_STATUS_FAILED,
}

STEP_EFFECT_REPLAY_SAFE = "replay_safe"
STEP_EFFECT_IDEMPOTENT = "idempotent"
STEP_EFFECT_REQUIRES_RECONCILIATION = "requires_reconciliation"

STEP_EFFECT_STATUS_INTENT = "intent"
STEP_EFFECT_STATUS_COMPLETED = "completed"
STEP_EFFECT_STATUS_UNCERTAIN = "uncertain"
STEP_EFFECT_STATUS_RECONCILED = "reconciled"
STEP_EFFECT_STATUS_REQUIRES_INTERVENTION = "requires_intervention"
_STEP_EFFECT_SKIP_HANDLER = "__skip_step_handler__"

WorkflowStepHandler = Callable[["WorkflowJobState", str], Awaitable[Mapping[str, Any] | None]]


@dataclass(frozen=True)
class WorkflowStep:
    """One durable step in a cold-path workflow."""

    name: str
    max_attempts: int | None = None
    handler: WorkflowStepHandler | None = None
    effect_mode: str = STEP_EFFECT_REPLAY_SAFE
    reconcile_handler: WorkflowStepHandler | None = None


@dataclass(frozen=True)
class WorkflowDefinition:
    """Contract describing an executable workflow and its ordered steps."""

    name: str
    steps: tuple[WorkflowStep, ...]
    description: str = ""


@dataclass
class WorkflowJobState:
    """Persisted state for one workflow job."""

    job_id: str
    tenant_id: str
    workflow_name: str
    payload: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    status: str = WORKFLOW_STATUS_PENDING
    active_step: str | None = None
    completed_steps: list[str] = field(default_factory=list)
    attempts: dict[str, int] = field(default_factory=dict)
    error: str | None = None
    max_attempts: int = 3
    lease_owner: str | None = None
    lease_expires_at: datetime | None = None
    last_heartbeat_at: datetime | None = None
    checkpoint_version: int = 0
    claimed_existing: bool = field(default=False, repr=False, compare=False)

    def mark_completed(self, step: str) -> None:
        """Record a completed step once, preserving first-completion order."""

        if step not in self.completed_steps:
            self.completed_steps.append(step)

    def next_attempt(self, step: str) -> int:
        """Increment and return the durable attempt counter for a step."""

        attempt = self.attempts.get(step, 0) + 1
        self.attempts[step] = attempt
        return attempt


@dataclass(frozen=True)
class WorkflowJobResult:
    """Result returned by a workflow runner."""

    success: bool
    state: WorkflowJobState
    error: str | None = None


class WorkflowConflictError(RuntimeError):
    """Raised when a workflow submission collides with an existing durable job."""

    def __init__(
        self,
        *,
        reason: str,
        job_id: str,
        existing_workflow_name: str,
        requested_workflow_name: str,
    ) -> None:
        if existing_workflow_name == requested_workflow_name:
            message = (
                f"workflow job {job_id} already has a different submission identity "
                f"for {existing_workflow_name}"
            )
        else:
            message = (
                f"workflow job {job_id} already belongs to {existing_workflow_name}; "
                f"cannot use it for {requested_workflow_name}"
            )
        super().__init__(message)
        self.reason = reason
        self.job_id = job_id
        self.existing_workflow_name = existing_workflow_name
        self.requested_workflow_name = requested_workflow_name


def _is_claimable_workflow_status(*, workflow_name: str, status: str) -> bool:
    if status in _CLAIMABLE_WORKFLOW_STATUSES:
        return True
    return (
        workflow_name == _LEGACY_DASHBOARD_INGESTION_WORKFLOW_NAME
        and status == _LEGACY_DASHBOARD_PROCESSING_STATUS
    )


class WorkflowJobStore:
    """Async persistence seam for workflow job state."""

    async def get(
        self,
        job_id: str,
        *,
        tenant_id: str | None = None,
    ) -> WorkflowJobState | None:
        """Return stored state for a job."""

        _ = tenant_id
        raise RuntimeError(f"WorkflowJobStore.get is not implemented for {type(self).__name__}")

    async def save(self, state: WorkflowJobState) -> None:
        """Persist a complete job-state snapshot."""

        raise RuntimeError(f"WorkflowJobStore.save is not implemented for {type(self).__name__}")

    async def find_by_idempotency_key(
        self,
        *,
        tenant_id: str,
        workflow_name: str,
        idempotency_key: str,
    ) -> WorkflowJobState | None:
        """Return an existing job for an idempotent workflow submission."""

        _ = (tenant_id, workflow_name, idempotency_key)
        return None

    async def claim_or_get_by_idempotency_key(
        self,
        state: WorkflowJobState,
        *,
        idempotency_key: str,
    ) -> WorkflowJobState:
        """Atomically claim a workflow idempotency key or return its existing job."""

        existing = await self.find_by_idempotency_key(
            tenant_id=state.tenant_id,
            workflow_name=state.workflow_name,
            idempotency_key=idempotency_key,
        )
        if existing is not None:
            existing.claimed_existing = True
            return existing
        await self.save(state)
        return state

    async def claim_or_get_submission(
        self,
        state: WorkflowJobState,
        *,
        idempotency_key: str | None = None,
    ) -> WorkflowJobState:
        """Atomically claim a workflow job submission or return the existing claim."""

        if idempotency_key:
            state.metadata.setdefault("idempotency_key", idempotency_key)
            existing = await self.find_by_idempotency_key(
                tenant_id=state.tenant_id,
                workflow_name=state.workflow_name,
                idempotency_key=idempotency_key,
            )
            if existing is not None:
                existing.claimed_existing = True
                return existing
        existing = await self.get(state.job_id, tenant_id=state.tenant_id)
        if existing is not None:
            existing.claimed_existing = True
            return existing
        await self.save(state)
        return state

    async def save_temporal_update(
        self,
        state: WorkflowJobState,
        *,
        merge: Callable[[WorkflowJobState], WorkflowJobState],
    ) -> WorkflowJobState:
        """Persist a Temporal-owned state update after merging with the latest durable row."""

        latest = await self.get(state.job_id, tenant_id=state.tenant_id)
        merged = merge(latest or state)
        await self.save(merged)
        refreshed = await self.get(merged.job_id, tenant_id=merged.tenant_id)
        return refreshed or merged

    async def claim_lease(
        self,
        state: WorkflowJobState,
        *,
        lease_owner: str,
        lease_ttl: timedelta,
    ) -> WorkflowJobState | None:
        """Claim an executable job lease when no active worker owns it."""

        now = datetime.now(UTC)
        if not _is_claimable_workflow_status(
            workflow_name=state.workflow_name,
            status=state.status,
        ):
            return None
        if (
            state.lease_owner
            and state.lease_owner != lease_owner
            and state.lease_expires_at is not None
            and _as_utc(state.lease_expires_at) > now
        ):
            return None
        state.lease_owner = lease_owner
        state.lease_expires_at = now + lease_ttl
        state.last_heartbeat_at = now
        state.checkpoint_version += 1
        await self.save(state)
        return state

    async def renew_lease(
        self,
        state: WorkflowJobState,
        *,
        lease_owner: str,
        lease_ttl: timedelta,
    ) -> WorkflowJobState:
        """Extend an active worker lease."""

        if state.lease_owner not in {None, lease_owner}:
            raise RuntimeError("Workflow job lease is owned by another worker")
        now = datetime.now(UTC)
        state.lease_owner = lease_owner
        state.lease_expires_at = now + lease_ttl
        state.last_heartbeat_at = now
        state.checkpoint_version += 1
        await self.save(state)
        return state

    async def release_lease(self, state: WorkflowJobState, *, lease_owner: str) -> WorkflowJobState:
        """Release a worker lease after terminal state persistence."""

        if state.lease_owner not in {None, lease_owner}:
            raise RuntimeError("Workflow job lease is owned by another worker")
        state.lease_owner = None
        state.lease_expires_at = None
        await self.save(state)
        return state


def _json_default(value: object) -> object:
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, UUID):
        return str(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _json_payload(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=_json_default)


class AsyncDBWorkflowJobStore(WorkflowJobStore):
    """Workflow job store backed by an async DB pool or connection."""

    def __init__(self, pool: Any) -> None:
        self.pool = pool

    async def get(
        self,
        job_id: str,
        *,
        tenant_id: str | None = None,
    ) -> WorkflowJobState | None:
        """Load one workflow job state by tenant and id when tenant is known."""

        async with _acquire_connection(self.pool, tenant_id=tenant_id) as conn:
            if tenant_id is not None:
                row = await conn.fetchrow(
                    """
                    SELECT job_id, tenant_id, workflow_name, status, active_step,
                           completed_steps, payload, metadata, attempts, error, max_attempts,
                           idempotency_key, lease_owner, lease_expires_at,
                           last_heartbeat_at, checkpoint_version
                    FROM rag_workflow_jobs
                    WHERE tenant_id = $1
                      AND job_id = $2
                    """,
                    tenant_id,
                    job_id,
                )
            else:
                row = await conn.fetchrow(
                    """
                    SELECT job_id, tenant_id, workflow_name, status, active_step,
                           completed_steps, payload, metadata, attempts, error, max_attempts,
                           idempotency_key, lease_owner, lease_expires_at,
                           last_heartbeat_at, checkpoint_version
                    FROM rag_workflow_jobs
                    WHERE job_id = $1
                    ORDER BY updated_at DESC
                    LIMIT 1
                    """,
                    job_id,
                )
        if row is None:
            return None
        return workflow_state_from_row(row)

    async def save(self, state: WorkflowJobState) -> None:
        """Upsert one complete workflow job-state snapshot."""

        async with _acquire_connection(self.pool, tenant_id=state.tenant_id) as conn:
            row = await conn.fetchrow(
                """
                INSERT INTO rag_workflow_jobs (
                    job_id, tenant_id, workflow_name, status, active_step,
                    completed_steps, payload, metadata, attempts, error,
                    max_attempts, idempotency_key, lease_owner, lease_expires_at,
                    last_heartbeat_at, checkpoint_version, updated_at
                )
                VALUES ($1, $2, $3, $4, $5, $6::jsonb, $7::jsonb, $8::jsonb,
                        $9::jsonb, $10, $11, $12, $13, $14, $15, $16,
                        CURRENT_TIMESTAMP)
                ON CONFLICT (tenant_id, job_id) DO UPDATE SET
                    tenant_id = EXCLUDED.tenant_id,
                    workflow_name = EXCLUDED.workflow_name,
                    status = EXCLUDED.status,
                    active_step = EXCLUDED.active_step,
                    completed_steps = EXCLUDED.completed_steps,
                    payload = EXCLUDED.payload,
                    metadata = EXCLUDED.metadata,
                    attempts = EXCLUDED.attempts,
                    error = EXCLUDED.error,
                    max_attempts = EXCLUDED.max_attempts,
                    idempotency_key = EXCLUDED.idempotency_key,
                    lease_owner = EXCLUDED.lease_owner,
                    lease_expires_at = EXCLUDED.lease_expires_at,
                    last_heartbeat_at = EXCLUDED.last_heartbeat_at,
                    checkpoint_version = rag_workflow_jobs.checkpoint_version + 1,
                    updated_at = EXCLUDED.updated_at
                WHERE rag_workflow_jobs.workflow_name = EXCLUDED.workflow_name
                  AND (
                    (
                    EXCLUDED.lease_owner IS NULL
                    AND (
                        rag_workflow_jobs.lease_owner IS NULL
                        OR rag_workflow_jobs.lease_expires_at <= CURRENT_TIMESTAMP
                    )
                    )
                    OR (
                    EXCLUDED.lease_owner IS NOT NULL
                    AND rag_workflow_jobs.lease_owner = EXCLUDED.lease_owner
                    AND rag_workflow_jobs.lease_expires_at > CURRENT_TIMESTAMP
                    )
                  )
                RETURNING job_id, tenant_id, workflow_name, status, active_step,
                          completed_steps, payload, metadata, attempts, error, max_attempts,
                          idempotency_key, lease_owner, lease_expires_at,
                          last_heartbeat_at, checkpoint_version
                """,
                state.job_id,
                state.tenant_id,
                state.workflow_name,
                state.status,
                state.active_step,
                _json_payload(state.completed_steps),
                _json_payload(state.payload),
                _json_payload(state.metadata),
                _json_payload(state.attempts),
                state.error,
                state.max_attempts,
                _state_idempotency_key(state),
                state.lease_owner,
                state.lease_expires_at,
                state.last_heartbeat_at,
                state.checkpoint_version,
            )
        if row is None:
            existing = await self.get(state.job_id, tenant_id=state.tenant_id)
            if existing is not None and existing.workflow_name != state.workflow_name:
                raise WorkflowConflictError(
                    reason="job_id_conflict",
                    job_id=existing.job_id,
                    existing_workflow_name=existing.workflow_name,
                    requested_workflow_name=state.workflow_name,
                )
            raise RuntimeError("Workflow job save failed; lease was lost")
        persisted = workflow_state_from_row(row)
        state.lease_owner = persisted.lease_owner
        state.lease_expires_at = persisted.lease_expires_at
        state.last_heartbeat_at = persisted.last_heartbeat_at
        state.checkpoint_version = persisted.checkpoint_version

    async def find_by_idempotency_key(
        self,
        *,
        tenant_id: str,
        workflow_name: str,
        idempotency_key: str,
    ) -> WorkflowJobState | None:
        """Load a workflow job by tenant, name, and stored idempotency key."""

        async with _acquire_connection(self.pool, tenant_id=tenant_id) as conn:
            row = await conn.fetchrow(
                """
                SELECT job_id, tenant_id, workflow_name, status, active_step,
                       completed_steps, payload, metadata, attempts, error, max_attempts,
                       idempotency_key, lease_owner, lease_expires_at,
                       last_heartbeat_at, checkpoint_version
                FROM rag_workflow_jobs
                WHERE tenant_id = $1
                  AND workflow_name = $2
                  AND idempotency_key = $3
                ORDER BY updated_at DESC
                LIMIT 1
                """,
                tenant_id,
                workflow_name,
                idempotency_key,
            )
            if row is None:
                rows = await conn.fetch(
                    """
                    SELECT job_id, tenant_id, workflow_name, status, active_step,
                           completed_steps, payload, metadata, attempts, error, max_attempts,
                           idempotency_key, lease_owner, lease_expires_at,
                           last_heartbeat_at, checkpoint_version
                    FROM rag_workflow_jobs
                    WHERE tenant_id = $1
                      AND workflow_name = $2
                      AND idempotency_key IS NULL
                      AND metadata->>'idempotency_key' = $3
                    ORDER BY updated_at DESC
                    LIMIT 2
                    """,
                    tenant_id,
                    workflow_name,
                    idempotency_key,
                )
                if len(rows) > 1:
                    raise RuntimeError(
                        "Ambiguous legacy workflow idempotency metadata; run V008 backfill "
                        "and resolve duplicate tenant/workflow/idempotency rows"
                    )
                row = rows[0] if rows else None
        if row is None:
            return None
        return workflow_state_from_row(row)

    async def claim_or_get_by_idempotency_key(
        self,
        state: WorkflowJobState,
        *,
        idempotency_key: str,
    ) -> WorkflowJobState:
        """Atomically claim a tenant/workflow idempotency key using the V008 index."""

        state.metadata.setdefault("idempotency_key", idempotency_key)
        try:
            async with _acquire_connection(self.pool, tenant_id=state.tenant_id) as conn:
                row = await conn.fetchrow(
                    """
                    INSERT INTO rag_workflow_jobs (
                        job_id, tenant_id, workflow_name, status, active_step,
                        completed_steps, payload, metadata, attempts, error,
                        max_attempts, idempotency_key, lease_owner, lease_expires_at,
                        last_heartbeat_at, checkpoint_version, updated_at
                    )
                    VALUES ($1, $2, $3, $4, $5, $6::jsonb, $7::jsonb, $8::jsonb,
                            $9::jsonb, $10, $11, $12, $13, $14, $15, $16,
                            CURRENT_TIMESTAMP)
                    ON CONFLICT (tenant_id, workflow_name, idempotency_key)
                        WHERE idempotency_key IS NOT NULL
                        DO NOTHING
                    RETURNING job_id, tenant_id, workflow_name, status, active_step,
                              completed_steps, payload, metadata, attempts, error, max_attempts,
                              idempotency_key, lease_owner, lease_expires_at,
                              last_heartbeat_at, checkpoint_version
                    """,
                    state.job_id,
                    state.tenant_id,
                    state.workflow_name,
                    state.status,
                    state.active_step,
                    _json_payload(state.completed_steps),
                    _json_payload(state.payload),
                    _json_payload(state.metadata),
                    _json_payload(state.attempts),
                    state.error,
                    state.max_attempts,
                    idempotency_key,
                    state.lease_owner,
                    state.lease_expires_at,
                    state.last_heartbeat_at,
                    state.checkpoint_version,
                )
        except Exception as exc:
            if not _is_unique_violation(exc):
                raise
            existing = await self.get(state.job_id, tenant_id=state.tenant_id)
            if existing is not None and existing.workflow_name != state.workflow_name:
                raise WorkflowConflictError(
                    reason="job_id_conflict",
                    job_id=existing.job_id,
                    existing_workflow_name=existing.workflow_name,
                    requested_workflow_name=state.workflow_name,
                ) from exc
            raise
        if row is not None:
            return workflow_state_from_row(row)
        existing = await self.find_by_idempotency_key(
            tenant_id=state.tenant_id,
            workflow_name=state.workflow_name,
            idempotency_key=idempotency_key,
        )
        if existing is None:
            raise RuntimeError("Workflow idempotency claim conflicted but no durable row was found")
        existing.claimed_existing = True
        return existing

    async def claim_or_get_submission(
        self,
        state: WorkflowJobState,
        *,
        idempotency_key: str | None = None,
    ) -> WorkflowJobState:
        """Atomically claim a durable submission by job id or idempotency key."""

        if idempotency_key:
            state.metadata.setdefault("idempotency_key", idempotency_key)
        try:
            async with _acquire_connection(self.pool, tenant_id=state.tenant_id) as conn:
                row = await conn.fetchrow(
                    """
                    INSERT INTO rag_workflow_jobs (
                        job_id, tenant_id, workflow_name, status, active_step,
                        completed_steps, payload, metadata, attempts, error,
                        max_attempts, idempotency_key, lease_owner, lease_expires_at,
                        last_heartbeat_at, checkpoint_version, updated_at
                    )
                    VALUES ($1, $2, $3, $4, $5, $6::jsonb, $7::jsonb, $8::jsonb,
                            $9::jsonb, $10, $11, $12, $13, $14, $15, $16,
                            CURRENT_TIMESTAMP)
                    ON CONFLICT DO NOTHING
                    RETURNING job_id, tenant_id, workflow_name, status, active_step,
                              completed_steps, payload, metadata, attempts, error, max_attempts,
                              idempotency_key, lease_owner, lease_expires_at,
                              last_heartbeat_at, checkpoint_version
                    """,
                    state.job_id,
                    state.tenant_id,
                    state.workflow_name,
                    state.status,
                    state.active_step,
                    _json_payload(state.completed_steps),
                    _json_payload(state.payload),
                    _json_payload(state.metadata),
                    _json_payload(state.attempts),
                    state.error,
                    state.max_attempts,
                    idempotency_key,
                    state.lease_owner,
                    state.lease_expires_at,
                    state.last_heartbeat_at,
                    state.checkpoint_version,
                )
        except Exception as exc:
            if not _is_unique_violation(exc):
                raise
            return await self._existing_submission_after_conflict(
                state, idempotency_key=idempotency_key
            )
        if row is not None:
            return workflow_state_from_row(row)
        return await self._existing_submission_after_conflict(
            state, idempotency_key=idempotency_key
        )

    async def _existing_submission_after_conflict(
        self,
        state: WorkflowJobState,
        *,
        idempotency_key: str | None,
    ) -> WorkflowJobState:
        existing = await self.get(state.job_id, tenant_id=state.tenant_id)
        if existing is None and idempotency_key:
            existing = await self.find_by_idempotency_key(
                tenant_id=state.tenant_id,
                workflow_name=state.workflow_name,
                idempotency_key=idempotency_key,
            )
        if existing is None:
            raise RuntimeError("Workflow submission claim conflicted but no durable row was found")
        existing.claimed_existing = True
        return existing

    async def save_temporal_update(
        self,
        state: WorkflowJobState,
        *,
        merge: Callable[[WorkflowJobState], WorkflowJobState],
    ) -> WorkflowJobState:
        """Atomically merge a Temporal adapter update into an existing DB row."""

        async with _acquire_connection(self.pool, tenant_id=state.tenant_id) as conn:
            transaction = getattr(conn, "transaction", None)
            if not callable(transaction):
                return await super().save_temporal_update(state, merge=merge)
            async with transaction():
                row = await conn.fetchrow(
                    """
                    SELECT job_id, tenant_id, workflow_name, status, active_step,
                           completed_steps, payload, metadata, attempts, error, max_attempts,
                           idempotency_key, lease_owner, lease_expires_at,
                           last_heartbeat_at, checkpoint_version
                    FROM rag_workflow_jobs
                    WHERE tenant_id = $1
                      AND job_id = $2
                    FOR UPDATE
                    """,
                    state.tenant_id,
                    state.job_id,
                )
                latest = workflow_state_from_row(row) if row is not None else state
                merged = merge(latest)
                saved = await conn.fetchrow(
                    """
                    INSERT INTO rag_workflow_jobs (
                        job_id, tenant_id, workflow_name, status, active_step,
                        completed_steps, payload, metadata, attempts, error,
                        max_attempts, idempotency_key, lease_owner, lease_expires_at,
                        last_heartbeat_at, checkpoint_version, updated_at
                    )
                    VALUES ($1, $2, $3, $4, $5, $6::jsonb, $7::jsonb, $8::jsonb,
                            $9::jsonb, $10, $11, $12, $13, $14, $15, $16,
                            CURRENT_TIMESTAMP)
                    ON CONFLICT (tenant_id, job_id) DO UPDATE SET
                        status = EXCLUDED.status,
                        active_step = EXCLUDED.active_step,
                        completed_steps = EXCLUDED.completed_steps,
                        metadata = EXCLUDED.metadata,
                        attempts = EXCLUDED.attempts,
                        error = EXCLUDED.error,
                        max_attempts = EXCLUDED.max_attempts,
                        idempotency_key = EXCLUDED.idempotency_key,
                        checkpoint_version = rag_workflow_jobs.checkpoint_version + 1,
                        updated_at = EXCLUDED.updated_at
                    WHERE rag_workflow_jobs.workflow_name = EXCLUDED.workflow_name
                    RETURNING job_id, tenant_id, workflow_name, status, active_step,
                              completed_steps, payload, metadata, attempts, error, max_attempts,
                              idempotency_key, lease_owner, lease_expires_at,
                              last_heartbeat_at, checkpoint_version
                    """,
                    merged.job_id,
                    merged.tenant_id,
                    merged.workflow_name,
                    merged.status,
                    merged.active_step,
                    _json_payload(merged.completed_steps),
                    _json_payload(merged.payload),
                    _json_payload(merged.metadata),
                    _json_payload(merged.attempts),
                    merged.error,
                    merged.max_attempts,
                    _state_idempotency_key(merged),
                    merged.lease_owner,
                    merged.lease_expires_at,
                    merged.last_heartbeat_at,
                    merged.checkpoint_version,
                )
        if saved is None:
            existing = await self.get(state.job_id, tenant_id=state.tenant_id)
            if existing is not None and existing.workflow_name != state.workflow_name:
                raise WorkflowConflictError(
                    reason="job_id_conflict",
                    job_id=existing.job_id,
                    existing_workflow_name=existing.workflow_name,
                    requested_workflow_name=state.workflow_name,
                )
            raise RuntimeError("Temporal workflow state update failed")
        return workflow_state_from_row(saved)

    async def claim_lease(
        self,
        state: WorkflowJobState,
        *,
        lease_owner: str,
        lease_ttl: timedelta,
    ) -> WorkflowJobState | None:
        """Atomically claim or reclaim an expired executable workflow lease."""

        async with _acquire_connection(self.pool, tenant_id=state.tenant_id) as conn:
            row = await conn.fetchrow(
                """
                UPDATE rag_workflow_jobs
                SET lease_owner = $3,
                    lease_expires_at = CURRENT_TIMESTAMP + $4::interval,
                    last_heartbeat_at = CURRENT_TIMESTAMP,
                    checkpoint_version = checkpoint_version + 1,
                    updated_at = CURRENT_TIMESTAMP
                WHERE tenant_id = $1
                  AND job_id = $2
                  AND (
                    status IN ('pending', 'running', 'failed')
                    OR (workflow_name = 'dashboard_ingestion' AND status = 'processing')
                  )
                  AND (
                    lease_owner IS NULL
                    OR lease_owner = $3
                    OR lease_expires_at IS NULL
                    OR lease_expires_at <= CURRENT_TIMESTAMP
                  )
                RETURNING job_id, tenant_id, workflow_name, status, active_step,
                          completed_steps, payload, metadata, attempts, error, max_attempts,
                          idempotency_key, lease_owner, lease_expires_at,
                          last_heartbeat_at, checkpoint_version
                """,
                state.tenant_id,
                state.job_id,
                lease_owner,
                lease_ttl,
            )
        return workflow_state_from_row(row) if row is not None else None

    async def renew_lease(
        self,
        state: WorkflowJobState,
        *,
        lease_owner: str,
        lease_ttl: timedelta,
    ) -> WorkflowJobState:
        """Extend a lease only for its current owner."""

        async with _acquire_connection(self.pool, tenant_id=state.tenant_id) as conn:
            row = await conn.fetchrow(
                """
                UPDATE rag_workflow_jobs
                SET lease_expires_at = CURRENT_TIMESTAMP + $4::interval,
                    last_heartbeat_at = CURRENT_TIMESTAMP,
                    checkpoint_version = checkpoint_version + 1,
                    updated_at = CURRENT_TIMESTAMP
                WHERE tenant_id = $1
                  AND job_id = $2
                  AND lease_owner = $3
                  AND lease_expires_at > CURRENT_TIMESTAMP
                RETURNING job_id, tenant_id, workflow_name, status, active_step,
                          completed_steps, payload, metadata, attempts, error, max_attempts,
                          idempotency_key, lease_owner, lease_expires_at,
                          last_heartbeat_at, checkpoint_version
                """,
                state.tenant_id,
                state.job_id,
                lease_owner,
                lease_ttl,
            )
        if row is None:
            raise RuntimeError("Workflow job lease renewal failed; lease was lost")
        return workflow_state_from_row(row)

    async def release_lease(self, state: WorkflowJobState, *, lease_owner: str) -> WorkflowJobState:
        """Clear a lease only for its current owner."""

        async with _acquire_connection(self.pool, tenant_id=state.tenant_id) as conn:
            row = await conn.fetchrow(
                """
                UPDATE rag_workflow_jobs
                SET lease_owner = NULL,
                    lease_expires_at = NULL,
                    last_heartbeat_at = CURRENT_TIMESTAMP,
                    checkpoint_version = checkpoint_version + 1,
                    updated_at = CURRENT_TIMESTAMP
                WHERE tenant_id = $1
                  AND job_id = $2
                  AND (lease_owner = $3 OR lease_owner IS NULL)
                RETURNING job_id, tenant_id, workflow_name, status, active_step,
                          completed_steps, payload, metadata, attempts, error, max_attempts,
                          idempotency_key, lease_owner, lease_expires_at,
                          last_heartbeat_at, checkpoint_version
                """,
                state.tenant_id,
                state.job_id,
                lease_owner,
            )
        if row is None:
            raise RuntimeError("Workflow job lease release failed; lease was lost")
        return workflow_state_from_row(row)


class LocalDBWorkflowRunner:
    """Local durable workflow runner that resumes from persisted job state."""

    def __init__(
        self,
        *,
        job_store: WorkflowJobStore,
        definitions: Sequence[WorkflowDefinition] | None = None,
        default_max_attempts: int = 3,
        runtime_budget: RuntimeBudget | None = None,
        lease_owner: str | None = None,
        lease_ttl: timedelta = timedelta(minutes=5),
    ) -> None:
        self.job_store = job_store
        self.definitions = {
            definition.name: definition
            for definition in (definitions or [default_cold_path_workflow_definition()])
        }
        self.default_max_attempts = default_max_attempts
        self.runtime_budget = runtime_budget or RuntimeBudget()
        self.lease_owner = lease_owner or f"local-db-runner-{uuid4()}"
        self.lease_ttl = lease_ttl
        self._lease_renew_interval = max(0.05, min(30.0, lease_ttl.total_seconds() / 2.0))
        self._semaphore = asyncio.Semaphore(self.runtime_budget.max_workflow_concurrency)

    async def run_workflow(
        self,
        workflow_name: str,
        payload: Mapping[str, Any],
        *,
        tenant_id: str,
        job_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        handlers: Mapping[str, WorkflowStepHandler] | None = None,
        resume: bool = True,
        idempotency_key: str | None = None,
    ) -> WorkflowJobResult:
        """Run or resume a workflow using durable completed-step checkpoints."""

        async with self._semaphore:
            return await self._run_workflow_locked(
                workflow_name,
                payload,
                tenant_id=tenant_id,
                job_id=job_id,
                metadata=metadata,
                handlers=handlers,
                resume=resume,
                idempotency_key=idempotency_key,
            )

    async def submit_workflow(
        self,
        workflow_name: str,
        payload: Mapping[str, Any],
        *,
        tenant_id: str,
        job_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        idempotency_key: str | None = None,
    ) -> WorkflowJobState:
        """Persist a pending local workflow job without starting external work."""

        state_metadata = dict(metadata or {})
        if job_id is not None:
            await self._reject_existing_job_id_conflict(
                job_id=job_id,
                tenant_id=tenant_id,
                workflow_name=workflow_name,
                allow_same_workflow_resume=False,
            )
        if idempotency_key:
            state_metadata["idempotency_key"] = idempotency_key
            return await self.job_store.claim_or_get_by_idempotency_key(
                self._initial_state(
                    job_id=job_id,
                    tenant_id=tenant_id,
                    workflow_name=workflow_name,
                    payload=payload,
                    metadata=state_metadata,
                ),
                idempotency_key=idempotency_key,
            )
        return await self._load_or_create_state(
            job_id=job_id,
            tenant_id=tenant_id,
            workflow_name=workflow_name,
            payload=payload,
            metadata=state_metadata,
            resume=False,
        )

    async def get_status(
        self,
        job_id: str,
        *,
        tenant_id: str | None = None,
    ) -> WorkflowJobState | None:
        """Return durable local workflow status."""

        return await _store_get(self.job_store, job_id, tenant_id=tenant_id)

    async def cancel_workflow(
        self,
        job_id: str,
        *,
        reason: str = "cancelled",
        tenant_id: str | None = None,
    ) -> WorkflowJobState:
        """Mark a local workflow job as cancelled."""

        state = await self._require_state(job_id, tenant_id=tenant_id)
        state.status = WORKFLOW_STATUS_CANCELLED
        state.active_step = None
        state.error = reason
        await self.job_store.save(state)
        return state

    async def retry_workflow(
        self,
        job_id: str,
        *,
        tenant_id: str | None = None,
    ) -> WorkflowJobState:
        """Reset a failed local workflow job to pending for a later run."""

        state = await self._require_state(job_id, tenant_id=tenant_id)
        state.status = WORKFLOW_STATUS_PENDING
        state.active_step = None
        state.error = None
        await self.job_store.save(state)
        return state

    async def _run_workflow_locked(
        self,
        workflow_name: str,
        payload: Mapping[str, Any],
        *,
        tenant_id: str,
        job_id: str | None,
        metadata: Mapping[str, Any] | None,
        handlers: Mapping[str, WorkflowStepHandler] | None,
        resume: bool,
        idempotency_key: str | None,
    ) -> WorkflowJobResult:
        definition = self._definition(workflow_name)
        state_metadata = dict(metadata or {})
        if job_id is not None:
            await self._reject_existing_job_id_conflict(
                job_id=job_id,
                tenant_id=tenant_id,
                workflow_name=workflow_name,
                allow_same_workflow_resume=resume,
            )
        if idempotency_key:
            state_metadata["idempotency_key"] = idempotency_key
            initial_state = self._initial_state(
                job_id=job_id,
                tenant_id=tenant_id,
                workflow_name=workflow_name,
                payload=payload,
                metadata=state_metadata,
            )
            state = await self.job_store.claim_or_get_by_idempotency_key(
                initial_state,
                idempotency_key=idempotency_key,
            )
            if (
                state.claimed_existing
                and state.status in {WORKFLOW_STATUS_PENDING, WORKFLOW_STATUS_RUNNING}
                and _has_active_foreign_lease(state, self.lease_owner)
            ):
                return WorkflowJobResult(success=False, state=state, error=state.error)
            if not resume or state.status in {
                WORKFLOW_STATUS_COMPLETED,
                WORKFLOW_STATUS_CANCELLED,
            }:
                return WorkflowJobResult(
                    success=state.status == WORKFLOW_STATUS_COMPLETED,
                    state=state,
                    error=state.error,
                )
        else:
            state = await self._load_or_create_state(
                job_id=job_id,
                tenant_id=tenant_id,
                workflow_name=workflow_name,
                payload=payload,
                metadata=state_metadata,
                resume=resume,
            )
        if resume and state.status == WORKFLOW_STATUS_COMPLETED:
            return WorkflowJobResult(success=True, state=state)

        leased_state = await self.job_store.claim_lease(
            state,
            lease_owner=self.lease_owner,
            lease_ttl=self.lease_ttl,
        )
        if leased_state is None:
            return WorkflowJobResult(success=False, state=state, error=state.error)
        state = leased_state

        active_handlers = dict(handlers or {})
        state.status = WORKFLOW_STATUS_RUNNING
        state.error = None
        await self.job_store.save(state)

        for step in definition.steps:
            if resume and step.name in state.completed_steps:
                continue
            error = await self._run_step(state, step, active_handlers)
            if error is not None:
                return WorkflowJobResult(success=False, state=state, error=error)

        state.status = WORKFLOW_STATUS_COMPLETED
        state.active_step = None
        state.error = None
        await self.job_store.save(state)
        state = await self.job_store.release_lease(state, lease_owner=self.lease_owner)
        return WorkflowJobResult(success=True, state=state)

    async def _load_or_create_state(
        self,
        *,
        job_id: str | None,
        tenant_id: str,
        workflow_name: str,
        payload: Mapping[str, Any],
        metadata: Mapping[str, Any] | None,
        resume: bool,
    ) -> WorkflowJobState:
        state = self._initial_state(
            job_id=job_id,
            tenant_id=tenant_id,
            workflow_name=workflow_name,
            payload=payload,
            metadata=metadata,
        )
        existing = await _store_get(self.job_store, state.job_id, tenant_id=tenant_id)
        if existing is not None:
            self._validate_existing_job_id(
                existing, workflow_name=workflow_name, allow_same_workflow_resume=resume
            )
            if resume:
                return existing
        await self.job_store.save(state)
        return state

    async def _reject_existing_job_id_conflict(
        self,
        *,
        job_id: str,
        tenant_id: str,
        workflow_name: str,
        allow_same_workflow_resume: bool,
    ) -> None:
        existing = await _store_get(self.job_store, job_id, tenant_id=tenant_id)
        if existing is None:
            return
        self._validate_existing_job_id(
            existing,
            workflow_name=workflow_name,
            allow_same_workflow_resume=allow_same_workflow_resume,
        )

    @staticmethod
    def _validate_existing_job_id(
        existing: WorkflowJobState, *, workflow_name: str, allow_same_workflow_resume: bool
    ) -> None:
        if existing.workflow_name == workflow_name and allow_same_workflow_resume:
            return
        raise WorkflowConflictError(
            reason="job_id_conflict",
            job_id=existing.job_id,
            existing_workflow_name=existing.workflow_name,
            requested_workflow_name=workflow_name,
        )

    def _initial_state(
        self,
        *,
        job_id: str | None,
        tenant_id: str,
        workflow_name: str,
        payload: Mapping[str, Any],
        metadata: Mapping[str, Any] | None,
    ) -> WorkflowJobState:
        return WorkflowJobState(
            job_id=job_id or str(uuid4()),
            tenant_id=tenant_id,
            workflow_name=workflow_name,
            payload=dict(payload),
            metadata=dict(metadata or {}),
            max_attempts=self.default_max_attempts,
        )

    async def _run_step(
        self,
        state: WorkflowJobState,
        step: WorkflowStep,
        handlers: Mapping[str, WorkflowStepHandler],
    ) -> str | None:
        max_attempts = step.max_attempts or state.max_attempts
        renewed = await self.job_store.renew_lease(
            state,
            lease_owner=self.lease_owner,
            lease_ttl=self.lease_ttl,
        )
        state.lease_owner = renewed.lease_owner
        state.lease_expires_at = renewed.lease_expires_at
        state.last_heartbeat_at = renewed.last_heartbeat_at
        state.checkpoint_version = renewed.checkpoint_version
        attempt = state.next_attempt(step.name)
        state.status = WORKFLOW_STATUS_RUNNING
        state.active_step = step.name
        state.error = None
        await self.job_store.save(state)
        if attempt > max_attempts:
            error = f"workflow step {step.name} exceeded {max_attempts} attempts"
            await self._mark_failed(state, error)
            return error

        if step.effect_mode != STEP_EFFECT_REPLAY_SAFE:
            gate_error = await self._prepare_step_effect(state, step, handlers)
            if gate_error == _STEP_EFFECT_SKIP_HANDLER:
                return None
            if gate_error is not None:
                return gate_error

        handler = handlers.get(step.name) or step.handler or _noop_step_handler
        try:
            output = await self._run_handler_with_lease_renewal(state, step.name, handler)
        except Exception as exc:
            error = str(exc)
            await self._mark_failed(state, error)
            return error

        try:
            renewed = await self.job_store.renew_lease(
                state,
                lease_owner=self.lease_owner,
                lease_ttl=self.lease_ttl,
            )
            state.lease_owner = renewed.lease_owner
            state.lease_expires_at = renewed.lease_expires_at
            state.last_heartbeat_at = renewed.last_heartbeat_at
            state.checkpoint_version = renewed.checkpoint_version
        except RuntimeError as exc:
            state.error = str(exc)
            return str(exc)

        if output:
            step_outputs = dict(state.metadata.get("step_outputs", {}))
            step_outputs[step.name] = dict(output)
            state.metadata["step_outputs"] = step_outputs
        if step.effect_mode != STEP_EFFECT_REPLAY_SAFE:
            effects = _step_effects(state)
            effect = effects.setdefault(
                step.name,
                {
                    "idempotency_key": workflow_step_idempotency_key(state, step.name),
                    "mode": step.effect_mode,
                },
            )
            effect["status"] = STEP_EFFECT_STATUS_COMPLETED
            effect["completed_at"] = datetime.now(UTC).isoformat()
            if output:
                effect["result"] = dict(output)
            state.metadata["step_effects"] = effects
        state.mark_completed(step.name)
        state.active_step = None
        state.error = None
        await self.job_store.save(state)
        return None

    async def _run_handler_with_lease_renewal(
        self,
        state: WorkflowJobState,
        step_name: str,
        handler: WorkflowStepHandler,
    ) -> Mapping[str, Any] | None:
        renew_error: BaseException | None = None

        async def renew_loop() -> None:
            nonlocal renew_error
            while True:
                await asyncio.sleep(self._lease_renew_interval)
                try:
                    renewed = await self.job_store.renew_lease(
                        state,
                        lease_owner=self.lease_owner,
                        lease_ttl=self.lease_ttl,
                    )
                except BaseException as exc:
                    renew_error = exc
                    return
                state.lease_owner = renewed.lease_owner
                state.lease_expires_at = renewed.lease_expires_at
                state.last_heartbeat_at = renewed.last_heartbeat_at
                state.checkpoint_version = renewed.checkpoint_version

        renew_task = asyncio.create_task(renew_loop())
        try:
            output = await handler(state, step_name)
        finally:
            renew_task.cancel()
            try:
                await renew_task
            except asyncio.CancelledError:
                pass
        if renew_error is not None:
            raise RuntimeError(str(renew_error)) from renew_error
        return output

    async def _prepare_step_effect(
        self,
        state: WorkflowJobState,
        step: WorkflowStep,
        handlers: Mapping[str, WorkflowStepHandler],
    ) -> str | None:
        effects = _step_effects(state)
        effect = effects.get(step.name)
        if effect is not None and effect.get("status") in {
            STEP_EFFECT_STATUS_COMPLETED,
            STEP_EFFECT_STATUS_RECONCILED,
        }:
            state.mark_completed(step.name)
            state.active_step = None
            await self.job_store.save(state)
            return _STEP_EFFECT_SKIP_HANDLER

        if effect is not None and effect.get("status") in {
            STEP_EFFECT_STATUS_INTENT,
            STEP_EFFECT_STATUS_UNCERTAIN,
            STEP_EFFECT_STATUS_REQUIRES_INTERVENTION,
        }:
            return await self._reconcile_step_effect(state, step, handlers, effects, effect)

        effects[step.name] = {
            "status": STEP_EFFECT_STATUS_INTENT,
            "idempotency_key": workflow_step_idempotency_key(state, step.name),
            "mode": step.effect_mode,
            "intent_at": datetime.now(UTC).isoformat(),
        }
        state.metadata["step_effects"] = effects
        await self.job_store.save(state)
        return None

    async def _reconcile_step_effect(
        self,
        state: WorkflowJobState,
        step: WorkflowStep,
        handlers: Mapping[str, WorkflowStepHandler],
        effects: dict[str, dict[str, Any]],
        effect: dict[str, Any],
    ) -> str | None:
        effect["status"] = STEP_EFFECT_STATUS_UNCERTAIN
        effect.setdefault("idempotency_key", workflow_step_idempotency_key(state, step.name))
        effect.setdefault("mode", step.effect_mode)
        state.metadata["step_effects"] = effects
        await self.job_store.save(state)

        reconciler = handlers.get(f"{step.name}:reconcile") or step.reconcile_handler
        if reconciler is None:
            error = (
                f"workflow step {step.name} has uncertain external effect; "
                "reconciliation or explicit intervention is required before retry"
            )
            effect["status"] = STEP_EFFECT_STATUS_REQUIRES_INTERVENTION
            effect["error"] = error
            state.metadata["step_effects"] = effects
            await self._mark_failed(state, error)
            return error

        try:
            output = await self._run_handler_with_lease_renewal(state, step.name, reconciler)
        except Exception as exc:
            error = f"workflow step {step.name} reconciliation failed: {exc}"
            effect["status"] = STEP_EFFECT_STATUS_REQUIRES_INTERVENTION
            effect["error"] = error
            state.metadata["step_effects"] = effects
            await self._mark_failed(state, error)
            return error

        if not _reconciliation_completed(output):
            error = (
                f"workflow step {step.name} reconciliation did not confirm completion; "
                "explicit intervention is required before retry"
            )
            effect["status"] = STEP_EFFECT_STATUS_REQUIRES_INTERVENTION
            effect["error"] = error
            if output:
                effect["reconciliation_result"] = dict(output)
            state.metadata["step_effects"] = effects
            await self._mark_failed(state, error)
            return error

        effect["status"] = STEP_EFFECT_STATUS_RECONCILED
        effect["completed_at"] = datetime.now(UTC).isoformat()
        if output:
            effect["reconciliation_result"] = dict(output)
        state.metadata["step_effects"] = effects
        state.mark_completed(step.name)
        state.active_step = None
        state.error = None
        await self.job_store.save(state)
        return _STEP_EFFECT_SKIP_HANDLER

    async def _mark_failed(self, state: WorkflowJobState, error: str) -> None:
        state.status = WORKFLOW_STATUS_FAILED
        state.error = error
        await self.job_store.save(state)
        released = await self.job_store.release_lease(state, lease_owner=self.lease_owner)
        state.lease_owner = released.lease_owner
        state.lease_expires_at = released.lease_expires_at
        state.last_heartbeat_at = released.last_heartbeat_at
        state.checkpoint_version = released.checkpoint_version

    def _definition(self, workflow_name: str) -> WorkflowDefinition:
        definition = self.definitions.get(workflow_name)
        if definition is None:
            raise ValueError(f"Unknown workflow definition: {workflow_name}")
        return definition

    async def _existing_idempotent_job(
        self,
        *,
        tenant_id: str,
        workflow_name: str,
        idempotency_key: str | None,
    ) -> WorkflowJobState | None:
        if not idempotency_key:
            return None
        return await self.job_store.find_by_idempotency_key(
            tenant_id=tenant_id,
            workflow_name=workflow_name,
            idempotency_key=idempotency_key,
        )

    async def _require_state(
        self,
        job_id: str,
        *,
        tenant_id: str | None = None,
    ) -> WorkflowJobState:
        state = await _store_get(self.job_store, job_id, tenant_id=tenant_id)
        if state is None:
            raise ValueError(f"Unknown workflow job: {job_id}")
        return state


class TemporalWorkflowAdapter:
    """Optional Temporal adapter backed by durable ``rag_workflow_jobs`` state."""

    def __init__(
        self,
        *,
        job_store: WorkflowJobStore | None = None,
        client: Any | None = None,
        client_factory: Callable[[], Awaitable[Any]] | None = None,
        address: str = "",
        namespace: str = "default",
        task_queue: str = "triple-hybrid-rag",
        api_key: str = "",
        tls: bool = False,
        connect_timeout: float = 5.0,
        start_timeout: float = 5.0,
        workflow_run_timeout: float = 3600.0,
        workflow_execution_timeout: float = 86400.0,
    ) -> None:
        self.job_store = job_store
        self._client = client
        self._client_factory = client_factory
        self.address = address
        self.namespace = namespace
        self.task_queue = task_queue
        self.api_key = api_key
        self.tls = tls
        self.connect_timeout = connect_timeout
        self.start_timeout = start_timeout
        self.workflow_run_timeout = workflow_run_timeout
        self.workflow_execution_timeout = workflow_execution_timeout

    async def run_workflow(
        self,
        workflow_name: str,
        payload: Mapping[str, Any],
        *,
        tenant_id: str,
        job_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        idempotency_key: str | None = None,
    ) -> WorkflowJobResult:
        """Submit a Temporal workflow, wait for completion, and persist the result."""

        state = await self.submit_workflow(
            workflow_name,
            payload,
            tenant_id=tenant_id,
            job_id=job_id,
            metadata=metadata,
            idempotency_key=idempotency_key,
        )
        return await self._wait_for_completion(state)

    async def submit_workflow(
        self,
        workflow_name: str,
        payload: Mapping[str, Any],
        *,
        tenant_id: str,
        job_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        idempotency_key: str | None = None,
    ) -> WorkflowJobState:
        """Create a durable job before starting Temporal with the job id as workflow id."""

        store = self._require_store()
        active_job_id = job_id or str(uuid4())
        state_metadata = dict(metadata or {})
        if idempotency_key:
            state_metadata["idempotency_key"] = idempotency_key
        state_metadata["temporal"] = {
            "namespace": self.namespace,
            "task_queue": self.task_queue,
            "workflow_id": active_job_id,
            "workflow_name": workflow_name,
        }
        safe_payload = self._safe_payload(payload)
        workflow_input = {
            "job_id": active_job_id,
            "tenant_id": tenant_id,
            "workflow_name": workflow_name,
            "payload": safe_payload,
            "metadata": self._safe_value(state_metadata),
            "idempotency_key": idempotency_key or "",
        }
        existing = await self._existing_idempotent_job(
            tenant_id=tenant_id,
            workflow_name=workflow_name,
            idempotency_key=idempotency_key,
        )
        state = WorkflowJobState(
            job_id=active_job_id,
            tenant_id=tenant_id,
            workflow_name=workflow_name,
            payload=safe_payload,
            metadata=state_metadata,
            status=WORKFLOW_STATUS_PENDING,
        )
        if existing is not None:
            self._validate_existing_submission(
                existing=existing,
                requested=state,
                conflict_reason="idempotency_key_conflict",
            )
            return existing
        claimed = await store.claim_or_get_submission(state, idempotency_key=idempotency_key)
        if claimed.claimed_existing:
            self._validate_existing_submission(
                existing=claimed,
                requested=state,
                conflict_reason=(
                    "job_id_identity_conflict"
                    if claimed.job_id == active_job_id
                    else "idempotency_key_conflict"
                ),
            )
            return claimed
        state = claimed

        try:
            client = await self._get_client()
            handle = await asyncio.wait_for(
                client.start_workflow(
                    self._workflow_reference(workflow_name),
                    workflow_input,
                    id=active_job_id,
                    task_queue=self.task_queue,
                    retry_policy=self._retry_policy(),
                    run_timeout=timedelta(seconds=self.workflow_run_timeout),
                    execution_timeout=timedelta(seconds=self.workflow_execution_timeout),
                    memo={
                        "tenant_id": tenant_id,
                        "job_id": active_job_id,
                        "idempotency_key": idempotency_key or "",
                    },
                    search_attributes={"TenantId": [tenant_id], "WorkflowJobId": [active_job_id]},
                ),
                timeout=self.start_timeout,
            )
        except Exception as exc:
            failed_state = await self._mark_failed(state, exc)
            raise RuntimeError(failed_state.error or "Temporal workflow start failed") from exc
        temporal_metadata = dict(state.metadata.get("temporal", {}))
        run_id = self._handle_run_id(handle)
        if run_id:
            temporal_metadata["run_id"] = run_id
        return await self._save_temporal_update(
            state,
            status=WORKFLOW_STATUS_RUNNING,
            error=None,
            temporal_metadata=temporal_metadata,
        )

    def _validate_existing_submission(
        self,
        *,
        existing: WorkflowJobState,
        requested: WorkflowJobState,
        conflict_reason: str,
    ) -> None:
        if existing.workflow_name != requested.workflow_name:
            raise WorkflowConflictError(
                reason="job_id_conflict",
                job_id=existing.job_id,
                existing_workflow_name=existing.workflow_name,
                requested_workflow_name=requested.workflow_name,
            )
        if existing.payload != requested.payload:
            raise WorkflowConflictError(
                reason=conflict_reason,
                job_id=existing.job_id,
                existing_workflow_name=existing.workflow_name,
                requested_workflow_name=requested.workflow_name,
            )
        include_temporal_identity = conflict_reason != "idempotency_key_conflict"
        if _temporal_submission_metadata_identity(
            existing.metadata,
            include_temporal_identity=include_temporal_identity,
        ) != _temporal_submission_metadata_identity(
            requested.metadata,
            include_temporal_identity=include_temporal_identity,
        ):
            raise WorkflowConflictError(
                reason=conflict_reason,
                job_id=existing.job_id,
                existing_workflow_name=existing.workflow_name,
                requested_workflow_name=requested.workflow_name,
            )

    async def get_status(
        self,
        job_id: str,
        *,
        tenant_id: str | None = None,
    ) -> WorkflowJobState | None:
        """Return durable status, refreshing terminal state from Temporal when available."""

        store = self._require_store()
        state = await _store_get(store, job_id, tenant_id=tenant_id)
        if state is None:
            return None
        if state.status in {
            WORKFLOW_STATUS_COMPLETED,
            WORKFLOW_STATUS_FAILED,
            WORKFLOW_STATUS_CANCELLED,
        }:
            return state
        try:
            description = await self._describe(job_id)
        except Exception as exc:
            return await self._save_temporal_update(
                state,
                status=state.status,
                error=state.error,
                worker_state={"metadata": {"temporal_status_error": self._safe_error(exc)}},
            )
        status_name = str(getattr(getattr(description, "status", None), "name", "")).lower()
        if status_name == "completed":
            result = await self._workflow_result(job_id)
            result_status, result_error = self._terminal_status_from_result(result)
            state = await self._save_temporal_update(
                state,
                status=result_status,
                error=result_error,
                result=result,
                worker_state=self._worker_state_from_result(result),
            )
        elif status_name in {"failed", "terminated", "timed_out"}:
            state = await self._save_temporal_update(
                state, status=WORKFLOW_STATUS_FAILED, error=status_name
            )
        elif status_name == "canceled":
            state = await self._save_temporal_update(
                state, status=WORKFLOW_STATUS_CANCELLED, error="cancelled"
            )
        return state

    async def cancel_workflow(
        self,
        job_id: str,
        *,
        reason: str = "cancelled",
        tenant_id: str | None = None,
    ) -> WorkflowJobState:
        """Cancel the Temporal run and persist the cancelled durable state."""

        state = await self._require_state(job_id, tenant_id=tenant_id)
        handle = await self._workflow_handle(job_id)
        await handle.cancel()
        return await self._save_temporal_update(
            state,
            status=WORKFLOW_STATUS_CANCELLED,
            error=reason,
        )

    async def retry_workflow(
        self,
        job_id: str,
        *,
        tenant_id: str | None = None,
    ) -> WorkflowJobState:
        """Restart a failed/cancelled durable job with Temporal reuse policy if available."""

        store = self._require_store()
        state = await self._require_state(job_id, tenant_id=tenant_id)
        if state.status not in {WORKFLOW_STATUS_FAILED, WORKFLOW_STATUS_CANCELLED}:
            raise WorkflowConflictError(
                reason="workflow_retry_conflict",
                job_id=state.job_id,
                existing_workflow_name=state.workflow_name,
                requested_workflow_name=state.workflow_name,
            )
        state = await store.save_temporal_update(state, merge=self._prepare_temporal_retry_state)
        retry_count = int(state.metadata.get("retry_count") or 0)
        client = await self._get_client()
        try:
            handle = await client.start_workflow(
                self._workflow_reference(state.workflow_name),
                {
                    "job_id": state.job_id,
                    "tenant_id": state.tenant_id,
                    "workflow_name": state.workflow_name,
                    "payload": self._safe_payload(state.payload),
                    "metadata": self._safe_value(state.metadata),
                    "idempotency_key": str(state.metadata.get("idempotency_key") or ""),
                },
                id=state.job_id,
                task_queue=self.task_queue,
                retry_policy=self._retry_policy(),
                id_reuse_policy=self._workflow_id_reuse_policy(),
                memo={
                    "tenant_id": state.tenant_id,
                    "job_id": state.job_id,
                    "retry_count": retry_count,
                },
            )
        except Exception as exc:
            failed_state = await self._save_temporal_update(
                state,
                status=WORKFLOW_STATUS_FAILED,
                error=self._safe_error(exc),
            )
            raise RuntimeError(failed_state.error or "Temporal workflow retry failed") from exc
        temporal_metadata = dict(state.metadata.get("temporal", {}))
        run_id = self._handle_run_id(handle)
        if run_id:
            temporal_metadata["run_id"] = run_id
        temporal_metadata["retry_count"] = retry_count
        return await self._save_temporal_update(
            state,
            status=WORKFLOW_STATUS_RUNNING,
            error=None,
            temporal_metadata=temporal_metadata,
        )

    async def readiness(self) -> dict[str, Any]:
        """Return timeout-bounded Temporal connectivity readiness."""

        configured = bool(
            (self._client is not None or self._client_factory is not None or self.address)
            and self.namespace
            and self.task_queue
        )
        if not configured:
            return {"ready": False, "status": "not_configured", "configured": False}
        try:
            client = await self._get_client()
            await asyncio.wait_for(self._check_client_health(client), timeout=self.connect_timeout)
        except Exception as exc:
            return {
                "ready": False,
                "status": "unreachable",
                "configured": True,
                "error": self._safe_error(exc),
            }
        return {"ready": True, "status": "ready", "configured": True}

    async def _check_client_health(self, client: Any) -> None:
        direct_check = getattr(client, "check_health", None)
        if callable(direct_check):
            result = await self._maybe_await(direct_check())
            if result is False:
                raise RuntimeError("Temporal client health check returned unhealthy")
            return
        service_client = getattr(client, "service_client", None)
        service_check = getattr(service_client, "check_health", None)
        if callable(service_check):
            result = await self._maybe_await(service_check())
            if result is False:
                raise RuntimeError("Temporal service health check returned unhealthy")
            return
        health_service = getattr(service_client, "health_service", None)
        health_check = getattr(health_service, "check", None)
        if callable(health_check):
            result = await self._maybe_await(health_check())
            if result is False:
                raise RuntimeError("Temporal health service returned unhealthy")
            return
        raise RuntimeError("Temporal client does not expose a health check")

    def _prepare_temporal_retry_state(self, latest: WorkflowJobState) -> WorkflowJobState:
        if latest.status not in {WORKFLOW_STATUS_FAILED, WORKFLOW_STATUS_CANCELLED}:
            raise WorkflowConflictError(
                reason="workflow_retry_conflict",
                job_id=latest.job_id,
                existing_workflow_name=latest.workflow_name,
                requested_workflow_name=latest.workflow_name,
            )
        metadata = dict(latest.metadata)
        metadata["retry_count"] = int(metadata.get("retry_count") or 0) + 1
        return WorkflowJobState(
            job_id=latest.job_id,
            tenant_id=latest.tenant_id,
            workflow_name=latest.workflow_name,
            payload=dict(latest.payload),
            metadata=metadata,
            status=WORKFLOW_STATUS_PENDING,
            active_step=None,
            completed_steps=list(latest.completed_steps),
            attempts=dict(latest.attempts),
            error=None,
            max_attempts=latest.max_attempts,
            lease_owner=latest.lease_owner,
            lease_expires_at=latest.lease_expires_at,
            last_heartbeat_at=latest.last_heartbeat_at,
            checkpoint_version=latest.checkpoint_version,
        )

    async def _wait_for_completion(self, state: WorkflowJobState) -> WorkflowJobResult:
        try:
            result = await asyncio.wait_for(
                self._workflow_result(state.job_id),
                timeout=self.workflow_execution_timeout,
            )
        except Exception as exc:
            failed_state = await self._mark_failed(state, exc)
            return WorkflowJobResult(success=False, state=failed_state, error=failed_state.error)

        result_status, result_error = self._terminal_status_from_result(result)
        state = await self._save_temporal_update(
            state,
            status=result_status,
            error=result_error,
            result=result,
            worker_state=self._worker_state_from_result(result),
        )
        return WorkflowJobResult(
            success=state.status == WORKFLOW_STATUS_COMPLETED and result_error is None,
            state=state,
            error=result_error,
        )

    async def _mark_failed(self, state: WorkflowJobState, exc: Exception) -> WorkflowJobState:
        return await self._save_temporal_update(
            state, status=WORKFLOW_STATUS_FAILED, error=self._safe_error(exc)
        )

    async def _save_temporal_update(
        self,
        state: WorkflowJobState,
        *,
        status: str,
        error: str | None,
        temporal_metadata: Mapping[str, Any] | None = None,
        result: Any = None,
        worker_state: Mapping[str, Any] | None = None,
    ) -> WorkflowJobState:
        return await self._require_store().save_temporal_update(
            state,
            merge=lambda latest: self._merge_temporal_state(
                latest,
                requested_status=status,
                error=error,
                temporal_metadata=temporal_metadata,
                result=result,
                worker_state=worker_state,
            ),
        )

    def _merge_temporal_state(
        self,
        base: WorkflowJobState,
        *,
        requested_status: str,
        error: str | None,
        temporal_metadata: Mapping[str, Any] | None,
        result: Any,
        worker_state: Mapping[str, Any] | None,
    ) -> WorkflowJobState:
        metadata = dict(base.metadata)
        worker_temporal_metadata: Mapping[str, Any] | None = None
        if worker_state is not None:
            worker_metadata = worker_state.get("metadata")
            if isinstance(worker_metadata, Mapping):
                for key, value in worker_metadata.items():
                    if key == "temporal" and isinstance(value, Mapping):
                        worker_temporal_metadata = value
                        continue
                    metadata[str(key)] = value
        existing_temporal = metadata.get("temporal")
        merged_temporal = dict(existing_temporal) if isinstance(existing_temporal, Mapping) else {}
        if worker_temporal_metadata is not None:
            for key, value in worker_temporal_metadata.items():
                merged_temporal.setdefault(str(key), value)
        if temporal_metadata is not None:
            merged_temporal.update(dict(temporal_metadata))
        if merged_temporal:
            metadata["temporal"] = merged_temporal
        if result is not None:
            metadata["result"] = result

        merged = WorkflowJobState(
            job_id=base.job_id,
            tenant_id=base.tenant_id,
            workflow_name=base.workflow_name,
            payload=dict(base.payload),
            metadata=metadata,
            status=base.status,
            active_step=base.active_step,
            completed_steps=list(base.completed_steps),
            attempts=dict(base.attempts),
            error=base.error,
            max_attempts=base.max_attempts,
            lease_owner=base.lease_owner,
            lease_expires_at=base.lease_expires_at,
            last_heartbeat_at=base.last_heartbeat_at,
            checkpoint_version=base.checkpoint_version,
        )
        if worker_state is not None:
            worker_completed = worker_state.get("completed_steps")
            if isinstance(worker_completed, list):
                merged.completed_steps = [str(step) for step in worker_completed]
            worker_attempts = worker_state.get("attempts")
            if isinstance(worker_attempts, Mapping):
                merged.attempts = {str(step): int(count) for step, count in worker_attempts.items()}
            if "active_step" in worker_state:
                active_step = worker_state.get("active_step")
                merged.active_step = str(active_step) if active_step is not None else None

        merged.status = self._merged_temporal_status(merged.status, requested_status)
        merged.error = error
        if worker_state is not None and error is None:
            worker_error = worker_state.get("error")
            if worker_error is not None:
                merged.error = str(worker_error)
        if merged.status in {
            WORKFLOW_STATUS_COMPLETED,
            WORKFLOW_STATUS_FAILED,
            WORKFLOW_STATUS_CANCELLED,
        }:
            merged.active_step = None
        return merged

    @staticmethod
    def _merged_temporal_status(current_status: str, requested_status: str) -> str:
        terminal = {WORKFLOW_STATUS_COMPLETED, WORKFLOW_STATUS_FAILED, WORKFLOW_STATUS_CANCELLED}
        if current_status in terminal and requested_status == WORKFLOW_STATUS_RUNNING:
            return current_status
        return requested_status

    def _terminal_status_from_result(self, result: Any) -> tuple[str, str | None]:
        if isinstance(result, Mapping) and result.get("success") is False:
            return WORKFLOW_STATUS_FAILED, self._result_error(result)
        worker_state = self._worker_state_from_result(result)
        if worker_state is not None:
            status = worker_state.get("status")
            if status in {WORKFLOW_STATUS_FAILED, WORKFLOW_STATUS_CANCELLED}:
                return str(status), self._result_error(result)
        return WORKFLOW_STATUS_COMPLETED, None

    @staticmethod
    def _worker_state_from_result(result: Any) -> Mapping[str, Any] | None:
        if not isinstance(result, Mapping):
            return None
        worker_state = result.get("state")
        return worker_state if isinstance(worker_state, Mapping) else None

    @staticmethod
    def _result_error(result: Mapping[str, Any]) -> str | None:
        error = result.get("error")
        if error is None:
            worker_state = result.get("state")
            if isinstance(worker_state, Mapping):
                error = worker_state.get("error")
        return str(error) if error is not None else None

    def _require_store(self) -> WorkflowJobStore:
        if self.job_store is None:
            raise RuntimeError("Temporal workflow adapter requires a durable job store")
        return self.job_store

    async def _require_state(
        self,
        job_id: str,
        *,
        tenant_id: str | None = None,
    ) -> WorkflowJobState:
        state = await _store_get(self._require_store(), job_id, tenant_id=tenant_id)
        if state is None:
            raise ValueError(f"Unknown workflow job: {job_id}")
        return state

    async def _existing_idempotent_job(
        self,
        *,
        tenant_id: str,
        workflow_name: str,
        idempotency_key: str | None,
    ) -> WorkflowJobState | None:
        if not idempotency_key:
            return None
        return await self._require_store().find_by_idempotency_key(
            tenant_id=tenant_id,
            workflow_name=workflow_name,
            idempotency_key=idempotency_key,
        )

    async def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        if self._client_factory is not None:
            self._client = await asyncio.wait_for(
                self._client_factory(), timeout=self.connect_timeout
            )
            return self._client
        if not self.address:
            raise RuntimeError("Temporal workflow adapter requires temporal_address")
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else None
        try:
            client_module = importlib.import_module("temporalio.client")
        except ImportError as exc:
            raise RuntimeError(
                "Temporal SDK is not installed; install temporalio or inject a client/client_factory"
            ) from exc
        self._client = await asyncio.wait_for(
            client_module.Client.connect(
                self.address,
                namespace=self.namespace,
                tls=self.tls,
                rpc_metadata=headers,
            ),
            timeout=self.connect_timeout,
        )
        return self._client

    async def _workflow_handle(self, job_id: str) -> Any:
        client = await self._get_client()
        return client.get_workflow_handle(job_id)

    async def _describe(self, job_id: str) -> Any:
        handle = await self._workflow_handle(job_id)
        return await handle.describe()

    async def _workflow_result(self, job_id: str) -> Any:
        handle = await self._workflow_handle(job_id)
        result_method = getattr(handle, "result", None)
        if result_method is None:
            return None
        result = result_method()
        if inspect.isawaitable(result):
            result = await result
        return self._safe_value(result)

    async def _maybe_await(self, value: Any) -> Any:
        if inspect.isawaitable(value):
            return await value
        return value

    def _handle_run_id(self, handle: Any) -> str:
        for attribute in ("run_id", "first_execution_run_id", "result_run_id"):
            value = getattr(handle, attribute, None)
            if value:
                return str(value)
        return ""

    def _retry_policy(self) -> Any:
        try:
            common_module = importlib.import_module("temporalio.common")
        except ImportError:
            return None
        return common_module.RetryPolicy(maximum_attempts=3)

    def _workflow_id_reuse_policy(self) -> Any:
        try:
            common_module = importlib.import_module("temporalio.common")
        except ImportError:
            return None
        return common_module.WorkflowIDReusePolicy.ALLOW_DUPLICATE_FAILED_ONLY

    def _workflow_reference(self, workflow_name: str) -> Any:
        if workflow_name != "cold_path":
            return workflow_name
        try:
            temporal_worker = importlib.import_module("triple_hybrid_rag.temporal_worker")
        except ImportError:
            return workflow_name
        workflow_type = getattr(temporal_worker, "ColdPathTemporalWorkflow", None)
        run_method = getattr(workflow_type, "run", None)
        return run_method or workflow_name

    def _safe_payload(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        return dict(self._safe_value(dict(payload)))

    def _safe_value(self, value: Any) -> Any:
        if isinstance(value, Mapping):
            return {
                str(key): self._redacted_value(str(key), nested_value)
                for key, nested_value in value.items()
            }
        if isinstance(value, list):
            return [self._safe_value(item) for item in value]
        if isinstance(value, tuple):
            return [self._safe_value(item) for item in value]
        if isinstance(value, str) and self.api_key and value == self.api_key:
            return "[REDACTED]"
        return value

    def _redacted_value(self, key: str, value: Any) -> Any:
        secret_markers = (
            "api_key",
            "apikey",
            "authorization",
            "bearer",
            "password",
            "secret",
            "token",
        )
        if any(marker in key.lower() for marker in secret_markers):
            return "[REDACTED]"
        return self._safe_value(value)

    def _safe_error(self, exc: Exception) -> str:
        message = str(exc)
        if self.api_key:
            message = message.replace(self.api_key, "[REDACTED]")
        return message


def default_cold_path_workflow_definition() -> WorkflowDefinition:
    """Return the contract-level cold-path workflow definition."""

    return WorkflowDefinition(
        name="cold_path",
        description="Parse, OCR, chunk, embed, store, extract, resolve, promote, summarize, reindex, repair, and delete.",
        steps=tuple(WorkflowStep(name=step) for step in COLD_PATH_JOB_STEPS),
    )


def workflow_state_from_row(row: Mapping[str, Any]) -> WorkflowJobState:
    """Build ``WorkflowJobState`` from an async DB row."""

    metadata = dict(_decode_json(_row_get(row, "metadata"), {}))
    idempotency_key = _row_get(row, "idempotency_key")
    if idempotency_key and "idempotency_key" not in metadata:
        metadata["idempotency_key"] = str(idempotency_key)
    return WorkflowJobState(
        job_id=str(row["job_id"]),
        tenant_id=str(row["tenant_id"]),
        workflow_name=str(row["workflow_name"]),
        status=str(_row_get(row, "status") or WORKFLOW_STATUS_PENDING),
        active_step=_row_get(row, "active_step"),
        completed_steps=list(_decode_json(_row_get(row, "completed_steps"), [])),
        payload=dict(_decode_json(_row_get(row, "payload"), {})),
        metadata=metadata,
        attempts={
            str(key): int(value)
            for key, value in _decode_json(_row_get(row, "attempts"), {}).items()
        },
        error=_row_get(row, "error"),
        max_attempts=int(_row_get(row, "max_attempts") or 3),
        lease_owner=_row_get(row, "lease_owner"),
        lease_expires_at=_row_get(row, "lease_expires_at"),
        last_heartbeat_at=_row_get(row, "last_heartbeat_at"),
        checkpoint_version=int(_row_get(row, "checkpoint_version") or 0),
    )


async def _store_get(
    store: WorkflowJobStore,
    job_id: str,
    *,
    tenant_id: str | None = None,
) -> WorkflowJobState | None:
    try:
        state = await store.get(job_id, tenant_id=tenant_id)
    except TypeError as exc:
        if tenant_id is None or "tenant_id" not in str(exc):
            raise
        state = await store.get(job_id)
    if state is None:
        return None
    if tenant_id is not None and state.tenant_id != tenant_id:
        return None
    return state


def _is_unique_violation(exc: Exception) -> bool:
    return (
        getattr(exc, "sqlstate", None) == "23505"
        or getattr(exc, "pgcode", None) == "23505"
        or type(exc).__name__ == "UniqueViolationError"
    )


def _temporal_submission_metadata_identity(
    metadata: Mapping[str, Any],
    *,
    include_temporal_identity: bool,
) -> dict[str, Any]:
    identity = dict(metadata)
    identity.pop("result", None)
    identity.pop("retry_count", None)
    identity.pop("temporal_status_error", None)
    temporal = identity.get("temporal")
    if not include_temporal_identity:
        identity.pop("temporal", None)
    elif isinstance(temporal, Mapping):
        temporal_identity = dict(temporal)
        temporal_identity.pop("run_id", None)
        temporal_identity.pop("retry_count", None)
        identity["temporal"] = temporal_identity
    return identity


async def _noop_step_handler(
    state: WorkflowJobState,
    step: str,
) -> Mapping[str, Any] | None:
    _ = (state, step)
    return None


def _decode_json(value: Any, default: Any) -> Any:
    if value is None:
        return default
    if isinstance(value, str):
        return json.loads(value)
    return value


def _row_get(row: Mapping[str, Any], key: str) -> Any:
    try:
        return row[key]
    except KeyError:
        return None


def _state_idempotency_key(state: WorkflowJobState) -> str | None:
    raw = state.metadata.get("idempotency_key")
    if raw is None:
        return None
    key = str(raw).strip()
    return key or None


def workflow_step_idempotency_key(state: WorkflowJobState, step: str) -> str:
    """Return the stable idempotency key for one workflow job step."""

    base = _state_idempotency_key(state) or state.job_id
    return f"{state.tenant_id}:{state.workflow_name}:{base}:{step}"


def current_workflow_step_idempotency_key(state: WorkflowJobState, step: str) -> str:
    """Return the persisted step idempotency key visible to effectful handlers."""

    effect = _step_effects(state).get(step, {})
    raw = effect.get("idempotency_key")
    if raw:
        return str(raw)
    return workflow_step_idempotency_key(state, step)


def _step_effects(state: WorkflowJobState) -> dict[str, dict[str, Any]]:
    raw = state.metadata.get("step_effects")
    if not isinstance(raw, Mapping):
        return {}
    return {str(step): dict(effect) for step, effect in raw.items() if isinstance(effect, Mapping)}


def _reconciliation_completed(output: Mapping[str, Any] | None) -> bool:
    if output is None:
        return False
    status = output.get("status")
    return bool(
        output.get("completed")
        or output.get("reconciled")
        or status in {STEP_EFFECT_STATUS_COMPLETED, STEP_EFFECT_STATUS_RECONCILED}
    )


def _as_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _has_active_foreign_lease(state: WorkflowJobState, lease_owner: str) -> bool:
    if state.lease_owner in {None, lease_owner} or state.lease_expires_at is None:
        return False
    return _as_utc(state.lease_expires_at) > datetime.now(UTC)


@asynccontextmanager
async def _acquire_connection(
    pool: Any,
    *,
    tenant_id: str | None = None,
) -> AsyncIterator[Any]:
    if hasattr(pool, "for_tenant") and tenant_id is not None:
        async with pool.for_tenant(tenant_id).acquire() as conn:
            yield conn
        return
    if hasattr(pool, "acquire"):
        async with pool.acquire() as conn:
            yield conn
        return
    yield pool
