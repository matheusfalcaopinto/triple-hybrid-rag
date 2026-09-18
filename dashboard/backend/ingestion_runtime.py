"""Durable dashboard ingestion recovery runtime."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, cast

from dashboard.backend._bootstrap import dashboard_environment_value
from triple_hybrid_rag.tenant import TenantScopedPool
from triple_hybrid_rag.workflows import (
    AsyncDBWorkflowJobStore,
    WorkflowJobState,
    WorkflowJobStore,
    workflow_state_from_row,
)

DASHBOARD_INGESTION_WORKFLOW_NAME = "dashboard_ingestion"
DASHBOARD_INGESTION_RECOVERABLE_STATUSES = ("pending", "running", "processing")
DASHBOARD_INGESTION_RECOVERY_LIMIT = 50
_DASHBOARD_INGESTION_WORKER_OWNER = f"dashboard-ingestion-worker-{uuid.uuid4()}"
_DASHBOARD_INGESTION_GLOBAL_LOCK_KEY = "triple-hybrid-rag:dashboard-ingestion:global-v1"
_DASHBOARD_INGESTION_ENTITY_EXTRACTION_SENTINEL = "__entity_extraction__"


class DashboardIngestionLeaseLostError(RuntimeError):
    """Raised when a dashboard ingestion worker loses its durable parent lease."""


@dataclass(frozen=True)
class DashboardIngestionRuntimeDeps:
    app: Any
    logger: Any
    document_storage_dir: Path
    ingestion_jobs: dict[str, Any]
    db_pool_getter: Callable[[], Any]
    run_ingestion: Callable[..., Coroutine[Any, Any, None]]
    content_pool_for_tenant: Callable[[Any, str], Any]
    row_get: Callable[..., Any]
    row_to_job: Callable[[Any], Any]
    persist_job: Callable[..., Awaitable[None]]


def dashboard_ingestion_canonical_job_id(job_id: str) -> str:
    return f"{job_id}:canonical"


def dashboard_ingestion_recovery_file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dashboard_ingestion_recovery_enabled(deps: DashboardIngestionRuntimeDeps) -> bool:
    return bool(getattr(deps.app.state, "dashboard_ingestion_recovery_enabled", True))


def dashboard_ingestion_lease_owner(deps: DashboardIngestionRuntimeDeps) -> str:
    return str(
        getattr(
            deps.app.state,
            "dashboard_ingestion_recovery_lease_owner",
            _DASHBOARD_INGESTION_WORKER_OWNER,
        )
    )


def dashboard_ingestion_lease_ttl(deps: DashboardIngestionRuntimeDeps) -> timedelta:
    configured = getattr(deps.app.state, "dashboard_ingestion_lease_ttl_seconds", None)
    if configured is None:
        configured = dashboard_environment_value("THR_DASHBOARD_INGESTION_LEASE_TTL_SECONDS")
    try:
        seconds = float(configured) if configured is not None else 300.0
    except (TypeError, ValueError):
        seconds = 300.0
    return timedelta(seconds=max(0.2, seconds))


def dashboard_ingestion_heartbeat_interval(
    deps: DashboardIngestionRuntimeDeps, lease_ttl: timedelta
) -> float:
    configured = getattr(deps.app.state, "dashboard_ingestion_heartbeat_interval_seconds", None)
    if configured is None:
        configured = dashboard_environment_value(
            "THR_DASHBOARD_INGESTION_HEARTBEAT_INTERVAL_SECONDS"
        )
    if configured is not None:
        try:
            return max(0.05, float(configured))
        except (TypeError, ValueError):
            pass
    return max(0.05, min(30.0, lease_ttl.total_seconds() / 2.0))


def dashboard_ingestion_recovery_poll_interval(deps: DashboardIngestionRuntimeDeps) -> float:
    configured = getattr(deps.app.state, "dashboard_ingestion_recovery_poll_interval_seconds", None)
    if configured is None:
        configured = dashboard_environment_value("THR_DASHBOARD_INGESTION_RECOVERY_POLL_SECONDS")
    try:
        seconds = float(configured) if configured is not None else 30.0
    except (TypeError, ValueError):
        seconds = 30.0
    return max(0.05, seconds)


def dashboard_ingestion_workflow_store(
    deps: DashboardIngestionRuntimeDeps, pool: Any
) -> AsyncDBWorkflowJobStore:
    factory = getattr(deps.app.state, "dashboard_ingestion_workflow_store_factory", None)
    if factory is not None:
        return cast(AsyncDBWorkflowJobStore, factory(pool))
    if isinstance(pool, TenantScopedPool):
        scoped_pool = pool
    elif hasattr(pool, "acquire"):
        scoped_pool = TenantScopedPool(pool)
    else:
        scoped_pool = pool
    return AsyncDBWorkflowJobStore(scoped_pool)


def dashboard_ingestion_recovery_tenant_filter(
    deps: DashboardIngestionRuntimeDeps,
) -> list[str] | None:
    configured = getattr(deps.app.state, "dashboard_ingestion_recovery_tenants", None)
    if configured is None:
        configured = dashboard_environment_value("THR_DASHBOARD_INGESTION_RECOVERY_TENANTS")
    if configured is None:
        return None
    if isinstance(configured, str):
        if not configured.strip():
            return None
        values = configured.split(",")
    else:
        values = list(configured)
    return [str(value).strip() for value in values if str(value).strip()]


async def dashboard_ingestion_recoverable_tenants(
    deps: DashboardIngestionRuntimeDeps, pool: Any
) -> list[str]:
    tenant_filter = dashboard_ingestion_recovery_tenant_filter(deps)
    if tenant_filter is not None:
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT id FROM rag_tenants
                WHERE is_active = TRUE AND id = ANY($1::text[])
                ORDER BY id
                """,
                tenant_filter,
            )
        allowed = {str(deps.row_get(row, "id")) for row in rows}
        return [tenant_id for tenant_id in tenant_filter if tenant_id in allowed]
    async with pool.acquire() as conn:
        rows = await conn.fetch("SELECT id FROM rag_tenants WHERE is_active = TRUE ORDER BY id")
    return [
        str(deps.row_get(row, "id")) for row in rows if str(deps.row_get(row, "id", "")).strip()
    ]


async def dashboard_ingestion_recoverable_rows(
    deps: DashboardIngestionRuntimeDeps, pool: Any, *, limit: int
) -> list[Any]:
    remaining = max(1, int(limit))
    rows: list[Any] = []
    for tenant_id in await dashboard_ingestion_recoverable_tenants(deps, pool):
        scoped_pool = deps.content_pool_for_tenant(pool, tenant_id)
        if scoped_pool is None:
            continue
        async with scoped_pool.acquire() as conn:
            tenant_rows = await conn.fetch(
                """
                SELECT job_id, tenant_id, workflow_name, status, active_step,
                       completed_steps, payload, metadata, attempts, error, max_attempts,
                       idempotency_key, lease_owner, lease_expires_at,
                       last_heartbeat_at, checkpoint_version, created_at, updated_at
                FROM rag_workflow_jobs
                WHERE tenant_id = $1
                  AND workflow_name = $2
                  AND status = ANY($3::text[])
                  AND (
                      lease_owner IS NULL
                      OR lease_expires_at IS NULL
                      OR lease_expires_at <= CURRENT_TIMESTAMP
                  )
                ORDER BY updated_at ASC NULLS FIRST, created_at ASC NULLS FIRST, job_id ASC
                LIMIT $4
                """,
                tenant_id,
                DASHBOARD_INGESTION_WORKFLOW_NAME,
                list(DASHBOARD_INGESTION_RECOVERABLE_STATUSES),
                remaining,
            )
        rows.extend(tenant_rows)
        remaining -= len(tenant_rows)
        if remaining <= 0:
            break
    return rows


def dashboard_ingestion_job_result(job: Any) -> dict[str, Any]:
    return dict(job.result or {})


def _dashboard_mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    return {}


def _dashboard_ingestion_job_mapping(job: Any, attr: str) -> dict[str, Any]:
    return _dashboard_mapping(getattr(job, attr, None))


def _dashboard_ingestion_accepted_metadata(job: Any) -> dict[str, Any]:
    for container in (
        _dashboard_ingestion_job_mapping(job, "metadata"),
        _dashboard_ingestion_job_mapping(job, "payload"),
        dashboard_ingestion_job_result(job),
    ):
        accepted = container.get("accepted_metadata")
        if isinstance(accepted, dict):
            return accepted
    return {}


def dashboard_ingestion_freeze_legacy_config_snapshot(
    accepted_metadata: dict[str, Any],
    snapshot: dict[str, Any],
    *,
    frozen_at: str,
    origin: str = "legacy_resume",
) -> dict[str, Any]:
    """Attach a durable ingestion config snapshot to legacy accepted metadata.

    Older dashboard ingestion parent jobs may predate accepted-time config
    snapshots. A recovered legacy parent must capture the effective config once,
    persist that frozen snapshot before executing, and use the same value on
    later retries.
    """

    updated = dict(accepted_metadata)
    updated["config_snapshot"] = dict(snapshot)
    updated["config_snapshot_origin"] = origin
    updated["config_snapshot_frozen_at"] = frozen_at
    updated["config_snapshot_audit"] = {
        "origin": origin,
        "frozen_at": frozen_at,
        "reason": "legacy_parent_missing_config_snapshot",
    }
    return updated


def _dashboard_ingestion_mapping_value(mapping: dict[str, Any], keys: tuple[str, ...]) -> Any:
    for key in keys:
        value = mapping.get(key)
        if value:
            return value
    return None


def dashboard_ingestion_entity_extraction_sentinel_path(
    deps: DashboardIngestionRuntimeDeps,
) -> Path:
    return deps.document_storage_dir / _DASHBOARD_INGESTION_ENTITY_EXTRACTION_SENTINEL


def _dashboard_ingestion_entity_extraction_document_id(
    metadata: dict[str, Any],
) -> uuid.UUID | None:
    if metadata.get("operation") != "entity_extraction":
        return None
    raw_document_id = metadata.get("document_id")
    if not raw_document_id:
        return None
    try:
        document_id = uuid.UUID(str(raw_document_id))
    except (TypeError, ValueError):
        return None
    raw_chunk_ids = metadata.get("chunk_ids")
    if raw_chunk_ids is not None:
        if not isinstance(raw_chunk_ids, list):
            return None
        for raw_chunk_id in raw_chunk_ids:
            try:
                uuid.UUID(str(raw_chunk_id))
            except (TypeError, ValueError):
                return None
    return document_id


@asynccontextmanager
async def _dashboard_ingestion_document_validation_connection(
    deps: DashboardIngestionRuntimeDeps, tenant_id: str
) -> AsyncIterator[Any]:
    base_pool = deps.db_pool_getter()
    scoped_pool = deps.content_pool_for_tenant(base_pool, tenant_id)
    if hasattr(scoped_pool, "for_tenant"):
        async with scoped_pool.for_tenant(tenant_id).acquire() as conn:
            yield conn
        return
    if hasattr(scoped_pool, "acquire"):
        async with scoped_pool.acquire() as conn:
            yield conn
        return
    yield scoped_pool


async def dashboard_ingestion_validate_entity_extraction_operation(
    deps: DashboardIngestionRuntimeDeps,
    *,
    tenant_id: str,
    accepted_metadata: dict[str, Any],
) -> uuid.UUID | None:
    document_id = _dashboard_ingestion_entity_extraction_document_id(accepted_metadata)
    if document_id is None:
        return None
    async with _dashboard_ingestion_document_validation_connection(deps, tenant_id) as conn:
        fetchval = getattr(conn, "fetchval", None)
        if fetchval is not None:
            exists = await fetchval(
                """
                SELECT TRUE
                FROM rag_documents
                WHERE tenant_id = $1
                  AND id = $2::uuid
                LIMIT 1
                """,
                tenant_id,
                str(document_id),
            )
            return document_id if bool(exists) else None
        fetchrow = getattr(conn, "fetchrow", None)
        if fetchrow is not None:
            row = await fetchrow(
                """
                SELECT TRUE AS exists
                FROM rag_documents
                WHERE tenant_id = $1
                  AND id = $2::uuid
                LIMIT 1
                """,
                tenant_id,
                str(document_id),
            )
            return document_id if row is not None else None
    return None


def _dashboard_ingestion_candidate_path(
    deps: DashboardIngestionRuntimeDeps, value: Any
) -> Path | None:
    if not value:
        return None
    path = Path(str(value))
    if not path.is_absolute():
        path = deps.document_storage_dir / path.name
    return path


def _dashboard_ingestion_hash_value(value: Any) -> str | None:
    if not value:
        return None
    normalized = str(value).strip().lower()
    if len(normalized) == 64 and all(char in "0123456789abcdef" for char in normalized):
        return normalized
    return None


def _dashboard_ingestion_hash_from_mapping(mapping: Any) -> str | None:
    if not isinstance(mapping, dict):
        return None
    for key in ("file_sha256", "sha256", "checksum", "content_hash", "source_hash"):
        candidate = _dashboard_ingestion_hash_value(mapping.get(key))
        if candidate:
            return candidate
    for nested_key in ("accepted_metadata", "result"):
        nested = mapping.get(nested_key)
        if isinstance(nested, dict):
            nested_hash = _dashboard_ingestion_hash_from_mapping(nested)
            if nested_hash:
                return nested_hash
    return None


async def dashboard_ingestion_child_source_uri(
    store: WorkflowJobStore,
    *,
    tenant_id: str,
    job_id: str,
) -> str | None:
    child = await store.get(dashboard_ingestion_canonical_job_id(job_id), tenant_id=tenant_id)
    if child is None:
        return None
    for mapping in (
        _dashboard_mapping(child.metadata.get("accepted_metadata")),
        _dashboard_mapping(child.payload.get("accepted_metadata")),
        child.metadata,
        child.payload,
        _dashboard_mapping(child.metadata.get("result")),
        _dashboard_mapping(child.payload.get("result")),
    ):
        source_uri = _dashboard_ingestion_mapping_value(
            mapping, ("canonical_source_uri", "source_uri")
        )
        if source_uri:
            return str(source_uri)
    return None


async def dashboard_ingestion_child_file_hash(
    store: AsyncDBWorkflowJobStore,
    *,
    tenant_id: str,
    job_id: str,
) -> str | None:
    child = await store.get(dashboard_ingestion_canonical_job_id(job_id), tenant_id=tenant_id)
    if child is None:
        return None
    return _dashboard_ingestion_hash_from_mapping(
        child.payload
    ) or _dashboard_ingestion_hash_from_mapping(child.metadata)


async def dashboard_ingestion_recovery_file_path(
    deps: DashboardIngestionRuntimeDeps,
    job: Any,
    store: AsyncDBWorkflowJobStore,
) -> Path | None:
    result = dashboard_ingestion_job_result(job)
    accepted_metadata = _dashboard_ingestion_accepted_metadata(job)
    document_id = await dashboard_ingestion_validate_entity_extraction_operation(
        deps, tenant_id=str(job.tenant_id), accepted_metadata=accepted_metadata
    )
    if document_id is not None:
        return dashboard_ingestion_entity_extraction_sentinel_path(deps)
    if accepted_metadata.get("operation") == "entity_extraction":
        return None
    path_value = _dashboard_ingestion_mapping_value(
        accepted_metadata,
        ("durable_file_path", "file_path", "stored_file_path"),
    ) or _dashboard_ingestion_mapping_value(
        result,
        ("durable_file_path", "file_path", "stored_file_path"),
    )
    path = _dashboard_ingestion_candidate_path(deps, path_value)
    if path is None or not path.exists() or not path.is_file():
        return None
    actual_hash = dashboard_ingestion_recovery_file_hash(path)
    expected_hash = _dashboard_ingestion_hash_from_mapping(
        accepted_metadata
    ) or _dashboard_ingestion_hash_from_mapping(result)
    if expected_hash:
        if actual_hash == expected_hash:
            return path
        return None
    child_hash = await dashboard_ingestion_child_file_hash(
        store,
        tenant_id=job.tenant_id,
        job_id=job.job_id,
    )
    if child_hash and actual_hash == child_hash:
        return path
    return None


async def dashboard_ingestion_source_uri(
    job: Any,
    file_path: Path,
    store: WorkflowJobStore | None = None,
) -> str:
    result = dashboard_ingestion_job_result(job)
    accepted_metadata = _dashboard_ingestion_accepted_metadata(job)
    document_id = _dashboard_ingestion_entity_extraction_document_id(accepted_metadata)
    if document_id is not None:
        return f"thr:document:{document_id}"
    for mapping in (accepted_metadata, result):
        value = _dashboard_ingestion_mapping_value(mapping, ("canonical_source_uri", "source_uri"))
        if value:
            return str(value)
    if store is not None:
        child_source_uri = await dashboard_ingestion_child_source_uri(
            store,
            tenant_id=job.tenant_id,
            job_id=job.job_id,
        )
        if child_source_uri:
            return child_source_uri
    return str(file_path)


def dashboard_ingestion_active_tasks(
    deps: DashboardIngestionRuntimeDeps,
) -> dict[str, asyncio.Task[Any]]:
    tasks = getattr(deps.app.state, "dashboard_ingestion_active_tasks", None)
    if tasks is None:
        tasks = {}
        deps.app.state.dashboard_ingestion_active_tasks = tasks
    return cast(dict[str, asyncio.Task[Any]], tasks)


def dashboard_ingestion_worker_semaphore(deps: DashboardIngestionRuntimeDeps) -> asyncio.Semaphore:
    semaphore = getattr(deps.app.state, "dashboard_ingestion_worker_semaphore", None)
    if semaphore is None:
        configured = getattr(deps.app.state, "dashboard_ingestion_max_active_jobs", None)
        if configured is None:
            configured = dashboard_environment_value("THR_DASHBOARD_INGESTION_MAX_ACTIVE_JOBS")
        try:
            limit = int(configured) if configured is not None else 1
        except (TypeError, ValueError):
            limit = 1
        semaphore = asyncio.Semaphore(max(1, limit))
        deps.app.state.dashboard_ingestion_worker_semaphore = semaphore
    return cast(asyncio.Semaphore, semaphore)


@asynccontextmanager
async def dashboard_ingestion_global_advisory_lock(pool: Any) -> Any:
    acquire = getattr(pool, "acquire", None)
    if acquire is None:
        yield
        return
    async with pool.acquire() as conn:
        execute = getattr(conn, "execute", None)
        if execute is None:
            yield
            return
        await execute("SELECT pg_advisory_lock(hashtext($1))", _DASHBOARD_INGESTION_GLOBAL_LOCK_KEY)
        try:
            yield
        finally:
            await execute(
                "SELECT pg_advisory_unlock(hashtext($1))",
                _DASHBOARD_INGESTION_GLOBAL_LOCK_KEY,
            )


def dashboard_ingestion_task_key(tenant_id: str, job_id: str) -> str:
    return f"{tenant_id}:{job_id}"


def dashboard_ingestion_task_is_active(
    deps: DashboardIngestionRuntimeDeps, tenant_id: str, job_id: str
) -> bool:
    task = dashboard_ingestion_active_tasks(deps).get(
        dashboard_ingestion_task_key(tenant_id, job_id)
    )
    return task is not None and not task.done()


def track_dashboard_ingestion_task(
    deps: DashboardIngestionRuntimeDeps, tenant_id: str, job_id: str, task: asyncio.Task[Any]
) -> None:
    key = dashboard_ingestion_task_key(tenant_id, job_id)
    tasks = dashboard_ingestion_active_tasks(deps)
    tasks[key] = task

    def _drop(done: asyncio.Task[Any]) -> None:
        if tasks.get(key) is done:
            tasks.pop(key, None)

    task.add_done_callback(_drop)


async def schedule_dashboard_ingestion_job(
    deps: DashboardIngestionRuntimeDeps,
    pool: Any | None,
    job: Any,
    file_path: Path,
    *,
    source_uri: str | None = None,
    lease_owner: str | None = None,
    lease_ttl: timedelta | None = None,
) -> bool:
    if pool is None:
        return False
    if dashboard_ingestion_task_is_active(deps, job.tenant_id, job.job_id):
        return False
    store = dashboard_ingestion_workflow_store(deps, pool)
    state = await store.get(job.job_id, tenant_id=job.tenant_id)
    if state is None:
        return False
    owner = lease_owner or dashboard_ingestion_lease_owner(deps)
    ttl = lease_ttl or dashboard_ingestion_lease_ttl(deps)
    claimed = await store.claim_lease(state, lease_owner=owner, lease_ttl=ttl)
    if claimed is None:
        return False
    deps.ingestion_jobs[job.job_id] = job
    scheduler = getattr(deps.app.state, "dashboard_ingestion_recovery_scheduler", None)
    if scheduler is not None:
        result = scheduler(job.job_id, file_path, tenant_id=job.tenant_id)
        if inspect.isawaitable(result):
            await result
        return True
    task = asyncio.create_task(
        run_dashboard_ingestion_job_with_parent_lease(
            deps,
            job.job_id,
            file_path,
            tenant_id=job.tenant_id,
            source_uri=source_uri,
            lease_owner=owner,
            lease_ttl=ttl,
        )
    )
    track_dashboard_ingestion_task(deps, job.tenant_id, job.job_id, task)
    return True


async def run_dashboard_ingestion_job_with_parent_lease(
    deps: DashboardIngestionRuntimeDeps,
    job_id: str,
    file_path: Path,
    *,
    tenant_id: str,
    source_uri: str | None,
    lease_owner: str,
    lease_ttl: timedelta,
) -> None:
    pool = deps.db_pool_getter()
    store = dashboard_ingestion_workflow_store(deps, pool)
    heartbeat_interval = dashboard_ingestion_heartbeat_interval(deps, lease_ttl)
    worker_semaphore = dashboard_ingestion_worker_semaphore(deps)

    async def _run_serialized_ingestion() -> None:
        async with worker_semaphore:
            async with dashboard_ingestion_global_advisory_lock(pool):
                await deps.run_ingestion(
                    job_id,
                    file_path,
                    tenant_id=tenant_id,
                    source_uri=source_uri,
                    parent_lease_owner=lease_owner,
                )

    ingestion_task = asyncio.create_task(_run_serialized_ingestion())
    heartbeat_error: BaseException | None = None

    async def _heartbeat() -> None:
        nonlocal heartbeat_error
        while not ingestion_task.done():
            await asyncio.sleep(heartbeat_interval)
            if ingestion_task.done():
                return
            try:
                latest = await store.get(job_id, tenant_id=tenant_id)
                if latest is None:
                    raise RuntimeError("Dashboard ingestion parent job disappeared")
                if latest.lease_owner != lease_owner:
                    raise RuntimeError("Dashboard ingestion lease heartbeat lost ownership")
                if latest.status not in DASHBOARD_INGESTION_RECOVERABLE_STATUSES:
                    if latest.status in {"completed", "failed"}:
                        return
                    raise RuntimeError(
                        f"Dashboard ingestion parent job reached terminal status {latest.status}"
                    )
                renewed = await store.renew_lease(
                    latest,
                    lease_owner=lease_owner,
                    lease_ttl=lease_ttl,
                )
                if renewed.lease_owner != lease_owner:
                    raise RuntimeError("Dashboard ingestion lease heartbeat lost ownership")
            except BaseException as exc:
                heartbeat_error = exc
                ingestion_task.cancel()
                return

    heartbeat_task = asyncio.create_task(_heartbeat())
    try:
        await ingestion_task
        if heartbeat_error is not None:
            raise RuntimeError(str(heartbeat_error)) from heartbeat_error
    except asyncio.CancelledError:
        ingestion_task.cancel()
        try:
            await ingestion_task
        except asyncio.CancelledError:
            pass
        if heartbeat_error is not None:
            deps.logger.warning(
                "Dashboard ingestion worker stopped after parent lease/status changed: %s",
                heartbeat_error,
            )
            return
        raise
    except Exception as exc:
        job = deps.ingestion_jobs.get(job_id)
        if job is not None:
            job.status = "failed"
            job.error = str(exc)
            job.updated_at = datetime.utcnow().isoformat()
            try:
                await deps.persist_job(tenant_id, job, expected_lease_owner=lease_owner)
            except DashboardIngestionLeaseLostError:
                deps.logger.warning(
                    "Dashboard ingestion worker lost parent lease before failure persistence"
                )
    finally:
        heartbeat_task.cancel()
        try:
            await heartbeat_task
        except asyncio.CancelledError:
            pass
        latest = await store.get(job_id, tenant_id=tenant_id)
        if (
            latest is not None
            and latest.lease_owner == lease_owner
            and latest.status
            in {
                "completed",
                "failed",
                "cancelled",
            }
        ):
            await store.release_lease(latest, lease_owner=lease_owner)


def dashboard_ingestion_canonical_state_snapshot(state: Any) -> dict[str, Any]:
    metadata = dict(getattr(state, "metadata", {}) or {})
    stage_status = metadata.get("stage_status")
    if not isinstance(stage_status, dict):
        stage_status = {}
    workflow_stages = list(metadata.get("workflow_stages") or [])
    stages = []
    completed = set(getattr(state, "completed_stages", []) or [])
    active = getattr(state, "active_stage", None)
    for stage in workflow_stages:
        payload = dict(stage_status.get(stage) or {})
        status = payload.get("status")
        if not status:
            if stage == active:
                status = "running"
            elif stage in completed:
                status = "completed"
            else:
                status = "pending"
        stages.append(
            {
                "stage": stage,
                "status": status,
                "attempt": payload.get(
                    "attempt", (getattr(state, "attempts", {}) or {}).get(stage)
                ),
                "counters": dict(payload.get("counters") or {}),
                "error": payload.get("error"),
                "updated_at": payload.get("updated_at"),
            }
        )
    result = dict(getattr(state, "result", {}) or {})
    extraction_status = getattr(state, "extraction_status", None)
    entity_extraction_status = getattr(state, "entity_extraction_status", None)
    if (
        active == "entity_extraction"
        and entity_extraction_status is None
        and extraction_status in {None, "pending"}
    ):
        extraction_status = "processing"
    return {
        "status": getattr(state, "status", None),
        "current_stage": active,
        "completed_stages": list(getattr(state, "completed_stages", []) or []),
        "stages": stages,
        "attempts": dict(getattr(state, "attempts", {}) or {}),
        "content_status": getattr(state, "content_status", None),
        "extraction_status": extraction_status,
        "graph_status": getattr(state, "graph_status", None),
        "entity_extraction_status": entity_extraction_status,
        "entity_extraction_result": getattr(state, "entity_extraction_result", None),
        "entity_extraction_error": getattr(state, "entity_extraction_error", None),
        "terminal_result": result
        if getattr(state, "terminal_result_available", lambda: False)()
        else None,
    }


async def mark_dashboard_ingestion_recovery_failed(
    deps: DashboardIngestionRuntimeDeps,
    store: AsyncDBWorkflowJobStore,
    state: WorkflowJobState,
    *,
    reason: str,
) -> None:
    owner = dashboard_ingestion_lease_owner(deps)
    latest = await store.get(state.job_id, tenant_id=state.tenant_id)
    if latest is None or latest.lease_owner != owner:
        return
    job = deps.row_to_job(
        {
            "job_id": latest.job_id,
            "tenant_id": latest.tenant_id,
            "workflow_name": latest.workflow_name,
            "status": latest.status,
            "payload": latest.payload,
            "metadata": latest.metadata,
            "error": latest.error,
            "created_at": None,
            "updated_at": None,
        }
    )
    job.status = "failed"
    job.error = reason
    job.updated_at = datetime.utcnow().isoformat()
    job.progress = max(0.0, min(float(job.progress or 0.0), 1.0))
    try:
        await deps.persist_job(job.tenant_id, job, expected_lease_owner=owner)
    except DashboardIngestionLeaseLostError:
        return
    latest = await store.get(state.job_id, tenant_id=state.tenant_id)
    if latest is not None and latest.lease_owner == owner:
        await store.release_lease(latest, lease_owner=owner)


async def recover_dashboard_ingestion_jobs(
    deps: DashboardIngestionRuntimeDeps,
    pool: Any | None,
    *,
    limit: int = DASHBOARD_INGESTION_RECOVERY_LIMIT,
) -> int:
    if pool is None:
        return 0
    store = dashboard_ingestion_workflow_store(deps, pool)
    recovered = 0
    for row in await dashboard_ingestion_recoverable_rows(deps, pool, limit=limit):
        state = workflow_state_from_row(row)
        if dashboard_ingestion_task_is_active(deps, state.tenant_id, state.job_id):
            continue
        job = deps.row_to_job(row)
        file_path = await dashboard_ingestion_recovery_file_path(deps, job, store)
        claimed = await store.claim_lease(
            state,
            lease_owner=dashboard_ingestion_lease_owner(deps),
            lease_ttl=dashboard_ingestion_lease_ttl(deps),
        )
        if claimed is None:
            continue
        if file_path is None:
            await mark_dashboard_ingestion_recovery_failed(
                deps,
                store,
                claimed,
                reason="Recovered dashboard ingestion job has unavailable or unverifiable durable upload",
            )
            continue
        source_uri = await dashboard_ingestion_source_uri(job, file_path, store)
        scheduled = await schedule_dashboard_ingestion_job(
            deps,
            pool,
            job,
            file_path,
            source_uri=source_uri,
            lease_owner=dashboard_ingestion_lease_owner(deps),
            lease_ttl=dashboard_ingestion_lease_ttl(deps),
        )
        if scheduled:
            recovered += 1
    return recovered


async def dashboard_ingestion_recovery_loop(
    deps: DashboardIngestionRuntimeDeps, pool: Any, stop_event: asyncio.Event
) -> None:
    while not stop_event.is_set():
        try:
            recovered = await recover_dashboard_ingestion_jobs(deps, pool)
            if recovered:
                deps.logger.info("Recovered %s dashboard ingestion jobs", recovered)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            deps.logger.warning("Dashboard ingestion recovery skipped: %s", exc)
        try:
            await asyncio.wait_for(
                stop_event.wait(),
                timeout=dashboard_ingestion_recovery_poll_interval(deps),
            )
        except TimeoutError:
            continue


def start_dashboard_ingestion_recovery_loop(
    deps: DashboardIngestionRuntimeDeps, pool: Any | None
) -> None:
    if pool is None:
        return
    existing = getattr(deps.app.state, "dashboard_ingestion_recovery_task", None)
    if existing is not None and not existing.done():
        return
    stop_event = asyncio.Event()
    deps.app.state.dashboard_ingestion_recovery_stop = stop_event
    deps.app.state.dashboard_ingestion_recovery_task = asyncio.create_task(
        dashboard_ingestion_recovery_loop(deps, pool, stop_event)
    )


async def stop_dashboard_ingestion_background_tasks(deps: DashboardIngestionRuntimeDeps) -> None:
    stop_event = getattr(deps.app.state, "dashboard_ingestion_recovery_stop", None)
    if stop_event is not None:
        stop_event.set()
    tasks_to_cancel: list[asyncio.Task[Any]] = []
    recovery_task = getattr(deps.app.state, "dashboard_ingestion_recovery_task", None)
    if recovery_task is not None and not recovery_task.done():
        tasks_to_cancel.append(recovery_task)
    tasks_to_cancel.extend(
        task for task in dashboard_ingestion_active_tasks(deps).values() if not task.done()
    )
    for task in tasks_to_cancel:
        task.cancel()
    for task in tasks_to_cancel:
        try:
            await task
        except asyncio.CancelledError:
            pass
    dashboard_ingestion_active_tasks(deps).clear()
    deps.app.state.dashboard_ingestion_recovery_task = None
    deps.app.state.dashboard_ingestion_recovery_stop = None
