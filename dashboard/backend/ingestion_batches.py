"""Durable ingestion batch manifest helpers for dashboard upload routes.

This module deliberately has no FastAPI route dependency. The dashboard root
module can call these helpers from POST/GET/upload handlers while the durable
state remains in ``rag_workflow_jobs`` through the existing workflow job store.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from pathlib import PurePosixPath
from typing import Any
from uuid import uuid4

from triple_hybrid_rag.workflows import (
    WORKFLOW_STATUS_PENDING,
    AsyncDBWorkflowJobStore,
    WorkflowJobState,
    WorkflowJobStore,
)

BATCH_WORKFLOW_NAME = "dashboard_ingestion_batch"
FILE_WORKFLOW_NAME = "dashboard_ingestion"
BATCH_MANIFEST_VERSION = 1
DEFAULT_MAX_BATCH_FILES = 100
DEFAULT_MAX_BATCH_BYTES = 250 * 1024 * 1024
_SAFE_IDENTIFIER = re.compile(r"^[A-Za-z0-9._:-]{1,128}$")
MAX_CLIENT_FILE_ID_LENGTH = 2048


class IngestionBatchError(ValueError):
    """Base class for manifest/admission errors safe for API translation."""

    status_code = 400
    reason = "ingestion_batch_error"

    def __init__(self, message: str, *, reason: str | None = None) -> None:
        super().__init__(message)
        if reason is not None:
            self.reason = reason


class IngestionBatchConflictError(IngestionBatchError):
    status_code = 409
    reason = "ingestion_batch_conflict"


class IngestionBatchNotFoundError(IngestionBatchError):
    status_code = 404
    reason = "ingestion_batch_not_found"


@dataclass(frozen=True)
class IngestionBatchLimits:
    max_files: int = DEFAULT_MAX_BATCH_FILES
    max_bytes: int = DEFAULT_MAX_BATCH_BYTES


@dataclass(frozen=True)
class IngestionBatchManifestFile:
    client_file_id: str
    relative_path: str
    size: int
    name: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class IngestionBatchCreateRequest:
    tenant_id: str
    collection: str
    files: Sequence[Mapping[str, Any] | IngestionBatchManifestFile]
    batch_id: str | None = None
    metadata: Mapping[str, Any] | None = None


@dataclass(frozen=True)
class IngestionBatchFileAdmission:
    batch_id: str
    client_file_id: str
    job_id: str
    status: str
    existing: bool
    file_sha256: str
    relative_path: str
    name: str
    collection: str


@dataclass(frozen=True)
class IngestionBatchStatus:
    batch_id: str
    tenant_id: str
    collection: str
    status: str
    files: list[dict[str, Any]]
    total_files: int
    total_bytes: int
    accepted_files: int
    completed_files: int
    failed_files: int
    pending_files: int
    metadata: dict[str, Any]


def ingestion_batch_limits(config: Any | None = None) -> IngestionBatchLimits:
    return IngestionBatchLimits(
        max_files=max(
            1,
            int(getattr(config, "rag_ingest_max_batch_files", DEFAULT_MAX_BATCH_FILES) or 0)
            if config is not None
            else DEFAULT_MAX_BATCH_FILES,
        ),
        max_bytes=max(
            1,
            int(getattr(config, "rag_ingest_max_batch_bytes", DEFAULT_MAX_BATCH_BYTES) or 0)
            if config is not None
            else DEFAULT_MAX_BATCH_BYTES,
        ),
    )


async def create_ingestion_batch(
    pool: Any,
    request: IngestionBatchCreateRequest,
    *,
    config: Any | None = None,
    store: WorkflowJobStore | None = None,
) -> IngestionBatchStatus:
    """Create or return a compatible durable batch manifest."""

    limits = ingestion_batch_limits(config)
    batch_id = _validate_identifier(request.batch_id or str(uuid4()), field="batch_id")
    files = _normalize_manifest_files(request.files, limits=limits)
    collection = _validate_collection(request.collection)
    tenant_id = _validate_tenant(request.tenant_id)
    payload = _batch_payload(
        batch_id=batch_id,
        collection=collection,
        files=files,
        limits=limits,
    )
    metadata = {
        "type": "dashboard_ingestion_batch",
        "kind": "ingestion_batch_manifest",
        "batch_id": batch_id,
        "collection": collection,
        "manifest_version": BATCH_MANIFEST_VERSION,
        **dict(request.metadata or {}),
    }
    state = WorkflowJobState(
        job_id=batch_id,
        tenant_id=tenant_id,
        workflow_name=BATCH_WORKFLOW_NAME,
        status=WORKFLOW_STATUS_PENDING,
        active_step="manifest",
        payload=payload,
        metadata=metadata,
        max_attempts=1,
    )
    idempotency_key = _batch_idempotency_key(tenant_id, batch_id)
    async with _ingestion_batch_advisory_lock(pool, tenant_id=tenant_id, batch_id=batch_id) as conn:
        workflow_store = _workflow_store_for_locked_connection(store, pool, conn)
        claimed = await workflow_store.claim_or_get_submission(
            state, idempotency_key=idempotency_key
        )
        _ensure_compatible_manifest(claimed, payload)
        file_jobs = await _load_batch_file_jobs(
            pool, tenant_id=tenant_id, batch_id=batch_id, conn=conn
        )
    return _batch_status_from_state(claimed, file_jobs)


async def get_ingestion_batch(
    pool: Any,
    *,
    tenant_id: str,
    batch_id: str,
    store: WorkflowJobStore | None = None,
) -> IngestionBatchStatus:
    """Return a durable batch manifest plus aggregate file job state."""

    tenant_id = _validate_tenant(tenant_id)
    batch_id = _validate_identifier(batch_id, field="batch_id")
    workflow_store = store or AsyncDBWorkflowJobStore(pool)
    state = await workflow_store.get(batch_id, tenant_id=tenant_id)
    if state is None or state.workflow_name != BATCH_WORKFLOW_NAME:
        raise IngestionBatchNotFoundError(
            f"ingestion batch {batch_id} was not found", reason="batch_not_found"
        )
    file_jobs = await _load_batch_file_jobs(pool, tenant_id=tenant_id, batch_id=batch_id)
    return _batch_status_from_state(state, file_jobs)


async def admit_batch_file_upload(
    pool: Any,
    *,
    tenant_id: str,
    batch_id: str,
    client_file_id: str,
    file_sha256: str,
    size: int,
    name: str | None = None,
    relative_path: str | None = None,
    collection: str | None = None,
    source_uri: str | None = None,
    dashboard_payload: Mapping[str, Any] | None = None,
    dashboard_metadata: Mapping[str, Any] | None = None,
    store: WorkflowJobStore | None = None,
) -> IngestionBatchFileAdmission:
    """Reserve or return the ingestion job for one uploaded batch file.

    The same tenant/batch/client_file_id with the same sha256 is idempotent and
    returns the existing job. A different sha256 for the same manifest item is a
    typed 409 conflict.
    """

    tenant_id = _validate_tenant(tenant_id)
    batch_id = _validate_identifier(batch_id, field="batch_id")
    client_file_id = _validate_client_file_id(client_file_id)
    file_sha256 = _validate_sha256(file_sha256)
    async with _ingestion_batch_advisory_lock(pool, tenant_id=tenant_id, batch_id=batch_id) as conn:
        workflow_store = _workflow_store_for_locked_connection(store, pool, conn)
        batch = await workflow_store.get(batch_id, tenant_id=tenant_id)
        if batch is None or batch.workflow_name != BATCH_WORKFLOW_NAME:
            raise IngestionBatchNotFoundError(
                f"ingestion batch {batch_id} was not found", reason="batch_not_found"
            )
        manifest_file = _manifest_file_by_client_id(batch, client_file_id)
        if manifest_file is None:
            raise IngestionBatchError(
                f"client_file_id {client_file_id} is not present in batch {batch_id}",
                reason="file_not_in_manifest",
            )
        _ensure_manifest_file_matches(
            manifest_file,
            size=size,
            name=name,
            relative_path=relative_path,
        )
        effective_collection = _validate_collection(collection or _batch_collection(batch))
        existing = await _find_batch_file_job(
            pool,
            tenant_id=tenant_id,
            batch_id=batch_id,
            client_file_id=client_file_id,
            conn=conn,
        )
        if existing is not None:
            existing_sha = str(existing.payload.get("file_sha256") or "")
            if existing_sha != file_sha256:
                raise IngestionBatchConflictError(
                    "batch file was already admitted with different content",
                    reason="batch_file_sha256_conflict",
                )
            return _file_admission_from_state(existing, existing=True)
        job_id = _batch_file_job_id(batch_id, client_file_id)
        file_payload = {
            **dict(dashboard_payload or {}),
            "type": "dashboard_ingestion_file",
            "batch_id": batch_id,
            "client_file_id": client_file_id,
            "collection": effective_collection,
            "relative_path": manifest_file.relative_path,
            "name": manifest_file.name,
            "size": int(size),
            "file_sha256": file_sha256,
            "source_uri": source_uri,
        }
        file_metadata = {
            **dict(dashboard_metadata or {}),
            "type": "dashboard_ingestion_file",
            "kind": "ingestion_batch_file",
            "batch_id": batch_id,
            "client_file_id": client_file_id,
            "relative_path": manifest_file.relative_path,
            "file_sha256": file_sha256,
            "current_stage": "queued",
        }
        state = WorkflowJobState(
            job_id=job_id,
            tenant_id=tenant_id,
            workflow_name=FILE_WORKFLOW_NAME,
            status=WORKFLOW_STATUS_PENDING,
            active_step=str(file_metadata.get("current_stage") or "queued"),
            payload=file_payload,
            metadata=file_metadata,
        )
        claimed = await workflow_store.claim_or_get_submission(
            state,
            idempotency_key=_batch_file_idempotency_key(
                tenant_id, batch_id, client_file_id, file_sha256
            ),
        )
    if str(claimed.payload.get("file_sha256") or "") != file_sha256:
        raise IngestionBatchConflictError(
            "batch file was already admitted with different content",
            reason="batch_file_sha256_conflict",
        )
    return _file_admission_from_state(claimed, existing=claimed.claimed_existing)


async def associate_batch_file_job(
    pool: Any,
    *,
    tenant_id: str,
    batch_id: str,
    client_file_id: str,
    job_id: str,
    store: WorkflowJobStore | None = None,
) -> WorkflowJobState:
    """Associate an existing ingestion job with a manifest file.

    This lets root create the canonical upload job separately and then attach it
    to the batch without adding a second persistence table.
    """

    tenant_id = _validate_tenant(tenant_id)
    batch_id = _validate_identifier(batch_id, field="batch_id")
    client_file_id = _validate_client_file_id(client_file_id)
    async with _ingestion_batch_advisory_lock(pool, tenant_id=tenant_id, batch_id=batch_id) as conn:
        workflow_store = _workflow_store_for_locked_connection(store, pool, conn)
        batch = await workflow_store.get(batch_id, tenant_id=tenant_id)
        if batch is None or batch.workflow_name != BATCH_WORKFLOW_NAME:
            raise IngestionBatchNotFoundError(
                f"ingestion batch {batch_id} was not found", reason="batch_not_found"
            )
        manifest_file = _manifest_file_by_client_id(batch, client_file_id)
        if manifest_file is None:
            raise IngestionBatchError(
                f"client_file_id {client_file_id} is not present in batch {batch_id}",
                reason="file_not_in_manifest",
            )
        state = await workflow_store.get(job_id, tenant_id=tenant_id)
        if state is None:
            raise IngestionBatchNotFoundError(
                f"ingestion job {job_id} was not found", reason="file_job_not_found"
            )
        payload = dict(state.payload)
        metadata = dict(state.metadata)
        payload.update(
            {
                "batch_id": batch_id,
                "client_file_id": client_file_id,
                "relative_path": manifest_file.relative_path,
                "name": manifest_file.name,
                "collection": payload.get("collection") or _batch_collection(batch),
            }
        )
        metadata.update(
            {
                "type": metadata.get("type") or "dashboard_ingestion_file",
                "kind": "ingestion_batch_file",
                "batch_id": batch_id,
                "client_file_id": client_file_id,
                "relative_path": manifest_file.relative_path,
            }
        )
        state.payload = payload
        state.metadata = metadata
        await workflow_store.save(state)
        return state


def _batch_payload(
    *,
    batch_id: str,
    collection: str,
    files: Sequence[IngestionBatchManifestFile],
    limits: IngestionBatchLimits,
) -> dict[str, Any]:
    return {
        "type": "dashboard_ingestion_batch",
        "manifest_version": BATCH_MANIFEST_VERSION,
        "batch_id": batch_id,
        "collection": collection,
        "files": [_manifest_file_payload(file) for file in files],
        "limits": {"max_files": limits.max_files, "max_bytes": limits.max_bytes},
        "total_files": len(files),
        "total_bytes": sum(file.size for file in files),
    }


def _manifest_file_payload(file: IngestionBatchManifestFile) -> dict[str, Any]:
    return {
        "client_file_id": file.client_file_id,
        "relative_path": file.relative_path,
        "size": file.size,
        "name": file.name,
        "metadata": dict(file.metadata),
    }


def _normalize_manifest_files(
    files: Sequence[Mapping[str, Any] | IngestionBatchManifestFile],
    *,
    limits: IngestionBatchLimits,
) -> list[IngestionBatchManifestFile]:
    if not files:
        raise IngestionBatchError(
            "batch manifest must include at least one file", reason="empty_batch"
        )
    if len(files) > limits.max_files:
        raise IngestionBatchError("batch exceeds configured file limit", reason="batch_file_limit")
    normalized: list[IngestionBatchManifestFile] = []
    seen_ids: set[str] = set()
    total_bytes = 0
    for item in files:
        if isinstance(item, IngestionBatchManifestFile):
            file = item
        else:
            file = IngestionBatchManifestFile(
                client_file_id=str(item.get("client_file_id") or ""),
                relative_path=str(item.get("relative_path") or item.get("name") or ""),
                size=int(item.get("size") or 0),
                name=str(
                    item.get("name") or PurePosixPath(str(item.get("relative_path") or "")).name
                ),
                metadata=dict(item.get("metadata") or {}),
            )
        client_file_id = _validate_client_file_id(file.client_file_id)
        if client_file_id in seen_ids:
            raise IngestionBatchError(
                f"duplicate client_file_id {client_file_id}", reason="duplicate_client_file_id"
            )
        seen_ids.add(client_file_id)
        size = _validate_file_size(file.size)
        relative_path = _safe_relative_path(file.relative_path)
        name = _safe_file_name(file.name or PurePosixPath(relative_path).name)
        total_bytes += size
        if total_bytes > limits.max_bytes:
            raise IngestionBatchError(
                "batch exceeds configured byte limit", reason="batch_byte_limit"
            )
        normalized.append(
            IngestionBatchManifestFile(
                client_file_id=client_file_id,
                relative_path=relative_path,
                size=size,
                name=name,
                metadata=dict(file.metadata),
            )
        )
    return normalized


def _ensure_compatible_manifest(state: WorkflowJobState, payload: Mapping[str, Any]) -> None:
    comparable_existing = {
        "collection": state.payload.get("collection"),
        "files": state.payload.get("files"),
        "total_files": state.payload.get("total_files"),
        "total_bytes": state.payload.get("total_bytes"),
    }
    comparable_requested = {
        "collection": payload.get("collection"),
        "files": payload.get("files"),
        "total_files": payload.get("total_files"),
        "total_bytes": payload.get("total_bytes"),
    }
    if comparable_existing != comparable_requested:
        raise IngestionBatchConflictError(
            "batch_id already exists with a different manifest", reason="batch_manifest_conflict"
        )


def _manifest_file_by_client_id(
    batch: WorkflowJobState, client_file_id: str
) -> IngestionBatchManifestFile | None:
    for raw in batch.payload.get("files", []):
        if not isinstance(raw, Mapping):
            continue
        if str(raw.get("client_file_id")) == client_file_id:
            return IngestionBatchManifestFile(
                client_file_id=client_file_id,
                relative_path=str(raw.get("relative_path") or ""),
                size=int(raw.get("size") or 0),
                name=str(raw.get("name") or ""),
                metadata=dict(raw.get("metadata") or {}),
            )
    return None


def _ensure_manifest_file_matches(
    manifest_file: IngestionBatchManifestFile,
    *,
    size: int,
    name: str | None,
    relative_path: str | None,
) -> None:
    if int(size) != int(manifest_file.size):
        raise IngestionBatchConflictError(
            "uploaded file size differs from batch manifest", reason="batch_file_size_conflict"
        )
    if name is not None and _safe_file_name(name) != manifest_file.name:
        raise IngestionBatchConflictError(
            "uploaded file name differs from batch manifest", reason="batch_file_name_conflict"
        )
    if (
        relative_path is not None
        and _safe_relative_path(relative_path) != manifest_file.relative_path
    ):
        raise IngestionBatchConflictError(
            "uploaded file path differs from batch manifest", reason="batch_file_path_conflict"
        )


def _batch_status_from_state(
    batch: WorkflowJobState, file_jobs: Sequence[WorkflowJobState]
) -> IngestionBatchStatus:
    jobs_by_client_id = {
        str(job.payload.get("client_file_id") or job.metadata.get("client_file_id")): job
        for job in file_jobs
    }
    files = []
    completed = failed = accepted = 0
    for raw in batch.payload.get("files", []):
        if not isinstance(raw, Mapping):
            continue
        item = dict(raw)
        client_file_id = str(item.get("client_file_id"))
        job = jobs_by_client_id.get(client_file_id)
        if job is not None:
            accepted += 1
            if job.status == "completed":
                completed += 1
            elif job.status == "failed":
                failed += 1
            item.update(
                {
                    "job_id": job.job_id,
                    "status": job.status,
                    "active_step": job.active_step,
                    "error": job.error,
                    "file_sha256": job.payload.get("file_sha256"),
                }
            )
        else:
            item.update({"job_id": None, "status": "not_uploaded", "active_step": None})
        files.append(item)
    return IngestionBatchStatus(
        batch_id=str(batch.payload.get("batch_id") or batch.job_id),
        tenant_id=batch.tenant_id,
        collection=_batch_collection(batch),
        status=_derived_batch_status(
            total_files=len(files), accepted=accepted, completed=completed, failed=failed
        ),
        files=files,
        total_files=len(files),
        total_bytes=int(batch.payload.get("total_bytes") or 0),
        accepted_files=accepted,
        completed_files=completed,
        failed_files=failed,
        pending_files=max(0, len(files) - completed - failed),
        metadata=dict(batch.metadata),
    )


def _derived_batch_status(*, total_files: int, accepted: int, completed: int, failed: int) -> str:
    if total_files > 0 and completed == total_files:
        return "completed"
    if failed > 0:
        return "failed"
    if accepted > 0:
        return "processing"
    return "pending"


def _file_admission_from_state(
    state: WorkflowJobState, *, existing: bool
) -> IngestionBatchFileAdmission:
    payload = dict(state.payload)
    metadata = dict(state.metadata)
    accepted_metadata = _mapping(metadata.get("accepted_metadata"))
    result = _mapping(metadata.get("result"))
    relative_path = str(
        payload.get("relative_path")
        or metadata.get("relative_path")
        or accepted_metadata.get("relative_path")
        or result.get("relative_path")
        or ""
    )
    return IngestionBatchFileAdmission(
        batch_id=str(payload.get("batch_id") or metadata.get("batch_id")),
        client_file_id=str(payload.get("client_file_id") or metadata.get("client_file_id")),
        job_id=state.job_id,
        status=state.status,
        existing=existing,
        file_sha256=str(
            payload.get("file_sha256")
            or metadata.get("file_sha256")
            or accepted_metadata.get("file_sha256")
            or result.get("file_sha256")
        ),
        relative_path=relative_path,
        name=_admission_file_name(payload, metadata, accepted_metadata, result, relative_path),
        collection=str(
            payload.get("collection")
            or metadata.get("collection")
            or accepted_metadata.get("collection")
            or result.get("collection")
            or "general"
        ),
    )


def _mapping(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def _admission_file_name(
    payload: Mapping[str, Any],
    metadata: Mapping[str, Any],
    accepted_metadata: Mapping[str, Any],
    result: Mapping[str, Any],
    relative_path: str,
) -> str:
    for mapping in (payload, metadata, accepted_metadata, result):
        for key in ("name", "file_name", "original_filename"):
            value = mapping.get(key)
            if value:
                try:
                    return _safe_file_name(str(value))
                except IngestionBatchError:
                    continue
    if relative_path:
        return PurePosixPath(relative_path).name
    return "uploaded-file"


async def _load_batch_file_jobs(
    pool: Any, *, tenant_id: str, batch_id: str, conn: Any | None = None
) -> list[WorkflowJobState]:
    if conn is not None:
        rows = await _fetch_batch_file_job_rows(conn, tenant_id=tenant_id, batch_id=batch_id)
    elif pool is None or not hasattr(pool, "acquire"):
        return []
    else:
        async with pool.acquire() as acquired:
            rows = await _fetch_batch_file_job_rows(
                acquired, tenant_id=tenant_id, batch_id=batch_id
            )
    from triple_hybrid_rag.workflows import workflow_state_from_row

    return [workflow_state_from_row(row) for row in rows]


async def _fetch_batch_file_job_rows(conn: Any, *, tenant_id: str, batch_id: str) -> list[Any]:
    fetch = getattr(conn, "fetch", None)
    if fetch is None:
        return []
    rows = await fetch(
        """
            SELECT job_id, tenant_id, workflow_name, status, active_step,
                   completed_steps, payload, metadata, attempts, error, max_attempts,
                   idempotency_key, lease_owner, lease_expires_at,
                   last_heartbeat_at, checkpoint_version
            FROM rag_workflow_jobs
            WHERE tenant_id = $1
              AND workflow_name = $2
              AND COALESCE(payload->>'batch_id', metadata->>'batch_id') = $3
            ORDER BY payload->>'relative_path', job_id
            """,
        tenant_id,
        FILE_WORKFLOW_NAME,
        batch_id,
    )
    return list(rows)


async def _find_batch_file_job(
    pool: Any, *, tenant_id: str, batch_id: str, client_file_id: str, conn: Any | None = None
) -> WorkflowJobState | None:
    if conn is not None:
        row = await _fetch_batch_file_job_row(
            conn, tenant_id=tenant_id, batch_id=batch_id, client_file_id=client_file_id
        )
    elif pool is None or not hasattr(pool, "acquire"):
        return None
    else:
        async with pool.acquire() as acquired:
            row = await _fetch_batch_file_job_row(
                acquired, tenant_id=tenant_id, batch_id=batch_id, client_file_id=client_file_id
            )
    if row is None:
        return None
    from triple_hybrid_rag.workflows import workflow_state_from_row

    return workflow_state_from_row(row)


async def _fetch_batch_file_job_row(
    conn: Any, *, tenant_id: str, batch_id: str, client_file_id: str
) -> Any | None:
    fetchrow = getattr(conn, "fetchrow", None)
    if fetchrow is None:
        return None
    return await fetchrow(
        """
            SELECT job_id, tenant_id, workflow_name, status, active_step,
                   completed_steps, payload, metadata, attempts, error, max_attempts,
                   idempotency_key, lease_owner, lease_expires_at,
                   last_heartbeat_at, checkpoint_version
            FROM rag_workflow_jobs
            WHERE tenant_id = $1
              AND workflow_name = $2
              AND COALESCE(payload->>'batch_id', metadata->>'batch_id') = $3
              AND COALESCE(payload->>'client_file_id', metadata->>'client_file_id') = $4
            ORDER BY updated_at DESC
            LIMIT 1
            """,
        tenant_id,
        FILE_WORKFLOW_NAME,
        batch_id,
        client_file_id,
    )


@asynccontextmanager
async def _ingestion_batch_advisory_lock(
    pool: Any, *, tenant_id: str, batch_id: str
) -> AsyncIterator[Any | None]:
    if pool is None or not hasattr(pool, "acquire"):
        yield None
        return
    lock_key = _advisory_lock_key(tenant_id, batch_id)
    async with pool.acquire() as conn:
        execute = getattr(conn, "execute", None)
        transaction = getattr(conn, "transaction", None)
        if execute is None:
            yield conn
            return
        if transaction is None:
            await execute("SELECT pg_advisory_lock($1)", lock_key)
            try:
                yield conn
            finally:
                await execute("SELECT pg_advisory_unlock($1)", lock_key)
            return
        async with transaction():
            await execute("SELECT pg_advisory_xact_lock($1)", lock_key)
            yield conn


def _workflow_store_for_locked_connection(
    store: WorkflowJobStore | None, pool: Any, conn: Any | None
) -> WorkflowJobStore:
    if store is not None:
        return store
    return AsyncDBWorkflowJobStore(conn if conn is not None else pool)


def _advisory_lock_key(tenant_id: str, batch_id: str) -> int:
    digest = hashlib.sha256(f"{tenant_id}:{batch_id}".encode()).digest()
    return int.from_bytes(digest[:8], "big", signed=True)


def _batch_idempotency_key(tenant_id: str, batch_id: str) -> str:
    return f"dashboard-ingestion-batch:{tenant_id}:{batch_id}"


def _batch_file_idempotency_key(
    tenant_id: str, batch_id: str, client_file_id: str, file_sha256: str
) -> str:
    return f"dashboard-ingestion-file:{tenant_id}:{batch_id}:{client_file_id}:{file_sha256}"


def _batch_file_job_id(batch_id: str, client_file_id: str) -> str:
    digest = hashlib.sha256(f"{batch_id}:{client_file_id}".encode()).hexdigest()[:24]
    return f"batch-file-{digest}"


def _batch_collection(batch: WorkflowJobState) -> str:
    return str(batch.payload.get("collection") or batch.metadata.get("collection") or "general")


def _validate_identifier(value: str, *, field: str) -> str:
    text = str(value or "").strip()
    if not _SAFE_IDENTIFIER.fullmatch(text):
        raise IngestionBatchError(f"invalid {field}", reason=f"invalid_{field}")
    return text


def _validate_client_file_id(value: str) -> str:
    text = str(value or "").strip()
    if (
        not text
        or len(text) > MAX_CLIENT_FILE_ID_LENGTH
        or any(char in text for char in "\x00\r\n")
    ):
        raise IngestionBatchError("invalid client_file_id", reason="invalid_client_file_id")
    return text


def _validate_tenant(value: str) -> str:
    return _validate_identifier(value, field="tenant_id")


def _validate_collection(value: str) -> str:
    text = str(value or "").strip()
    if not text or len(text) > 128 or any(char in text for char in "\x00\r\n"):
        raise IngestionBatchError("invalid collection", reason="invalid_collection")
    return text


def _validate_file_size(value: int) -> int:
    size = int(value)
    if size < 0:
        raise IngestionBatchError("file size must be non-negative", reason="invalid_file_size")
    return size


def _validate_sha256(value: str) -> str:
    text = str(value or "").strip().lower()
    if not re.fullmatch(r"[0-9a-f]{64}", text):
        raise IngestionBatchError("invalid file sha256", reason="invalid_file_sha256")
    return text


def _safe_file_name(value: str) -> str:
    text = str(value or "").strip()
    if not text or text in {".", ".."} or "/" in text or "\\" in text or "\x00" in text:
        raise IngestionBatchError("invalid file name", reason="invalid_file_name")
    return text


def validate_relative_path(value: str) -> str:
    """Validate upload relative-path metadata without using it as a write path."""

    return _safe_relative_path(value)


def _safe_relative_path(value: str) -> str:
    raw = str(value or "").replace("\\", "/").strip()
    if not raw or raw.startswith("/") or "\x00" in raw or ":" in PurePosixPath(raw).parts[0]:
        raise IngestionBatchError("invalid relative path", reason="invalid_relative_path")
    path = PurePosixPath(raw)
    if any(part in {"", ".", ".."} for part in path.parts):
        raise IngestionBatchError("invalid relative path", reason="invalid_relative_path")
    return path.as_posix()


def status_payload(status: IngestionBatchStatus) -> dict[str, Any]:
    """JSON-ready representation for route adapters."""

    return {
        "batch_id": status.batch_id,
        "tenant_id": status.tenant_id,
        "collection": status.collection,
        "status": status.status,
        "files": list(status.files),
        "total_files": status.total_files,
        "total_bytes": status.total_bytes,
        "accepted_files": status.accepted_files,
        "completed_files": status.completed_files,
        "failed_files": status.failed_files,
        "pending_files": status.pending_files,
        "metadata": dict(status.metadata),
    }


def admission_payload(admission: IngestionBatchFileAdmission) -> dict[str, Any]:
    """JSON-ready representation for upload route adapters."""

    return {
        "batch_id": admission.batch_id,
        "client_file_id": admission.client_file_id,
        "job_id": admission.job_id,
        "status": admission.status,
        "existing": admission.existing,
        "file_sha256": admission.file_sha256,
        "relative_path": admission.relative_path,
        "name": admission.name,
        "collection": admission.collection,
    }


# Compact helper for tests and route adapters that receive raw bytes.
def sha256_bytes(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


# Keep json imported: route adapters often use this helper to log compact payloads.
def compact_json(value: Mapping[str, Any]) -> str:
    return json.dumps(dict(value), sort_keys=True, separators=(",", ":"))
