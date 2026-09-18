"""Durable repository for analytics engine runs."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Any
from uuid import uuid4

from triple_hybrid_rag.tenant import TenantScopedPool

ANALYTICS_STATUS_PENDING = "pending"
ANALYTICS_STATUS_RUNNING = "running"
ANALYTICS_STATUS_COMPLETED = "completed"
ANALYTICS_STATUS_FAILED = "failed"


class AnalyticsRunConflictError(ValueError):
    """An existing run cannot be overwritten or finalized again."""


@dataclass(frozen=True)
class AnalyticsRunRecord:
    tenant_id: str
    run_id: str
    function_name: str
    function_version: str
    input_payload: dict[str, Any] = field(default_factory=dict)
    result_payload: dict[str, Any] = field(default_factory=dict)
    status: str = ANALYTICS_STATUS_PENDING
    error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: datetime | None = None
    completed_at: datetime | None = None


class AnalyticsRunRepository:
    """Tenant-scoped persistence for advanced analytics inputs and results."""

    def __init__(self, pool: Any) -> None:
        self.pool = pool

    async def start_run(
        self,
        *,
        tenant_id: str,
        function_name: str,
        function_version: str,
        input_payload: Mapping[str, Any],
        run_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> AnalyticsRunRecord:
        active_tenant_id = _required_text("tenant_id", tenant_id)
        active_function_name = _required_text("function_name", function_name)
        active_function_version = _required_text("function_version", function_version)
        active_run_id = _required_text("run_id", run_id or str(uuid4()))
        async with _acquire_tenant_connection(self.pool, tenant_id=active_tenant_id) as conn:
            row = await conn.fetchrow(
                """
                INSERT INTO rag_analytics_runs (
                    tenant_id, run_id, function_name, function_version, input_payload,
                    result_payload, status, error, metadata
                )
                VALUES ($1, $2, $3, $4, $5::jsonb, '{}'::jsonb, $6, NULL, $7::jsonb)
                ON CONFLICT (tenant_id, run_id) DO NOTHING
                RETURNING tenant_id, run_id, function_name, function_version, input_payload,
                          result_payload, status, error, metadata, created_at, completed_at
                """,
                active_tenant_id,
                active_run_id,
                active_function_name,
                active_function_version,
                _json_payload(input_payload),
                ANALYTICS_STATUS_RUNNING,
                _json_payload(metadata or {}),
            )
        if row is None:
            raise AnalyticsRunConflictError(f"Analytics run already exists: {active_run_id}")
        return analytics_run_from_row(row)

    async def complete_run(
        self,
        *,
        tenant_id: str,
        run_id: str,
        result_payload: Mapping[str, Any],
        metadata: Mapping[str, Any] | None = None,
    ) -> AnalyticsRunRecord:
        return await self._finish_run(
            tenant_id=_required_text("tenant_id", tenant_id),
            run_id=_required_text("run_id", run_id),
            status=ANALYTICS_STATUS_COMPLETED,
            result_payload=result_payload,
            error=None,
            metadata=metadata,
        )

    async def fail_run(
        self,
        *,
        tenant_id: str,
        run_id: str,
        error: str,
        result_payload: Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> AnalyticsRunRecord:
        return await self._finish_run(
            tenant_id=_required_text("tenant_id", tenant_id),
            run_id=_required_text("run_id", run_id),
            status=ANALYTICS_STATUS_FAILED,
            result_payload=result_payload or {},
            error=error,
            metadata=metadata,
        )

    async def get_run(self, *, tenant_id: str, run_id: str) -> AnalyticsRunRecord | None:
        active_tenant_id = _required_text("tenant_id", tenant_id)
        active_run_id = _required_text("run_id", run_id)
        async with _acquire_tenant_connection(self.pool, tenant_id=active_tenant_id) as conn:
            row = await conn.fetchrow(
                """
                SELECT tenant_id, run_id, function_name, function_version, input_payload,
                       result_payload, status, error, metadata, created_at, completed_at
                FROM rag_analytics_runs
                WHERE tenant_id = $1 AND run_id = $2
                """,
                active_tenant_id,
                active_run_id,
            )
        return analytics_run_from_row(row) if row is not None else None

    async def list_runs(
        self,
        *,
        tenant_id: str,
        function_name: str | None = None,
        limit: int = 50,
    ) -> list[AnalyticsRunRecord]:
        active_tenant_id = _required_text("tenant_id", tenant_id)
        if limit < 1:
            raise ValueError("limit must be greater than zero")
        async with _acquire_tenant_connection(self.pool, tenant_id=active_tenant_id) as conn:
            if function_name:
                active_function_name = _required_text("function_name", function_name)
                rows = await conn.fetch(
                    """
                    SELECT tenant_id, run_id, function_name, function_version, input_payload,
                           result_payload, status, error, metadata, created_at, completed_at
                    FROM rag_analytics_runs
                    WHERE tenant_id = $1 AND function_name = $2
                    ORDER BY created_at DESC
                    LIMIT $3
                    """,
                    active_tenant_id,
                    active_function_name,
                    limit,
                )
            else:
                rows = await conn.fetch(
                    """
                    SELECT tenant_id, run_id, function_name, function_version, input_payload,
                           result_payload, status, error, metadata, created_at, completed_at
                    FROM rag_analytics_runs
                    WHERE tenant_id = $1
                    ORDER BY created_at DESC
                    LIMIT $2
                    """,
                    active_tenant_id,
                    limit,
                )
        return [analytics_run_from_row(row) for row in rows]

    async def _finish_run(
        self,
        *,
        tenant_id: str,
        run_id: str,
        status: str,
        result_payload: Mapping[str, Any],
        error: str | None,
        metadata: Mapping[str, Any] | None,
    ) -> AnalyticsRunRecord:
        if status not in {
            ANALYTICS_STATUS_COMPLETED,
            ANALYTICS_STATUS_FAILED,
        }:
            raise ValueError(f"Invalid analytics run terminal status: {status}")
        active_tenant_id = _required_text("tenant_id", tenant_id)
        active_run_id = _required_text("run_id", run_id)
        async with _acquire_tenant_connection(self.pool, tenant_id=active_tenant_id) as conn:
            row = await conn.fetchrow(
                """
                UPDATE rag_analytics_runs
                SET result_payload = $3::jsonb,
                    status = $4,
                    error = $5,
                    metadata = metadata || $6::jsonb,
                    completed_at = CURRENT_TIMESTAMP
                WHERE tenant_id = $1 AND run_id = $2 AND status = 'running'
                RETURNING tenant_id, run_id, function_name, function_version, input_payload,
                          result_payload, status, error, metadata, created_at, completed_at
                """,
                active_tenant_id,
                active_run_id,
                _json_payload(result_payload),
                status,
                error,
                _json_payload(metadata or {}),
            )
        if row is None:
            existing = await self.get_run(tenant_id=active_tenant_id, run_id=active_run_id)
            if existing is not None:
                raise AnalyticsRunConflictError(
                    f"Analytics run is already terminal: {active_run_id}"
                )
            raise ValueError(f"Unknown analytics run: {run_id}")
        return analytics_run_from_row(row)


def analytics_run_from_row(row: Mapping[str, Any]) -> AnalyticsRunRecord:
    return AnalyticsRunRecord(
        tenant_id=str(row["tenant_id"]),
        run_id=str(row["run_id"]),
        function_name=str(row["function_name"]),
        function_version=str(row["function_version"]),
        input_payload=dict(_decode_json(row["input_payload"], {})),
        result_payload=dict(_decode_json(row["result_payload"], {})),
        status=str(row["status"]),
        error=row.get("error"),
        metadata=dict(_decode_json(row["metadata"], {})),
        created_at=row.get("created_at"),
        completed_at=row.get("completed_at"),
    )


def _json_default(value: object) -> object:
    if isinstance(value, datetime | date):
        return value.isoformat()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def _json_payload(value: object) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=_json_default)


def _required_text(field_name: str, value: str) -> str:
    normalized = str(value).strip()
    if not normalized:
        raise ValueError(f"{field_name} must not be empty")
    return normalized


def _decode_json(value: Any, default: Any) -> Any:
    if value is None:
        return default
    if isinstance(value, str):
        return json.loads(value)
    return value


@asynccontextmanager
async def _acquire_tenant_connection(pool: Any, *, tenant_id: str) -> AsyncIterator[Any]:
    if hasattr(pool, "for_tenant"):
        async with pool.for_tenant(tenant_id).acquire() as conn:
            yield conn
        return
    if isinstance(pool, TenantScopedPool):
        async with pool.acquire() as conn:
            yield conn
        return
    if hasattr(pool, "acquire"):
        async with TenantScopedPool(pool, tenant_id).acquire() as conn:
            yield conn
        return
    yield pool
