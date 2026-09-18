"""CLI controls for durable workflow backends and jobs."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Mapping
from typing import Any, TextIO

from triple_hybrid_rag.config import RAGConfig, get_settings
from triple_hybrid_rag.tenant import TenantScopedPool
from triple_hybrid_rag.workflow_controls import (
    cancel_workflow_job,
    get_workflow_job,
    list_workflow_jobs,
    resolve_workflow_database,
    retry_workflow_job,
    submit_workflow_job,
    workflow_backend_status,
    workflow_state_public,
)


def register_workflow_commands(subparsers: argparse._SubParsersAction[Any]) -> None:
    workflows = subparsers.add_parser("workflows", help="Durable workflow backend and job controls")
    workflows_sub = workflows.add_subparsers(dest="workflow_command", required=True)

    status = workflows_sub.add_parser("status", help="Show workflow backend configuration status")
    status.add_argument("--tenant", default="default")
    status.add_argument("--verify", action="store_true", help="Verify DB reachability")
    status.add_argument("--json", action="store_true")

    jobs = workflows_sub.add_parser("jobs", help="List tenant-scoped workflow jobs")
    jobs.add_argument("--tenant", default="default")
    jobs.add_argument("--limit", type=int, default=50)
    jobs.add_argument("--json", action="store_true")

    job_status = workflows_sub.add_parser("job-status", help="Read one tenant-scoped workflow job")
    job_status.add_argument("job_id")
    job_status.add_argument("--tenant", default="default")
    job_status.add_argument("--json", action="store_true")

    submit = workflows_sub.add_parser(
        "submit", help="Persist a pending workflow job without executing effects"
    )
    submit.add_argument("--tenant", default="default")
    submit.add_argument("--workflow-name", default="cold_path")
    submit.add_argument("--payload-json", default="{}")
    submit.add_argument("--metadata-json", default="{}")
    submit.add_argument("--step", action="append", default=[])
    submit.add_argument("--job-id", default=None)
    submit.add_argument("--idempotency-key", default=None)
    submit.add_argument("--json", action="store_true")

    cancel = workflows_sub.add_parser("cancel", help="Cancel one tenant-scoped workflow job")
    cancel.add_argument("job_id")
    cancel.add_argument("--tenant", default="default")
    cancel.add_argument("--reason", default="cancelled")
    cancel.add_argument("--json", action="store_true")

    retry = workflows_sub.add_parser("retry", help="Reset one failed workflow job to pending")
    retry.add_argument("job_id")
    retry.add_argument("--tenant", default="default")
    retry.add_argument("--json", action="store_true")


def run_workflow_command(
    args: argparse.Namespace,
    *,
    output_stream: TextIO | None = None,
) -> int:
    stream = output_stream or sys.stdout
    try:
        payload = asyncio.run(_run_payload(args))
        exit_code = 0 if payload.get("status") in {"ok", "pass"} else 1
    except ValueError as exc:
        payload = {"command": _command(args), "status": "invalid", "error": str(exc)}
        exit_code = 2
    except Exception as exc:
        payload = {
            "command": _command(args),
            "status": "error",
            "error_type": type(exc).__name__,
        }
        exit_code = 1
    print(json.dumps(payload, default=str, indent=2), file=stream)
    return exit_code


async def _run_payload(args: argparse.Namespace) -> dict[str, Any]:
    config = get_settings()
    command = _command(args)
    if args.workflow_command == "status":
        pool = await _optional_pool(config, tenant_id=args.tenant) if args.verify else None
        try:
            status = await workflow_backend_status(
                config,
                pool=pool,
                tenant_id=args.tenant,
                verify=bool(args.verify),
            )
        finally:
            if pool is not None:
                await _close_pool(pool)
        return {
            "command": command,
            "status": "ok",
            "tenant_id": args.tenant,
            **status.public_dict(),
        }

    pool = await _required_pool(config, tenant_id=args.tenant)
    try:
        if args.workflow_command == "jobs":
            jobs = await list_workflow_jobs(pool, tenant_id=args.tenant, limit=args.limit)
            return {
                "command": command,
                "status": "ok",
                "tenant_id": args.tenant,
                "jobs": [workflow_state_public(job) for job in jobs],
            }
        if args.workflow_command == "job-status":
            state = await get_workflow_job(pool, tenant_id=args.tenant, job_id=args.job_id)
            if state is None:
                return {"command": command, "status": "missing", "tenant_id": args.tenant}
            return {
                "command": command,
                "status": "ok",
                "tenant_id": args.tenant,
                "job": workflow_state_public(state),
            }
        if args.workflow_command == "submit":
            state = await submit_workflow_job(
                pool,
                tenant_id=args.tenant,
                workflow_name=args.workflow_name,
                payload=_loads_mapping(args.payload_json, field="payload_json"),
                metadata={
                    **_loads_mapping(args.metadata_json, field="metadata_json"),
                    "submitted_via": "cli",
                },
                job_id=args.job_id,
                idempotency_key=args.idempotency_key,
                steps=tuple(args.step or ("execute",)),
            )
            return {
                "command": command,
                "status": "ok",
                "tenant_id": args.tenant,
                "job": workflow_state_public(state),
            }
        if args.workflow_command == "cancel":
            state = await cancel_workflow_job(
                pool, tenant_id=args.tenant, job_id=args.job_id, reason=args.reason
            )
            return {
                "command": command,
                "status": "ok",
                "tenant_id": args.tenant,
                "job": workflow_state_public(state),
            }
        if args.workflow_command == "retry":
            state = await retry_workflow_job(pool, tenant_id=args.tenant, job_id=args.job_id)
            return {
                "command": command,
                "status": "ok",
                "tenant_id": args.tenant,
                "job": workflow_state_public(state),
            }
    finally:
        await _close_pool(pool)
    raise ValueError(f"unknown workflow command: {args.workflow_command}")


async def _optional_pool(config: RAGConfig, *, tenant_id: str) -> Any | None:
    resolution = resolve_workflow_database(config)
    if not resolution.configured:
        return None
    return await _create_pool(resolution.value, tenant_id=tenant_id)


async def _required_pool(config: RAGConfig, *, tenant_id: str) -> Any:
    resolution = resolve_workflow_database(config)
    if not resolution.configured:
        raise ValueError("workflow database is not configured")
    return await _create_pool(resolution.value, tenant_id=tenant_id)


async def _create_pool(database_url: str, *, tenant_id: str) -> TenantScopedPool:
    asyncpg = __import__("asyncpg")
    pool = await asyncpg.create_pool(database_url, min_size=1, max_size=2)
    return TenantScopedPool(pool, tenant_id)


async def _close_pool(pool: Any) -> None:
    raw = getattr(pool, "raw_pool", pool)
    close = getattr(raw, "close", None)
    if close is not None:
        result = close()
        if hasattr(result, "__await__"):
            await result


def _loads_mapping(raw: str, *, field: str) -> Mapping[str, Any]:
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{field} must be valid JSON") from exc
    if not isinstance(value, Mapping):
        raise ValueError(f"{field} must be a JSON object")
    return value


def _command(args: argparse.Namespace) -> str:
    return f"workflows {getattr(args, 'workflow_command', '')}".strip()


__all__ = ["register_workflow_commands", "run_workflow_command"]
