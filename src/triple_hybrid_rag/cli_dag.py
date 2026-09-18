"""CLI adapter for durable DAG execution plans."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, TextIO

from triple_hybrid_rag.agents.dag_workflow import DAGPlan, build_dag_handlers, parse_dag_plan
from triple_hybrid_rag.cli_workflows import _close_pool, _loads_mapping, _required_pool
from triple_hybrid_rag.config import get_settings
from triple_hybrid_rag.workflow_controls import workflow_state_public
from triple_hybrid_rag.workflows import (
    AsyncDBWorkflowJobStore,
    LocalDBWorkflowRunner,
    WorkflowDefinition,
    WorkflowJobState,
)


def register_dag_commands(subparsers: argparse._SubParsersAction[Any]) -> None:
    """Register durable DAG execution-plan commands."""

    dag = subparsers.add_parser(
        "dag",
        help="Validate and run durable DAG execution plans through workflow checkpoints",
    )
    dag_sub = dag.add_subparsers(dest="dag_command", required=True)

    validate = dag_sub.add_parser("validate", help="Validate a DAG plan and show execution order")
    _add_plan_args(validate)
    validate.add_argument("--json", action="store_true")

    submit = dag_sub.add_parser(
        "submit",
        help="Persist a pending executable DAG workflow job without running actions",
    )
    _add_plan_args(submit)
    _add_job_args(submit)
    submit.add_argument("--json", action="store_true")

    execute = dag_sub.add_parser(
        "execute",
        help="Run or resume a DAG workflow job with durable per-step checkpoints",
    )
    _add_plan_args(execute)
    _add_job_args(execute)
    resume = execute.add_mutually_exclusive_group()
    resume.add_argument("--resume", dest="resume", action="store_true", default=True)
    resume.add_argument("--no-resume", dest="resume", action="store_false")
    execute.add_argument("--json", action="store_true")

    status = dag_sub.add_parser("status", help="Read one tenant-scoped DAG workflow job")
    status.add_argument("job_id")
    status.add_argument("--tenant", default="default")
    status.add_argument("--json", action="store_true")


def run_dag_command(
    args: argparse.Namespace,
    *,
    output_stream: TextIO | None = None,
) -> int:
    """Run a DAG CLI command and emit a JSON payload."""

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
    command = _command(args)
    if args.dag_command == "validate":
        plan = load_dag_plan(args)
        return {
            "command": command,
            "status": "ok",
            "plan": plan.public_dict(),
        }

    config = get_settings()
    pool = await _required_pool(config, tenant_id=args.tenant)
    try:
        if args.dag_command == "status":
            runner = _runner_for_pool(pool, definitions=())
            state = await runner.get_status(args.job_id, tenant_id=args.tenant)
            if state is None:
                return {"command": command, "status": "missing", "tenant_id": args.tenant}
            return {
                "command": command,
                "status": "ok",
                "tenant_id": args.tenant,
                "job": workflow_state_public(state),
            }

        plan = load_dag_plan(args)
        plan.require_executable()
        definition = plan.workflow_definition()
        runner = _runner_for_pool(pool, definitions=(definition,))
        payload = _loads_mapping(args.payload_json, field="payload_json")
        metadata = _dag_metadata(plan, args)
        if args.dag_command == "submit":
            state = await runner.submit_workflow(
                definition.name,
                payload,
                tenant_id=args.tenant,
                job_id=args.job_id,
                metadata=metadata,
                idempotency_key=args.idempotency_key,
            )
            return _job_payload(command, args.tenant, state, plan=plan)
        if args.dag_command == "execute":
            result = await runner.run_workflow(
                definition.name,
                payload,
                tenant_id=args.tenant,
                job_id=args.job_id,
                metadata=metadata,
                handlers=build_dag_handlers(plan, pool),
                resume=bool(args.resume),
                idempotency_key=args.idempotency_key,
            )
            response = _job_payload(command, args.tenant, result.state, plan=plan)
            response["result"] = {"success": result.success, "error": result.error}
            if not result.success:
                response["status"] = "error"
            return response
    finally:
        await _close_pool(pool)
    raise ValueError(f"unknown DAG command: {args.dag_command}")


def _runner_for_pool(
    pool: Any, *, definitions: Sequence[WorkflowDefinition]
) -> LocalDBWorkflowRunner:
    return LocalDBWorkflowRunner(
        job_store=AsyncDBWorkflowJobStore(pool),
        definitions=definitions or None,
    )


def _job_payload(
    command: str, tenant_id: str, state: WorkflowJobState, *, plan: DAGPlan
) -> dict[str, Any]:
    return {
        "command": command,
        "status": "ok",
        "tenant_id": tenant_id,
        "plan": plan.public_dict(),
        "job": workflow_state_public(state),
    }


def _dag_metadata(plan: DAGPlan, args: argparse.Namespace) -> dict[str, Any]:
    return {
        **_loads_mapping(args.metadata_json, field="metadata_json"),
        "capability_id": plan.public_dict()["capability_id"],
        "submitted_via": "cli.dag",
        "dag_plan": plan.public_dict(),
    }


def _add_plan_args(parser: argparse.ArgumentParser) -> None:
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--plan-json", help="DAG plan JSON object")
    source.add_argument("--plan-file", type=Path, help="Path to a DAG plan JSON file")


def _add_job_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--tenant", default="default")
    parser.add_argument("--payload-json", default="{}")
    parser.add_argument("--metadata-json", default="{}")
    parser.add_argument("--job-id", default=None)
    parser.add_argument("--idempotency-key", default=None)


def load_dag_plan(args: argparse.Namespace) -> DAGPlan:
    raw = args.plan_json if args.plan_json is not None else args.plan_file.read_text()
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("DAG plan must be valid JSON") from exc
    if not isinstance(payload, Mapping):
        raise ValueError("DAG plan must be a JSON object")
    return parse_dag_plan(payload)


def _command(args: argparse.Namespace) -> str:
    return f"dag {getattr(args, 'dag_command', '')}".strip()


__all__ = ["load_dag_plan", "register_dag_commands", "run_dag_command"]
