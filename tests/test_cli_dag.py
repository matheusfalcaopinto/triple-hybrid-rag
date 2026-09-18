from __future__ import annotations

import argparse
import copy
import json
from contextlib import asynccontextmanager
from datetime import timedelta
from typing import Any

import pytest

from triple_hybrid_rag import cli, cli_dag
from triple_hybrid_rag.agents.dag_workflow import build_dag_handlers, parse_dag_plan
from triple_hybrid_rag.workflows import (
    LocalDBWorkflowRunner,
    WorkflowDefinition,
    WorkflowJobState,
    WorkflowJobStore,
)


class MemoryAuditConnection:
    def __init__(self) -> None:
        self.events: dict[tuple[str, str], dict[str, Any]] = {}

    async def fetchval(self, query: str, *args: Any) -> bool | None:
        normalized = " ".join(query.lower().split())
        if "insert into rag_audit_events" not in normalized:
            raise AssertionError(f"unexpected fetchval query: {query}")
        event_id, tenant_id = str(args[0]), str(args[1])
        key = (tenant_id, event_id)
        if key in self.events:
            return None
        self.events[key] = {
            "event_id": event_id,
            "tenant_id": tenant_id,
            "actor": str(args[2]),
            "action": str(args[3]),
            "resource_type": str(args[4]),
            "resource_id": str(args[5]),
            "outcome": str(args[6]),
            "metadata": json.loads(args[7]),
        }
        return True

    async def fetchrow(self, query: str, *args: Any) -> dict[str, Any] | None:
        normalized = " ".join(query.lower().split())
        if "from rag_audit_events" not in normalized:
            raise AssertionError(f"unexpected fetchrow query: {query}")
        row = self.events.get((str(args[0]), str(args[1])))
        return None if row is None else dict(row)


class MemoryAuditPool:
    def __init__(self) -> None:
        self.conn = MemoryAuditConnection()

    @asynccontextmanager
    async def acquire(self) -> Any:
        yield self.conn


class MemoryWorkflowStore(WorkflowJobStore):
    def __init__(self) -> None:
        self.rows: dict[tuple[str, str], WorkflowJobState] = {}

    async def get(self, job_id: str, *, tenant_id: str | None = None) -> WorkflowJobState | None:
        if tenant_id is not None:
            return self.rows.get((tenant_id, job_id))
        matches = [
            state for (_tenant, row_job_id), state in self.rows.items() if row_job_id == job_id
        ]
        return matches[0] if matches else None

    async def save(self, state: WorkflowJobState) -> None:
        self.rows[(state.tenant_id, state.job_id)] = copy.deepcopy(state)

    async def find_by_idempotency_key(
        self, *, tenant_id: str, workflow_name: str, idempotency_key: str
    ) -> WorkflowJobState | None:
        for state in self.rows.values():
            if (
                state.tenant_id == tenant_id
                and state.workflow_name == workflow_name
                and state.metadata.get("idempotency_key") == idempotency_key
            ):
                return state
        return None

    async def claim_lease(
        self,
        state: WorkflowJobState,
        *,
        lease_owner: str,
        lease_ttl: timedelta,
    ) -> WorkflowJobState | None:
        return await super().claim_lease(state, lease_owner=lease_owner, lease_ttl=lease_ttl)


@pytest.fixture
def memory_cli(monkeypatch: pytest.MonkeyPatch) -> tuple[MemoryWorkflowStore, MemoryAuditPool]:
    store = MemoryWorkflowStore()
    audit_pool = MemoryAuditPool()

    async def fake_required_pool(_config: Any, *, tenant_id: str) -> MemoryAuditPool:
        return audit_pool

    async def fake_close_pool(_pool: Any) -> None:
        return None

    def fake_runner_for_pool(
        _pool: Any, *, definitions: tuple[WorkflowDefinition, ...]
    ) -> LocalDBWorkflowRunner:
        return LocalDBWorkflowRunner(job_store=store, definitions=definitions or None)

    monkeypatch.setattr(cli_dag, "_required_pool", fake_required_pool)
    monkeypatch.setattr(cli_dag, "_close_pool", fake_close_pool)
    monkeypatch.setattr(cli_dag, "_runner_for_pool", fake_runner_for_pool)
    return store, audit_pool


def _args(argv: list[str]) -> argparse.Namespace:
    return cli._build_parser().parse_args(argv)


def test_dag_validate_outputs_topological_checkpoint_contract(
    capsys: pytest.CaptureFixture[str],
) -> None:
    plan = json.dumps(
        {
            "name": "research.plan",
            "nodes": [
                {"id": "plan"},
                {"id": "execute", "depends_on": ["plan"]},
                {"id": "verify", "depends_on": ["execute"]},
            ],
        }
    )

    code = cli_dag.run_dag_command(_args(["dag", "validate", "--plan-json", plan, "--json"]))

    payload = json.loads(capsys.readouterr().out)
    assert code == 0
    assert payload["status"] == "ok"
    assert payload["plan"]["capability_id"] == "research.dag_execution_plans"
    assert payload["plan"]["execution_order"] == ["plan", "execute", "verify"]
    assert payload["plan"]["checkpoint_contract"] == (
        "rag_workflow_jobs.completed_steps in topological order"
    )


def test_dag_validate_rejects_cycles(capsys: pytest.CaptureFixture[str]) -> None:
    plan = json.dumps(
        {
            "nodes": ["plan", "execute"],
            "edges": [["plan", "execute"], ["execute", "plan"]],
        }
    )

    code = cli_dag.run_dag_command(_args(["dag", "validate", "--plan-json", plan, "--json"]))

    payload = json.loads(capsys.readouterr().out)
    assert code == 2
    assert payload["status"] == "invalid"
    assert "cycle" in payload["error"]


def test_dag_execute_uses_durable_workflow_runner_and_checkpoints_steps(
    memory_cli: tuple[MemoryWorkflowStore, MemoryAuditPool],
    capsys: pytest.CaptureFixture[str],
) -> None:
    plan = json.dumps(
        {
            "name": "research.plan",
            "nodes": [
                {"id": "plan", "action": {"type": "assert_payload", "key": "query"}},
                {"id": "execute", "action": {"type": "audit_event", "resource_id": "exec"}},
                {"id": "verify", "action": {"type": "audit_event", "resource_id": "verify"}},
            ],
            "edges": [["plan", "execute"], ["execute", "verify"]],
        }
    )

    code = cli_dag.run_dag_command(
        _args(
            [
                "dag",
                "execute",
                "--tenant",
                "tenant-a",
                "--job-id",
                "dag-job-1",
                "--idempotency-key",
                "dag-key-1",
                "--payload-json",
                '{"query":"q"}',
                "--metadata-json",
                '{"api_key":"secret"}',
                "--plan-json",
                plan,
                "--json",
            ]
        )
    )

    payload = json.loads(capsys.readouterr().out)
    store, audit_pool = memory_cli
    state = store.rows[("tenant-a", "dag-job-1")]
    assert code == 0
    assert payload["status"] == "ok"
    assert payload["result"] == {"success": True, "error": None}
    assert payload["job"]["status"] == "completed"
    assert payload["job"]["completed_steps"] == ["plan", "execute", "verify"]
    assert payload["job"]["metadata"]["api_key"] == "<redacted>"
    assert state.completed_steps == ["plan", "execute", "verify"]
    assert state.metadata["step_outputs"]["verify"]["effect"] == "audit_event"
    assert len(audit_pool.conn.events) == 2
    assert state.checkpoint_version > 0


def test_dag_status_is_tenant_scoped(
    memory_cli: tuple[MemoryWorkflowStore, MemoryAuditPool],
    capsys: pytest.CaptureFixture[str],
) -> None:
    plan = json.dumps(
        {
            "name": "research.plan",
            "nodes": [{"id": "plan", "action": {"type": "assert_payload", "key": "query"}}],
        }
    )
    submit_code = cli_dag.run_dag_command(
        _args(
            [
                "dag",
                "submit",
                "--tenant",
                "tenant-a",
                "--job-id",
                "dag-job-2",
                "--plan-json",
                plan,
                "--json",
            ]
        )
    )
    capsys.readouterr()

    missing_code = cli_dag.run_dag_command(
        _args(["dag", "status", "dag-job-2", "--tenant", "tenant-b", "--json"])
    )
    missing = json.loads(capsys.readouterr().out)

    found_code = cli_dag.run_dag_command(
        _args(["dag", "status", "dag-job-2", "--tenant", "tenant-a", "--json"])
    )
    found = json.loads(capsys.readouterr().out)

    assert submit_code == 0
    assert missing_code == 1
    assert missing == {"command": "dag status", "status": "missing", "tenant_id": "tenant-b"}
    assert found_code == 0
    assert found["job"]["job_id"] == "dag-job-2"
    assert found["job"]["tenant_id"] == "tenant-a"


class CrashAfterAuditCheckpointStore(MemoryWorkflowStore):
    def __init__(self) -> None:
        super().__init__()
        self.crash_once = True

    async def save(self, state: WorkflowJobState) -> None:
        if (
            self.crash_once
            and state.metadata.get("step_outputs", {}).get("execute") is not None
            and "execute" in state.completed_steps
            and state.status == "running"
        ):
            self.crash_once = False
            raise RuntimeError("simulated crash after DAG effect before checkpoint")
        await super().save(state)


@pytest.mark.asyncio
async def test_dag_audit_action_replays_after_crash_without_duplicate_effect() -> None:
    store = CrashAfterAuditCheckpointStore()
    audit_pool = MemoryAuditPool()
    plan = parse_dag_plan(
        {
            "name": "research.plan",
            "nodes": [{"id": "execute", "action": {"type": "audit_event", "resource_id": "exec"}}],
        }
    )
    runner = LocalDBWorkflowRunner(
        job_store=store,
        definitions=(plan.workflow_definition(),),
        lease_owner="dag-test-runner",
    )

    with pytest.raises(RuntimeError, match="simulated crash after DAG effect before checkpoint"):
        await runner.run_workflow(
            plan.name,
            {"query": "q"},
            tenant_id="tenant-a",
            job_id="dag-crash",
            idempotency_key="dag-crash-key",
            handlers=build_dag_handlers(plan, audit_pool),
        )
    assert len(audit_pool.conn.events) == 1

    recovered = await runner.run_workflow(
        plan.name,
        {"query": "q"},
        tenant_id="tenant-a",
        job_id="dag-crash",
        idempotency_key="dag-crash-key",
        handlers=build_dag_handlers(plan, audit_pool),
    )

    assert recovered.success is True
    assert recovered.state.completed_steps == ["execute"]
    assert len(audit_pool.conn.events) == 1
    assert recovered.state.metadata["step_outputs"]["execute"]["idempotent_replay"] is True


def test_dag_execute_rejects_missing_node_actions(
    memory_cli: tuple[MemoryWorkflowStore, MemoryAuditPool],
    capsys: pytest.CaptureFixture[str],
) -> None:
    plan = json.dumps({"name": "research.plan", "nodes": ["plan"]})

    code = cli_dag.run_dag_command(
        _args(
            [
                "dag",
                "execute",
                "--tenant",
                "tenant-a",
                "--job-id",
                "bad",
                "--plan-json",
                plan,
                "--json",
            ]
        )
    )

    payload = json.loads(capsys.readouterr().out)
    assert code == 2
    assert payload["status"] == "invalid"
    assert "requires every node to declare an action" in payload["error"]


def test_thr_help_lists_dag_command(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc_info:
        cli._build_parser().parse_args(["--help"])

    assert exc_info.value.code == 0
    assert "dag" in capsys.readouterr().out
