"""Durable DAG execution-plan helpers backed by canonical workflow jobs."""

from __future__ import annotations

import hashlib
import json
from collections import defaultdict, deque
from collections.abc import Mapping, Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from triple_hybrid_rag.workflows import (
    WorkflowDefinition,
    WorkflowJobState,
    WorkflowStep,
    WorkflowStepHandler,
    current_workflow_step_idempotency_key,
)

DAG_CAPABILITY_ID = "research.dag_execution_plans"
DAG_DEFAULT_NAME = "dag_execution_plan"
DAG_ACTION_AUDIT_EVENT = "audit_event"
DAG_ACTION_ASSERT_PAYLOAD = "assert_payload"
_SUPPORTED_ACTIONS = {DAG_ACTION_AUDIT_EVENT, DAG_ACTION_ASSERT_PAYLOAD}
_SECRET_MARKERS = ("secret", "token", "api_key", "apikey", "password", "credential")


@dataclass(frozen=True)
class DAGNodeAction:
    """Validated executable action for one DAG node."""

    action_type: str
    parameters: Mapping[str, Any]
    action_hash: str

    def public_dict(self) -> dict[str, Any]:
        return {"type": self.action_type, "action_hash": self.action_hash}


class DAGPlan:
    """Validated DAG plan projected to workflow steps."""

    def __init__(
        self,
        *,
        name: str,
        nodes: tuple[str, ...],
        edges: tuple[tuple[str, str], ...],
        execution_order: tuple[str, ...],
        plan_hash: str,
        actions: Mapping[str, DAGNodeAction | None],
    ) -> None:
        self.name = name
        self.nodes = nodes
        self.edges = edges
        self.execution_order = execution_order
        self.plan_hash = plan_hash
        self.actions = dict(actions)
        dependencies: dict[str, list[str]] = {node: [] for node in nodes}
        for before, after in edges:
            dependencies[after].append(before)
        self.dependencies = {node: tuple(dependencies[node]) for node in nodes}

    def workflow_definition(self) -> WorkflowDefinition:
        return WorkflowDefinition(
            name=self.name,
            description=f"DAG execution plan for {DAG_CAPABILITY_ID}",
            steps=tuple(WorkflowStep(name=step) for step in self.execution_order),
        )

    def require_executable(self) -> None:
        missing = [node for node in self.execution_order if self.actions.get(node) is None]
        if missing:
            raise ValueError(
                "DAG execute requires every node to declare an action; missing: "
                + ", ".join(missing)
            )

    def public_dict(self) -> dict[str, Any]:
        return {
            "capability_id": DAG_CAPABILITY_ID,
            "name": self.name,
            "nodes": list(self.nodes),
            "edges": [[source, target] for source, target in self.edges],
            "execution_order": list(self.execution_order),
            "actions": {
                node: action.public_dict()
                for node, action in self.actions.items()
                if action is not None
            },
            "plan_hash": self.plan_hash,
            "checkpoint_contract": "rag_workflow_jobs.completed_steps in topological order",
            "effect_contract": "declared DAG node actions are idempotent by workflow step key",
        }


def parse_dag_plan(payload: Mapping[str, Any]) -> DAGPlan:
    """Validate a DAG JSON object and return deterministic execution metadata."""

    name = _identifier(str(payload.get("name") or DAG_DEFAULT_NAME), field="name")
    nodes, actions = _nodes(payload)
    edges = _edges(payload, nodes)
    order = _topological_order(nodes, edges)
    canonical = {
        "name": name,
        "nodes": list(nodes),
        "edges": [[a, b] for a, b in edges],
        "actions": {
            node: action.public_dict() if action is not None else None
            for node, action in actions.items()
        },
    }
    plan_hash = (
        "sha256:"
        + hashlib.sha256(
            json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:16]
    )
    return DAGPlan(
        name=name,
        nodes=nodes,
        edges=edges,
        execution_order=order,
        plan_hash=plan_hash,
        actions=actions,
    )


def build_dag_handlers(plan: DAGPlan, pool: Any) -> dict[str, WorkflowStepHandler]:
    """Build real DAG step handlers over the selected workflow database pool."""

    plan.require_executable()

    async def handler(state: WorkflowJobState, step_name: str) -> Mapping[str, Any]:
        action = plan.actions.get(step_name)
        if action is None:
            raise ValueError(f"DAG node {step_name} has no executable action")
        if action.action_type == DAG_ACTION_AUDIT_EVENT:
            return await _run_audit_event_action(plan, pool, state, step_name, action)
        if action.action_type == DAG_ACTION_ASSERT_PAYLOAD:
            return _run_assert_payload_action(state, step_name, action)
        raise ValueError(f"unsupported DAG action type: {action.action_type}")

    return dict.fromkeys(plan.execution_order, handler)


async def _run_audit_event_action(
    plan: DAGPlan,
    pool: Any,
    state: WorkflowJobState,
    step_name: str,
    action: DAGNodeAction,
) -> Mapping[str, Any]:
    event_id = _event_id(state, step_name, action)
    metadata = {
        "contract": "research.dag_execution_plans.audit_event.v1",
        "capability_id": DAG_CAPABILITY_ID,
        "plan_hash": plan.plan_hash,
        "step": step_name,
        "dependencies": list(plan.dependencies.get(step_name, ())),
        "action_hash": action.action_hash,
        "workflow_job_id": state.job_id,
        "workflow_name": state.workflow_name,
    }
    actor = str(action.parameters.get("actor") or state.metadata.get("subject_id") or "cli.dag")
    resource_type = str(action.parameters.get("resource_type") or "dag_step")
    resource_id = str(action.parameters.get("resource_id") or f"{state.job_id}:{step_name}")
    outcome = str(action.parameters.get("outcome") or "completed")
    async with _acquire(pool) as conn:
        inserted = await conn.fetchval(
            """
            INSERT INTO rag_audit_events (
                event_id, tenant_id, actor, action, resource_type, resource_id,
                outcome, metadata, created_at
            ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8::jsonb, $9)
            ON CONFLICT (tenant_id, event_id) DO NOTHING
            RETURNING true
            """,
            event_id,
            state.tenant_id,
            actor,
            str(action.parameters.get("action") or "dag.step.completed"),
            resource_type,
            resource_id,
            outcome,
            json.dumps(metadata, sort_keys=True, separators=(",", ":")),
            datetime.now(UTC),
        )
        row = await conn.fetchrow(
            """
            SELECT metadata, resource_id, outcome
            FROM rag_audit_events
            WHERE tenant_id = $1 AND event_id = $2
            """,
            state.tenant_id,
            event_id,
        )
    if row is None:
        raise RuntimeError(f"DAG audit event {event_id} was not persisted")
    persisted = _mapping_from_json(row["metadata"])
    if (
        persisted.get("action_hash") != action.action_hash
        or persisted.get("plan_hash") != plan.plan_hash
    ):
        raise RuntimeError(f"DAG audit event {event_id} conflicts with a different action")
    return {
        "capability_id": DAG_CAPABILITY_ID,
        "effect": DAG_ACTION_AUDIT_EVENT,
        "event_id": event_id,
        "inserted": bool(inserted),
        "idempotent_replay": not bool(inserted),
        "resource_id": str(row["resource_id"]),
        "outcome": str(row["outcome"]),
        "step": step_name,
        "dependencies": list(plan.dependencies.get(step_name, ())),
        "action_hash": action.action_hash,
    }


def _run_assert_payload_action(
    state: WorkflowJobState, step_name: str, action: DAGNodeAction
) -> Mapping[str, Any]:
    key = str(action.parameters.get("key") or "").strip()
    if not key:
        raise ValueError(f"DAG node {step_name} assert_payload action requires key")
    exists = key in state.payload
    expected = action.parameters.get("equals", _Missing)
    matched = exists if expected is _Missing else state.payload.get(key) == expected
    if not matched:
        raise ValueError(f"DAG node {step_name} payload assertion failed for key {key}")
    return {
        "capability_id": DAG_CAPABILITY_ID,
        "effect": DAG_ACTION_ASSERT_PAYLOAD,
        "key": key,
        "matched": True,
        "step": step_name,
        "action_hash": action.action_hash,
    }


def _nodes(payload: Mapping[str, Any]) -> tuple[tuple[str, ...], dict[str, DAGNodeAction | None]]:
    raw_nodes = payload.get("nodes", payload.get("steps"))
    if not isinstance(raw_nodes, Sequence) or isinstance(raw_nodes, str | bytes):
        raise ValueError("DAG plan requires a nodes or steps array")
    nodes: list[str] = []
    actions: dict[str, DAGNodeAction | None] = {}
    for index, raw in enumerate(raw_nodes):
        if isinstance(raw, Mapping):
            raw_id = raw.get("id", raw.get("name"))
            raw_action = raw.get("action")
        else:
            raw_id = raw
            raw_action = None
        node = _identifier(str(raw_id or ""), field=f"nodes[{index}]")
        if node in nodes:
            raise ValueError(f"duplicate DAG node: {node}")
        nodes.append(node)
        actions[node] = _action(raw_action, field=f"nodes[{index}].action")
    if not nodes:
        raise ValueError("DAG plan requires at least one node")
    return tuple(nodes), actions


def _action(raw: Any, *, field: str) -> DAGNodeAction | None:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        raise ValueError(f"{field} must be an object")
    action_type = _identifier(str(raw.get("type") or ""), field=f"{field}.type")
    if action_type not in _SUPPORTED_ACTIONS:
        raise ValueError(f"{field}.type must be one of: {', '.join(sorted(_SUPPORTED_ACTIONS))}")
    parameters = {
        str(key): _json_value(value, field=f"{field}.{key}") for key, value in raw.items()
    }
    canonical = _redact_for_hash({"type": action_type, **parameters})
    action_hash = (
        "sha256:"
        + hashlib.sha256(
            json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()[:16]
    )
    return DAGNodeAction(action_type=action_type, parameters=parameters, action_hash=action_hash)


def _edges(payload: Mapping[str, Any], nodes: tuple[str, ...]) -> tuple[tuple[str, str], ...]:
    node_set = set(nodes)
    edges: list[tuple[str, str]] = []
    raw_edges = payload.get("edges", ())
    if raw_edges is None:
        raw_edges = ()
    if not isinstance(raw_edges, Sequence) or isinstance(raw_edges, str | bytes):
        raise ValueError("DAG plan edges must be an array")
    for index, raw in enumerate(raw_edges):
        if isinstance(raw, Mapping):
            source = raw.get("from", raw.get("source", raw.get("before")))
            target = raw.get("to", raw.get("target", raw.get("after")))
        elif isinstance(raw, Sequence) and not isinstance(raw, str | bytes) and len(raw) == 2:
            source, target = raw[0], raw[1]
        else:
            raise ValueError(f"edges[{index}] must be [from, to] or an object")
        edges.append(_edge(source, target, node_set=node_set, field=f"edges[{index}]"))
    raw_nodes = payload.get("nodes", payload.get("steps"))
    if isinstance(raw_nodes, Sequence) and not isinstance(raw_nodes, str | bytes):
        for index, raw in enumerate(raw_nodes):
            if not isinstance(raw, Mapping):
                continue
            target = raw.get("id", raw.get("name"))
            depends_on = raw.get("depends_on", raw.get("after", ()))
            if depends_on is None:
                depends_on = ()
            if isinstance(depends_on, str):
                depends_on = (depends_on,)
            if not isinstance(depends_on, Sequence):
                raise ValueError(f"nodes[{index}].depends_on must be an array")
            for dep_index, source in enumerate(depends_on):
                edges.append(
                    _edge(
                        source,
                        target,
                        node_set=node_set,
                        field=f"nodes[{index}].depends_on[{dep_index}]",
                    )
                )
    return tuple(dict.fromkeys(edges))


def _edge(source: Any, target: Any, *, node_set: set[str], field: str) -> tuple[str, str]:
    before = _identifier(str(source or ""), field=f"{field}.from")
    after = _identifier(str(target or ""), field=f"{field}.to")
    missing = [node for node in (before, after) if node not in node_set]
    if missing:
        raise ValueError(f"{field} references unknown node(s): {', '.join(missing)}")
    if before == after:
        raise ValueError(f"{field} creates a self dependency on {before}")
    return before, after


def _topological_order(
    nodes: tuple[str, ...], edges: tuple[tuple[str, str], ...]
) -> tuple[str, ...]:
    indegree = dict.fromkeys(nodes, 0)
    outgoing: dict[str, list[str]] = defaultdict(list)
    for source, target in edges:
        outgoing[source].append(target)
        indegree[target] += 1
    ready = deque(node for node in nodes if indegree[node] == 0)
    ordered: list[str] = []
    while ready:
        node = ready.popleft()
        ordered.append(node)
        for target in outgoing[node]:
            indegree[target] -= 1
            if indegree[target] == 0:
                ready.append(target)
    if len(ordered) != len(nodes):
        blocked = sorted(node for node, count in indegree.items() if count > 0)
        raise ValueError(f"DAG plan contains a cycle involving: {', '.join(blocked)}")
    return tuple(ordered)


def _event_id(state: WorkflowJobState, step_name: str, action: DAGNodeAction) -> str:
    return f"dag:{current_workflow_step_idempotency_key(state, step_name)}:{action.action_hash}"


def _mapping_from_json(value: Any) -> dict[str, Any]:
    if isinstance(value, str):
        decoded = json.loads(value)
    else:
        decoded = value
    if not isinstance(decoded, Mapping):
        raise RuntimeError("DAG audit metadata is malformed")
    return dict(decoded)


def _json_value(value: Any, *, field: str) -> Any:
    try:
        json.dumps(value, sort_keys=True, separators=(",", ":"))
    except TypeError as exc:
        raise ValueError(f"{field} must be JSON-serializable") from exc
    return value


def _redact_for_hash(value: Any) -> Any:
    if isinstance(value, Mapping):
        result: dict[str, Any] = {}
        for key, item in value.items():
            lowered = str(key).lower()
            if any(marker in lowered for marker in _SECRET_MARKERS):
                result[str(key)] = "<redacted>"
            else:
                result[str(key)] = _redact_for_hash(item)
        return result
    if isinstance(value, list | tuple):
        return [_redact_for_hash(item) for item in value]
    return value


def _identifier(value: str, *, field: str) -> str:
    candidate = str(value or "").strip()
    if not candidate:
        raise ValueError(f"{field} is required")
    if not all(char.isalnum() or char in "_.:-" for char in candidate):
        raise ValueError(
            f"{field} may only contain letters, digits, underscore, dot, colon, or dash"
        )
    return candidate


class _MissingType:
    pass


_Missing = _MissingType()


class _AcquireContext:
    def __init__(self, pool: Any) -> None:
        self._pool = pool
        self._manager: AbstractAsyncContextManager[Any] | None = None
        self._conn: Any | None = None

    async def __aenter__(self) -> Any:
        if hasattr(self._pool, "acquire"):
            self._manager = self._pool.acquire()
            self._conn = await self._manager.__aenter__()
            return self._conn
        return self._pool

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._manager is not None:
            await self._manager.__aexit__(exc_type, exc, tb)


def _acquire(pool: Any) -> _AcquireContext:
    return _AcquireContext(pool)


__all__ = [
    "DAGPlan",
    "DAG_CAPABILITY_ID",
    "build_dag_handlers",
    "parse_dag_plan",
]
