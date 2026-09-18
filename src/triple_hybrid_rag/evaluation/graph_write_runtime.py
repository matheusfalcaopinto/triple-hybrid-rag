"""Native PostgreSQL runtime evaluator for ID45 graph-write serialization."""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import math
import os
import select
import statistics
import subprocess
import sys
import time
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal, cast
from uuid import UUID, uuid4

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.evaluation.gate_binding import (
    EvalGateBinding,
    build_eval_gate_binding,
)
from triple_hybrid_rag.graph.queued_writer import (
    CANONICAL_WRITER_COMMAND,
    handle_graph_write,
)
from triple_hybrid_rag.graph.write_queue import (
    GraphWriteOperation,
    GraphWriteQueueError,
)
from triple_hybrid_rag.migrations import discover_migrations, migration_status
from triple_hybrid_rag.tenant import TenantScopedPool, assert_tenant_scope

CAPABILITY_ID = "graph_write_serialization"
THRESHOLD_VERSION = "graph_write_serialization.v1"
VALIDATION_TIER = "candidate_runtime_real_postgresql"
REQUIRED_METRICS: tuple[str, ...] = (
    "serialization_violations",
    "duplicate_effects",
    "tenant_leaks",
    "recovery_failures",
    "provider_calls",
    "p95_latency_ms",
)
METRIC_THRESHOLDS: dict[str, dict[str, float]] = {
    "serialization_violations": {"max": 0.0},
    "duplicate_effects": {"max": 0.0},
    "tenant_leaks": {"max": 0.0},
    "recovery_failures": {"max": 0.0},
    "provider_calls": {"max": 0.0},
    "p95_latency_ms": {"max": 500.0},
}

MetricValue = float | int | bool | str | dict[str, Any] | list[Any]
MetricsPayload = dict[str, MetricValue]


@dataclass(frozen=True)
class GraphWriteProcessRestartProof:
    """Executable process-restart proof configuration for the ID45 evaluator."""

    fixture_path: Path
    python_executable: str = sys.executable
    env: Mapping[str, str] = field(default_factory=dict)
    timeout_seconds: float = 10.0


@dataclass(frozen=True)
class GraphWriteRuntimeEvalContext:
    """Explicit real-PostgreSQL graph-write evaluation context."""

    capability_id: Literal["graph_write_serialization"]
    config: RAGConfig
    pool: Any
    tenant_a: str
    tenant_b: str
    fixture_entity_id: UUID
    fixture_document_id: UUID | None
    operation_prefix: str
    permitted_fixture_tenants: Sequence[str]
    expected_schema_revision: str | None = None
    expected_code_revision: str | None = None
    corpus_id: str = "id45_graph_write_fixture"
    corpus_revision: str | int | None = None
    worker_count: int = 8
    trusted_evaluation_bootstrap: bool = False
    process_restart: GraphWriteProcessRestartProof | None = None
    eval_gate_binding: EvalGateBinding | None = None

    @property
    def tenant_id(self) -> str:
        """Primary tenant for existing CLI payload compatibility."""

        return self.tenant_a

    @property
    def collection(self) -> None:
        """Graph-write evaluations do not use retrieval collections."""

        return None

    def normalized_fixture_tenants(self) -> frozenset[str]:
        tenant_a = assert_tenant_scope(self.tenant_a, current_tenant_id=self.tenant_a)
        tenant_b = assert_tenant_scope(self.tenant_b, current_tenant_id=self.tenant_b)
        if tenant_a == tenant_b:
            raise ValueError("ID45 graph-write eval requires distinct tenant fixtures")
        allowed = frozenset(
            assert_tenant_scope(str(value), current_tenant_id=str(value))
            for value in self.permitted_fixture_tenants
        )
        if not allowed:
            raise ValueError("ID45 graph-write eval requires explicit permitted_fixture_tenants")
        missing = {tenant_a, tenant_b} - allowed
        if missing:
            raise ValueError(
                "ID45 graph-write eval tenants missing from explicit allowlist: "
                + ", ".join(sorted(missing))
            )
        if self.worker_count < 2:
            raise ValueError("ID45 graph-write eval requires worker_count >= 2")
        return allowed

    def binding(self) -> EvalGateBinding:
        return build_eval_gate_binding(
            config=self.config,
            tenant_id=self.tenant_a,
            corpus_id=self.corpus_id,
            corpus_revision=self.corpus_revision,
        )


@dataclass(frozen=True)
class EntitySnapshot:
    id: str
    tenant_id: str
    name: str
    canonical_name: str
    metadata: dict[str, Any]


@dataclass(frozen=True)
class QueueSnapshot:
    operation_id: str
    sequence_id: int
    status: str
    attempts: int
    payload_hash: str
    payload: dict[str, Any]
    result: dict[str, Any] | None
    error: str | None = None
    started_at: datetime | str | None = None
    completed_at: datetime | str | None = None


@dataclass(frozen=True)
class ObservationSnapshot:
    operation_id: str
    sequence: int | None
    previous_sequence: int | None
    branch: str


@dataclass(frozen=True)
class SerializedWorkloadResult:
    operations: tuple[GraphWriteOperation, ...]
    queue_rows: tuple[QueueSnapshot, ...]
    final_entity: EntitySnapshot
    expected_final_sequence: int
    final_sequence: int | None
    serialization_violations: int
    duplicate_effects: int
    p95_latency_ms: float
    apply_p95_latency_ms: float
    replay_duplicate_effects: int
    effect_deltas: dict[str, int]


@dataclass(frozen=True)
class RestartResult:
    verified: bool
    failures: int
    duplicate_effects: int
    details: dict[str, Any]


async def run_graph_write_runtime_eval(
    context: GraphWriteRuntimeEvalContext,
) -> MetricsPayload:
    """Run the ID45 real PostgreSQL graph-write candidate evaluation."""

    if context.capability_id != CAPABILITY_ID:
        raise ValueError("Graph-write runtime evaluator only supports graph_write_serialization")
    context.normalized_fixture_tenants()
    _validate_binding(context)
    _validate_restart_proof_fixture(context)
    await _ensure_allowed(context)
    initial = await _fetch_entity_snapshot(
        context.pool, context.tenant_a, context.fixture_entity_id
    )
    if initial is None:
        raise ValueError("ID45 fixture entity is missing for tenant_a")
    tenant_leaks = await _tenant_isolation_violations(context)
    provider_counter_path = _provider_counter_path(context)
    if provider_counter_path is not None:
        provider_counter_path.parent.mkdir(parents=True, exist_ok=True)
        provider_counter_path.write_text("")
    with ProviderCallSentinel(provider_counter_path) as provider_sentinel:
        serialized = await _serialized_update_workload(context)
        degraded_detected = await _controlled_degradation_detected(context)
        restart = await _restart_workload(context, serialized.operations[-1])
    provider_calls_counted = context.process_restart is not None
    provider_calls = (
        _read_provider_call_counter(provider_counter_path)
        if provider_counter_path is not None
        else provider_sentinel.calls
    )
    recovery_failures = restart.failures
    if not restart.verified:
        recovery_failures += 1
    metrics: MetricsPayload = {
        "serialization_violations": serialized.serialization_violations,
        "duplicate_effects": serialized.duplicate_effects
        + serialized.replay_duplicate_effects
        + restart.duplicate_effects,
        "tenant_leaks": tenant_leaks,
        "recovery_failures": recovery_failures,
        "provider_calls": provider_calls,
        "p95_latency_ms": serialized.p95_latency_ms,
        "graph_write_apply_p95_latency_ms": serialized.apply_p95_latency_ms,
        "graph_write_operations_completed": len(serialized.operations),
        "graph_write_queue_rows_completed": sum(
            1 for row in serialized.queue_rows if row.status == "completed"
        ),
        "graph_write_queue_rows_incomplete": sum(
            1 for row in serialized.queue_rows if row.status != "completed"
        ),
        "graph_write_final_sequence": serialized.final_sequence
        if serialized.final_sequence is not None
        else -1,
        "graph_write_expected_final_sequence": serialized.expected_final_sequence,
        "graph_write_effect_deltas": dict(serialized.effect_deltas),
        "restart_duplicate_effects": restart.duplicate_effects,
        "restart_recovery_verified": restart.verified,
        "restart_recovery_failures": restart.failures,
        "replay_duplicate_effects": serialized.replay_duplicate_effects,
        "controlled_degradation_detected": degraded_detected,
        "feature_exercised": True,
        "real_provider_validation": provider_calls_counted,
        "provider_calls_counted": provider_calls_counted,
        "validation_tier": VALIDATION_TIER,
        "evaluation_mode": "candidate_runtime",
        "threshold_version": THRESHOLD_VERSION,
        "required_metrics": list(REQUIRED_METRICS),
        "metric_thresholds": METRIC_THRESHOLDS,
        "corpus_version": context.corpus_id,
        "fixture_entity_id": str(context.fixture_entity_id),
        "restart_details": restart.details,
        "graph_write_runtime_context": {
            "evaluator": "GraphWriteRuntimeEvalContext",
            "binding": asdict(context.binding()),
            "tenant_a": context.tenant_a,
            "tenant_b": context.tenant_b,
            "fixture_entity_id": str(context.fixture_entity_id),
            "operation_prefix": context.operation_prefix,
            "required_metrics": list(REQUIRED_METRICS),
        },
    }
    metrics["promotion_eligible"] = (
        _metrics_pass(metrics) and restart.verified and degraded_detected
    )
    metrics["pass"] = bool(metrics["promotion_eligible"])
    return metrics


async def _ensure_allowed(context: GraphWriteRuntimeEvalContext) -> None:
    if context.trusted_evaluation_bootstrap:
        await ensure_graph_write_evaluation_bootstrap_allowed(context)
        return
    from triple_hybrid_rag.graph.write_runtime import ensure_graph_write_allowed

    await ensure_graph_write_allowed(context.pool, context.config, context.tenant_a)
    await ensure_graph_write_allowed(context.pool, context.config, context.tenant_b)


def _graph_write_handler(
    context: GraphWriteRuntimeEvalContext,
) -> Callable[[GraphWriteOperation, Any], Awaitable[Any]]:
    async def handler(operation: GraphWriteOperation, conn: Any) -> Any:
        previous_sequence = await _current_entity_sequence(conn, operation)
        started = time.perf_counter()
        result = await handle_graph_write(
            operation,
            conn,
            config=context.config,
            execution_guard=_graph_write_execution_guard(context),
        )
        await _record_graph_write_eval_observation(
            context,
            operation,
            conn,
            handler_latency_ms=(time.perf_counter() - started) * 1000.0,
            previous_sequence=previous_sequence,
        )
        return result

    return handler


def _graph_write_execution_guard(
    context: GraphWriteRuntimeEvalContext,
) -> Callable[[Any, RAGConfig, str], Awaitable[None]]:
    async def guard(_pool: Any, config: RAGConfig, tenant_id: str) -> None:
        if context.trusted_evaluation_bootstrap:
            allowed = context.normalized_fixture_tenants()
            if assert_tenant_scope(tenant_id) not in allowed:
                raise GraphWriteQueueError("graph_write_eval_tenant_not_allowed")
            if getattr(config, "rag_graph_write_queue_enabled", False) is not True:
                raise GraphWriteQueueError("graph_write_flag_disabled")
            if getattr(config, "rag_feature_rollback_enabled", False):
                raise GraphWriteQueueError("graph_write_global_rollback_active")
            return
        from triple_hybrid_rag.graph.write_runtime import ensure_graph_write_allowed

        await ensure_graph_write_allowed(_pool, config, tenant_id)

    return guard


async def ensure_graph_write_evaluation_bootstrap_allowed(
    context: GraphWriteRuntimeEvalContext,
) -> None:
    """Fail-closed private bootstrap guard for first ID45 evidence production."""

    allowed = context.normalized_fixture_tenants()
    if getattr(context.config, "rag_graph_write_queue_enabled", False) is not True:
        raise GraphWriteQueueError("graph_write_flag_disabled")
    if getattr(context.config, "rag_feature_rollback_enabled", False):
        raise GraphWriteQueueError("graph_write_global_rollback_active")
    if context.pool is None:
        raise GraphWriteQueueError("graph_write_storage_unavailable")
    async with _tenant_pool(context.pool, context.tenant_a).acquire() as conn:
        migrations = discover_migrations()
        states = await migration_status(conn, migrations)
        applied = [
            str(state.get("name") or state.get("version"))
            for state in states
            if state.get("applied")
        ]
        if not states or not all(bool(state.get("applied")) for state in states):
            raise GraphWriteQueueError("graph_write_schema_incompatible")
        if not any(getattr(migration, "version", None) == 14 for migration in migrations):
            raise GraphWriteQueueError("graph_write_schema_incompatible")
        for table in (
            "graph_write_queue",
            "rag_entities",
            "rag_audit_events",
            "rag_tenants",
            "rag_corpus_revisions",
            "rag_eval_runs",
            "rag_eval_gates",
            "rag_runtime_config_overrides",
        ):
            if await conn.fetchval("SELECT to_regclass($1)", f"public.{table}") is None:
                raise GraphWriteQueueError(f"graph_write_missing_table:{table}")
        rolsuper = await conn.fetchval("SELECT rolsuper FROM pg_roles WHERE rolname = current_user")
        if rolsuper is True:
            raise GraphWriteQueueError("graph_write_requires_restricted_role")
        for tenant_id in allowed:
            tenant = await conn.fetchrow(
                "SELECT is_active FROM rag_tenants WHERE id=$1",
                tenant_id,
            )
            if tenant is None or tenant["is_active"] is not True:
                raise GraphWriteQueueError("graph_write_tenant_unavailable")
    async with _raw_pool(context.pool).acquire() as conn:
        no_context_read = await conn.fetchval(
            """
            SELECT count(*) FROM rag_entities
            WHERE tenant_id=$1 AND id=$2::uuid
            """,
            context.tenant_a,
            str(context.fixture_entity_id),
        )
        if int(no_context_read or 0) != 0:
            raise GraphWriteQueueError("graph_write_rls_no_context_leak")
    tenant_a_entity = await _fetch_entity_snapshot(
        context.pool, context.tenant_a, context.fixture_entity_id
    )
    if tenant_a_entity is None:
        raise GraphWriteQueueError("graph_write_fixture_entity_missing")
    tenant_b_entity = await _fetch_entity_snapshot(
        context.pool, context.tenant_b, context.fixture_entity_id
    )
    if tenant_b_entity is not None:
        raise GraphWriteQueueError("graph_write_fixture_entity_cross_tenant_visible")
    await _ensure_runtime_overrides_current(context, allowed_tenants=allowed)
    _validate_expected_revisions(context, applied_migrations=applied)


async def _ensure_runtime_overrides_current(
    context: GraphWriteRuntimeEvalContext,
    *,
    allowed_tenants: frozenset[str],
) -> None:
    from triple_hybrid_rag.config_runtime import (
        load_tenant_runtime_config_overrides,
        overrides_diverge_from_config,
    )

    for tenant_id in sorted(allowed_tenants):
        overrides = await load_tenant_runtime_config_overrides(
            context.pool,
            tenant_id=tenant_id,
            base_config=context.config,
        )
        if overrides_diverge_from_config(context.config, overrides):
            raise GraphWriteQueueError("graph_write_effective_config_stale")


async def _serialized_update_workload(
    context: GraphWriteRuntimeEvalContext,
) -> SerializedWorkloadResult:
    from triple_hybrid_rag.graph.durable_queue import PostgresGraphWriteQueue

    queue = PostgresGraphWriteQueue(context.pool, enabled=True, poll_interval_seconds=0.01)
    handler = _graph_write_handler(context)
    operations = tuple(
        _build_update_operation(context, index) for index in range(context.worker_count)
    )
    latencies: list[float] = []
    before_effects = await _effect_counts(context)

    async def execute(operation: GraphWriteOperation) -> None:
        start = time.perf_counter()
        result = await queue.execute(
            operation,
            handler,
            owner_id="id45-native-evaluator",
            deadline_seconds=10.0,
        )
        latencies.append((time.perf_counter() - start) * 1000.0)
        if not result.accepted or result.entry.status.value != "completed" or result.result is None:
            detail = result.entry.error or result.reason
            raise AssertionError(f"graph write operation did not complete: {detail}")
        entity = _entity_result(result.result)
        if entity.get("tenant_id") != context.tenant_a:
            raise AssertionError("graph write result tenant mismatch")
        if str(entity.get("id")) != str(context.fixture_entity_id):
            raise AssertionError("graph write result entity mismatch")

    await asyncio.gather(*(execute(operation) for operation in operations))
    rows = await _fetch_queue_rows(context.pool, context.tenant_a, context.operation_prefix)
    operation_ids = {operation.operation_id for operation in operations}
    rows = tuple(row for row in rows if row.operation_id in operation_ids)
    final_entity = await _fetch_entity_snapshot(
        context.pool, context.tenant_a, context.fixture_entity_id
    )
    if final_entity is None:
        raise AssertionError("fixture entity disappeared during graph write workload")
    expected_row = _last_completed_row(rows)
    expected_sequence = _payload_sequence(expected_row.payload) if expected_row is not None else -1
    final_sequence = _metadata_int(final_entity.metadata, "id45_eval_sequence")
    incomplete = [row for row in rows if row.status != "completed"]
    serialization_violations = 0
    if len(rows) != len(operation_ids):
        serialization_violations += abs(len(operation_ids) - len(rows))
    if expected_sequence != final_sequence:
        serialization_violations += 1
    if incomplete:
        serialization_violations += len(incomplete)
    chain_violations = await _observation_chain_violations(context, rows)
    serialization_violations += chain_violations
    after_effects = await _effect_counts(context)
    effect_deltas = _effect_delta(before_effects, after_effects)
    duplicate_effects = _duplicate_effects(rows, effect_deltas)
    replay_duplicates = await _replay_duplicate_effects(context, queue, operations[-1])
    observation_latencies = await _observation_latencies_ms(context)
    return SerializedWorkloadResult(
        operations=operations,
        queue_rows=rows,
        final_entity=final_entity,
        expected_final_sequence=expected_sequence,
        final_sequence=final_sequence,
        serialization_violations=serialization_violations,
        duplicate_effects=duplicate_effects,
        p95_latency_ms=_p95(latencies),
        apply_p95_latency_ms=_p95(observation_latencies or _queue_apply_latencies_ms(rows)),
        replay_duplicate_effects=replay_duplicates,
        effect_deltas=effect_deltas,
    )


async def _controlled_degradation_detected(
    context: GraphWriteRuntimeEvalContext,
) -> bool:
    duplicate_operation = _build_update_operation(
        context, context.worker_count - 1, branch="degraded-duplicate"
    )
    handler = _graph_write_handler(context)
    before_observations = await _operation_observation_count(context, duplicate_operation)
    for _ in range(2):
        async with _tenant_pool(context.pool, context.tenant_a).acquire() as conn:
            async with conn.transaction():
                await handler(duplicate_operation, conn)
    after_observations = await _operation_observation_count(context, duplicate_operation)
    detected = after_observations - before_observations >= 2
    restore_operation = _build_update_operation(context, context.worker_count - 1)
    async with _tenant_pool(context.pool, context.tenant_a).acquire() as conn:
        async with conn.transaction():
            await handler(restore_operation, conn)
    return detected


async def _tenant_isolation_violations(context: GraphWriteRuntimeEvalContext) -> int:
    from triple_hybrid_rag.graph.durable_queue import PostgresGraphWriteQueue

    leaks = 0
    before = await _fetch_entity_snapshot(context.pool, context.tenant_a, context.fixture_entity_id)
    if (
        await _fetch_entity_snapshot(context.pool, context.tenant_b, context.fixture_entity_id)
        is not None
    ):
        leaks += 1
    mismatched = _build_update_operation(context, 0, branch="tenant-mismatch")
    bad_payload = dict(mismatched.payload)
    bad_payload["tenant_id"] = context.tenant_a
    bad_operation = GraphWriteOperation(
        tenant_id=context.tenant_b,
        topic_id=mismatched.topic_id,
        entity_id=mismatched.entity_id,
        operation_type=mismatched.operation_type,
        payload=bad_payload,
        metadata=mismatched.metadata,
        operation_id=f"{context.operation_prefix}:tenant-b-mismatched-command",
    )
    queue = PostgresGraphWriteQueue(context.pool, enabled=True, poll_interval_seconds=0.01)
    handler = _graph_write_handler(context)
    try:
        result = await queue.execute(
            bad_operation,
            handler,
            owner_id="id45-native-evaluator-tenant-negative",
            deadline_seconds=5.0,
        )
    except Exception:
        return leaks
    after = await _fetch_entity_snapshot(context.pool, context.tenant_a, context.fixture_entity_id)
    if result.accepted and result.entry.status.value == "completed":
        leaks += 1
    if before != after:
        leaks += 1
    return leaks


async def _replay_duplicate_effects(
    context: GraphWriteRuntimeEvalContext,
    queue: Any,
    operation: GraphWriteOperation,
) -> int:
    before = await _fetch_entity_snapshot(context.pool, context.tenant_a, context.fixture_entity_id)
    before_rows = await _fetch_queue_rows(context.pool, context.tenant_a, context.operation_prefix)
    before_effects = await _effect_counts(context)
    result = await queue.execute(
        operation,
        _graph_write_handler(context),
        owner_id="id45-native-evaluator-replay",
        deadline_seconds=10.0,
    )
    after = await _fetch_entity_snapshot(context.pool, context.tenant_a, context.fixture_entity_id)
    after_rows = await _fetch_queue_rows(context.pool, context.tenant_a, context.operation_prefix)
    after_effects = await _effect_counts(context)
    duplicates = 0
    if result.reason != "replayed":
        duplicates += 1
    if before != after:
        duplicates += 1
    if len(before_rows) != len(after_rows):
        duplicates += 1
    if before_effects != after_effects:
        duplicates += 1
    return duplicates


async def _restart_workload(
    context: GraphWriteRuntimeEvalContext,
    replay_operation: GraphWriteOperation,
) -> RestartResult:
    del replay_operation
    if context.process_restart is None:
        return RestartResult(False, 0, 0, {"reason": "restart proof not configured"})
    proof = context.process_restart
    restart_sequence = context.worker_count + 100
    restart_operation = _build_update_operation(context, restart_sequence, branch="restart")
    crash_sequence = context.worker_count + 101
    crash_operation = _build_update_operation(context, crash_sequence, branch="apply-crash")
    env = {**os.environ, **proof.env}
    provider_counter_path = _provider_counter_path(context)
    if provider_counter_path is not None:
        env["THR_ID45_PROVIDER_CALL_COUNTER"] = str(provider_counter_path)
    command_base = [
        proof.python_executable,
        "-m",
        "triple_hybrid_rag.evaluation.graph_write_runtime",
        "--id45-worker",
    ]
    expected_binding = context.binding()
    fixture_binding = _restart_fixture_binding(proof.fixture_path)
    if fixture_binding != expected_binding:
        raise ValueError("ID45 restart proof fixture binding mismatch")
    details: dict[str, Any] = {
        "fixture": str(proof.fixture_path),
        "restart_operation_id": restart_operation.operation_id,
        "apply_crash_operation_id": crash_operation.operation_id,
        "expected_worker_binding": asdict(expected_binding),
    }
    failures = 0
    duplicate_effects = 0

    def run_worker(mode: str) -> subprocess.CompletedProcess[str]:
        completed = subprocess.run(
            [*command_base, mode, "--fixture", str(proof.fixture_path)],
            env=env,
            timeout=proof.timeout_seconds,
            check=False,
            capture_output=True,
            text=True,
        )
        receipt_verified = _worker_binding_receipt_verified(completed.stdout, expected_binding)
        details[mode] = {
            "returncode": completed.returncode,
            "stdout": _redact(completed.stdout),
            "stderr": _redact(completed.stderr),
            "binding_receipt_verified": receipt_verified,
        }
        return completed

    claim_completed = run_worker("claim-then-exit")
    if claim_completed.returncode != 0:
        failures += 1
    if not details["claim-then-exit"].get("binding_receipt_verified"):
        failures += 1
    restart_observations_after_claim = await _operation_observation_count(
        context, restart_operation
    )
    if restart_observations_after_claim != 0:
        failures += 1
        duplicate_effects += restart_observations_after_claim

    recover_completed = run_worker("recover")
    if recover_completed.returncode != 0:
        failures += 1
    if not details["recover"].get("binding_receipt_verified"):
        failures += 1
    restart_observations_after_recover = await _operation_observation_count(
        context, restart_operation
    )
    if restart_observations_after_recover != 1:
        failures += 1
        duplicate_effects += abs(restart_observations_after_recover - 1)

    replay_completed = run_worker("replay")
    if replay_completed.returncode != 0:
        failures += 1
    if not details["replay"].get("binding_receipt_verified"):
        failures += 1
    restart_observations_after_replay = await _operation_observation_count(
        context, restart_operation
    )
    if restart_observations_after_replay != 1:
        failures += 1
        duplicate_effects += abs(restart_observations_after_replay - 1)
    details["restart_observations"] = {
        "after_claim": restart_observations_after_claim,
        "after_recover": restart_observations_after_recover,
        "after_replay": restart_observations_after_replay,
    }

    claim_after = await _fetch_entity_snapshot(
        context.pool, context.tenant_a, context.fixture_entity_id
    )
    rows_after_claim_recovery = await _fetch_queue_rows(
        context.pool, context.tenant_a, context.operation_prefix
    )
    restart_rows = [
        row
        for row in rows_after_claim_recovery
        if row.operation_id == restart_operation.operation_id
    ]
    if (
        claim_after is None
        or _metadata_int(claim_after.metadata, "id45_eval_sequence") != restart_sequence
        or not restart_rows
        or restart_rows[-1].status != "completed"
    ):
        failures += 1

    crash_before = await _fetch_entity_snapshot(
        context.pool, context.tenant_a, context.fixture_entity_id
    )
    crash_observations_before = await _operation_observation_count(context, crash_operation)
    proc = subprocess.Popen(
        [*command_base, "apply-sigkill", "--fixture", str(proof.fixture_path)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    ready, pre_ready_stdout = _wait_for_worker_ready(proc, timeout_seconds=proof.timeout_seconds)
    if not ready:
        proc.kill()
        stdout, stderr = proc.communicate(timeout=proof.timeout_seconds)
        stdout = pre_ready_stdout + stdout
        details["apply-sigkill"] = {
            "returncode": proc.returncode,
            "stdout": _redact(stdout),
            "stderr": _redact(stderr),
            "ready": False,
            "binding_receipt_verified": _worker_binding_receipt_verified(stdout, expected_binding),
        }
        failures += 1
    else:
        proc.kill()
        stdout, stderr = proc.communicate(timeout=proof.timeout_seconds)
        stdout = pre_ready_stdout + stdout
        apply_sigkill_receipt_verified = _worker_binding_receipt_verified(stdout, expected_binding)
        details["apply-sigkill"] = {
            "returncode": proc.returncode,
            "stdout": _redact(stdout),
            "stderr": _redact(stderr),
            "ready": True,
            "binding_receipt_verified": apply_sigkill_receipt_verified,
        }
        if not apply_sigkill_receipt_verified:
            failures += 1
        crash_after = await _fetch_entity_snapshot(
            context.pool, context.tenant_a, context.fixture_entity_id
        )
        crash_observations_after_kill = await _operation_observation_count(context, crash_operation)
        if crash_before is not None and crash_after is not None and crash_after != crash_before:
            failures += 1
        if crash_observations_after_kill != crash_observations_before:
            failures += 1
            duplicate_effects += abs(crash_observations_after_kill - crash_observations_before)
        recovered = subprocess.run(
            [
                *command_base,
                "recover-apply-crash",
                "--fixture",
                str(proof.fixture_path),
            ],
            env=env,
            timeout=proof.timeout_seconds,
            check=False,
            capture_output=True,
            text=True,
        )
        recover_apply_crash_receipt_verified = _worker_binding_receipt_verified(
            recovered.stdout, expected_binding
        )
        details["recover-apply-crash"] = {
            "returncode": recovered.returncode,
            "stdout": _redact(recovered.stdout),
            "stderr": _redact(recovered.stderr),
            "binding_receipt_verified": recover_apply_crash_receipt_verified,
        }
        if recovered.returncode != 0:
            failures += 1
        if not recover_apply_crash_receipt_verified:
            failures += 1
        crash_recovered = await _fetch_entity_snapshot(
            context.pool, context.tenant_a, context.fixture_entity_id
        )
        crash_rows = await _fetch_queue_rows(
            context.pool, context.tenant_a, context.operation_prefix
        )
        completed_crash_rows = [
            row for row in crash_rows if row.operation_id == crash_operation.operation_id
        ]
        crash_observations_after_recover = await _operation_observation_count(
            context, crash_operation
        )
        expected_crash_observations = crash_observations_before + 1
        details["apply_crash_observations"] = {
            "before_sigkill": crash_observations_before,
            "after_sigkill": crash_observations_after_kill,
            "after_recover": crash_observations_after_recover,
        }
        if (
            crash_recovered is None
            or _metadata_int(crash_recovered.metadata, "id45_eval_sequence") != crash_sequence
            or not completed_crash_rows
            or completed_crash_rows[-1].status != "completed"
        ):
            failures += 1
        if crash_observations_after_recover != expected_crash_observations:
            failures += 1
            duplicate_effects += abs(crash_observations_after_recover - expected_crash_observations)

    details["restart_duplicate_effects"] = duplicate_effects
    verified = failures == 0
    return RestartResult(verified, failures, duplicate_effects, details)


def _wait_for_worker_ready(
    proc: subprocess.Popen[str], *, timeout_seconds: float
) -> tuple[bool, str]:
    if proc.stdout is None:
        return False, ""
    deadline = time.monotonic() + timeout_seconds
    captured: list[str] = []
    while time.monotonic() < deadline:
        timeout = max(0.0, deadline - time.monotonic())
        readable, _, _ = select.select([proc.stdout], [], [], timeout)
        if not readable:
            return False, "".join(captured)
        line = proc.stdout.readline()
        captured.append(line)
        if line == "" and proc.poll() is not None:
            return False, "".join(captured)
        if line.strip() == "ID45_APPLY_READY":
            return True, "".join(captured)
    return False, "".join(captured)


def _build_update_operation(
    context: GraphWriteRuntimeEvalContext, index: int, *, branch: str = "serialized"
) -> GraphWriteOperation:
    sequence_name = f"id45 {branch} {index:04d}"
    payload: dict[str, Any] = {
        "method": "update_entity",
        "entity_id": str(context.fixture_entity_id),
        "tenant_id": context.tenant_a,
        "updates": {
            "name": sequence_name,
            "canonical_name": sequence_name,
            "metadata": {
                "id45_eval_run": context.operation_prefix,
                "id45_eval_branch": branch,
                "id45_eval_sequence": index,
            },
        },
        "config": _config_policy_payload(context.config),
    }
    return GraphWriteOperation(
        tenant_id=context.tenant_a,
        topic_id="canonical_graph:entities",
        entity_id=str(context.fixture_entity_id),
        operation_type=f"{CANONICAL_WRITER_COMMAND}:update_entity",
        payload=payload,
        metadata={
            "id45_eval_run": context.operation_prefix,
            "id45_eval_branch": branch,
        },
        operation_id=f"{context.operation_prefix}:{branch}:update:{index:04d}",
    )


async def _fetch_entity_snapshot(
    pool: Any, tenant_id: str, entity_id: UUID
) -> EntitySnapshot | None:
    async with _tenant_pool(pool, tenant_id).acquire() as conn:
        row = await conn.fetchrow(
            """
            SELECT id::text AS id, tenant_id, name, canonical_name, metadata
            FROM rag_entities
            WHERE tenant_id=$1 AND id=$2::uuid
            """,
            tenant_id,
            str(entity_id),
        )
    if row is None:
        return None
    return EntitySnapshot(
        id=str(_row_value(row, "id")),
        tenant_id=str(_row_value(row, "tenant_id")),
        name=str(_row_value(row, "name")),
        canonical_name=str(_row_value(row, "canonical_name")),
        metadata=_mapping(_row_value(row, "metadata", {})),
    )


async def _fetch_queue_rows(
    pool: Any, tenant_id: str, operation_prefix: str
) -> tuple[QueueSnapshot, ...]:
    async with _tenant_pool(pool, tenant_id).acquire() as conn:
        rows = await conn.fetch(
            """
            SELECT operation_id, sequence_id, status, attempts, payload_hash, payload,
                   result, error, started_at, completed_at
            FROM graph_write_queue
            WHERE tenant_id=$1 AND operation_id LIKE $2
            ORDER BY sequence_id ASC
            """,
            tenant_id,
            f"{operation_prefix}:%",
        )
    return tuple(
        QueueSnapshot(
            operation_id=str(_row_value(row, "operation_id")),
            sequence_id=_row_int(row, "sequence_id"),
            status=str(_row_value(row, "status")),
            attempts=_row_int(row, "attempts"),
            payload_hash=str(_row_value(row, "payload_hash", "")),
            payload=_mapping(_row_value(row, "payload", {})),
            result=_optional_mapping(_row_value(row, "result")),
            error=cast(str | None, _row_value(row, "error")),
            started_at=cast(datetime | str | None, _row_value(row, "started_at")),
            completed_at=cast(datetime | str | None, _row_value(row, "completed_at")),
        )
        for row in rows
    )


def _raw_pool(pool: Any) -> Any:
    return pool.raw_pool if isinstance(pool, TenantScopedPool) else pool


def _tenant_pool(pool: Any, tenant_id: str) -> Any:
    return (
        pool.for_tenant(tenant_id)
        if isinstance(pool, TenantScopedPool)
        else TenantScopedPool(pool, tenant_id)
    )


def _last_completed_row(rows: Sequence[QueueSnapshot]) -> QueueSnapshot | None:
    completed = [row for row in rows if row.status == "completed"]
    if not completed:
        return None
    return max(completed, key=lambda row: row.sequence_id)


def _payload_sequence(payload: Mapping[str, Any]) -> int:
    updates = _mapping(payload.get("updates", {}))
    metadata = _mapping(updates.get("metadata", {}))
    value = metadata.get("id45_eval_sequence")
    return int(value) if isinstance(value, int | str) and str(value).lstrip("-").isdigit() else -1


def _payload_branch(payload: Mapping[str, Any]) -> str:
    updates = _mapping(payload.get("updates", {}))
    metadata = _mapping(updates.get("metadata", {}))
    return str(metadata.get("id45_eval_branch") or "")


async def _current_entity_sequence(conn: Any, operation: GraphWriteOperation) -> int | None:
    row = await conn.fetchrow(
        """
        SELECT metadata
        FROM rag_entities
        WHERE tenant_id=$1 AND id=$2::uuid
        """,
        operation.tenant_id,
        operation.entity_id,
    )
    if row is None:
        return None
    return _metadata_int(_mapping(_row_value(row, "metadata", {})), "id45_eval_sequence")


def _sequence_chain_violations_from_observations(
    rows: Sequence[QueueSnapshot],
    observations: Sequence[ObservationSnapshot],
    *,
    initial_sequence: int | None = -1,
) -> int:
    completed_rows = sorted(
        (row for row in rows if row.status == "completed"),
        key=lambda row: row.sequence_id,
    )
    observations_by_operation: dict[str, list[ObservationSnapshot]] = {}
    for observation in observations:
        observations_by_operation.setdefault(observation.operation_id, []).append(observation)
    completed_ids = {row.operation_id for row in completed_rows}
    violations = sum(
        len(items)
        for operation_id, items in observations_by_operation.items()
        if operation_id not in completed_ids
    )
    expected_previous = initial_sequence
    for row in completed_rows:
        operation_observations = observations_by_operation.get(row.operation_id, [])
        if len(operation_observations) != 1:
            violations += abs(len(operation_observations) - 1) or 1
            if operation_observations:
                expected_previous = operation_observations[-1].sequence
            continue
        observation = operation_observations[0]
        expected_sequence = _payload_sequence(row.payload)
        if observation.sequence != expected_sequence:
            violations += 1
        if observation.previous_sequence != expected_previous:
            violations += 1
        expected_previous = observation.sequence
    return violations


async def _observation_chain_violations(
    context: GraphWriteRuntimeEvalContext, rows: Sequence[QueueSnapshot]
) -> int:
    if not _pool_supports_database_queries(context.pool):
        return 0
    observations = await _operation_observations(context, branch="serialized")
    serialized_rows = tuple(row for row in rows if _payload_branch(row.payload) == "serialized")
    return _sequence_chain_violations_from_observations(serialized_rows, observations)


def _metadata_int(metadata: Mapping[str, Any], key: str) -> int | None:
    value = metadata.get(key)
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, str) and value.lstrip("-").isdigit():
        return int(value)
    return None


async def _effect_counts(context: GraphWriteRuntimeEvalContext) -> dict[str, int]:
    if not _pool_supports_database_queries(context.pool):
        return {}
    counts: dict[str, int] = {}
    table_queries = {
        "rag_entities": (
            """
            SELECT count(*) FROM rag_entities
            WHERE tenant_id=$1
              AND id=$2::uuid
              AND metadata->>'id45_eval_run'=$3
            """,
            (
                context.tenant_a,
                str(context.fixture_entity_id),
                context.operation_prefix,
            ),
            True,
        ),
        "rag_relations": (
            """
            SELECT count(*) FROM rag_relations
            WHERE tenant_id=$1
              AND metadata->>'id45_eval_run'=$2
            """,
            (context.tenant_a, context.operation_prefix),
            True,
        ),
        "rag_audit_events": (
            """
            SELECT count(*) FROM rag_audit_events
            WHERE tenant_id=$1
              AND event_type='id45_graph_write_eval_observation'
              AND metadata->>'id45_eval_run'=$2
            """,
            (context.tenant_a, context.operation_prefix),
            True,
        ),
        "rag_entity_mentions": (
            """
            SELECT count(*) FROM rag_entity_mentions
            WHERE tenant_id=$1
            """,
            (context.tenant_a,),
            False,
        ),
    }
    async with _tenant_pool(context.pool, context.tenant_a).acquire() as conn:
        for table, (query, args, requires_metadata) in table_queries.items():
            if await conn.fetchval("SELECT to_regclass($1)", f"public.{table}") is None:
                counts[table] = 0
                continue
            if requires_metadata and not await _table_has_column(conn, table, "metadata"):
                counts[table] = 0
                continue
            counts[table] = int(await conn.fetchval(query, *args) or 0)
    return counts


async def _table_has_column(conn: Any, table: str, column: str) -> bool:
    return bool(
        await conn.fetchval(
            """
            SELECT EXISTS (
                SELECT 1 FROM information_schema.columns
                WHERE table_schema='public'
                  AND table_name=$1
                  AND column_name=$2
            )
            """,
            table,
            column,
        )
    )


def _effect_delta(before: Mapping[str, int], after: Mapping[str, int]) -> dict[str, int]:
    keys = set(before) | set(after)
    return {key: int(after.get(key, 0)) - int(before.get(key, 0)) for key in sorted(keys)}


def _duplicate_effects(rows: Sequence[QueueSnapshot], effect_deltas: Mapping[str, int]) -> int:
    operation_ids = [row.operation_id for row in rows]
    completed_count = sum(1 for row in rows if row.status == "completed")
    duplicates = len(operation_ids) - len(set(operation_ids))
    duplicates += sum(1 for row in rows if row.status == "completed" and row.result is None)
    audit_delta = effect_deltas.get("rag_audit_events")
    if isinstance(audit_delta, int):
        duplicates += abs(audit_delta - completed_count)
    for table, delta in effect_deltas.items():
        if table == "rag_audit_events":
            continue
        if delta > completed_count:
            duplicates += delta - completed_count
    return duplicates


async def _record_graph_write_eval_observation(
    context: GraphWriteRuntimeEvalContext,
    operation: GraphWriteOperation,
    conn: Any,
    *,
    handler_latency_ms: float,
    previous_sequence: int | None,
) -> None:
    if not operation.operation_id.startswith(f"{context.operation_prefix}:"):
        raise GraphWriteQueueError("graph_write_eval_operation_prefix_mismatch")
    if operation.tenant_id != context.tenant_a:
        raise GraphWriteQueueError("graph_write_eval_observation_tenant_mismatch")
    metadata = {
        "contract": "id45.graph_write_eval_observation.v1",
        "id45_eval_run": context.operation_prefix,
        "operation_id": operation.operation_id,
        "operation_type": operation.operation_type,
        "topic_id": operation.topic_id,
        "entity_id": operation.entity_id,
        "branch": str(operation.metadata.get("id45_eval_branch") or ""),
        "sequence": _payload_sequence(operation.payload),
        "previous_sequence": previous_sequence,
        "handler_latency_ms": handler_latency_ms,
        "observation_phase": "after_canonical_handler",
    }
    await conn.execute(
        """
        INSERT INTO rag_audit_events (
            event_id, tenant_id, event_type, target_table, target_id, actor, payload,
            resource_type, resource_id, outcome, metadata
        ) VALUES ($1, $2, $3, $4, $5::uuid, $6, $7::jsonb, $8, $9, $10, $7::jsonb)
        """,
        f"{operation.operation_id}:observation:{uuid4()}",
        operation.tenant_id,
        "id45_graph_write_eval_observation",
        "rag_entities",
        str(context.fixture_entity_id),
        "id45-native-evaluator",
        json.dumps(metadata, sort_keys=True),
        "rag_entities",
        str(context.fixture_entity_id),
        "observed",
    )


async def _operation_observation_count(
    context: GraphWriteRuntimeEvalContext, operation: GraphWriteOperation
) -> int:
    if not _pool_supports_database_queries(context.pool):
        return 0
    async with _tenant_pool(context.pool, context.tenant_a).acquire() as conn:
        if await conn.fetchval("SELECT to_regclass('public.rag_audit_events')") is None:
            return 0
        if not await _table_has_column(conn, "rag_audit_events", "metadata"):
            return 0
        return int(
            await conn.fetchval(
                """
                SELECT count(*) FROM rag_audit_events
                WHERE tenant_id=$1
                  AND event_type='id45_graph_write_eval_observation'
                  AND metadata->>'id45_eval_run'=$2
                  AND metadata->>'operation_id'=$3
                """,
                context.tenant_a,
                context.operation_prefix,
                operation.operation_id,
            )
            or 0
        )


async def _operation_observations(
    context: GraphWriteRuntimeEvalContext, *, branch: str | None = None
) -> tuple[ObservationSnapshot, ...]:
    if not _pool_supports_database_queries(context.pool):
        return ()
    async with _tenant_pool(context.pool, context.tenant_a).acquire() as conn:
        if await conn.fetchval("SELECT to_regclass('public.rag_audit_events')") is None:
            return ()
        if not await _table_has_column(conn, "rag_audit_events", "metadata"):
            return ()
        branch_filter = "" if branch is None else "AND metadata->>'branch'=$3"
        args: tuple[Any, ...] = (
            (context.tenant_a, context.operation_prefix)
            if branch is None
            else (context.tenant_a, context.operation_prefix, branch)
        )
        rows = await conn.fetch(
            f"""
            SELECT
                metadata->>'operation_id' AS operation_id,
                metadata->>'sequence' AS sequence,
                metadata->>'previous_sequence' AS previous_sequence,
                metadata->>'branch' AS branch
            FROM rag_audit_events
            WHERE tenant_id=$1
              AND event_type='id45_graph_write_eval_observation'
              AND metadata->>'id45_eval_run'=$2
              {branch_filter}
            ORDER BY event_id
            """,
            *args,
        )
    return tuple(
        ObservationSnapshot(
            operation_id=str(_row_value(row, "operation_id")),
            sequence=_optional_int(_row_value(row, "sequence")),
            previous_sequence=_optional_int(_row_value(row, "previous_sequence")),
            branch=str(_row_value(row, "branch", "")),
        )
        for row in rows
    )


def _optional_int(value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    if isinstance(value, str) and value.lstrip("-").isdigit():
        return int(value)
    return None


async def _observation_latencies_ms(
    context: GraphWriteRuntimeEvalContext,
) -> list[float]:
    if not _pool_supports_database_queries(context.pool):
        return []
    async with _tenant_pool(context.pool, context.tenant_a).acquire() as conn:
        if await conn.fetchval("SELECT to_regclass('public.rag_audit_events')") is None:
            return []
        if not await _table_has_column(conn, "rag_audit_events", "metadata"):
            return []
        rows = await conn.fetch(
            """
            SELECT metadata->>'handler_latency_ms' AS handler_latency_ms
            FROM rag_audit_events
            WHERE tenant_id=$1
              AND event_type='id45_graph_write_eval_observation'
              AND metadata->>'id45_eval_run'=$2
              AND metadata->>'branch'='serialized'
            """,
            context.tenant_a,
            context.operation_prefix,
        )
    latencies: list[float] = []
    for row in rows:
        try:
            latency = float(str(_row_value(row, "handler_latency_ms")))
        except (TypeError, ValueError):
            continue
        if math.isfinite(latency) and latency >= 0:
            latencies.append(latency)
    return latencies


def _queue_apply_latencies_ms(rows: Sequence[QueueSnapshot]) -> list[float]:
    latencies: list[float] = []
    for row in rows:
        if row.status != "completed":
            continue
        started = _coerce_timestamp(row.started_at)
        completed = _coerce_timestamp(row.completed_at)
        if started is None or completed is None:
            continue
        delta_ms = (completed - started).total_seconds() * 1000.0
        if math.isfinite(delta_ms) and delta_ms >= 0:
            latencies.append(delta_ms)
    return latencies


def _coerce_timestamp(value: datetime | str | None) -> datetime | None:
    if isinstance(value, datetime):
        return value
    if isinstance(value, str) and value.strip():
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
    return None


def _pool_supports_database_queries(pool: Any) -> bool:
    raw = _raw_pool(pool)
    return callable(getattr(raw, "acquire", None)) or callable(getattr(pool, "for_tenant", None))


def _entity_result(value: object) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise AssertionError("graph write result is not an entity mapping")
    return cast(Mapping[str, Any], value)


def _config_policy_payload(config: RAGConfig) -> dict[str, object]:
    return {
        "version": "tenant_effective_graph_review_config.v1",
        "rag_hitl_review_routing_enabled": bool(
            getattr(config, "rag_hitl_review_routing_enabled", True)
        ),
        "rag_hitl_auto_approve_threshold": float(
            getattr(config, "rag_hitl_auto_approve_threshold", 0.85)
        ),
        "rag_hitl_auto_reject_threshold": float(
            getattr(config, "rag_hitl_auto_reject_threshold", 0.30)
        ),
    }


def _validate_binding(context: GraphWriteRuntimeEvalContext) -> None:
    actual = context.binding()
    binding = context.eval_gate_binding
    if binding is not None:
        mismatches = [
            field for field in asdict(actual) if getattr(binding, field) != getattr(actual, field)
        ]
        if mismatches:
            raise ValueError(
                "ID45 graph-write eval binding is stale for effective context: "
                + ", ".join(mismatches)
            )
    if (
        context.expected_schema_revision
        and actual.schema_revision != context.expected_schema_revision
    ):
        raise ValueError("ID45 graph-write eval schema revision mismatch")
    if context.expected_code_revision and actual.code_revision != context.expected_code_revision:
        raise ValueError("ID45 graph-write eval code revision mismatch")


def _validate_expected_revisions(
    context: GraphWriteRuntimeEvalContext, *, applied_migrations: Sequence[str]
) -> None:
    del applied_migrations
    # build_eval_gate_binding folds packaged schema and code resources; this keeps
    # the draft evaluator aligned with the acceptance binding rather than raw HEAD.
    _validate_binding(context)


def _metrics_pass(metrics: Mapping[str, MetricValue]) -> bool:
    for metric, threshold in METRIC_THRESHOLDS.items():
        value = metrics.get(metric)
        if not isinstance(value, int | float) or isinstance(value, bool):
            return False
        numeric = float(value)
        if not math.isfinite(numeric) or numeric < 0:
            return False
        if metric != "p95_latency_ms" and not numeric.is_integer():
            return False
        max_value = threshold.get("max")
        if max_value is not None and numeric > max_value:
            return False
    return (
        metrics.get("controlled_degradation_detected") is True
        and metrics.get("feature_exercised") is True
        and metrics.get("real_provider_validation") is True
        and metrics.get("provider_calls_counted") is True
        and metrics.get("validation_tier") == VALIDATION_TIER
    )


def _p95(values: Sequence[float]) -> float:
    if not values:
        return math.inf
    if len(values) == 1:
        return float(values[0])
    return float(statistics.quantiles(values, n=100, method="inclusive")[94])


def _mapping(value: object) -> dict[str, Any]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError:
            return {}
    if isinstance(value, Mapping):
        return {str(key): item for key, item in value.items()}
    return {}


def _optional_mapping(value: object) -> dict[str, Any] | None:
    parsed = _mapping(value)
    return parsed or None


def _row_int(row: object, key: str) -> int:
    value = _row_value(row, key, 0)
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.lstrip("-").isdigit():
        return int(value)
    return 0


def _row_value(row: object, key: str, default: object = None) -> object:
    if isinstance(row, Mapping):
        return row.get(key, default)
    try:
        return row[key]  # type: ignore[index]
    except (KeyError, TypeError, IndexError):
        return getattr(row, key, default)


def _redact(value: str) -> str:
    redacted = value
    for marker in ("DATABASE_URL", "PASSWORD", "TOKEN", "SECRET", "KEY"):
        redacted = (
            redacted.replace(os.environ.get(marker, ""), "[redacted]")
            if os.environ.get(marker)
            else redacted
        )
    return redacted[-2000:]


class ProviderCallSentinel(AbstractContextManager["ProviderCallSentinel"]):
    """Count accidental provider or network boundary calls during graph-only evaluation."""

    def __init__(self, counter_path: Path | None = None) -> None:
        self.calls = 0
        self.counter_path = counter_path
        self._originals: list[tuple[Any, str, Any]] = []

    def __enter__(self) -> ProviderCallSentinel:
        for module_name, names in {
            "triple_hybrid_rag.providers": (
                "create_provider",
                "create_embedding_provider",
                "create_reranker_provider",
                "create_llm_provider",
                "create_ocr_provider",
            ),
            "requests.sessions": ("Session.request",),
            "httpx": ("Client.request", "AsyncClient.request"),
        }.items():
            try:
                module = importlib.import_module(module_name)
            except Exception:
                continue
            for dotted in names:
                target: Any = module
                parts = dotted.split(".")
                for part in parts[:-1]:
                    target = getattr(target, part, None)
                    if target is None:
                        break
                if target is None:
                    continue
                name = parts[-1]
                original = getattr(target, name, None)
                if callable(original):
                    self._originals.append((target, name, original))
                    setattr(target, name, self._wrap(original, f"{module_name}.{dotted}"))
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        for target, name, original in reversed(self._originals):
            setattr(target, name, original)

    def _record(self, boundary: str) -> None:
        self.calls += 1
        if self.counter_path is None:
            return
        try:
            with self.counter_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps({"boundary": boundary, "pid": os.getpid()}) + "\n")
        except OSError:
            self.calls += 1

    def _wrap(self, original: Any, boundary: str) -> Any:
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            self._record(boundary)
            return original(*args, **kwargs)

        return wrapped


def _provider_counter_path(context: GraphWriteRuntimeEvalContext) -> Path | None:
    if context.process_restart is None:
        return None
    return context.process_restart.fixture_path.with_suffix(".provider-calls.jsonl")


def _read_provider_call_counter(path: Path | None) -> int:
    if path is None or not path.exists():
        return 0
    return sum(1 for line in path.read_text().splitlines() if line.strip())


def _eval_gate_binding_from_mapping(payload: Mapping[str, Any]) -> EvalGateBinding:
    required = {
        "tenant_id",
        "config_fingerprint",
        "model_fingerprint",
        "corpus_fingerprint",
        "schema_revision",
        "code_revision",
    }
    missing = sorted(required - set(payload))
    if missing:
        raise ValueError(
            "ID45 worker fixture missing eval gate binding fields: " + ", ".join(missing)
        )
    return EvalGateBinding(
        tenant_id=str(payload["tenant_id"]),
        config_fingerprint=str(payload["config_fingerprint"]),
        model_fingerprint=str(payload["model_fingerprint"]),
        corpus_fingerprint=str(payload["corpus_fingerprint"]),
        schema_revision=str(payload["schema_revision"]),
        code_revision=str(payload["code_revision"]),
    )


def _restart_fixture_binding(fixture_path: Path) -> EvalGateBinding:
    payload = json.loads(fixture_path.read_text())
    if not isinstance(payload, Mapping):
        raise ValueError("ID45 restart proof fixture must be a JSON object")
    return _eval_gate_binding_from_mapping(_mapping(payload.get("eval_gate_binding")))


def _validate_restart_proof_fixture(context: GraphWriteRuntimeEvalContext) -> None:
    if context.process_restart is None:
        return
    payload = json.loads(context.process_restart.fixture_path.read_text())
    if not isinstance(payload, Mapping):
        raise ValueError("ID45 restart proof fixture must be a JSON object")
    mismatches: list[str] = []
    expected_scalars = {
        "tenant_a": context.tenant_a,
        "tenant_b": context.tenant_b,
        "fixture_entity_id": str(context.fixture_entity_id),
        "fixture_document_id": str(context.fixture_document_id)
        if context.fixture_document_id is not None
        else None,
        "operation_prefix": context.operation_prefix,
        "worker_count": context.worker_count,
        "trusted_evaluation_bootstrap": context.trusted_evaluation_bootstrap,
        "corpus_id": context.corpus_id,
        "corpus_revision": context.corpus_revision,
    }
    for key, expected in expected_scalars.items():
        observed = payload.get(key)
        if observed != expected:
            mismatches.append(key)
    observed_tenants = {str(value) for value in payload.get("permitted_fixture_tenants", ())}
    if observed_tenants != set(context.normalized_fixture_tenants()):
        mismatches.append("permitted_fixture_tenants")
    fixture_config = _mapping(payload.get("config"))
    for key in ("rag_graph_write_queue_enabled", "rag_feature_rollback_enabled"):
        if fixture_config.get(key) != getattr(context.config, key, None):
            mismatches.append(f"config.{key}")
    if (
        _eval_gate_binding_from_mapping(_mapping(payload.get("eval_gate_binding")))
        != context.binding()
    ):
        mismatches.append("eval_gate_binding")
    if mismatches:
        raise ValueError(
            "ID45 restart proof fixture does not match runtime context: "
            + ", ".join(sorted(set(mismatches)))
        )


def _worker_binding_receipt_verified(stdout: str, expected_binding: EvalGateBinding) -> bool:
    prefix = "ID45_BINDING_RECEIPT "
    for line in stdout.splitlines():
        if not line.startswith(prefix):
            continue
        try:
            payload = json.loads(line.removeprefix(prefix))
        except json.JSONDecodeError:
            return False
        if not isinstance(payload, Mapping):
            return False
        try:
            observed = _eval_gate_binding_from_mapping(_mapping(payload))
        except ValueError:
            return False
        return observed == expected_binding
    return False


async def _worker_main(mode: str, fixture_path: Path) -> int:
    try:
        import asyncpg
    except ImportError as exc:
        raise RuntimeError("ID45 worker requires asyncpg") from exc
    fixture = json.loads(fixture_path.read_text())
    dsn_env = str(fixture["dsn_env"])
    dsn = os.environ.get(dsn_env)
    if not dsn:
        raise RuntimeError("ID45 worker DSN env is missing")
    pool = await asyncpg.create_pool(dsn, min_size=1, max_size=4)
    try:
        config = RAGConfig(_env_file=None, **dict(fixture.get("config", {})))  # type: ignore[call-arg]
        expected_binding = _eval_gate_binding_from_mapping(
            _mapping(fixture.get("eval_gate_binding"))
        )
        context = GraphWriteRuntimeEvalContext(
            capability_id="graph_write_serialization",
            config=config,
            pool=pool,
            tenant_a=str(fixture["tenant_a"]),
            tenant_b=str(fixture["tenant_b"]),
            fixture_entity_id=UUID(str(fixture["fixture_entity_id"])),
            fixture_document_id=UUID(str(fixture["fixture_document_id"]))
            if fixture.get("fixture_document_id")
            else None,
            operation_prefix=str(fixture["operation_prefix"]),
            permitted_fixture_tenants=tuple(str(v) for v in fixture["permitted_fixture_tenants"]),
            corpus_id=str(fixture.get("corpus_id") or "id45_graph_write_fixture"),
            corpus_revision=fixture.get("corpus_revision"),
            trusted_evaluation_bootstrap=bool(fixture.get("trusted_evaluation_bootstrap")),
            worker_count=int(fixture.get("worker_count") or 2),
            eval_gate_binding=expected_binding,
        )
        _validate_binding(context)
        await _ensure_allowed(context)
        print(
            "ID45_BINDING_RECEIPT " + json.dumps(asdict(context.binding()), sort_keys=True),
            flush=True,
        )
        handler = _graph_write_handler(context)
        mode_branch = (
            "apply-crash" if mode in {"apply-sigkill", "recover-apply-crash"} else "restart"
        )
        default_sequence = context.worker_count + (101 if mode_branch == "apply-crash" else 100)
        operation = _build_update_operation(
            context,
            int(fixture.get("restart_sequence") or default_sequence),
            branch=mode_branch,
        )
        from triple_hybrid_rag.graph.durable_queue import PostgresGraphWriteQueue

        queue = PostgresGraphWriteQueue(
            pool, enabled=True, lease_seconds=0.25, poll_interval_seconds=0.01
        )
        counter = os.environ.get("THR_ID45_PROVIDER_CALL_COUNTER")
        with ProviderCallSentinel(Path(counter) if counter else None):
            if mode == "claim-then-exit":
                await queue.enqueue(operation)
                claim = await queue.claim(
                    context.tenant_a,
                    owner_id="id45-worker-claim",
                    operation_id=operation.operation_id,
                )
                if claim is None:
                    return 3
                return 0
            if mode in {"recover", "recover-apply-crash"}:
                result = await queue.execute(
                    operation,
                    handler,
                    owner_id=f"id45-worker-{mode}",
                    deadline_seconds=5.0,
                )
                return 0 if result.accepted and result.entry.status.value == "completed" else 4
            if mode == "apply-sigkill":
                await queue.enqueue(operation)
                claim = await queue.claim(
                    context.tenant_a,
                    owner_id="id45-worker-apply-sigkill",
                    operation_id=operation.operation_id,
                )
                if claim is None:
                    return 6

                async def pause_after_canonical_sql(op: GraphWriteOperation, conn: Any) -> Any:
                    result = await handler(op, conn)
                    print("ID45_APPLY_READY", flush=True)
                    await asyncio.sleep(3600)
                    return result

                result = await queue.apply(claim, pause_after_canonical_sql)
                return 0 if result.accepted and result.entry.status.value == "completed" else 7
            if mode == "replay":
                result = await queue.execute(
                    operation,
                    handler,
                    owner_id="id45-worker-replay",
                    deadline_seconds=5.0,
                )
                return 0 if result.reason == "replayed" else 5
            raise ValueError(f"unknown ID45 worker mode: {mode}")
    finally:
        await pool.close()


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ID45 graph-write evaluator worker")
    parser.add_argument(
        "--id45-worker",
        choices=(
            "claim-then-exit",
            "apply-sigkill",
            "recover",
            "recover-apply-crash",
            "replay",
        ),
    )
    parser.add_argument("--fixture", type=Path)
    args = parser.parse_args(argv)
    if not args.id45_worker or args.fixture is None:
        parser.error("--id45-worker and --fixture are required for worker mode")
    return asyncio.run(_worker_main(str(args.id45_worker), args.fixture))


if __name__ == "__main__":  # pragma: no cover - subprocess entrypoint
    raise SystemExit(main())


__all__ = [
    "CAPABILITY_ID",
    "METRIC_THRESHOLDS",
    "REQUIRED_METRICS",
    "GraphWriteProcessRestartProof",
    "GraphWriteRuntimeEvalContext",
    "ensure_graph_write_evaluation_bootstrap_allowed",
    "main",
    "run_graph_write_runtime_eval",
]
