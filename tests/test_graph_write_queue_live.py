"""Opt-in live PostgreSQL regressions for ID45 graph write queue integration.

These tests require isolated, migrated synthetic PostgreSQL databases. They do
not publish feature acceptance evidence: synthetic eval-gate rows are fixtures
that authorize exercising the runtime guard in this test only.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import os
import signal
import subprocess
import sys
import textwrap
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import Any
from urllib.parse import urlsplit
from uuid import UUID, uuid4

import asyncpg
import pytest

pytestmark = [pytest.mark.integration, pytest.mark.requires_docker]

_RUNTIME_DSN_ENV = "THR_GRAPH_WRITE_QUEUE_LIVE_DSN"
_PROVISION_DSN_ENV = "THR_GRAPH_WRITE_QUEUE_LIVE_PROVISION_DSN"
_GATE_ID = "eval.graph_write_serialization.serialization_quality"


class LiveEnv(tuple[str, str, str]):
    __slots__ = ()

    @property
    def runtime_dsn(self) -> str:
        return self[0]

    @property
    def provision_dsn(self) -> str:
        return self[1]

    @property
    def database_name(self) -> str:
        return self[2]


def _live_env() -> LiveEnv:
    runtime_dsn = os.getenv(_RUNTIME_DSN_ENV, "").strip()
    provision_dsn = os.getenv(_PROVISION_DSN_ENV, "").strip()
    if not runtime_dsn:
        pytest.skip(f"{_RUNTIME_DSN_ENV} must point at an isolated migrated runtime database")
    if not provision_dsn:
        pytest.skip(f"{_PROVISION_DSN_ENV} must provision exact synthetic fixtures")
    runtime_db = urlsplit(runtime_dsn).path.removeprefix("/")
    provision_db = urlsplit(provision_dsn).path.removeprefix("/")
    if not runtime_db or runtime_db != provision_db:
        pytest.skip("runtime and provisioning DSNs must target the same isolated test database")
    if not runtime_db.startswith("thr_completion_graph_queue_"):
        pytest.skip("graph write queue live test only runs against synthetic queue databases")
    return LiveEnv((runtime_dsn, provision_dsn, runtime_db))


def _required_module(name: str) -> ModuleType:
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as exc:
        if os.getenv(_RUNTIME_DSN_ENV):
            raise AssertionError(f"required ID45 module is not importable: {name}") from exc
        pytest.skip(f"required ID45 module is not importable yet: {name}")


def _config(database_url: str, *, enabled: bool = True) -> Any:
    config_module = _required_module("triple_hybrid_rag.config")
    return config_module.RAGConfig(
        _env_file=None,
        database_url=database_url,
        rag_graph_write_queue_enabled=enabled,
        rag_feature_rollback_enabled=False,
    )


def _json_obj(value: object) -> dict[str, Any]:
    parsed = json.loads(value) if isinstance(value, str) else value
    if not isinstance(parsed, dict):
        raise AssertionError("expected JSON object")
    return dict(parsed)


def _module_hashes() -> dict[str, str]:
    rels = [
        "triple_hybrid_rag/graph/durable_queue.py",
        "triple_hybrid_rag/graph/queued_writer.py",
        "triple_hybrid_rag/graph/write_runtime.py",
        "triple_hybrid_rag/graph/write_queue.py",
        "triple_hybrid_rag/config_runtime.py",
        "triple_hybrid_rag/tenant.py",
        "triple_hybrid_rag/capabilities.py",
    ]
    import hashlib

    package_file = importlib.import_module("triple_hybrid_rag").__file__
    if package_file is None:
        raise AssertionError("triple_hybrid_rag package has no file path")
    package_root = Path(package_file).resolve().parent
    hashes: dict[str, str] = {}
    for rel in rels:
        path = package_root.parent / rel
        if path.is_file():
            hashes[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


async def _runtime_pool(env: LiveEnv, *, min_size: int = 1, max_size: int = 4) -> asyncpg.Pool:
    return await asyncpg.create_pool(env.runtime_dsn, min_size=min_size, max_size=max_size)


async def _provision_conn(env: LiveEnv) -> asyncpg.Connection:
    return await asyncpg.connect(env.provision_dsn)


async def _cleanup_runtime(pool: asyncpg.Pool, tenants: tuple[str, ...]) -> None:
    for tenant_id in tenants:
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                await conn.execute("DELETE FROM graph_write_queue WHERE tenant_id = $1", tenant_id)
                await conn.execute("DELETE FROM rag_eval_gates WHERE tenant_id = $1", tenant_id)
                await conn.execute("DELETE FROM rag_eval_runs WHERE tenant_id = $1", tenant_id)
                await conn.execute(
                    "DELETE FROM rag_runtime_config_overrides WHERE tenant_id = $1",
                    tenant_id,
                )
                await conn.execute("DELETE FROM rag_audit_events WHERE tenant_id = $1", tenant_id)
                await conn.execute("DELETE FROM rag_relations WHERE tenant_id = $1", tenant_id)
                await conn.execute("DELETE FROM rag_entities WHERE tenant_id = $1", tenant_id)
                await conn.execute(
                    "DELETE FROM rag_corpus_revisions WHERE tenant_id = $1",
                    tenant_id,
                )


async def _cleanup_tenants(conn: asyncpg.Connection, tenants: tuple[str, ...]) -> None:
    await conn.execute("DELETE FROM rag_tenants WHERE id = ANY($1::text[])", list(tenants))


async def _cleanup_all(env: LiveEnv, pool: asyncpg.Pool, tenants: tuple[str, ...]) -> None:
    await _cleanup_runtime(pool, tenants)
    provision = await _provision_conn(env)
    try:
        await _cleanup_tenants(provision, tenants)
    finally:
        await provision.close()


async def _provision_tenants(env: LiveEnv, pool: asyncpg.Pool, tenants: Mapping[str, bool]) -> None:
    tenant_ids = tuple(tenants)
    provision = await _provision_conn(env)
    try:
        await _cleanup_runtime(pool, tenant_ids)
        await _cleanup_tenants(provision, tenant_ids)
        for tenant_id in tenant_ids:
            await provision.execute(
                "INSERT INTO rag_tenants(id, display_name) VALUES ($1, $2)",
                tenant_id,
                f"Synthetic graph queue live {tenant_id}",
            )
    finally:
        await provision.close()
    for tenant_id, queue_enabled in tenants.items():
        async with pool.acquire() as conn:
            async with conn.transaction():
                await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
                await conn.execute(
                    "INSERT INTO rag_corpus_revisions(tenant_id, revision) VALUES ($1, 0)",
                    tenant_id,
                )
                await conn.execute(
                    """
                    INSERT INTO rag_runtime_config_overrides(
                        tenant_id, config_key, value_json, metadata, set_by
                    ) VALUES
                        ($1, 'rag_graph_write_queue_enabled', $2::jsonb, $3::jsonb, 'graph-write-queue-live-test'),
                        ($1, 'rag_feature_rollback_enabled', 'false'::jsonb, $3::jsonb, 'graph-write-queue-live-test')
                    ON CONFLICT(tenant_id, config_key) DO UPDATE SET
                        value_json = EXCLUDED.value_json,
                        metadata = EXCLUDED.metadata,
                        set_by = EXCLUDED.set_by,
                        expires_at = NULL,
                        updated_at = now()
                    """,
                    tenant_id,
                    json.dumps(queue_enabled),
                    json.dumps(
                        {
                            "synthetic_guard_fixture": True,
                            "acceptance_publication": False,
                            "proof_scope": "test_graph_write_queue_live",
                        },
                        sort_keys=True,
                    ),
                )


async def _revision(pool: asyncpg.Pool, tenant_id: str) -> int:
    async with pool.acquire() as conn:
        async with conn.transaction():
            await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
            value = await conn.fetchval(
                "SELECT revision FROM rag_corpus_revisions WHERE tenant_id = $1", tenant_id
            )
    if not isinstance(value, int):
        raise AssertionError("tenant corpus revision is unavailable")
    return value


async def _publish_synthetic_gate(
    pool: asyncpg.Pool,
    *,
    env: LiveEnv,
    tenant_id: str,
    mutate_code_revision: bool = False,
) -> dict[str, Any]:
    capabilities = _required_module("triple_hybrid_rag.capabilities")
    gate_binding = _required_module("triple_hybrid_rag.evaluation.gate_binding")
    harness = _required_module("triple_hybrid_rag.evaluation.harness")
    config = _config(env.runtime_dsn, enabled=True)
    revision = await _revision(pool, tenant_id)
    binding = gate_binding.build_eval_gate_binding(
        config=config,
        tenant_id=tenant_id,
        corpus_id="canonical_retrieval_corpus",
        corpus_revision=revision,
    )
    definition = capabilities.CAPABILITY_REGISTRY["graph_write_serialization"]
    if definition.eval_gate is None:
        raise AssertionError("graph_write_serialization eval gate is not configured")
    metric_thresholds = {
        "duplicate_effects": {"max": 0.0},
        "provider_calls": {"max": 0.0},
        "p95_latency_ms": {"max": 500.0},
        "recovery_failures": {"max": 0.0},
        "serialization_violations": {"max": 0.0},
        "tenant_leaks": {"max": 0.0},
    }
    metrics = {
        "duplicate_effects": 0,
        "provider_calls": 0,
        "p95_latency_ms": 125.0,
        "recovery_failures": 0,
        "serialization_violations": 0,
        "tenant_leaks": 0,
        "pass": True,
    }
    metadata = {
        **binding.to_dict(),
        "capability_id": "graph_write_serialization",
        "required_metrics": sorted(metric_thresholds),
        "pass_explicit": True,
        "validation_tier": "candidate_runtime_real_postgresql",
        "real_provider_validation": True,
        "real_postgresql_validation": True,
        "controlled_degradation_detected": True,
        "feature_exercised": True,
        "promotion_eligible": True,
        "threshold_version": "graph_write_serialization.v1",
        "metric_thresholds": metric_thresholds,
        "synthetic_guard_fixture": True,
        "acceptance_publication": False,
        "proof_scope": "test_graph_write_queue_live",
        "completed_at": datetime.now(UTC).isoformat(),
    }
    if mutate_code_revision:
        metadata["code_revision"] = "wrong-code-revision-for-negative-live-test"
    record = harness.EvalGateRecord(
        gate_id=_GATE_ID,
        status="passing",
        suite="synthetic-graph-write-queue-live-test",
        completed_at=metadata["completed_at"],
        metrics=metrics,
        evidence_path="synthetic://test_graph_write_queue_live/non_acceptance_fixture",
        metadata=metadata,
    )
    async with pool.acquire() as conn:
        run_id = await harness.EvalGateRepository(conn).publish(
            record,
            tenant_id=tenant_id,
            required_for=["graph_write_serialization"],
        )
    return {"run_id": run_id, "revision": revision, "binding": binding.to_dict()}


async def _expect_guard_error(pool: asyncpg.Pool, env: LiveEnv, tenant_id: str, reason: str) -> str:
    runtime = _required_module("triple_hybrid_rag.graph.write_runtime")
    errors = _required_module("triple_hybrid_rag.graph.write_queue")
    try:
        await runtime.ensure_graph_write_allowed(
            pool, _config(env.runtime_dsn, enabled=True), tenant_id
        )
    except errors.GraphWriteQueueError as exc:
        assert reason in str(exc)
        return str(exc)
    raise AssertionError(f"expected graph write guard error containing {reason}")


def _operation(
    *,
    tenant_id: str,
    operation_id: str,
    entity_id: str = "counter",
    payload: Mapping[str, object] | None = None,
) -> Any:
    write_queue = _required_module("triple_hybrid_rag.graph.write_queue")
    return write_queue.GraphWriteOperation(
        tenant_id=tenant_id,
        topic_id="live:queue",
        entity_id=entity_id,
        operation_type="synthetic_counter_increment.v1",
        payload=payload or {"delta": 1},
        metadata={
            "source": "test_graph_write_queue_live",
            "synthetic_guard_fixture": True,
            "acceptance_publication": False,
        },
        operation_id=operation_id,
        created_at=datetime.now(UTC),
    )


async def _effect_count(pool: asyncpg.Pool, tenant_id: str, operation_id: str) -> int:
    async with pool.acquire() as conn:
        async with conn.transaction():
            await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
            value = await conn.fetchval(
                """
                SELECT count(*) FROM rag_audit_events
                WHERE tenant_id = $1
                  AND event_type = 'graph_write_queue_live.effect'
                  AND payload->>'operation_id' = $2
                """,
                tenant_id,
                operation_id,
            )
    return int(value or 0)


async def _insert_effect(operation: Any, conn: asyncpg.Connection) -> dict[str, object]:
    await conn.execute(
        """
        INSERT INTO rag_audit_events(tenant_id, event_type, target_table, actor, payload)
        VALUES ($1, 'graph_write_queue_live.effect', 'graph_write_queue', 'graph-write-queue-live-test', $2::jsonb)
        """,
        operation.tenant_id,
        json.dumps({"operation_id": operation.operation_id}, sort_keys=True),
    )
    return {"operation_id": operation.operation_id, "applied": True}


async def _queue_row(pool: asyncpg.Pool, tenant_id: str, operation_id: str) -> dict[str, Any]:
    async with pool.acquire() as conn:
        async with conn.transaction():
            await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
            row = await conn.fetchrow(
                """
                SELECT status, attempts, owner_id, result
                FROM graph_write_queue
                WHERE tenant_id = $1 AND operation_id = $2
                """,
                tenant_id,
                operation_id,
            )
    if row is None:
        raise AssertionError("missing graph_write_queue row")
    return dict(row)


async def _relation_audit_count(pool: asyncpg.Pool, tenant_id: str, relation_id: UUID) -> int:
    async with pool.acquire() as conn:
        async with conn.transaction():
            await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_id)
            value = await conn.fetchval(
                """
                SELECT count(*) FROM rag_audit_events
                WHERE tenant_id = $1
                  AND action = 'graph.fact_event.appended'
                  AND resource_id = $2::text
                """,
                tenant_id,
                str(relation_id),
            )
    return int(value or 0)


@pytest.mark.asyncio
async def test_live_postgres_queue_recovers_committed_claim_after_sigkill(
    tmp_path: Path,
) -> None:
    env = _live_env()
    durable = _required_module("triple_hybrid_rag.graph.durable_queue")
    tenant_id = f"graph-queue-live-kill-a-{uuid4().hex}"
    tenants = {tenant_id: True}
    pool = await _runtime_pool(env, max_size=2)
    await _provision_tenants(env, pool, tenants)
    operation_id = "kill-reclaim-" + uuid4().hex
    marker = tmp_path / "claim-committed.marker"
    try:
        queue = durable.PostgresGraphWriteQueue(
            pool, lease_seconds=0.25, poll_interval_seconds=0.01
        )
        operation = _operation(tenant_id=tenant_id, operation_id=operation_id)
        await queue.enqueue(operation)
        child_code = textwrap.dedent(
            """
            import asyncio
            import os
            from pathlib import Path
            import asyncpg
            from triple_hybrid_rag.graph.durable_queue import PostgresGraphWriteQueue

            async def main():
                pool = await asyncpg.create_pool(os.environ['THR_GRAPH_WRITE_QUEUE_LIVE_DSN'], min_size=1, max_size=1)
                try:
                    queue = PostgresGraphWriteQueue(pool, lease_seconds=0.25, poll_interval_seconds=0.01)
                    claim = await queue.claim(
                        os.environ['THR_GRAPH_WRITE_QUEUE_CHILD_TENANT'],
                        owner_id='sigkill-child',
                        lease_seconds=0.25,
                        operation_id=os.environ['THR_GRAPH_WRITE_QUEUE_CHILD_OPERATION'],
                    )
                    if claim is None:
                        raise SystemExit('child failed to claim operation')
                    Path(os.environ['THR_GRAPH_WRITE_QUEUE_CHILD_MARKER']).write_text('claimed', encoding='utf-8')
                    await asyncio.sleep(30)
                finally:
                    await pool.close()

            asyncio.run(main())
            """
        )
        child_env = {
            **os.environ,
            "THR_GRAPH_WRITE_QUEUE_CHILD_TENANT": tenant_id,
            "THR_GRAPH_WRITE_QUEUE_CHILD_OPERATION": operation_id,
            "THR_GRAPH_WRITE_QUEUE_CHILD_MARKER": str(marker),
        }
        child = subprocess.Popen(
            [sys.executable, "-c", child_code],
            env=child_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        try:
            for _ in range(100):
                if marker.exists():
                    break
                if child.poll() is not None:
                    stdout, stderr = child.communicate(timeout=1)
                    raise AssertionError(f"child exited before claim marker: {stdout} {stderr}")
                await asyncio.sleep(0.05)
            assert marker.exists(), "child did not commit claim before timeout"
            os.kill(child.pid, signal.SIGKILL)
            child.wait(timeout=5)
            await asyncio.sleep(0.4)
            result = await queue.execute(operation, _insert_effect, owner_id="sigkill-reclaimer")
            assert result.accepted is True
            assert result.reason == "completed"
            assert await _effect_count(pool, tenant_id, operation_id) == 1
            row = await _queue_row(pool, tenant_id, operation_id)
            assert row["status"] == "completed"
            assert row["attempts"] == 2
            await pool.close()
            pool = await _runtime_pool(env, max_size=2)
            replay_queue = durable.PostgresGraphWriteQueue(pool)
            replay = await replay_queue.execute(operation, _insert_effect)
            assert replay.reason == "replayed"
            assert await _effect_count(pool, tenant_id, operation_id) == 1
        finally:
            if child.poll() is None:
                os.kill(child.pid, signal.SIGKILL)
                child.wait(timeout=5)
    finally:
        await _cleanup_all(env, pool, tuple(tenants))
        await pool.close()


@pytest.mark.asyncio
async def test_live_postgres_public_guard_and_default_writer_contract() -> None:
    env = _live_env()
    runtime = _required_module("triple_hybrid_rag.graph.write_runtime")
    queued_writer = _required_module("triple_hybrid_rag.graph.queued_writer")
    write_queue = _required_module("triple_hybrid_rag.graph.write_queue")
    types = _required_module("triple_hybrid_rag.types")
    tenant_a = f"graph-queue-live-a-{uuid4().hex}"
    tenant_b = f"graph-queue-live-b-{uuid4().hex}"
    tenant_flag_false = f"graph-queue-live-flag-false-{uuid4().hex}"
    tenants = {tenant_a: True, tenant_b: True, tenant_flag_false: False}
    pool = await _runtime_pool(env, min_size=1, max_size=1)
    await _provision_tenants(env, pool, tenants)
    try:
        assert _module_hashes()
        missing = await _expect_guard_error(pool, env, tenant_a, "gate_missing")
        gate = await _publish_synthetic_gate(pool, env=env, tenant_id=tenant_a)
        await runtime.ensure_graph_write_allowed(
            pool, _config(env.runtime_dsn, enabled=True), tenant_a
        )
        cannot_borrow = await _expect_guard_error(pool, env, tenant_b, "gate_missing")
        flag_false = await _expect_guard_error(
            pool, env, tenant_flag_false, "effective_config_stale"
        )
        writer = queued_writer.create_canonical_graph_writer(
            pool,
            _config(env.runtime_dsn, enabled=True),
        )
        relation_id = uuid4()
        operation_id = "default-relation-" + uuid4().hex
        relation = types.Relation(
            id=relation_id,
            tenant_id=tenant_a,
            relation_type=types.RelationType.RELATED_TO,
            subject_entity_id=uuid4(),
            object_entity_id=uuid4(),
            confidence=0.92,
            metadata={
                "source": "synthetic:test_graph_write_queue_live",
                "evidence_ids": ["synthetic:evidence:default-writer"],
                "graph_topic_id": "synthetic:topic:default-writer",
                "graph_write_operation_id": operation_id,
                "acceptance_publication": False,
            },
            created_at=datetime.now(UTC),
        )
        created = await writer.create_relation(relation)
        assert created is not None
        assert created.id == relation_id
        row = await _queue_row(pool, tenant_a, operation_id)
        assert row["status"] == "completed"
        assert row["attempts"] == 1
        assert await _relation_audit_count(pool, tenant_a, relation_id) == 1
        stale = await _expect_guard_error(pool, env, tenant_a, "eval_gate_context_mismatch")
        fresh_gate = await _publish_synthetic_gate(pool, env=env, tenant_id=tenant_a)
        await runtime.ensure_graph_write_allowed(
            pool, _config(env.runtime_dsn, enabled=True), tenant_a
        )
        replayed = await writer.create_relation(relation)
        assert replayed is not None
        replay_row = await _queue_row(pool, tenant_a, operation_id)
        assert replay_row["attempts"] == 1
        assert await _relation_audit_count(pool, tenant_a, relation_id) == 1
        dispatcher_operation = write_queue.GraphWriteOperation(
            tenant_id=tenant_a,
            topic_id="canonical_graph:relations",
            entity_id="unsupported",
            operation_type="unsupported_command.v1:create_relation",
            payload={"method": "create_relation", "tenant_id": tenant_a},
            operation_id="unsupported-" + uuid4().hex,
        )
        with pytest.raises(ValueError, match="unsupported graph write command"):
            async with pool.acquire() as conn:
                async with conn.transaction():
                    await conn.execute("SELECT set_config('app.tenant_id', $1, true)", tenant_a)
                    await queued_writer.handle_graph_write(
                        dispatcher_operation,
                        conn,
                        config=_config(env.runtime_dsn, enabled=True),
                    )
        assert missing == "graph_write_gate_missing"
        assert cannot_borrow == "graph_write_gate_missing"
        assert flag_false == "graph_write_effective_config_stale"
        assert stale == "graph_write_eval_gate_context_mismatch"
        assert gate["binding"]["tenant_id"] == tenant_a
        assert fresh_gate["revision"] == 1
    finally:
        await _cleanup_all(env, pool, tuple(tenants))
        await pool.close()
