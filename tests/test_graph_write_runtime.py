from __future__ import annotations

import copy
import json
import uuid
from contextlib import asynccontextmanager
from dataclasses import replace
from types import SimpleNamespace
from typing import Any

import pytest

from triple_hybrid_rag.capabilities import LatencyCostBudget
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.evaluation.gate_binding import EvalGateBinding
from triple_hybrid_rag.graph import write_runtime as runtime
from triple_hybrid_rag.graph.write_queue import GraphWriteQueueError
from triple_hybrid_rag.tenant import TenantContext, TenantScopeError

pytestmark = pytest.mark.asyncio


class Pool:
    def __init__(self) -> None:
        self.tenant_id: str | None = None
        self.tenant: dict[str, Any] | None = {"is_active": True, "revision": 4}
        self.gate: dict[str, Any] | None = None
        self.overrides: list[dict[str, Any]] = []
        self.applied = True
        self.table_exists = True
        self.acquired = 0
        self.unsafe_role = False

    @asynccontextmanager
    async def acquire(self):
        self.acquired += 1
        yield self

    @asynccontextmanager
    async def transaction(self):
        previous = self.tenant_id
        try:
            yield
        finally:
            self.tenant_id = previous

    async def execute(self, sql, *args):
        assert "set_config('app.tenant_id'" in sql
        self.tenant_id = args[0]

    async def fetchval(self, sql, *args):
        if "r.rolsuper" in sql:
            return self.unsafe_role
        assert "graph_write_queue" in sql
        return "graph_write_queue" if self.table_exists else None

    async def fetch(self, sql, *args):
        assert self.tenant_id == args[0] == "tenant-a"
        assert "rag_runtime_config_overrides" in sql
        return self.overrides

    async def fetchrow(self, sql, *args):
        assert self.tenant_id == args[0] == "tenant-a"
        if "FROM rag_tenants" in sql:
            return self.tenant
        assert "JOIN rag_eval_runs" in sql
        return self.gate


@pytest.fixture
def setup(monkeypatch):
    config = RAGConfig(_env_file=None, rag_graph_write_queue_enabled=True)  # type: ignore[call-arg]
    pool = Pool()
    monkeypatch.setattr(runtime, "discover_migrations", lambda: [SimpleNamespace(version=14)])

    async def migration_status(connection, migrations):
        assert connection is pool
        return [{"applied": pool.applied}]

    monkeypatch.setattr(runtime, "migration_status", migration_status)
    binding = EvalGateBinding("tenant-a", "config-a", "model-a", "corpus-4", "schema", "code")

    def build_binding(**kwargs):
        assert kwargs["tenant_id"] == "tenant-a"
        assert kwargs["config"] is config
        return replace(binding, corpus_fingerprint=f"corpus-{kwargs['corpus_revision']}")

    monkeypatch.setitem(
        runtime.CAPABILITY_REGISTRY,
        runtime.CAPABILITY_ID,
        replace(
            runtime.CAPABILITY_REGISTRY[runtime.CAPABILITY_ID],
            latency_cost_budget=LatencyCostBudget(
                max_latency_ms=500, cost_tier="test", max_provider_calls=0
            ),
        ),
    )
    monkeypatch.setattr(runtime, "build_eval_gate_binding", build_binding)
    metadata = {
        **binding.to_dict(),
        "capability_id": runtime.CAPABILITY_ID,
        "pass_explicit": True,
        "real_provider_validation": True,
        "real_postgresql_validation": True,
        "controlled_degradation_detected": True,
        "feature_exercised": True,
        "validation_tier": "candidate_runtime_real_postgresql",
        "promotion_eligible": True,
        "required_metrics": [
            "serialization_violations",
            "duplicate_effects",
            "tenant_leaks",
            "recovery_failures",
            "provider_calls",
            "p95_latency_ms",
        ],
        "threshold_version": "graph_write_serialization.v1",
        "metric_thresholds": {
            "serialization_violations": {"max": 0.0},
            "duplicate_effects": {"max": 0.0},
            "tenant_leaks": {"max": 0.0},
            "recovery_failures": {"max": 0.0},
            "provider_calls": {"max": 0.0},
            "p95_latency_ms": {"max": 500.0},
        },
    }
    metrics = {"pass": True, **dict.fromkeys(metadata["required_metrics"], 0.0)}
    pool.gate = {
        "status": "passing",
        "run_status": "passing",
        "metrics": metrics,
        "run_metrics": copy.deepcopy(metrics),
        "metadata": metadata,
        "run_metadata": copy.deepcopy(metadata),
    }
    return config, pool


async def test_current_persisted_gate_and_tenant_allow_write(setup):
    config, pool = setup
    await runtime.ensure_graph_write_allowed(pool, config, "tenant-a")
    assert pool.acquired == 1
    assert pool.tenant_id is None


async def test_json_scalar_override_matching_uuid_field_is_not_stale(setup):
    """Persisted overrides are JSON scalars; equivalent UUID values are not stale."""

    config, pool = setup
    profile_id = uuid.uuid4()
    config.rag_entity_extraction_profile_id = profile_id
    pool.overrides = [
        {
            "config_key": "rag_entity_extraction_profile_id",
            "value_json": json.dumps(str(profile_id)),
        }
    ]

    await runtime.ensure_graph_write_allowed(pool, config, "tenant-a")

    assert pool.acquired == 1


async def test_json_scalar_override_with_different_uuid_is_stale(setup):
    config, pool = setup
    config.rag_entity_extraction_profile_id = uuid.uuid4()
    pool.overrides = [
        {
            "config_key": "rag_entity_extraction_profile_id",
            "value_json": json.dumps(str(uuid.uuid4())),
        }
    ]

    with pytest.raises(GraphWriteQueueError, match="graph_write_effective_config_stale"):
        await runtime.ensure_graph_write_allowed(pool, config, "tenant-a")


@pytest.mark.parametrize("field", ["rag_graph_write_queue_enabled", "rag_feature_rollback_enabled"])
async def test_disabled_or_rollback_denies_without_database_access(setup, field):
    config, pool = setup
    setattr(config, field, field == "rag_feature_rollback_enabled")
    with pytest.raises(GraphWriteQueueError):
        await runtime.ensure_graph_write_allowed(pool, config, "tenant-a")
    assert pool.acquired == 0


async def test_cross_tenant_scope_is_rejected_before_pool(setup):
    config, pool = setup
    with TenantContext("tenant-b").use(), pytest.raises(TenantScopeError):
        await runtime.ensure_graph_write_allowed(pool, config, "tenant-a")
    assert pool.acquired == 0


@pytest.mark.parametrize(
    "failure,reason",
    [
        ("missing_gate", "gate_missing"),
        ("missing_tenant", "tenant_unavailable"),
        ("inactive_tenant", "tenant_unavailable"),
        ("missing_corpus", "corpus_revision_unavailable"),
        ("schema_pending", "schema_incompatible"),
        ("table_missing", "schema_incompatible"),
        ("run_mismatch", "gate_run_mismatch"),
        ("metadata_mismatch", "gate_run_mismatch"),
        ("stale_corpus", "eval_gate_context_mismatch"),
        ("override_disabled", "effective_config_stale"),
        ("unsafe_role", "gate_storage_unavailable"),
    ],
)
async def test_denies_incompatible_or_unavailable_evidence(setup, failure, reason):
    config, pool = setup
    if failure == "missing_gate":
        pool.gate = None
    elif failure == "missing_tenant":
        pool.tenant = None
    elif failure == "inactive_tenant":
        pool.tenant["is_active"] = False
    elif failure == "missing_corpus":
        pool.tenant["revision"] = None
    elif failure == "schema_pending":
        pool.applied = False
    elif failure == "table_missing":
        pool.table_exists = False
    elif failure == "run_mismatch":
        pool.gate["run_status"] = "failing"
    elif failure == "metadata_mismatch":
        pool.gate["run_metadata"]["code_revision"] = "older"
    elif failure == "stale_corpus":
        pool.tenant["revision"] = 5
    elif failure == "override_disabled":
        pool.overrides = [{"config_key": "rag_graph_write_queue_enabled", "value_json": "false"}]
    elif failure == "unsafe_role":
        pool.unsafe_role = True
    with pytest.raises(GraphWriteQueueError, match=f"graph_write_{reason}"):
        await runtime.ensure_graph_write_allowed(pool, config, "tenant-a")
    assert pool.tenant_id is None


async def test_database_exception_is_redacted(setup, monkeypatch):
    config, pool = setup

    async def fail(*args):
        raise RuntimeError("postgres://private-token and private document text")

    monkeypatch.setattr(pool, "fetchrow", fail)
    with pytest.raises(GraphWriteQueueError) as exc:
        await runtime.ensure_graph_write_allowed(pool, config, "tenant-a")
    assert str(exc.value) == "graph_write_gate_storage_unavailable"
