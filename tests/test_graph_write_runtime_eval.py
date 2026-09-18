from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import Any
from uuid import UUID, uuid4

import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.evaluation.graph_write_runtime import (
    CAPABILITY_ID,
    GraphWriteProcessRestartProof,
    GraphWriteRuntimeEvalContext,
    ObservationSnapshot,
    ProviderCallSentinel,
    QueueSnapshot,
    _build_update_operation,
    _last_completed_row,
    _metrics_pass,
    _payload_sequence,
    _restart_fixture_binding,
    _restart_workload,
    _sequence_chain_violations_from_observations,
    _serialized_update_workload,
    _validate_restart_proof_fixture,
    _worker_binding_receipt_verified,
)


class _FakeEntity:
    def __init__(self, tenant_id: str, entity_id: UUID) -> None:
        self.tenant_id = tenant_id
        self.entity_id = entity_id
        self.name = "initial"
        self.canonical_name = "initial"
        self.metadata: dict[str, Any] = {}


class _FakePool:
    def __init__(self, entity: _FakeEntity) -> None:
        self.entity = entity
        self.rows: list[QueueSnapshot] = []
        self.next_sequence = 10
        self.replayed: set[str] = set()


class _FakeQueue:
    def __init__(self, pool: _FakePool, **_: Any) -> None:
        self.pool = pool

    async def execute(self, operation: Any, handler: Any, **_: Any) -> Any:
        existing = next(
            (row for row in self.pool.rows if row.operation_id == operation.operation_id),
            None,
        )
        if existing is not None:
            self.pool.replayed.add(operation.operation_id)
            entry = SimpleNamespace(status=SimpleNamespace(value="completed"))
            return SimpleNamespace(
                accepted=True, entry=entry, result=existing.result, reason="replayed"
            )
        sequence_id = self.pool.next_sequence
        self.pool.next_sequence -= 1
        payload = dict(operation.payload)
        updates = dict(payload["updates"])
        metadata = dict(updates["metadata"])
        self.pool.entity.name = str(updates["name"])
        self.pool.entity.canonical_name = str(updates["canonical_name"])
        self.pool.entity.metadata.update(metadata)
        result = {
            "id": str(self.pool.entity.entity_id),
            "tenant_id": self.pool.entity.tenant_id,
            "name": self.pool.entity.name,
            "canonical_name": self.pool.entity.canonical_name,
            "metadata": dict(self.pool.entity.metadata),
        }
        self.pool.rows.append(
            QueueSnapshot(
                operation_id=operation.operation_id,
                sequence_id=sequence_id,
                status="completed",
                attempts=1,
                payload_hash="a" * 64,
                payload=payload,
                result=result,
            )
        )
        entry = SimpleNamespace(status=SimpleNamespace(value="completed"))
        return SimpleNamespace(accepted=True, entry=entry, result=result, reason="completed")


def _config() -> RAGConfig:
    return RAGConfig(_env_file=None, rag_graph_write_queue_enabled=True)  # type: ignore[call-arg]


def _context(
    pool: Any | None = None, entity_id: UUID | None = None
) -> GraphWriteRuntimeEvalContext:
    entity_id = entity_id or uuid4()
    return GraphWriteRuntimeEvalContext(
        capability_id=CAPABILITY_ID,
        config=_config(),
        pool=pool if pool is not None else object(),
        tenant_a="tenant-a",
        tenant_b="tenant-b",
        fixture_entity_id=entity_id,
        fixture_document_id=None,
        operation_prefix=f"id45-test-{entity_id.hex}",
        permitted_fixture_tenants=("tenant-a", "tenant-b"),
        worker_count=4,
        trusted_evaluation_bootstrap=True,
    )


def test_context_requires_explicit_fixture_tenant_allowlist() -> None:
    context = GraphWriteRuntimeEvalContext(
        capability_id=CAPABILITY_ID,
        config=_config(),
        pool=object(),
        tenant_a="tenant-a",
        tenant_b="tenant-b",
        fixture_entity_id=uuid4(),
        fixture_document_id=None,
        operation_prefix="id45-no-allowlist",
        permitted_fixture_tenants=(),
    )

    with pytest.raises(ValueError, match="explicit permitted_fixture_tenants"):
        context.normalized_fixture_tenants()


def test_update_operation_uses_registered_canonical_dispatcher_shape() -> None:
    context = _context()
    operation = _build_update_operation(context, 2)

    assert operation.operation_type == "canonical_graph_writer.v1:update_entity"
    assert operation.topic_id == "canonical_graph:entities"
    assert operation.entity_id == str(context.fixture_entity_id)
    assert operation.payload["method"] == "update_entity"
    assert operation.payload["tenant_id"] == "tenant-a"
    assert operation.payload["entity_id"] == str(context.fixture_entity_id)
    assert "rag_runtime_config_overrides" not in str(operation.payload)
    assert _payload_sequence(operation.payload) == 2


def test_observation_chain_detects_middle_reordering() -> None:
    context = _context()
    rows = tuple(
        QueueSnapshot(
            operation_id=f"op-{index}",
            sequence_id=index,
            status="completed",
            attempts=1,
            payload_hash="a" * 64,
            payload=dict(_build_update_operation(context, index).payload),
            result=None,
        )
        for index in range(3)
    )
    observations = (
        ObservationSnapshot("op-0", sequence=0, previous_sequence=-1, branch="serialized"),
        ObservationSnapshot("op-1", sequence=1, previous_sequence=0, branch="serialized"),
        ObservationSnapshot("op-2", sequence=2, previous_sequence=1, branch="serialized"),
    )
    reordered = (
        ObservationSnapshot("op-0", sequence=0, previous_sequence=-1, branch="serialized"),
        ObservationSnapshot("op-1", sequence=1, previous_sequence=2, branch="serialized"),
        ObservationSnapshot("op-2", sequence=2, previous_sequence=0, branch="serialized"),
    )

    assert _sequence_chain_violations_from_observations(rows, observations) == 0
    assert _sequence_chain_violations_from_observations(rows, reordered) > 0


def _write_restart_fixture(path: Any, context: GraphWriteRuntimeEvalContext) -> None:
    import json

    path.write_text(
        json.dumps(
            {
                "tenant_a": context.tenant_a,
                "tenant_b": context.tenant_b,
                "fixture_entity_id": str(context.fixture_entity_id),
                "fixture_document_id": str(context.fixture_document_id)
                if context.fixture_document_id is not None
                else None,
                "operation_prefix": context.operation_prefix,
                "permitted_fixture_tenants": list(context.permitted_fixture_tenants),
                "worker_count": context.worker_count,
                "trusted_evaluation_bootstrap": context.trusted_evaluation_bootstrap,
                "corpus_id": context.corpus_id,
                "corpus_revision": context.corpus_revision,
                "config": {
                    "rag_graph_write_queue_enabled": context.config.rag_graph_write_queue_enabled,
                    "rag_feature_rollback_enabled": context.config.rag_feature_rollback_enabled,
                },
                "eval_gate_binding": context.binding().to_dict(),
            }
        ),
        encoding="utf-8",
    )


def test_restart_fixture_validation_accepts_nondefault_corpus(tmp_path: Any) -> None:
    fixture = tmp_path / "restart_fixture.json"
    context = replace(
        _context(),
        corpus_id="id45-nondefault-corpus",
        corpus_revision="rev-7",
    )
    context = replace(
        context,
        process_restart=GraphWriteProcessRestartProof(fixture_path=fixture),
    )
    _write_restart_fixture(fixture, context)

    _validate_restart_proof_fixture(context)


def test_restart_fixture_validation_rejects_effect_scope_mismatch(
    tmp_path: Any,
) -> None:
    fixture = tmp_path / "restart_fixture.json"
    context = replace(
        _context(),
        corpus_id="id45-nondefault-corpus",
        corpus_revision="rev-7",
    )
    context = replace(
        context,
        process_restart=GraphWriteProcessRestartProof(fixture_path=fixture),
    )
    _write_restart_fixture(fixture, context)
    payload = fixture.read_text(encoding="utf-8").replace(
        context.operation_prefix, "id45-wrong-prefix", 1
    )
    fixture.write_text(payload, encoding="utf-8")

    with pytest.raises(ValueError, match="operation_prefix"):
        _validate_restart_proof_fixture(context)


@pytest.mark.asyncio
async def test_restart_workload_rejects_unbound_fixture(tmp_path: Any) -> None:
    fixture = tmp_path / "restart_fixture.json"
    fixture.write_text("{}", encoding="utf-8")
    context = replace(
        _context(),
        process_restart=GraphWriteProcessRestartProof(fixture_path=fixture),
    )

    with pytest.raises(ValueError, match="eval gate binding fields"):
        await _restart_workload(context, _build_update_operation(context, 0))


def test_worker_binding_receipt_rejects_code_revision_mismatch(tmp_path: Any) -> None:
    context = _context()
    binding = context.binding()
    payload = binding.to_dict()
    fixture = tmp_path / "restart_fixture.json"
    fixture.write_text(
        __import__("json").dumps({"eval_gate_binding": payload}),
        encoding="utf-8",
    )

    assert _restart_fixture_binding(fixture) == binding
    assert (
        _worker_binding_receipt_verified(
            "ID45_BINDING_RECEIPT " + __import__("json").dumps(payload, sort_keys=True),
            binding,
        )
        is True
    )
    payload["code_revision"] = "0" * 64
    assert (
        _worker_binding_receipt_verified(
            "ID45_BINDING_RECEIPT " + __import__("json").dumps(payload, sort_keys=True),
            binding,
        )
        is False
    )


def test_expected_final_update_comes_from_persisted_queue_sequence() -> None:
    context = _context()
    rows = tuple(
        QueueSnapshot(
            operation_id=f"op-{index}",
            sequence_id=sequence_id,
            status="completed",
            attempts=1,
            payload_hash="a" * 64,
            payload=dict(_build_update_operation(context, index).payload),
            result=None,
        )
        for index, sequence_id in ((0, 30), (3, 10), (1, 40), (2, 20))
    )

    last = _last_completed_row(rows)

    assert last is not None
    assert last.sequence_id == 40
    assert _payload_sequence(last.payload) == 1


@pytest.mark.asyncio
async def test_serialized_workload_uses_queue_and_replay_without_duplicate_application(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from triple_hybrid_rag.evaluation import graph_write_runtime as module

    entity = _FakeEntity("tenant-a", uuid4())
    pool = _FakePool(entity)
    context = _context(pool, entity.entity_id)

    async def fake_fetch_entity_snapshot(
        pool_arg: _FakePool, tenant_id: str, entity_id: UUID
    ) -> Any:
        assert pool_arg is pool
        if tenant_id != pool.entity.tenant_id or entity_id != pool.entity.entity_id:
            return None
        return module.EntitySnapshot(
            id=str(entity_id),
            tenant_id=tenant_id,
            name=pool.entity.name,
            canonical_name=pool.entity.canonical_name,
            metadata=dict(pool.entity.metadata),
        )

    async def fake_fetch_queue_rows(
        pool_arg: _FakePool, tenant_id: str, prefix: str
    ) -> tuple[QueueSnapshot, ...]:
        assert pool_arg is pool
        assert tenant_id == "tenant-a"
        return tuple(row for row in pool.rows if row.operation_id.startswith(prefix))

    monkeypatch.setattr(module, "PostgresGraphWriteQueue", _FakeQueue, raising=False)
    monkeypatch.setattr(module, "_fetch_entity_snapshot", fake_fetch_entity_snapshot)
    monkeypatch.setattr(module, "_fetch_queue_rows", fake_fetch_queue_rows)
    # The module imports PostgresGraphWriteQueue inside the function; patch that source too.
    import triple_hybrid_rag.graph.durable_queue as durable_queue

    monkeypatch.setattr(durable_queue, "PostgresGraphWriteQueue", _FakeQueue)

    result = await _serialized_update_workload(context)

    assert result.duplicate_effects == 0
    assert result.replay_duplicate_effects == 0
    assert result.expected_final_sequence == 0
    assert result.final_sequence == 3
    assert result.serialization_violations > 0
    assert context.operation_prefix + ":serialized:update:0003" in pool.replayed


@pytest.mark.asyncio
async def test_missing_restart_proof_is_unverified_recovery_not_success() -> None:
    context = _context()
    operation = _build_update_operation(context, 0)

    result = await _restart_workload(context, operation)

    assert result.verified is False
    assert result.failures == 0
    assert result.details["reason"] == "restart proof not configured"


def test_metrics_keep_existing_required_names_and_missing_restart_blocks_pass() -> None:
    metrics = {
        "serialization_violations": 0,
        "duplicate_effects": 0,
        "tenant_leaks": 0,
        "recovery_failures": 1,
        "provider_calls": 0,
        "p95_latency_ms": 12.0,
        "controlled_degradation_detected": True,
        "feature_exercised": True,
        "real_provider_validation": True,
        "validation_tier": "candidate_runtime_real_postgresql",
    }

    assert _metrics_pass(metrics) is False
    assert set(metrics) >= {
        "serialization_violations",
        "duplicate_effects",
        "tenant_leaks",
        "recovery_failures",
        "provider_calls",
        "p95_latency_ms",
    }


def test_provider_call_sentinel_counts_provider_factory_calls() -> None:
    import triple_hybrid_rag.providers as providers

    with ProviderCallSentinel() as sentinel:
        with pytest.raises(providers.ProviderConfigurationError):
            providers.create_provider(
                "embedding", provider_name="definitely-missing-provider", config=_config()
            )

    assert sentinel.calls == 1
