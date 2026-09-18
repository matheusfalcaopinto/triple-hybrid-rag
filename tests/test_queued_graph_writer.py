from __future__ import annotations

import asyncio
import sys
from datetime import datetime
from types import ModuleType, SimpleNamespace
from uuid import uuid4

import pytest
from fastapi import HTTPException

from triple_hybrid_rag.graph import queued_writer as module


@pytest.fixture(autouse=True)
def _restore_candidate_module():
    original = dict(vars(module))
    yield
    for name in set(vars(module)) - set(original):
        delattr(module, name)
    vars(module).update(original)


class RecordingQueue:
    def __init__(self):
        self.operations = []

    async def execute(
        self, operation, handler, *, owner_id="graph-write-queue", deadline_seconds=5.0
    ):
        self.operations.append(operation)
        from triple_hybrid_rag.graph.write_queue import (
            GraphWriteQueueEntry,
            GraphWriteResult,
            GraphWriteStatus,
        )

        entry = GraphWriteQueueEntry(
            operation=operation,
            status=GraphWriteStatus.COMPLETED,
            attempts=1,
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow(),
        )
        return GraphWriteResult(entry, True)


async def _allow(_pool, _config, _tenant_id):
    return None


def test_default_operation_ids_are_fresh_for_equal_update_payloads():
    first = module._new_operation(
        tenant_id="tenant-a",
        topic_id="canonical_graph:relations",
        entity_id="relation-1",
        operation_type="canonical_graph_writer.v1:update_relation",
        payload={"method": "update_relation", "value": "A"},
    )
    second = module._new_operation(
        tenant_id="tenant-a",
        topic_id="canonical_graph:relations",
        entity_id="relation-1",
        operation_type="canonical_graph_writer.v1:update_relation",
        payload={"method": "update_relation", "value": "A"},
    )
    assert first.operation_id != second.operation_id


def test_explicit_operation_id_is_preserved_for_idempotency():
    operation = module._new_operation(
        tenant_id="tenant-a",
        topic_id="canonical_graph:relations",
        entity_id="relation-1",
        operation_type="canonical_graph_writer.v1:update_relation",
        payload={"method": "update_relation", "value": "B"},
        metadata={"idempotency_key": "request-123"},
    )
    assert operation.operation_id == "request-123"


def test_outer_guard_runs_before_enqueue():
    calls = []

    async def guard(pool, config, tenant_id):
        calls.append((pool, config, tenant_id))

    queue = RecordingQueue()
    service = module.QueuedGraphFactPromotionService(
        pool="pool",
        queue=queue,
        config=SimpleNamespace(),
        execution_guard=guard,
    )

    asyncio.run(service.delete_promoted_fact("relation-1", tenant_id="tenant-a", reason="test"))

    assert calls == [("pool", service.config, "tenant-a")]
    assert queue.operations[0].operation_type == "fact_promotion.v1:delete_promoted_fact"


def test_queue_failure_is_not_reconstructed_as_success():
    from datetime import datetime

    from triple_hybrid_rag.graph.write_queue import (
        GraphWriteOperation,
        GraphWriteQueueEntry,
        GraphWriteResult,
        GraphWriteStatus,
    )

    op = GraphWriteOperation(
        tenant_id="tenant-a",
        topic_id="canonical_graph:entities",
        entity_id="entity-1",
        operation_type="canonical_graph_writer.v1:create_entity",
    )
    entry = GraphWriteQueueEntry(
        operation=op,
        status=GraphWriteStatus.FAILED,
        attempts=1,
        created_at=datetime.utcnow(),
        updated_at=datetime.utcnow(),
        error="sanitized failure",
    )
    result = GraphWriteResult(entry, None, accepted=False, reason="failed")

    try:
        module._completed_result(result, "create_entity")
    except RuntimeError as exc:
        assert "create_entity" in str(exc)
        assert "failed" in str(exc)
    else:  # pragma: no cover - assertion guard
        raise AssertionError("queue failure was accepted")


def test_entity_relation_and_promotion_result_roundtrip_preserves_models_and_keep_both():
    from datetime import datetime
    from uuid import uuid4

    from triple_hybrid_rag.contracts import ArtifactKind, EvidenceLink, SpanOffsets
    from triple_hybrid_rag.graph.fact_promotion import (
        CandidateFactRecord,
        CandidateFactStatus,
        CanonicalGraphFact,
        PromotionResult,
    )
    from triple_hybrid_rag.types import Entity, EntityType, Relation, RelationType

    entity = Entity(
        id=uuid4(),
        tenant_id="tenant-a",
        document_id=uuid4(),
        entity_type=EntityType.ORGANIZATION,
        name="Acme",
        canonical_name="acme",
        metadata={"m": "v"},
    )
    assert module._entity_from_json(module._entity_to_json(entity)).canonical_name == "acme"
    assert module._entity_from_json(None) is None

    relation = Relation(
        id=uuid4(),
        tenant_id="tenant-a",
        document_id=uuid4(),
        relation_type=RelationType.OWNED_BY,
        subject_entity_id=uuid4(),
        object_entity_id=uuid4(),
        metadata={"keep_both": True, "evidence_ids": ["ev-1"]},
    )
    restored_relation = module._relation_from_json(module._relation_to_json(relation))
    assert restored_relation.metadata["keep_both"] is True
    assert module._relation_from_json(None) is None

    evidence = EvidenceLink(
        evidence_id="ev-1",
        tenant_id="tenant-a",
        owner_type=ArtifactKind.RELATION,
        owner_id=str(relation.id),
        document_id=str(relation.document_id),
        chunk_id=str(uuid4()),
        span_offsets=SpanOffsets(char_start=0, char_end=4),
        weight=1.0,
        extractor_id="test",
        model_id="model",
        provider="provider",
        provider_version="v1",
        citation_label="[1]",
    )
    candidate = CandidateFactRecord(
        fact_id="fact-1",
        tenant_id="tenant-a",
        document_id=evidence.document_id,
        chunk_id=evidence.chunk_id,
        subject="Acme",
        predicate="OWNED_BY",
        object_value="Parent",
        confidence=0.9,
        evidence_links=[evidence],
        extractor_id="test",
        extractor_version="v1",
        model_id="model",
        provider="provider",
        provider_version="v1",
        status=CandidateFactStatus.PROMOTED,
        metadata={"keep_both": True},
        created_at=datetime.utcnow(),
    )
    canonical = CanonicalGraphFact(
        relation_id=str(relation.id),
        tenant_id="tenant-a",
        subject="Acme",
        predicate="OWNED_BY",
        object_value="Parent",
        confidence=0.9,
        evidence_links=[evidence],
        candidate_fact_ids=[candidate.fact_id],
        metadata={"keep_both": True},
    )
    restored = module._promotion_result_from_json(
        module._promotion_result_to_json(
            PromotionResult(candidate, canonical, CandidateFactStatus.PROMOTED, "promoted")
        )
    )
    assert restored.promoted is True
    assert restored.promoted_fact.metadata["keep_both"] is True
    assert restored.candidate.metadata["keep_both"] is True


def test_dispatch_rejects_tenant_mismatch_and_method_mismatch():
    op = module._new_operation(
        tenant_id="tenant-a",
        topic_id="canonical_graph:entities",
        entity_id="entity-1",
        operation_type="canonical_graph_writer.v1:create_entity",
        payload={"method": "delete_entity", "tenant_id": "tenant-b", "entity_id": "entity-1"},
    )
    try:
        asyncio.run(
            module.handle_graph_write(
                op, object(), config=SimpleNamespace(), execution_guard=_allow
            )
        )
    except ValueError as exc:
        assert "action mismatch" in str(exc)
    else:  # pragma: no cover - assertion guard
        raise AssertionError("method mismatch was accepted")


def test_fact_review_failed_queue_result_preserves_failure_reason():
    from datetime import datetime

    from triple_hybrid_rag.graph.write_queue import (
        GraphWriteQueueEntry,
        GraphWriteResult,
        GraphWriteStatus,
    )

    class FailedQueue:
        async def execute(
            self, operation, handler, *, owner_id="graph-write-queue", deadline_seconds=5.0
        ):
            entry = GraphWriteQueueEntry(
                operation=operation,
                status=GraphWriteStatus.FAILED,
                attempts=1,
                created_at=datetime.utcnow(),
                updated_at=datetime.utcnow(),
                error="safe failure",
            )
            return GraphWriteResult(entry, None, accepted=False, reason="failed")

    async def allow(_pool, _config, _tenant_id):
        return None

    try:
        asyncio.run(
            module.queued_fact_review_transition(
                queue=FailedQueue(),
                pool="pool",
                tenant_id="tenant-a",
                reviewed_by="reviewer",
                config=SimpleNamespace(),
                fact_id="fact-1",
                new_status="promoted",
                reason="test",
                execution_guard=allow,
            )
        )
    except RuntimeError as exc:
        assert "fact_review_transition" in str(exc)
        assert "failed" in str(exc)
    else:  # pragma: no cover - assertion guard
        raise AssertionError("failed queue result was hidden")


def test_guard_failure_blocks_enqueue_and_surfaces_unavailable_reason():
    async def deny(_pool, _config, _tenant_id):
        raise RuntimeError("graph write capability unavailable")

    queue = RecordingQueue()
    service = module.QueuedGraphFactPromotionService(
        pool="pool",
        queue=queue,
        config=SimpleNamespace(),
        execution_guard=deny,
    )

    with pytest.raises(RuntimeError, match="capability unavailable"):
        asyncio.run(service.delete_promoted_fact("relation-1", tenant_id="tenant-a", reason="test"))

    assert queue.operations == []


def test_dispatch_rejects_payload_tenant_mismatch_independently_of_action():
    op = module._new_operation(
        tenant_id="tenant-a",
        topic_id="canonical_graph:entities",
        entity_id="entity-1",
        operation_type="canonical_graph_writer.v1:delete_entity",
        payload={"method": "delete_entity", "tenant_id": "tenant-b", "entity_id": str(uuid4())},
    )

    with pytest.raises(ValueError, match="tenant mismatch"):
        asyncio.run(
            module.handle_graph_write(
                op, object(), config=SimpleNamespace(), execution_guard=_allow
            )
        )


def test_promotion_envelope_persists_policy_for_restart_replay():
    from triple_hybrid_rag.graph.fact_promotion import PromotionPolicy

    policy = PromotionPolicy(
        min_confidence=0.72,
        hitl_auto_routing_enabled=False,
        hitl_auto_approve_threshold=0.91,
        hitl_auto_reject_threshold=0.12,
        min_independent_evidence=3,
        high_impact_predicates=frozenset({"TREATS"}),
        conflict_sensitive_predicates=frozenset({"OWNS"}),
    )
    envelope = module._promotion_envelope(
        "delete_promoted_fact",
        {"relation_id": "rel-1", "tenant_id": "tenant-a", "reason": "test"},
        policy=policy,
        config=SimpleNamespace(),
    )

    restored = module._policy_from_envelope(envelope)

    assert restored.min_confidence == 0.72
    assert restored.hitl_auto_routing_enabled is False
    assert restored.hitl_auto_approve_threshold == 0.91
    assert restored.hitl_auto_reject_threshold == 0.12
    assert restored.min_independent_evidence == 3
    assert restored.high_impact_predicates == frozenset({"TREATS"})
    assert restored.conflict_sensitive_predicates == frozenset({"OWNS"})


def test_canonical_dispatch_replays_without_queue_closure_and_uses_supplied_connection():
    relation_id = uuid4()
    calls = []

    class FakeBoundPool:
        def __init__(self, connection):
            self.connection = connection

    class FakeWriter:
        def __init__(self, pool):
            self.pool = pool

        async def delete_relation(self, relation_id_arg, tenant_id_arg):
            calls.append((self.pool.connection, relation_id_arg, tenant_id_arg))
            return True

    module.ConnectionBoundPool = FakeBoundPool
    module.PostgresCanonicalGraphWriter = FakeWriter
    op = module._new_operation(
        tenant_id="tenant-a",
        topic_id="canonical_graph:relations",
        entity_id=str(relation_id),
        operation_type="canonical_graph_writer.v1:delete_relation",
        payload={
            "method": "delete_relation",
            "tenant_id": "tenant-a",
            "relation_id": str(relation_id),
        },
    )
    conn = object()

    assert (
        asyncio.run(
            module.handle_graph_write(op, conn, config=SimpleNamespace(), execution_guard=_allow)
        )
        is True
    )
    assert calls == [(conn, relation_id, "tenant-a")]


def test_fact_review_dispatcher_reenters_runtime_on_same_connection_without_closure(monkeypatch):
    captured = {}
    fake_module = ModuleType("dashboard.backend.fact_review_runtime")

    class FakeBoundPool:
        def __init__(self, connection):
            self.connection = connection

    class FactReviewRuntime:
        def __init__(self, *, pool, tenant_id, reviewed_by, config):
            self.pool = pool
            self.tenant_id = tenant_id
            self.reviewed_by = reviewed_by
            self.config = config
            captured["pool_connection"] = pool.connection
            captured["tenant_id"] = tenant_id
            captured["reviewed_by"] = reviewed_by
            captured["config_enabled"] = config.rag_hitl_review_routing_enabled

    async def review_candidate_fact_transition(
        fact_id,
        *,
        runtime,
        new_status,
        reason,
        expected_status=None,
        override_reason=None,
        supersedes_fact_id=None,
        _queued_apply=False,
    ):
        captured["fact_id"] = fact_id
        captured["new_status"] = new_status
        captured["reason"] = reason
        captured["expected_status"] = expected_status
        captured["override_reason"] = override_reason
        captured["supersedes_fact_id"] = supersedes_fact_id
        captured["queued_apply"] = _queued_apply
        return {"status": "ok", "tenant_id": runtime.tenant_id}

    fake_module.FactReviewRuntime = FactReviewRuntime
    fake_module.review_candidate_fact_transition = review_candidate_fact_transition
    monkeypatch.setitem(sys.modules, "dashboard.backend.fact_review_runtime", fake_module)
    module.ConnectionBoundPool = FakeBoundPool
    config = SimpleNamespace(
        rag_hitl_review_routing_enabled=False,
        rag_hitl_auto_approve_threshold=0.93,
        rag_hitl_auto_reject_threshold=0.11,
    )
    op = module._new_operation(
        tenant_id="tenant-a",
        topic_id="dashboard_fact_review",
        entity_id="fact-1",
        operation_type="fact_review_transition.v1:promoted",
        payload=module._review_envelope(
            "review_candidate_fact_transition",
            {
                "fact_id": "fact-1",
                "tenant_id": "tenant-a",
                "reviewed_by": "reviewer",
                "new_status": "promoted",
                "reason": "approve",
                "expected_status": "approved",
                "override_reason": None,
                "supersedes_fact_id": None,
            },
            config=config,
        ),
    )
    conn = object()

    response = asyncio.run(
        module.handle_graph_write(op, conn, config=config, execution_guard=_allow)
    )

    assert response == {"response": {"status": "ok", "tenant_id": "tenant-a"}}
    assert captured == {
        "pool_connection": conn,
        "tenant_id": "tenant-a",
        "reviewed_by": "reviewer",
        "config_enabled": False,
        "fact_id": "fact-1",
        "new_status": "promoted",
        "reason": "approve",
        "expected_status": "approved",
        "override_reason": None,
        "supersedes_fact_id": None,
        "queued_apply": True,
    }


def test_dispatch_guard_denial_prevents_handler_effects():
    relation_id = uuid4()
    calls = []

    class FakeBoundPool:
        def __init__(self, connection):
            self.connection = connection

    class FakeWriter:
        def __init__(self, pool):
            self.pool = pool

        async def delete_relation(self, relation_id_arg, tenant_id_arg):
            calls.append((relation_id_arg, tenant_id_arg))
            return True

    async def deny(_pool, _config, _tenant_id):
        raise RuntimeError("gate denied")

    module.ConnectionBoundPool = FakeBoundPool
    module.PostgresCanonicalGraphWriter = FakeWriter
    op = module._new_operation(
        tenant_id="tenant-a",
        topic_id="canonical_graph:relations",
        entity_id=str(relation_id),
        operation_type="canonical_graph_writer.v1:delete_relation",
        payload={
            "method": "delete_relation",
            "tenant_id": "tenant-a",
            "relation_id": str(relation_id),
        },
    )

    with pytest.raises(RuntimeError, match="gate denied"):
        asyncio.run(
            module.handle_graph_write(op, object(), config=SimpleNamespace(), execution_guard=deny)
        )

    assert calls == []


def test_dispatch_guard_receives_connection_bound_pool_current_config_and_operation_tenant():
    calls = []

    class FakeBoundPool:
        def __init__(self, connection):
            self.connection = connection

    class FakeWriter:
        def __init__(self, pool):
            self.pool = pool

        async def delete_entity(self, entity_id_arg, tenant_id_arg):
            raise AssertionError("handler should not run after denied guard")

    async def deny_unless_config_matches(pool, config, tenant_id):
        calls.append((pool.connection, config, tenant_id))
        if getattr(config, "allowed_tenant", None) != tenant_id:
            raise RuntimeError("tenant gate denied")

    module.ConnectionBoundPool = FakeBoundPool
    module.PostgresCanonicalGraphWriter = FakeWriter
    conn = object()
    config = SimpleNamespace(allowed_tenant="tenant-b")
    op = module._new_operation(
        tenant_id="tenant-a",
        topic_id="canonical_graph:entities",
        entity_id=str(uuid4()),
        operation_type="canonical_graph_writer.v1:delete_entity",
        payload={
            "method": "delete_entity",
            "tenant_id": "tenant-a",
            "entity_id": str(uuid4()),
        },
    )

    with pytest.raises(RuntimeError, match="tenant gate denied"):
        asyncio.run(
            module.handle_graph_write(
                op,
                conn,
                config=config,
                execution_guard=deny_unless_config_matches,
            )
        )

    assert calls == [(conn, config, "tenant-a")]


def test_promotion_dispatch_uses_stored_policy_despite_current_config_difference():
    from triple_hybrid_rag.graph.fact_promotion import PromotionPolicy

    captured = {}

    class FakeBoundPool:
        def __init__(self, connection):
            self.connection = connection

    class FakeStore:
        def __init__(self, pool, canonical_writer=None, transaction_bound=False):
            self.pool = pool
            self.canonical_writer = canonical_writer
            self.transaction_bound = transaction_bound

    class FakePromotionService:
        def __init__(self, *, store, policy, config=None, provenance_repository=None):
            captured["pool_connection"] = store.pool.connection
            captured["policy_min_confidence"] = policy.min_confidence
            captured["policy_auto_approve"] = policy.hitl_auto_approve_threshold
            captured["config"] = config

        async def delete_promoted_fact(self, relation_id, *, reason):
            captured["relation_id"] = relation_id
            captured["reason"] = reason
            return True

    async def allow(pool, config, tenant_id):
        captured["guard"] = (pool.connection, config, tenant_id)

    module.ConnectionBoundPool = FakeBoundPool
    module.AsyncPostgresGraphFactStore = FakeStore
    module.GraphFactPromotionService = FakePromotionService
    stored_policy = PromotionPolicy(min_confidence=0.77, hitl_auto_approve_threshold=0.96)
    current_config = SimpleNamespace(
        rag_hitl_review_routing_enabled=True,
        rag_hitl_auto_approve_threshold=0.51,
        rag_hitl_auto_reject_threshold=0.49,
    )
    conn = object()
    op = module._new_operation(
        tenant_id="tenant-a",
        topic_id="graph_fact_promotion",
        entity_id="rel-1",
        operation_type="fact_promotion.v1:delete_promoted_fact",
        payload=module._promotion_envelope(
            "delete_promoted_fact",
            {"relation_id": "rel-1", "tenant_id": "tenant-a", "reason": "cleanup"},
            policy=stored_policy,
            config=current_config,
        ),
    )

    assert (
        asyncio.run(
            module.handle_graph_write(op, conn, config=current_config, execution_guard=allow)
        )
        is True
    )
    assert captured["guard"] == (conn, current_config, "tenant-a")
    assert captured["policy_min_confidence"] == 0.77
    assert captured["policy_auto_approve"] == 0.96
    assert captured["config"] is None
    assert captured["relation_id"] == "rel-1"
    assert captured["reason"] == "cleanup"


def _candidate_record(module, *, tenant_id="tenant-a", keep_both=False):
    from triple_hybrid_rag.contracts import ArtifactKind, EvidenceLink, SpanOffsets
    from triple_hybrid_rag.graph.fact_promotion import CandidateFactRecord, CandidateFactStatus

    evidence = EvidenceLink(
        evidence_id="ev-cli",
        tenant_id=tenant_id,
        owner_type=ArtifactKind.RELATION,
        owner_id="fact-cli",
        document_id=str(uuid4()),
        chunk_id=str(uuid4()),
        span_offsets=SpanOffsets(char_start=0, char_end=4),
        weight=1.0,
        extractor_id="test",
        model_id="model",
        provider="provider",
        provider_version="v1",
        citation_label="[1]",
    )
    return CandidateFactRecord(
        fact_id="fact-cli",
        tenant_id=tenant_id,
        document_id=evidence.document_id,
        chunk_id=evidence.chunk_id,
        subject="Acme",
        predicate="OWNS",
        object_value="Widget",
        confidence=0.99,
        evidence_links=[evidence],
        extractor_id="test",
        extractor_version="v1",
        model_id="model",
        provider="provider",
        provider_version="v1",
        status=CandidateFactStatus.PENDING,
        metadata={"keep_both": keep_both},
        created_at=datetime.utcnow(),
    )


def _canonical_fact(module, candidate):
    from triple_hybrid_rag.graph.fact_promotion import CanonicalGraphFact

    return CanonicalGraphFact(
        relation_id="relation-cli",
        tenant_id=candidate.tenant_id,
        subject=candidate.subject,
        predicate=candidate.predicate,
        object_value=candidate.object_value,
        confidence=candidate.confidence,
        evidence_links=candidate.evidence_links,
        candidate_fact_ids=[candidate.fact_id],
        metadata={"keep_both": bool(candidate.metadata.get("keep_both"))},
    )


class InlineQueue:
    def __init__(self):
        self.operations = []
        self.connections = []
        self.conn = object()

    async def execute(
        self, operation, handler, *, owner_id="graph-write-queue", deadline_seconds=5.0
    ):
        self.operations.append(operation)
        self.connections.append(self.conn)
        from triple_hybrid_rag.graph.write_queue import (
            GraphWriteQueueEntry,
            GraphWriteResult,
            GraphWriteStatus,
        )

        result = await handler(operation, self.conn)
        entry = GraphWriteQueueEntry(
            operation=operation,
            status=GraphWriteStatus.COMPLETED,
            attempts=1,
            created_at=datetime.utcnow(),
            updated_at=datetime.utcnow(),
        )
        return GraphWriteResult(entry, result)


class FailingInlineQueue(InlineQueue):
    async def execute(
        self, operation, handler, *, owner_id="graph-write-queue", deadline_seconds=5.0
    ):
        self.operations.append(operation)
        from triple_hybrid_rag.graph.write_queue import (
            GraphWriteQueueEntry,
            GraphWriteResult,
            GraphWriteStatus,
        )

        try:
            await handler(operation, self.conn)
        except RuntimeError as exc:
            entry = GraphWriteQueueEntry(
                operation=operation,
                status=GraphWriteStatus.FAILED,
                attempts=1,
                created_at=datetime.utcnow(),
                updated_at=datetime.utcnow(),
                error=str(exc),
            )
            return GraphWriteResult(entry, None, accepted=False, reason="failed")
        raise AssertionError("handler unexpectedly completed")


def test_queued_fact_promote_command_enqueues_one_atomic_operation_and_rehydrates_pair():
    from triple_hybrid_rag.graph.fact_promotion import CandidateFactStatus, PromotionResult

    calls = []
    captured = {}

    class FakeBoundPool:
        def __init__(self, connection):
            self.connection = connection

    class FakeStore:
        def __init__(self, pool, canonical_writer=None, transaction_bound=False):
            captured["store"] = (pool.connection, transaction_bound)

        async def acquire_promotion_lock(self, signature):
            calls.append(("lock", signature))

    class FakePromotionService:
        def __init__(self, *, store, policy, config=None, provenance_repository=None):
            captured["policy"] = policy
            captured["config"] = config

        async def submit_candidate(self, candidate):
            calls.append(("submit", candidate.fact_id))
            captured["candidate_created_at"] = candidate.created_at
            captured["evidence_created_at"] = [link.created_at for link in candidate.evidence_links]
            return candidate

        async def route_candidate(self, candidate, *, actor="hitl-auto-router"):
            calls.append(("route", actor))
            return PromotionResult(candidate, None, CandidateFactStatus.APPROVED, "routed")

        async def promote_candidate_serialized(self, fact_id, *, manual_review_approved=False):
            calls.append(("promote", fact_id, manual_review_approved))
            candidate = _candidate_record(module, keep_both=True)
            candidate.status = CandidateFactStatus.PROMOTED
            return PromotionResult(
                candidate,
                _canonical_fact(module, candidate),
                CandidateFactStatus.PROMOTED,
                "promoted",
            )

    guard_calls = []

    async def allow(pool, config, tenant_id):
        guard_calls.append((pool, config, tenant_id))

    module.ConnectionBoundPool = FakeBoundPool
    module.AsyncPostgresGraphFactStore = FakeStore
    module.GraphFactPromotionService = FakePromotionService
    module.PostgresCanonicalGraphWriter = lambda pool: object()
    queue = InlineQueue()
    config = SimpleNamespace(
        rag_hitl_review_routing_enabled=True,
        rag_hitl_auto_approve_threshold=0.91,
        rag_hitl_auto_reject_threshold=0.13,
    )
    candidate = _candidate_record(module, keep_both=True)

    routed, promoted = asyncio.run(
        module.queued_fact_promote_command(
            queue=queue,
            pool="pool",
            config=config,
            candidate=candidate,
            manual_review_approved=True,
            actor="graph-cli",
            operation_id="cli-op-1",
            created_at_from_queue=True,
            execution_guard=allow,
        )
    )

    assert len(queue.operations) == 1
    assert queue.operations[0].operation_id == "cli-op-1"
    assert queue.operations[0].operation_type == "graph_fact_promote_command.v1:promote_candidate"
    assert queue.operations[0].payload["command_version"] == "graph_fact_promote_command.v1"
    assert queue.operations[0].payload["flags"] == {
        "manual_review_approved": True,
        "actor": "graph-cli",
    }
    assert guard_calls[0] == ("pool", config, "tenant-a")
    assert guard_calls[1][0].connection is queue.conn
    assert guard_calls[1][1:] == (config, "tenant-a")
    assert calls[0:2] == [("submit", "fact-cli"), ("route", "graph-cli")]
    assert calls[2][0] == "lock"
    assert calls[3] == ("promote", "fact-cli", True)
    assert routed.reason == "routed"
    assert promoted.promoted is True
    assert promoted.candidate.metadata["keep_both"] is True
    assert promoted.promoted_fact.metadata["keep_both"] is True
    assert captured["config"] is None

    assert captured["candidate_created_at"] == queue.operations[0].created_at
    assert all(
        stamp.replace(tzinfo=None) == queue.operations[0].created_at.replace(tzinfo=None)
        for stamp in captured["evidence_created_at"]
    )


def test_queued_fact_promote_command_failure_is_one_failed_queue_result():
    from triple_hybrid_rag.graph.fact_promotion import CandidateFactStatus, PromotionResult

    calls = []

    class FakeBoundPool:
        def __init__(self, connection):
            self.connection = connection

    class FakeStore:
        def __init__(self, pool, canonical_writer=None, transaction_bound=False):
            pass

        async def acquire_promotion_lock(self, signature):
            calls.append(("lock", signature))

    class FakePromotionService:
        def __init__(self, *, store, policy, config=None, provenance_repository=None):
            pass

        async def submit_candidate(self, candidate):
            calls.append(("submit", candidate.fact_id))
            return candidate

        async def route_candidate(self, candidate, *, actor="hitl-auto-router"):
            calls.append(("route", actor))
            raise RuntimeError("route failed")

        async def promote_candidate_serialized(self, fact_id, *, manual_review_approved=False):
            calls.append(("promote", fact_id, manual_review_approved))
            return PromotionResult(None, None, CandidateFactStatus.PROMOTED, "unexpected")

    module.ConnectionBoundPool = FakeBoundPool
    module.AsyncPostgresGraphFactStore = FakeStore
    module.GraphFactPromotionService = FakePromotionService
    module.PostgresCanonicalGraphWriter = lambda pool: object()
    queue = FailingInlineQueue()
    config = SimpleNamespace(
        rag_hitl_review_routing_enabled=True,
        rag_hitl_auto_approve_threshold=0.91,
        rag_hitl_auto_reject_threshold=0.13,
    )

    with pytest.raises(RuntimeError, match="graph_fact_promote_payload"):
        asyncio.run(
            module.queued_fact_promote_command(
                queue=queue,
                pool="pool",
                config=config,
                candidate=_candidate_record(module),
                manual_review_approved=False,
                execution_guard=_allow,
            )
        )

    assert len(queue.operations) == 1
    assert calls == [("submit", "fact-cli"), ("route", "graph-cli")]


def test_fact_promote_dispatch_replay_requires_current_guard_and_uses_stored_policy():
    from triple_hybrid_rag.graph.fact_promotion import (
        CandidateFactStatus,
        PromotionPolicy,
        PromotionResult,
    )

    captured = {"calls": []}

    class FakeBoundPool:
        def __init__(self, connection):
            self.connection = connection

    class FakeStore:
        def __init__(self, pool, canonical_writer=None, transaction_bound=False):
            self.pool = pool
            captured["transaction_bound"] = transaction_bound

        async def acquire_promotion_lock(self, signature):
            captured["calls"].append(("lock", signature))

    class FakePromotionService:
        def __init__(self, *, store, policy, config=None, provenance_repository=None):
            captured["policy_min_confidence"] = policy.min_confidence
            captured["policy_auto_approve"] = policy.hitl_auto_approve_threshold
            captured["config"] = config

        async def submit_candidate(self, candidate):
            captured["calls"].append(("submit", candidate.fact_id))
            return candidate

        async def route_candidate(self, candidate, *, actor="hitl-auto-router"):
            captured["calls"].append(("route", actor))
            return PromotionResult(
                candidate, None, CandidateFactStatus.APPROVED, "stored-policy-route"
            )

        async def promote_candidate_serialized(self, fact_id, *, manual_review_approved=False):
            captured["calls"].append(("promote", fact_id, manual_review_approved))
            candidate = _candidate_record(module)
            candidate.status = CandidateFactStatus.PROMOTED
            return PromotionResult(
                candidate,
                _canonical_fact(module, candidate),
                CandidateFactStatus.PROMOTED,
                "stored-policy-promoted",
            )

    async def allow(pool, config, tenant_id):
        captured["guard"] = (pool.connection, config, tenant_id)

    module.ConnectionBoundPool = FakeBoundPool
    module.AsyncPostgresGraphFactStore = FakeStore
    module.GraphFactPromotionService = FakePromotionService
    module.PostgresCanonicalGraphWriter = lambda pool: object()
    stored_policy = PromotionPolicy(min_confidence=0.78, hitl_auto_approve_threshold=0.97)
    current_config = SimpleNamespace(
        rag_hitl_review_routing_enabled=True,
        rag_hitl_auto_approve_threshold=0.52,
        rag_hitl_auto_reject_threshold=0.48,
    )
    conn = object()
    candidate = _candidate_record(module)
    op = module._new_operation(
        tenant_id="tenant-a",
        topic_id="graph_fact_promote_payload",
        entity_id=candidate.fact_id,
        operation_type="graph_fact_promote_command.v1:promote_candidate",
        payload=module._fact_promote_command_envelope(
            "promote_candidate",
            {
                "candidate": module._candidate_to_json(candidate),
                "tenant_id": "tenant-a",
                "manual_review_approved": True,
                "actor": "graph-cli",
            },
            policy=stored_policy,
            config=current_config,
        ),
    )

    result = asyncio.run(
        module.handle_graph_write(op, conn, config=current_config, execution_guard=allow)
    )
    routed, promoted = module._promotion_result_pair_from_json(result)

    assert captured["guard"] == (conn, current_config, "tenant-a")
    assert captured["transaction_bound"] is True
    assert captured["policy_min_confidence"] == 0.78
    assert captured["policy_auto_approve"] == 0.97
    assert captured["config"] is None
    assert captured["calls"][0:2] == [("submit", "fact-cli"), ("route", "graph-cli")]
    assert captured["calls"][2][0] == "lock"
    assert captured["calls"][3] == ("promote", "fact-cli", True)
    assert routed.reason == "stored-policy-route"
    assert promoted.reason == "stored-policy-promoted"


def test_create_canonical_graph_writer_factory_selects_direct_or_durable_wrapper():
    direct_config = SimpleNamespace(rag_graph_write_queue_enabled=False)
    queued_config = SimpleNamespace(rag_graph_write_queue_enabled=True)
    queue = RecordingQueue()

    direct = module.create_canonical_graph_writer("pool", direct_config)
    queued = module.create_canonical_graph_writer("pool", queued_config, queue=queue)

    assert direct.__class__.__name__ == "PostgresCanonicalGraphWriter"
    assert isinstance(queued, module.DurableQueuedCanonicalGraphWriter)
    assert queued.queue is queue
    assert queued.config is queued_config


def test_shared_candidate_request_id_is_action_qualified_for_distinct_stages():
    from triple_hybrid_rag.graph.fact_promotion import CandidateFactStatus, PromotionResult
    from triple_hybrid_rag.graph.write_queue import (
        GraphWriteQueueEntry,
        GraphWriteResult,
        GraphWriteStatus,
    )

    class StageQueue:
        def __init__(self):
            self.operations = []

        async def execute(
            self, operation, handler, *, owner_id="graph-write-queue", deadline_seconds=5.0
        ):
            self.operations.append(operation)
            entry = GraphWriteQueueEntry(
                operation=operation,
                status=GraphWriteStatus.COMPLETED,
                attempts=1,
                created_at=datetime.utcnow(),
                updated_at=datetime.utcnow(),
            )
            if operation.payload["action"] == "submit_candidate":
                result = operation.payload["candidate"]
            else:
                candidate = module._candidate_from_json_required(operation.payload["candidate"])
                result = module._promotion_result_to_json(
                    PromotionResult(candidate, None, CandidateFactStatus.APPROVED, "routed")
                )
            return GraphWriteResult(entry, result)

    queue = StageQueue()
    service = module.QueuedGraphFactPromotionService(
        pool="pool",
        queue=queue,
        config=SimpleNamespace(),
        execution_guard=_allow,
    )
    candidate = _candidate_record(module)
    candidate.metadata["request_id"] = "shared-request"

    asyncio.run(service.submit_candidate(candidate))
    asyncio.run(service.route_candidate(candidate))

    assert [op.operation_id for op in queue.operations] == [
        "shared-request:submit_candidate",
        "shared-request:route_candidate",
    ]


def test_durable_graph_writer_rejects_custom_callbacks_but_direct_factory_preserves_compat():
    queued_config = SimpleNamespace(rag_graph_write_queue_enabled=True)
    direct_config = SimpleNamespace(rag_graph_write_queue_enabled=False)
    queue = RecordingQueue()
    custom_event_store = object()

    with pytest.raises(ValueError, match="custom components are not replayable"):
        module.create_canonical_graph_writer(
            "pool",
            queued_config,
            queue=queue,
            event_store=custom_event_store,
        )

    direct = module.create_canonical_graph_writer(
        "pool",
        direct_config,
        queue=queue,
        event_store=custom_event_store,
    )
    assert direct.event_store is custom_event_store


def test_durable_fact_promotion_public_wrapper_rejects_custom_side_effect_injection():
    with pytest.raises(ValueError, match="custom provenance repositories"):
        module.QueuedGraphFactPromotionService(
            pool="pool",
            queue=RecordingQueue(),
            config=SimpleNamespace(),
            provenance_repository=object(),
        )
    with pytest.raises(ValueError, match="custom canonical writer factories"):
        module.QueuedGraphFactPromotionService(
            pool="pool",
            queue=RecordingQueue(),
            config=SimpleNamespace(),
            direct_canonical_writer_factory=lambda pool: object(),
        )


def test_dispatch_rejects_payload_scope_id_mismatch_before_effects():
    calls = []

    class FakeBoundPool:
        def __init__(self, connection):
            self.connection = connection

    class FakeWriter:
        async def delete_entity(self, entity_id, tenant_id):
            calls.append((entity_id, tenant_id))
            return True

    module.ConnectionBoundPool = FakeBoundPool
    module.PostgresCanonicalGraphWriter = lambda pool: FakeWriter()
    op = module._new_operation(
        tenant_id="tenant-a",
        topic_id="canonical_graph:entities",
        entity_id=str(uuid4()),
        operation_type="canonical_graph_writer.v1:delete_entity",
        payload={
            "method": "delete_entity",
            "tenant_id": "tenant-a",
            "entity_id": str(uuid4()),
        },
    )

    with pytest.raises(ValueError, match="scope id mismatch"):
        asyncio.run(
            module.handle_graph_write(
                op, object(), config=SimpleNamespace(), execution_guard=_allow
            )
        )
    assert calls == []


def test_fact_review_replay_uses_persisted_config_but_guard_uses_current_config(monkeypatch):
    captured = {}
    fake_module = ModuleType("dashboard.backend.fact_review_runtime")

    class FakeBoundPool:
        def __init__(self, connection):
            self.connection = connection

    class FactReviewRuntime:
        def __init__(self, *, pool, tenant_id, reviewed_by, config):
            captured["runtime_config_enabled"] = config.rag_hitl_review_routing_enabled
            self.pool = pool
            self.tenant_id = tenant_id
            self.reviewed_by = reviewed_by
            self.config = config

    async def review_candidate_fact_transition(
        fact_id,
        *,
        runtime,
        new_status,
        reason,
        expected_status=None,
        override_reason=None,
        supersedes_fact_id=None,
        _queued_apply=False,
    ):
        captured["queued_apply"] = _queued_apply
        return {"ok": True, "config_enabled": runtime.config.rag_hitl_review_routing_enabled}

    async def guard(pool, config, tenant_id):
        captured["guard_config_enabled"] = config.rag_hitl_review_routing_enabled
        captured["guard_tenant"] = tenant_id

    fake_module.FactReviewRuntime = FactReviewRuntime
    fake_module.review_candidate_fact_transition = review_candidate_fact_transition
    monkeypatch.setitem(sys.modules, "dashboard.backend.fact_review_runtime", fake_module)
    module.ConnectionBoundPool = FakeBoundPool
    persisted_config = SimpleNamespace(
        rag_hitl_review_routing_enabled=False,
        rag_hitl_auto_approve_threshold=0.93,
        rag_hitl_auto_reject_threshold=0.11,
    )
    current_config = SimpleNamespace(
        rag_hitl_review_routing_enabled=True,
        rag_hitl_auto_approve_threshold=0.51,
        rag_hitl_auto_reject_threshold=0.49,
    )
    op = module._new_operation(
        tenant_id="tenant-a",
        topic_id="dashboard_fact_review",
        entity_id="fact-1",
        operation_type="fact_review_transition.v1:promoted",
        payload=module._review_envelope(
            "review_candidate_fact_transition",
            {
                "fact_id": "fact-1",
                "tenant_id": "tenant-a",
                "reviewed_by": "reviewer",
                "new_status": "promoted",
                "reason": "approve",
            },
            config=persisted_config,
        ),
    )

    response = asyncio.run(
        module.handle_graph_write(op, object(), config=current_config, execution_guard=guard)
    )

    assert response == {"response": {"ok": True, "config_enabled": False}}
    assert captured == {
        "guard_config_enabled": True,
        "guard_tenant": "tenant-a",
        "runtime_config_enabled": False,
        "queued_apply": True,
    }


def test_fact_review_dispatcher_rethrows_5xx_http_errors_for_queue_failure(monkeypatch):
    fake_module = ModuleType("dashboard.backend.fact_review_runtime")

    class FakeBoundPool:
        def __init__(self, connection):
            self.connection = connection

    class FactReviewRuntime:
        def __init__(self, *, pool, tenant_id, reviewed_by, config):
            self.pool = pool
            self.tenant_id = tenant_id
            self.reviewed_by = reviewed_by
            self.config = config

    async def review_candidate_fact_transition(*args, **kwargs):
        raise HTTPException(status_code=503, detail="database unavailable")

    fake_module.FactReviewRuntime = FactReviewRuntime
    fake_module.review_candidate_fact_transition = review_candidate_fact_transition
    monkeypatch.setitem(sys.modules, "dashboard.backend.fact_review_runtime", fake_module)
    module.ConnectionBoundPool = FakeBoundPool
    config = SimpleNamespace(
        rag_hitl_review_routing_enabled=True,
        rag_hitl_auto_approve_threshold=0.9,
        rag_hitl_auto_reject_threshold=0.1,
    )
    op = module._new_operation(
        tenant_id="tenant-a",
        topic_id="dashboard_fact_review",
        entity_id="fact-1",
        operation_type="fact_review_transition.v1:promoted",
        payload=module._review_envelope(
            "review_candidate_fact_transition",
            {
                "fact_id": "fact-1",
                "tenant_id": "tenant-a",
                "reviewed_by": "reviewer",
                "new_status": "promoted",
                "reason": "approve",
            },
            config=config,
        ),
    )

    with pytest.raises(HTTPException) as exc_info:
        asyncio.run(module.handle_graph_write(op, object(), config=config, execution_guard=_allow))
    assert exc_info.value.status_code == 503
