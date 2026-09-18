"""Recoverable canonical graph commands with atomic PostgreSQL effects and results."""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import asdict
from datetime import datetime
from enum import Enum
from typing import Any, Literal, Protocol, cast
from uuid import UUID, uuid4

from fastapi import HTTPException

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.contracts import EvidenceLink
from triple_hybrid_rag.graph.durable_queue import PostgresGraphWriteQueue
from triple_hybrid_rag.graph.fact_promotion import (
    CandidateFactRecord,
    CandidateFactStatus,
    CanonicalGraphFact,
    GraphFactPromotionService,
    PromotionPolicy,
    PromotionResult,
    promotion_policy_from_config,
)
from triple_hybrid_rag.graph.fact_promotion_db import AsyncPostgresGraphFactStore
from triple_hybrid_rag.graph.puppygraph import PostgresCanonicalGraphWriter
from triple_hybrid_rag.graph.write_queue import GraphWriteOperation, GraphWriteResult
from triple_hybrid_rag.tenant import ConnectionBoundPool
from triple_hybrid_rag.types import Entity, EntityType, Relation, RelationType

QueueHandler = Callable[[GraphWriteOperation, Any], Awaitable[object] | object]


class DurableGraphWriteQueue(Protocol):
    """Queue API supplied by the durable core implementation."""

    async def execute(
        self,
        operation: GraphWriteOperation,
        handler: QueueHandler,
        *,
        owner_id: str = "graph-write-queue",
        deadline_seconds: float = 5.0,
    ) -> GraphWriteResult: ...


ExecutionGuard = Callable[[Any, RAGConfig, str], Awaitable[None]]


async def _default_ensure_graph_write_allowed(pool: Any, config: RAGConfig, tenant_id: str) -> None:
    """Invoke the root-owned tenant/capability gate immediately before enqueue."""

    from triple_hybrid_rag.graph.write_runtime import ensure_graph_write_allowed

    await ensure_graph_write_allowed(pool, config, tenant_id)


CANONICAL_WRITER_COMMAND = "canonical_graph_writer.v1"
FACT_PROMOTION_COMMAND = "fact_promotion.v1"
FACT_PROMOTE_CLI_COMMAND = "graph_fact_promote_command.v1"
FACT_REVIEW_COMMAND = "fact_review_transition.v1"
DefaultDurableGraphWriteQueue = PostgresGraphWriteQueue

_ENTITY_METHODS = {"create_entity", "update_entity", "delete_entity"}
_RELATION_METHODS = {"create_relation", "update_relation", "delete_relation"}
_FACT_PROMOTION_ACTIONS = {
    "submit_candidate",
    "route_candidate",
    "decide_review",
    "promote_candidate",
    "invalidate_promoted_fact",
    "delete_promoted_fact",
}
_FACT_REVIEW_STATUSES = {"approved", "rejected", "promoted", "superseded"}
_FACT_PROMOTE_CLI_ACTION = "promote_candidate"


def create_canonical_graph_writer(
    pool: Any,
    config: RAGConfig,
    *,
    queue: DurableGraphWriteQueue | None = None,
    enabled: bool | None = None,
    event_store: Any | None = None,
    cascade_service: Any | None = None,
    cascade_repository: Any | None = None,
    investigation_queue: Any | None = None,
    execution_guard: ExecutionGuard = _default_ensure_graph_write_allowed,
) -> PostgresCanonicalGraphWriter | DurableQueuedCanonicalGraphWriter:
    """Create the canonical graph writer selected by the tenant-effective queue flag."""

    queue_enabled = bool(
        getattr(config, "rag_graph_write_queue_enabled", False) if enabled is None else enabled
    )
    if not queue_enabled:
        return PostgresCanonicalGraphWriter(
            pool,
            event_store=event_store,
            cascade_service=cascade_service,
            cascade_repository=cascade_repository,
            investigation_queue=investigation_queue,
        )
    _reject_durable_custom_graph_components(
        event_store=event_store,
        cascade_service=cascade_service,
        cascade_repository=cascade_repository,
        investigation_queue=investigation_queue,
    )
    return DurableQueuedCanonicalGraphWriter(
        pool,
        queue or DefaultDurableGraphWriteQueue(pool, enabled=True),
        config=config,
        enabled=True,
        event_store=event_store,
        cascade_service=cascade_service,
        cascade_repository=cascade_repository,
        investigation_queue=investigation_queue,
        execution_guard=execution_guard,
    )


def fresh_graph_write_operation_id() -> str:
    """Return a new request id so content-equivalent updates are not stale-replayed."""

    return str(uuid4())


def explicit_operation_id(metadata: Mapping[str, object] | None) -> str | None:
    """Extract a caller-provided idempotency key from public metadata fields."""

    if not metadata:
        return None
    for key in ("graph_write_operation_id", "operation_id", "idempotency_key", "request_id"):
        value = metadata.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip()
    return None


def action_qualified_operation_id(metadata: Mapping[str, object] | None, action: str) -> str | None:
    """Return a stage-specific id from a shared caller idempotency key."""

    operation_id = explicit_operation_id(metadata)
    if operation_id is None:
        return None
    return f"{operation_id}:{action}"


def _reject_durable_custom_graph_components(**components: Any | None) -> None:
    """Reject non-recoverable custom graph side-effect adapters for durable replay."""

    unsupported = sorted(name for name, component in components.items() if component is not None)
    if unsupported:
        raise ValueError(
            "durable graph write queue supports only default recoverable graph components; "
            f"custom components are not replayable: {', '.join(unsupported)}"
        )


def _new_operation(
    *,
    tenant_id: str,
    topic_id: str,
    entity_id: str,
    operation_type: str,
    payload: Mapping[str, object],
    metadata: Mapping[str, object] | None = None,
    operation_id: str | None = None,
) -> GraphWriteOperation:
    metadata_dict = dict(metadata or {})
    return GraphWriteOperation(
        tenant_id=tenant_id,
        topic_id=topic_id,
        entity_id=entity_id,
        operation_type=operation_type,
        payload=dict(payload),
        metadata=metadata_dict,
        operation_id=operation_id
        or explicit_operation_id(metadata_dict)
        or fresh_graph_write_operation_id(),
    )


class DurableQueuedCanonicalGraphWriter:
    """Queue-backed ``CanonicalGraphWriter`` preserving existing return models.

    When enabled, each public CRUD method submits a versioned data envelope to the
    durable queue and the built-in dispatcher applies it with a connection-bound
    ``PostgresCanonicalGraphWriter``. Promotion service code must use the full
    promotion-command wrapper instead of this writer to avoid nested queueing.
    """

    def __init__(
        self,
        pool: Any,
        queue: DurableGraphWriteQueue,
        *,
        config: RAGConfig,
        enabled: bool = True,
        owner_id: str = "canonical-graph-writer",
        deadline_seconds: float = 5.0,
        event_store: Any | None = None,
        cascade_service: Any | None = None,
        cascade_repository: Any | None = None,
        investigation_queue: Any | None = None,
        execution_guard: ExecutionGuard = _default_ensure_graph_write_allowed,
    ) -> None:
        if enabled:
            _reject_durable_custom_graph_components(
                event_store=event_store,
                cascade_service=cascade_service,
                cascade_repository=cascade_repository,
                investigation_queue=investigation_queue,
            )
        self.pool = pool
        self.queue = queue
        self.config = config
        self.enabled = enabled
        self.owner_id = owner_id
        self.deadline_seconds = deadline_seconds
        self.execution_guard = execution_guard
        self._event_store = event_store
        self._cascade_service = cascade_service
        self._cascade_repository = cascade_repository
        self._investigation_queue = investigation_queue
        self._direct_writer = PostgresCanonicalGraphWriter(
            pool,
            event_store=event_store,
            cascade_service=cascade_service,
            cascade_repository=cascade_repository,
            investigation_queue=investigation_queue,
        )

    def bind_pool(self, pool: Any) -> DurableQueuedCanonicalGraphWriter:
        """Return a writer bound to a transaction or connection-backed pool."""

        return type(self)(
            pool,
            self.queue,
            config=self.config,
            enabled=self.enabled,
            owner_id=self.owner_id,
            deadline_seconds=self.deadline_seconds,
            event_store=self._event_store,
            cascade_service=self._cascade_service,
            cascade_repository=self._cascade_repository,
            investigation_queue=self._investigation_queue,
            execution_guard=self.execution_guard,
        )

    def bind_connection(self, connection: Any) -> DurableQueuedCanonicalGraphWriter:
        """Return a writer that will use the supplied already-bound connection."""

        return self.bind_pool(ConnectionBoundPool(connection))

    def without_queue(self, pool: Any | None = None) -> PostgresCanonicalGraphWriter:
        """Return the direct writer for nested effects inside an outer queued command."""

        return PostgresCanonicalGraphWriter(
            pool if pool is not None else self.pool,
            event_store=self._event_store,
            cascade_service=self._cascade_service,
            cascade_repository=self._cascade_repository,
            investigation_queue=self._investigation_queue,
        )

    async def create_entity(self, entity: Entity) -> Entity | None:
        if not await self._should_queue(entity.tenant_id):
            return await self._direct_writer.create_entity(entity)
        result = await self._execute(
            _new_operation(
                tenant_id=entity.tenant_id,
                topic_id="canonical_graph:entities",
                entity_id=str(entity.id),
                operation_type=f"{CANONICAL_WRITER_COMMAND}:create_entity",
                payload=_envelope(
                    "create_entity", {"entity": _entity_to_json(entity)}, config=self.config
                ),
                metadata=entity.metadata,
            )
        )
        return _entity_from_json(
            cast(dict[str, Any] | None, _completed_result(result, "create_entity"))
        )

    async def update_entity(
        self, entity_id: UUID, tenant_id: str, updates: Mapping[str, Any]
    ) -> Entity | None:
        if not await self._should_queue(tenant_id):
            return await self._direct_writer.update_entity(entity_id, tenant_id, updates)
        result = await self._execute(
            _new_operation(
                tenant_id=tenant_id,
                topic_id="canonical_graph:entities",
                entity_id=str(entity_id),
                operation_type=f"{CANONICAL_WRITER_COMMAND}:update_entity",
                payload=_envelope(
                    "update_entity",
                    {
                        "entity_id": str(entity_id),
                        "tenant_id": tenant_id,
                        "updates": _jsonable(dict(updates)),
                    },
                    config=self.config,
                ),
                metadata=dict(updates.get("metadata") or {})
                if isinstance(updates, Mapping)
                else {},
            )
        )
        return _entity_from_json(
            cast(dict[str, Any] | None, _completed_result(result, "update_entity"))
        )

    async def delete_entity(self, entity_id: UUID, tenant_id: str) -> bool:
        if not await self._should_queue(tenant_id):
            return await self._direct_writer.delete_entity(entity_id, tenant_id)
        result = await self._execute(
            _new_operation(
                tenant_id=tenant_id,
                topic_id="canonical_graph:entities",
                entity_id=str(entity_id),
                operation_type=f"{CANONICAL_WRITER_COMMAND}:delete_entity",
                payload=_envelope(
                    "delete_entity",
                    {"entity_id": str(entity_id), "tenant_id": tenant_id},
                    config=self.config,
                ),
            )
        )
        return bool(_completed_result(result, "delete_entity"))

    async def create_relation(self, relation: Relation) -> Relation | None:
        if not await self._should_queue(relation.tenant_id):
            return await self._direct_writer.create_relation(relation)
        result = await self._execute(
            _new_operation(
                tenant_id=relation.tenant_id,
                topic_id="canonical_graph:relations",
                entity_id=str(relation.id),
                operation_type=f"{CANONICAL_WRITER_COMMAND}:create_relation",
                payload=_envelope(
                    "create_relation",
                    {"relation": _relation_to_json(relation)},
                    config=self.config,
                ),
                metadata=relation.metadata,
            )
        )
        return _relation_from_json(
            cast(dict[str, Any] | None, _completed_result(result, "create_relation"))
        )

    async def update_relation(
        self, relation_id: UUID, tenant_id: str, updates: Mapping[str, Any]
    ) -> Relation | None:
        if not await self._should_queue(tenant_id):
            return await self._direct_writer.update_relation(relation_id, tenant_id, updates)
        result = await self._execute(
            _new_operation(
                tenant_id=tenant_id,
                topic_id="canonical_graph:relations",
                entity_id=str(relation_id),
                operation_type=f"{CANONICAL_WRITER_COMMAND}:update_relation",
                payload=_envelope(
                    "update_relation",
                    {
                        "relation_id": str(relation_id),
                        "tenant_id": tenant_id,
                        "updates": _jsonable(dict(updates)),
                    },
                    config=self.config,
                ),
                metadata=dict(updates.get("metadata") or {})
                if isinstance(updates, Mapping)
                else {},
            )
        )
        return _relation_from_json(
            cast(dict[str, Any] | None, _completed_result(result, "update_relation"))
        )

    async def delete_relation(self, relation_id: UUID, tenant_id: str) -> bool:
        if not await self._should_queue(tenant_id):
            return await self._direct_writer.delete_relation(relation_id, tenant_id)
        result = await self._execute(
            _new_operation(
                tenant_id=tenant_id,
                topic_id="canonical_graph:relations",
                entity_id=str(relation_id),
                operation_type=f"{CANONICAL_WRITER_COMMAND}:delete_relation",
                payload=_envelope(
                    "delete_relation",
                    {"relation_id": str(relation_id), "tenant_id": tenant_id},
                    config=self.config,
                ),
            )
        )
        return bool(_completed_result(result, "delete_relation"))

    async def _should_queue(self, tenant_id: str) -> bool:
        if not self.enabled:
            return False
        await self.execution_guard(self.pool, self.config, tenant_id)
        return True

    async def _execute(self, operation: GraphWriteOperation) -> GraphWriteResult:
        return await self.queue.execute(
            operation,
            self.handle_graph_write,
            owner_id=self.owner_id,
            deadline_seconds=self.deadline_seconds,
        )

    async def handle_graph_write(
        self, operation: GraphWriteOperation, conn: Any
    ) -> dict[str, Any] | bool | None:
        return await handle_graph_write(
            operation,
            conn,
            config=self.config,
            execution_guard=self.execution_guard,
            canonical_writer_factory=lambda bound_pool: self.without_queue(bound_pool),
        )


class QueuedGraphFactPromotionService:
    """Queue full fact-promotion commands at the outer transaction boundary."""

    def __init__(
        self,
        pool: Any,
        queue: DurableGraphWriteQueue,
        *,
        config: RAGConfig,
        policy: PromotionPolicy | None = None,
        provenance_repository: Any | None = None,
        enabled: bool = True,
        owner_id: str = "graph-fact-promotion",
        deadline_seconds: float = 5.0,
        execution_guard: ExecutionGuard = _default_ensure_graph_write_allowed,
        direct_canonical_writer_factory: Callable[[Any], Any] | None = None,
    ) -> None:
        self.pool = pool
        self.queue = queue
        self.config = config
        self.policy = policy
        self.provenance_repository = provenance_repository
        self.enabled = enabled
        self.owner_id = owner_id
        self.deadline_seconds = deadline_seconds
        self.execution_guard = execution_guard
        if enabled and provenance_repository is not None:
            raise ValueError(
                "durable fact promotion queue cannot persist custom provenance repositories"
            )
        if enabled and direct_canonical_writer_factory is not None:
            raise ValueError(
                "durable fact promotion queue cannot persist custom canonical writer factories"
            )
        self.direct_canonical_writer_factory = direct_canonical_writer_factory

    async def submit_candidate(self, candidate: CandidateFactRecord) -> CandidateFactRecord:
        if not await self._should_queue(candidate.tenant_id):
            return await GraphFactPromotionService(
                store=AsyncPostgresGraphFactStore(self.pool),
                policy=self.policy,
                config=self.config,
                provenance_repository=self.provenance_repository,
            ).submit_candidate(candidate)
        result = await self._execute_candidate_action(
            candidate.tenant_id,
            candidate.fact_id,
            "submit_candidate",
            {"candidate": _candidate_to_json(candidate)},
            scope_entity_id=candidate.fact_id,
            operation_id=action_qualified_operation_id(candidate.metadata, "submit_candidate"),
        )
        return cast(
            CandidateFactRecord, _candidate_from_json(_completed_result(result, "submit_candidate"))
        )

    async def route_candidate(
        self, candidate: CandidateFactRecord, *, actor: str = "hitl-auto-router"
    ) -> PromotionResult:
        if not await self._should_queue(candidate.tenant_id):
            return await GraphFactPromotionService(
                store=AsyncPostgresGraphFactStore(self.pool),
                policy=self.policy,
                config=self.config,
                provenance_repository=self.provenance_repository,
            ).route_candidate(candidate, actor=actor)
        result = await self._execute_candidate_action(
            candidate.tenant_id,
            candidate.fact_id,
            "route_candidate",
            {"candidate": _candidate_to_json(candidate), "actor": actor},
            scope_entity_id=candidate.fact_id,
            operation_id=action_qualified_operation_id(candidate.metadata, "route_candidate"),
        )
        return _promotion_result_from_json(
            cast(dict[str, Any], _completed_result(result, "route_candidate"))
        )

    async def decide_review(
        self,
        fact_id: str,
        *,
        tenant_id: str,
        decision: Literal["approve", "reject"],
        actor: str,
        reason: str,
        operation_id: str | None = None,
        expected_fingerprint: str | None = None,
    ) -> PromotionResult:
        if not await self._should_queue(tenant_id):
            return await GraphFactPromotionService(
                store=AsyncPostgresGraphFactStore(self.pool),
                policy=self.policy,
                config=self.config,
                provenance_repository=self.provenance_repository,
            ).decide_review(
                fact_id,
                tenant_id=tenant_id,
                decision=decision,
                actor=actor,
                reason=reason,
                expected_fingerprint=expected_fingerprint,
            )
        result = await self._execute_candidate_action(
            tenant_id,
            fact_id,
            "decide_review",
            {
                "fact_id": fact_id,
                "tenant_id": tenant_id,
                "decision": decision,
                "actor": actor,
                "reason": reason,
                "expected_fingerprint": expected_fingerprint,
            },
            scope_entity_id=fact_id,
            operation_id=operation_id,
        )
        return _promotion_result_from_json(
            cast(dict[str, Any], _completed_result(result, "decide_review"))
        )

    async def promote_candidate(
        self,
        fact_id: str,
        *,
        tenant_id: str,
        manual_review_approved: bool = False,
        operation_id: str | None = None,
    ) -> PromotionResult:
        if not await self._should_queue(tenant_id):
            return await GraphFactPromotionService(
                store=AsyncPostgresGraphFactStore(self.pool),
                policy=self.policy,
                config=self.config,
                provenance_repository=self.provenance_repository,
            ).promote_candidate(fact_id, manual_review_approved=manual_review_approved)
        result = await self._execute_candidate_action(
            tenant_id,
            fact_id,
            "promote_candidate",
            {
                "fact_id": fact_id,
                "tenant_id": tenant_id,
                "manual_review_approved": manual_review_approved,
            },
            scope_entity_id=fact_id,
            operation_id=operation_id,
        )
        return _promotion_result_from_json(
            cast(dict[str, Any], _completed_result(result, "promote_candidate"))
        )

    async def invalidate_promoted_fact(
        self,
        relation_id: str,
        *,
        tenant_id: str,
        reason: str,
        source_claim_id: str | None = None,
        target_claim_id: str | None = None,
        source_event_id: str | None = None,
        reviewer_subject_id: str | None = None,
        operation_id: str | None = None,
    ) -> bool:
        if not await self._should_queue(tenant_id):
            return await GraphFactPromotionService(
                store=AsyncPostgresGraphFactStore(self.pool),
                policy=self.policy,
                config=self.config,
                provenance_repository=self.provenance_repository,
            ).invalidate_promoted_fact(
                relation_id,
                reason=reason,
                source_claim_id=source_claim_id,
                target_claim_id=target_claim_id,
                source_event_id=source_event_id,
                reviewer_subject_id=reviewer_subject_id,
            )
        result = await self._execute_candidate_action(
            tenant_id,
            relation_id,
            "invalidate_promoted_fact",
            {
                "relation_id": relation_id,
                "tenant_id": tenant_id,
                "reason": reason,
                "source_claim_id": source_claim_id,
                "target_claim_id": target_claim_id,
                "source_event_id": source_event_id,
                "reviewer_subject_id": reviewer_subject_id,
            },
            scope_entity_id=relation_id,
            operation_id=operation_id,
        )
        return bool(_completed_result(result, "invalidate_promoted_fact"))

    async def delete_promoted_fact(
        self, relation_id: str, *, tenant_id: str, reason: str, operation_id: str | None = None
    ) -> bool:
        if not await self._should_queue(tenant_id):
            return await GraphFactPromotionService(
                store=AsyncPostgresGraphFactStore(self.pool),
                policy=self.policy,
                config=self.config,
                provenance_repository=self.provenance_repository,
            ).delete_promoted_fact(relation_id, reason=reason)
        result = await self._execute_candidate_action(
            tenant_id,
            relation_id,
            "delete_promoted_fact",
            {"relation_id": relation_id, "tenant_id": tenant_id, "reason": reason},
            scope_entity_id=relation_id,
            operation_id=operation_id,
        )
        return bool(_completed_result(result, "delete_promoted_fact"))

    async def _should_queue(self, tenant_id: str) -> bool:
        if not self.enabled:
            return False
        await self.execution_guard(self.pool, self.config, tenant_id)
        return True

    async def _execute_candidate_action(
        self,
        tenant_id: str,
        fact_or_relation_id: str,
        action: str,
        payload: Mapping[str, object],
        *,
        scope_entity_id: str,
        operation_id: str | None = None,
    ) -> GraphWriteResult:
        if action not in _FACT_PROMOTION_ACTIONS:
            raise ValueError(f"unsupported fact promotion action: {action}")
        operation = _new_operation(
            tenant_id=tenant_id,
            topic_id="graph_fact_promotion",
            entity_id=scope_entity_id,
            operation_type=f"{FACT_PROMOTION_COMMAND}:{action}",
            payload=_promotion_envelope(action, payload, policy=self.policy, config=self.config),
            metadata={"fact_or_relation_id": fact_or_relation_id},
            operation_id=operation_id,
        )
        return await self.queue.execute(
            operation,
            lambda op, conn: handle_graph_write(
                op,
                conn,
                config=self.config,
                execution_guard=self.execution_guard,
                policy=self.policy,
                provenance_repository=self.provenance_repository,
                canonical_writer_factory=self.direct_canonical_writer_factory,
            ),
            owner_id=self.owner_id,
            deadline_seconds=self.deadline_seconds,
        )


async def queued_fact_promote_command(
    *,
    queue: DurableGraphWriteQueue,
    pool: Any,
    config: RAGConfig,
    candidate: CandidateFactRecord,
    manual_review_approved: bool,
    actor: str = "graph-cli",
    operation_id: str | None = None,
    created_at_from_queue: bool = False,
    owner_id: str = "graph-cli-fact-promote",
    deadline_seconds: float = 5.0,
    execution_guard: ExecutionGuard = _default_ensure_graph_write_allowed,
) -> tuple[PromotionResult, PromotionResult]:
    """Queue the CLI submit-route-promote flow as one atomic graph-write command."""

    await execution_guard(pool, config, candidate.tenant_id)
    candidate_payload = cast(dict[str, Any], _candidate_to_json(candidate))
    if created_at_from_queue:
        # CLI parsing generates these timestamps on every invocation. Persist their
        # creation time from the committed queue row so retries keep the same body.
        candidate_payload.pop("created_at", None)
        for link in candidate_payload["evidence_links"]:
            link.pop("created_at", None)
    operation = _new_operation(
        tenant_id=candidate.tenant_id,
        topic_id="graph_fact_promote_payload",
        entity_id=candidate.fact_id,
        operation_type=f"{FACT_PROMOTE_CLI_COMMAND}:{_FACT_PROMOTE_CLI_ACTION}",
        payload=_fact_promote_command_envelope(
            _FACT_PROMOTE_CLI_ACTION,
            {
                "candidate": candidate_payload,
                "tenant_id": candidate.tenant_id,
                "manual_review_approved": manual_review_approved,
                "actor": actor,
            },
            policy=None,
            config=config,
        ),
        metadata={"source": "graph_fact_promote_payload"},
        operation_id=operation_id,
    )
    result = await queue.execute(
        operation,
        lambda op, conn: handle_graph_write(
            op,
            conn,
            config=config,
            execution_guard=execution_guard,
        ),
        owner_id=owner_id,
        deadline_seconds=deadline_seconds,
    )
    return _promotion_result_pair_from_json(
        cast(dict[str, Any], _completed_result(result, "graph_fact_promote_payload"))
    )


async def queued_fact_review_transition(
    *,
    queue: DurableGraphWriteQueue,
    pool: Any,
    tenant_id: str,
    reviewed_by: str,
    config: RAGConfig,
    fact_id: str,
    new_status: Literal["approved", "rejected", "promoted", "superseded"],
    reason: str | None,
    expected_status: str | None = None,
    override_reason: str | None = None,
    supersedes_fact_id: str | None = None,
    expected_fingerprint: str | None = None,
    operation_id: str | None = None,
    owner_id: str = "dashboard-fact-review",
    deadline_seconds: float = 5.0,
    execution_guard: ExecutionGuard = _default_ensure_graph_write_allowed,
) -> dict[str, Any]:
    """Queue the full dashboard review command before opening its transaction.

    This preserves the current post-commit-error behavior: the queued handler
    returns either the route payload or an HTTP error envelope that the caller can
    raise after queue completion without committing partial graph state.
    """

    if new_status not in _FACT_REVIEW_STATUSES:
        raise HTTPException(status_code=400, detail="Unsupported candidate fact status")
    await execution_guard(pool, config, tenant_id)
    operation = _new_operation(
        tenant_id=tenant_id,
        topic_id="dashboard_fact_review",
        entity_id=fact_id,
        operation_type=f"{FACT_REVIEW_COMMAND}:{new_status}",
        payload=_review_envelope(
            "review_candidate_fact_transition",
            {
                "fact_id": fact_id,
                "tenant_id": tenant_id,
                "reviewed_by": reviewed_by,
                "new_status": new_status,
                "reason": reason,
                "expected_status": expected_status,
                "override_reason": override_reason,
                "supersedes_fact_id": supersedes_fact_id,
                "expected_fingerprint": expected_fingerprint,
            },
            config=config,
        ),
        operation_id=operation_id,
    )
    result = await queue.execute(
        operation,
        lambda op, conn: handle_graph_write(
            op,
            conn,
            pool=pool,
            config=config,
            execution_guard=execution_guard,
        ),
        owner_id=owner_id,
        deadline_seconds=deadline_seconds,
    )
    payload = cast(dict[str, Any], _completed_result(result, "fact_review_transition"))
    if payload.get("http_error"):
        error = cast(dict[str, Any], payload["http_error"])
        raise HTTPException(status_code=int(error["status_code"]), detail=error["detail"])
    return cast(dict[str, Any], payload["response"])


async def handle_graph_write(
    operation: GraphWriteOperation,
    conn: Any,
    *,
    config: RAGConfig,
    execution_guard: ExecutionGuard = _default_ensure_graph_write_allowed,
    pool: Any | None = None,
    policy: PromotionPolicy | None = None,
    provenance_repository: Any | None = None,
    canonical_writer_factory: Callable[[Any], Any] | None = None,
) -> dict[str, Any] | bool | None:
    """Recoverable built-in dispatcher for persisted graph-write envelopes."""

    if operation.operation_type == "ingestion.entity_extraction.store.v1":
        from triple_hybrid_rag.core.entity_extractor import handle_entity_store_operation

        return await handle_entity_store_operation(operation, conn, config=config)
    if operation.operation_type == "ingestion.obsidian.materialize_notes.v1":
        from triple_hybrid_rag.ingestion.obsidian_graph import handle_obsidian_graph_operation

        return await handle_obsidian_graph_operation(operation, conn, config=config)
    kind, _, action = operation.operation_type.partition(":")
    _validate_operation_action(operation, action)
    guard_pool = ConnectionBoundPool(conn)
    await execution_guard(guard_pool, config, operation.tenant_id)
    if kind == CANONICAL_WRITER_COMMAND:
        return await _dispatch_canonical_writer(operation, conn, canonical_writer_factory)
    if kind == FACT_PROMOTION_COMMAND:
        return await _dispatch_fact_promotion(
            operation,
            conn,
            config=config,
            policy=policy,
            provenance_repository=provenance_repository,
            canonical_writer_factory=canonical_writer_factory,
        )
    if kind == FACT_PROMOTE_CLI_COMMAND:
        return await _dispatch_fact_promote_command(
            operation,
            conn,
            policy=policy,
            provenance_repository=provenance_repository,
            canonical_writer_factory=canonical_writer_factory,
        )
    if kind == FACT_REVIEW_COMMAND:
        return await _dispatch_fact_review_transition(operation, conn, pool=pool, config=config)
    raise ValueError(f"unsupported graph write command: {kind or action}")


async def _dispatch_canonical_writer(
    operation: GraphWriteOperation,
    conn: Any,
    canonical_writer_factory: Callable[[Any], Any] | None,
) -> dict[str, Any] | bool | None:
    payload = _payload(operation)
    method = str(payload.get("method") or "")
    _validate_operation_action(operation, method)
    _validate_payload_tenant(operation, payload)
    if method not in _ENTITY_METHODS | _RELATION_METHODS:
        raise ValueError(f"unsupported canonical writer method: {method}")
    _validate_locked_scope_id(operation, payload, method)
    bound_pool = ConnectionBoundPool(conn)
    writer = (
        canonical_writer_factory(bound_pool)
        if canonical_writer_factory
        else PostgresCanonicalGraphWriter(bound_pool)
    )
    if method == "create_entity":
        return _entity_to_json(
            await writer.create_entity(_entity_from_json_required(payload.get("entity")))
        )
    if method == "update_entity":
        return _entity_to_json(
            await writer.update_entity(
                UUID(str(payload["entity_id"])),
                str(payload["tenant_id"]),
                _mapping(payload.get("updates")),
            )
        )
    if method == "delete_entity":
        return await writer.delete_entity(
            UUID(str(payload["entity_id"])), str(payload["tenant_id"])
        )
    if method == "create_relation":
        return _relation_to_json(
            await writer.create_relation(_relation_from_json_required(payload.get("relation")))
        )
    if method == "update_relation":
        return _relation_to_json(
            await writer.update_relation(
                UUID(str(payload["relation_id"])),
                str(payload["tenant_id"]),
                _mapping(payload.get("updates")),
            )
        )
    return await writer.delete_relation(
        UUID(str(payload["relation_id"])), str(payload["tenant_id"])
    )


async def _dispatch_fact_promotion(
    operation: GraphWriteOperation,
    conn: Any,
    *,
    config: RAGConfig | None,
    policy: PromotionPolicy | None,
    provenance_repository: Any | None,
    canonical_writer_factory: Callable[[Any], Any] | None,
) -> dict[str, Any] | bool:
    payload = _payload(operation)
    action = str(payload.get("action") or "")
    _validate_operation_action(operation, action)
    _validate_payload_tenant(operation, payload)
    if action not in _FACT_PROMOTION_ACTIONS:
        raise ValueError(f"unsupported fact promotion action: {action}")
    _validate_locked_scope_id(operation, payload, action)
    bound_pool = ConnectionBoundPool(conn)
    direct_writer = (
        canonical_writer_factory(bound_pool)
        if canonical_writer_factory
        else PostgresCanonicalGraphWriter(bound_pool)
    )
    store = AsyncPostgresGraphFactStore(
        bound_pool, canonical_writer=direct_writer, transaction_bound=True
    )
    service = GraphFactPromotionService(
        store=store,
        policy=policy or _policy_from_envelope(payload),
        config=None,
        provenance_repository=provenance_repository,
    )

    if action == "submit_candidate":
        stored_candidate = await service.submit_candidate(
            _candidate_from_json_required(payload.get("candidate"))
        )
        return cast(dict[str, Any], _candidate_to_json(stored_candidate))
    if action == "route_candidate":
        return _promotion_result_to_json(
            await service.route_candidate(
                _candidate_from_json_required(payload.get("candidate")),
                actor=str(payload.get("actor") or "hitl-auto-router"),
            )
        )
    if action == "decide_review":
        return _promotion_result_to_json(
            await service.decide_review(
                str(payload["fact_id"]),
                tenant_id=str(payload["tenant_id"]),
                decision=cast(Literal["approve", "reject"], payload["decision"]),
                actor=str(payload["actor"]),
                reason=str(payload["reason"]),
                expected_fingerprint=_optional_str(payload.get("expected_fingerprint")),
            )
        )
    if action == "promote_candidate":
        # Do not call the public non-serialized path here; the durable queue has
        # already acquired the scope lock. The store is transaction-bound, so the
        # service takes the existing promotion advisory lock next on the same conn.
        await store.acquire_promotion_lock(
            await _candidate_signature(store, str(payload["fact_id"]))
        )
        promote_serialized = getattr(service, "promote_candidate_serialized", None)
        if callable(promote_serialized):
            promoted_result = await promote_serialized(
                str(payload["fact_id"]),
                manual_review_approved=bool(payload.get("manual_review_approved")),
            )
        else:  # Compatibility until the companion fact_promotion.py patch lands.
            promoted_result = await service.promote_candidate(
                str(payload["fact_id"]),
                manual_review_approved=bool(payload.get("manual_review_approved")),
                _serialized=True,
            )
        return _promotion_result_to_json(promoted_result)
    if action == "invalidate_promoted_fact":
        return await service.invalidate_promoted_fact(
            str(payload["relation_id"]),
            reason=str(payload["reason"]),
            source_claim_id=_optional_str(payload.get("source_claim_id")),
            target_claim_id=_optional_str(payload.get("target_claim_id")),
            source_event_id=_optional_str(payload.get("source_event_id")),
            reviewer_subject_id=_optional_str(payload.get("reviewer_subject_id")),
        )
    return await service.delete_promoted_fact(
        str(payload["relation_id"]), reason=str(payload["reason"])
    )


async def _dispatch_fact_promote_command(
    operation: GraphWriteOperation,
    conn: Any,
    *,
    policy: PromotionPolicy | None,
    provenance_repository: Any | None,
    canonical_writer_factory: Callable[[Any], Any] | None,
) -> dict[str, Any]:
    payload = _payload(operation)
    action = str(payload.get("action") or "")
    _validate_operation_action(operation, action)
    _validate_payload_tenant(operation, payload)
    if action != _FACT_PROMOTE_CLI_ACTION:
        raise ValueError(f"unsupported graph fact promote command action: {action}")
    _validate_locked_scope_id(operation, payload, action)
    candidate_data = dict(_mapping(payload.get("candidate")))
    created_at = operation.created_at
    if created_at is None:
        raise ValueError("graph fact promote command has no persisted creation time")
    candidate_data.setdefault("created_at", created_at.isoformat())
    evidence = [dict(_mapping(link)) for link in candidate_data.get("evidence_links", [])]
    for link in evidence:
        link.setdefault("created_at", created_at.isoformat())
    candidate_data["evidence_links"] = evidence
    candidate = _candidate_from_json_required(candidate_data)
    if candidate.tenant_id != operation.tenant_id:
        raise ValueError("graph fact promote candidate tenant mismatch")
    bound_pool = ConnectionBoundPool(conn)
    direct_writer = (
        canonical_writer_factory(bound_pool)
        if canonical_writer_factory
        else PostgresCanonicalGraphWriter(bound_pool)
    )
    store = AsyncPostgresGraphFactStore(
        bound_pool, canonical_writer=direct_writer, transaction_bound=True
    )
    service = GraphFactPromotionService(
        store=store,
        policy=policy or _policy_from_envelope(payload),
        config=None,
        provenance_repository=provenance_repository,
    )
    submitted = await service.submit_candidate(candidate)
    routed = await service.route_candidate(
        submitted, actor=str(payload.get("actor") or "graph-cli")
    )
    await store.acquire_promotion_lock(submitted.signature)
    promote_serialized = getattr(service, "promote_candidate_serialized", None)
    if callable(promote_serialized):
        promoted = await promote_serialized(
            submitted.fact_id,
            manual_review_approved=bool(payload.get("manual_review_approved")),
        )
    else:  # Compatibility until the companion fact_promotion.py patch lands.
        promoted = await service.promote_candidate(
            submitted.fact_id,
            manual_review_approved=bool(payload.get("manual_review_approved")),
            _serialized=True,
        )
    return _promotion_result_pair_to_json(routed, promoted)


async def _dispatch_fact_review_transition(
    operation: GraphWriteOperation,
    conn: Any,
    *,
    pool: Any | None,
    config: RAGConfig | None,
) -> dict[str, Any]:
    # Import lazily to avoid a dashboard dependency cycle in the graph module.
    from dashboard.backend.fact_review_runtime import (  # type: ignore[import-not-found]
        FactReviewRuntime,
        review_candidate_fact_transition,
    )

    payload = _payload(operation)
    _validate_operation_action(operation, str(payload.get("new_status") or ""))
    _validate_payload_tenant(operation, payload)
    _validate_locked_scope_id(operation, payload, "fact_review_transition")
    replay_config = _config_from_review_envelope(payload)
    bound_runtime = FactReviewRuntime(
        pool=ConnectionBoundPool(conn) if pool is None else ConnectionBoundPool(conn),
        tenant_id=str(payload["tenant_id"]),
        reviewed_by=str(payload["reviewed_by"]),
        config=replay_config,
    )
    try:
        review_kwargs: dict[str, Any] = {
            "runtime": bound_runtime,
            "new_status": cast(
                Literal["approved", "rejected", "promoted", "superseded"], payload["new_status"]
            ),
            "reason": _optional_str(payload.get("reason")),
            "expected_status": _optional_str(payload.get("expected_status")),
            "override_reason": _optional_str(payload.get("override_reason")),
            "supersedes_fact_id": _optional_str(payload.get("supersedes_fact_id")),
            "_queued_apply": True,
        }
        if "expected_fingerprint" in inspect.signature(review_candidate_fact_transition).parameters:
            review_kwargs["expected_fingerprint"] = _optional_str(
                payload.get("expected_fingerprint")
            )
        response = await review_candidate_fact_transition(
            str(payload["fact_id"]),
            **review_kwargs,
        )
    except HTTPException as exc:
        if int(exc.status_code) >= 500:
            raise
        return {"http_error": {"status_code": exc.status_code, "detail": exc.detail}}
    return {"response": response}


async def _candidate_signature(
    store: AsyncPostgresGraphFactStore, fact_id: str
) -> tuple[str, str, str, str]:
    candidate = await store.get_candidate(fact_id)
    if candidate is None:
        raise ValueError(f"candidate fact not found: {fact_id}")
    return candidate.signature


def _completed_result(result: GraphWriteResult, operation_label: str) -> object:
    if not result.accepted or result.entry.status.value != "completed":
        raise RuntimeError(f"graph write {operation_label} did not complete: {result.reason}")
    return result.result


def _envelope(
    method: str, payload: Mapping[str, object], *, config: RAGConfig
) -> dict[str, object]:
    return {
        "method": method,
        **dict(payload),
        "config": _config_policy_payload(config),
    }


def _promotion_envelope(
    action: str,
    payload: Mapping[str, object],
    *,
    policy: PromotionPolicy | None,
    config: RAGConfig,
) -> dict[str, object]:
    effective_policy = policy or _policy_from_config_values(config)
    return {
        "action": action,
        **dict(payload),
        "policy": _policy_to_json(effective_policy),
        "policy_version": "graph_fact_promotion_policy.v1",
    }


def _fact_promote_command_envelope(
    action: str,
    payload: Mapping[str, object],
    *,
    policy: PromotionPolicy | None,
    config: RAGConfig,
) -> dict[str, object]:
    return {
        **_promotion_envelope(action, payload, policy=policy, config=config),
        "command_version": "graph_fact_promote_command.v1",
        "flags": {
            "manual_review_approved": bool(payload.get("manual_review_approved")),
            "actor": str(payload.get("actor") or "graph-cli"),
        },
    }


def _review_envelope(
    action: str, payload: Mapping[str, object], *, config: RAGConfig
) -> dict[str, object]:
    return {
        "action": action,
        **dict(payload),
        "config": _config_policy_payload(config),
    }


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
        "rag_graph_promotion_policy": str(
            getattr(config, "rag_graph_promotion_policy", "corroborated_v1")
        ),
    }


def _policy_from_config_values(config: RAGConfig) -> PromotionPolicy:
    return promotion_policy_from_config(config)


def _policy_to_json(policy: PromotionPolicy) -> dict[str, object]:
    return {
        "name": policy.name,
        "min_confidence": policy.min_confidence,
        "hitl_auto_routing_enabled": policy.hitl_auto_routing_enabled,
        "hitl_auto_approve_threshold": policy.hitl_auto_approve_threshold,
        "hitl_auto_reject_threshold": policy.hitl_auto_reject_threshold,
        "min_independent_evidence": policy.min_independent_evidence,
        "requires_human_review_for_valid_candidate": (
            policy.requires_human_review_for_valid_candidate
        ),
        "requires_manual_review_for_promotion": policy.requires_manual_review_for_promotion,
        "high_impact_predicates": sorted(policy.high_impact_predicates),
        "conflict_sensitive_predicates": sorted(policy.conflict_sensitive_predicates),
    }


def _policy_from_envelope(payload: Mapping[str, Any]) -> PromotionPolicy:
    data = _mapping(payload.get("policy"))
    if not data:
        raise ValueError("recoverable fact promotion requires persisted policy envelope")
    return PromotionPolicy(
        name=cast(
            Literal["corroborated_v1", "manual_single_source_v1"],
            str(data.get("name") or "corroborated_v1"),
        ),
        min_confidence=float(data.get("min_confidence", 0.6)),
        hitl_auto_routing_enabled=bool(data.get("hitl_auto_routing_enabled", True)),
        hitl_auto_approve_threshold=float(data.get("hitl_auto_approve_threshold", 0.85)),
        hitl_auto_reject_threshold=float(data.get("hitl_auto_reject_threshold", 0.30)),
        min_independent_evidence=int(data.get("min_independent_evidence", 2)),
        requires_human_review_for_valid_candidate=bool(
            data.get("requires_human_review_for_valid_candidate", False)
        ),
        requires_manual_review_for_promotion=bool(
            data.get("requires_manual_review_for_promotion", False)
        ),
        high_impact_predicates=frozenset(str(v) for v in data.get("high_impact_predicates", [])),
        conflict_sensitive_predicates=frozenset(
            str(v) for v in data.get("conflict_sensitive_predicates", [])
        ),
    )


def _config_from_review_envelope(payload: Mapping[str, Any]) -> RAGConfig:
    data = _mapping(payload.get("config"))
    if not data:
        raise ValueError(
            "recoverable fact review requires persisted tenant-effective config envelope"
        )
    return RAGConfig(
        _env_file=None,  # type: ignore[call-arg]
        rag_hitl_review_routing_enabled=bool(data.get("rag_hitl_review_routing_enabled", True)),
        rag_hitl_auto_approve_threshold=float(data.get("rag_hitl_auto_approve_threshold", 0.85)),
        rag_hitl_auto_reject_threshold=float(data.get("rag_hitl_auto_reject_threshold", 0.30)),
        rag_graph_promotion_policy=cast(
            Literal["corroborated_v1", "manual_single_source_v1"],
            str(data.get("rag_graph_promotion_policy") or "corroborated_v1"),
        ),
    )


def _validate_operation_action(operation: GraphWriteOperation, payload_action: str) -> None:
    _kind, _sep, operation_action = operation.operation_type.partition(":")
    if not operation_action or operation_action != payload_action:
        raise ValueError("graph write operation_type action mismatch")


def _validate_payload_tenant(operation: GraphWriteOperation, payload: Mapping[str, Any]) -> None:
    payload_tenant = payload.get("tenant_id")
    if payload_tenant is not None and str(payload_tenant) != operation.tenant_id:
        raise ValueError("graph write payload tenant mismatch")
    for key in ("entity", "relation", "candidate"):
        nested = payload.get(key)
        if isinstance(nested, Mapping) and str(nested.get("tenant_id")) != operation.tenant_id:
            raise ValueError("graph write embedded tenant mismatch")


def _validate_locked_scope_id(
    operation: GraphWriteOperation, payload: Mapping[str, Any], action: str
) -> None:
    expected = str(operation.entity_id)
    candidates: list[object] = []
    if action in {"create_entity", "update_entity", "delete_entity"}:
        candidates.append(payload.get("entity_id"))
        entity = payload.get("entity")
        if isinstance(entity, Mapping):
            candidates.append(entity.get("id"))
    elif action in {"create_relation", "update_relation", "delete_relation"}:
        candidates.append(payload.get("relation_id"))
        relation = payload.get("relation")
        if isinstance(relation, Mapping):
            candidates.append(relation.get("id"))
    elif action in {"submit_candidate", "route_candidate"}:
        candidate = payload.get("candidate")
        if isinstance(candidate, Mapping):
            candidates.append(candidate.get("fact_id"))
    elif action in {"decide_review", "promote_candidate", "fact_review_transition"}:
        candidates.append(payload.get("fact_id"))
        candidate = payload.get("candidate")
        if isinstance(candidate, Mapping):
            candidates.append(candidate.get("fact_id"))
    elif action in {"invalidate_promoted_fact", "delete_promoted_fact"}:
        candidates.append(payload.get("relation_id"))

    actual = [str(value) for value in candidates if value is not None]
    if not actual:
        raise ValueError("graph write payload missing locked scope id")
    for value in actual:
        if value != expected:
            raise ValueError("graph write payload scope id mismatch")


def _payload(operation: GraphWriteOperation) -> dict[str, Any]:
    return dict(cast(Mapping[str, Any], operation.payload))


def _mapping(value: object) -> Mapping[str, Any]:
    if isinstance(value, Mapping):
        return cast(Mapping[str, Any], value)
    return {}


def _jsonable(value: object) -> object:
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat()
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Mapping):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    return value


def _entity_to_json(entity: Entity | None) -> dict[str, Any] | None:
    if entity is None:
        return None
    return {
        "id": str(entity.id),
        "tenant_id": entity.tenant_id,
        "document_id": str(entity.document_id) if entity.document_id else None,
        "entity_type": entity.entity_type.value,
        "name": entity.name,
        "canonical_name": entity.canonical_name,
        "description": entity.description,
        "metadata": _jsonable(entity.metadata),
        "created_at": entity.created_at.isoformat() if entity.created_at else None,
    }


def _entity_from_json(value: dict[str, Any] | None) -> Entity | None:
    if value is None:
        return None
    return _entity_from_json_required(value)


def _entity_from_json_required(value: object) -> Entity:
    data = _mapping(value)
    return Entity(
        id=UUID(str(data["id"])),
        tenant_id=str(data.get("tenant_id") or ""),
        document_id=UUID(str(data["document_id"])) if data.get("document_id") else None,
        entity_type=_enum(EntityType, data.get("entity_type"), EntityType.CONCEPT),
        name=str(data.get("name") or ""),
        canonical_name=str(data.get("canonical_name") or ""),
        description=_optional_str(data.get("description")),
        metadata=dict(_mapping(data.get("metadata"))),
        created_at=_datetime(data.get("created_at")) or datetime.utcnow(),
    )


def _relation_to_json(relation: Relation | None) -> dict[str, Any] | None:
    if relation is None:
        return None
    return {
        "id": str(relation.id),
        "tenant_id": relation.tenant_id,
        "document_id": str(relation.document_id) if relation.document_id else None,
        "relation_type": relation.relation_type.value,
        "subject_entity_id": str(relation.subject_entity_id),
        "object_entity_id": str(relation.object_entity_id),
        "confidence": relation.confidence,
        "source_parent_id": str(relation.source_parent_id) if relation.source_parent_id else None,
        "metadata": _jsonable(relation.metadata),
        "created_at": relation.created_at.isoformat() if relation.created_at else None,
    }


def _relation_from_json(value: dict[str, Any] | None) -> Relation | None:
    if value is None:
        return None
    return _relation_from_json_required(value)


def _relation_from_json_required(value: object) -> Relation:
    data = _mapping(value)
    return Relation(
        id=UUID(str(data["id"])),
        tenant_id=str(data.get("tenant_id") or ""),
        document_id=UUID(str(data["document_id"])) if data.get("document_id") else None,
        relation_type=_enum(RelationType, data.get("relation_type"), RelationType.RELATED_TO),
        subject_entity_id=UUID(str(data["subject_entity_id"])),
        object_entity_id=UUID(str(data["object_entity_id"])),
        confidence=float(data.get("confidence") or 0.0),
        source_parent_id=UUID(str(data["source_parent_id"]))
        if data.get("source_parent_id")
        else None,
        metadata=dict(_mapping(data.get("metadata"))),
        created_at=_datetime(data.get("created_at")) or datetime.utcnow(),
    )


def _candidate_to_json(candidate: CandidateFactRecord | None) -> dict[str, Any] | None:
    if candidate is None:
        return None
    data = asdict(candidate)
    data["status"] = candidate.status.value
    data["created_at"] = candidate.created_at.isoformat() if candidate.created_at else None
    data["evidence_links"] = [_evidence_to_json(link) for link in candidate.evidence_links]
    data["metadata"] = _jsonable(candidate.metadata)
    return cast(dict[str, Any], _jsonable(data))


def _candidate_from_json(value: object | None) -> CandidateFactRecord | None:
    if value is None:
        return None
    return _candidate_from_json_required(value)


def _candidate_from_json_required(value: object) -> CandidateFactRecord:
    data = _mapping(value)
    return CandidateFactRecord(
        fact_id=str(data["fact_id"]),
        tenant_id=str(data["tenant_id"]),
        document_id=str(data.get("document_id") or ""),
        chunk_id=str(data.get("chunk_id") or ""),
        subject=str(data.get("subject") or ""),
        predicate=str(data.get("predicate") or ""),
        object_value=str(data.get("object_value") or ""),
        confidence=float(data.get("confidence") or 0.0),
        evidence_links=[
            _evidence_from_json(item) for item in cast(list[Any], data.get("evidence_links") or [])
        ],
        extractor_id=str(data.get("extractor_id") or ""),
        extractor_version=str(data.get("extractor_version") or ""),
        model_id=str(data.get("model_id") or ""),
        provider=str(data.get("provider") or ""),
        provider_version=str(data.get("provider_version") or ""),
        occurrence_id=_optional_str(data.get("occurrence_id")),
        status=CandidateFactStatus(str(data.get("status") or CandidateFactStatus.PENDING.value)),
        promoted_relation_id=_optional_str(data.get("promoted_relation_id")),
        review_required=bool(data.get("review_required")),
        created_at=_datetime(data.get("created_at")) or datetime.utcnow(),
        metadata=dict(_mapping(data.get("metadata"))),
    )


def _promotion_result_to_json(result: PromotionResult) -> dict[str, Any]:
    return {
        "candidate": _candidate_to_json(result.candidate),
        "promoted_fact": _canonical_to_json(result.promoted_fact),
        "status": result.status.value
        if isinstance(result.status, CandidateFactStatus)
        else str(result.status),
        "reason": result.reason,
    }


def _promotion_result_from_json(value: dict[str, Any]) -> PromotionResult:
    return PromotionResult(
        candidate=_candidate_from_json_required(value["candidate"]),
        promoted_fact=_canonical_from_json(value.get("promoted_fact")),
        status=CandidateFactStatus(str(value["status"])),
        reason=str(value.get("reason") or ""),
    )


def _promotion_result_pair_to_json(
    routed: PromotionResult, promoted: PromotionResult
) -> dict[str, Any]:
    return {
        "result_version": "graph_fact_promote_result.v1",
        "routed": _promotion_result_to_json(routed),
        "promoted": _promotion_result_to_json(promoted),
    }


def _promotion_result_pair_from_json(
    value: dict[str, Any],
) -> tuple[PromotionResult, PromotionResult]:
    if value.get("result_version") != "graph_fact_promote_result.v1":
        raise ValueError("unsupported graph fact promote result envelope")
    return (
        _promotion_result_from_json(cast(dict[str, Any], value["routed"])),
        _promotion_result_from_json(cast(dict[str, Any], value["promoted"])),
    )


def _canonical_to_json(fact: CanonicalGraphFact | None) -> dict[str, Any] | None:
    if fact is None:
        return None
    data = asdict(fact)
    data["evidence_links"] = [_evidence_to_json(link) for link in fact.evidence_links]
    data["valid_from"] = fact.valid_from.isoformat() if fact.valid_from else None
    return cast(dict[str, Any], _jsonable(data))


def _canonical_from_json(value: object) -> CanonicalGraphFact | None:
    if value is None:
        return None
    data = _mapping(value)
    return CanonicalGraphFact(
        relation_id=str(data["relation_id"]),
        tenant_id=str(data["tenant_id"]),
        subject=str(data.get("subject") or ""),
        predicate=str(data.get("predicate") or ""),
        object_value=str(data.get("object_value") or ""),
        confidence=float(data.get("confidence") or 0.0),
        evidence_links=[
            _evidence_from_json(item) for item in cast(list[Any], data.get("evidence_links") or [])
        ],
        candidate_fact_ids=[
            str(item) for item in cast(list[Any], data.get("candidate_fact_ids") or [])
        ],
        valid_from=_datetime(data.get("valid_from")) or datetime.utcnow(),
        status=str(data.get("status") or "canonical"),
        metadata=dict(_mapping(data.get("metadata"))),
    )


def _evidence_to_json(link: EvidenceLink) -> dict[str, Any]:
    to_dict = getattr(link, "to_dict", None)
    if callable(to_dict):
        return cast(dict[str, Any], _jsonable(to_dict()))
    return cast(dict[str, Any], _jsonable(asdict(link)))


def _evidence_from_json(value: object) -> EvidenceLink:
    data = dict(_mapping(value))
    from_dict = getattr(EvidenceLink, "from_dict", None)
    if callable(from_dict):
        return cast(EvidenceLink, from_dict(data))
    return EvidenceLink(**data)


def _enum(enum_type: type[Enum], value: object, default: Any) -> Any:
    try:
        return enum_type(str(value)) if value is not None else default
    except ValueError:
        return default


def _datetime(value: object) -> datetime | None:
    if isinstance(value, datetime):
        return value
    if isinstance(value, str) and value.strip():
        try:
            return datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
    return None


def _optional_str(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text or None
