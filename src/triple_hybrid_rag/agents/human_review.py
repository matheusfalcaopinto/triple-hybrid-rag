"""Durable human-in-the-loop gates for agent workflow effects.

The store intentionally reuses ``rag_workflow_jobs`` as the durable checkpoint
and ``rag_audit_events`` as the audit stream. It does not introduce a parallel
review table: each review is bound to one tenant/job/step and stored under the
workflow job metadata so restarts resume against the exact approved payload.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, date, datetime
from typing import Any
from uuid import UUID

from triple_hybrid_rag.tenant import TenantScopedPool, assert_tenant_scope
from triple_hybrid_rag.workflows import (
    STEP_EFFECT_STATUS_REQUIRES_INTERVENTION,
    WORKFLOW_STATUS_FAILED,
    AsyncDBWorkflowJobStore,
    WorkflowJobState,
    WorkflowJobStore,
    workflow_state_from_row,
)

HUMAN_REVIEW_STATUS_PENDING = "pending"
HUMAN_REVIEW_STATUS_APPROVED = "approved"
HUMAN_REVIEW_STATUS_REJECTED = "rejected"
HUMAN_REVIEW_STATUS_APPLIED = "applied"

HUMAN_REVIEW_METADATA_KEY = "human_reviews"
HUMAN_REVIEW_PENDING_KEY = "human_review_pending"
HUMAN_REVIEW_DECISION_KEYS = "human_review_decision_keys"
HUMAN_REVIEW_AUDIT_ACTION_PROPOSED = "human_review.proposed"
HUMAN_REVIEW_AUDIT_ACTION_DECIDED = "human_review.decided"
HUMAN_REVIEW_AUDIT_ACTION_APPLIED = "human_review.applied"

_JOB_SELECT = """
SELECT job_id, tenant_id, workflow_name, status, active_step,
       completed_steps, payload, metadata, attempts, error, max_attempts,
       idempotency_key, lease_owner, lease_expires_at,
       last_heartbeat_at, checkpoint_version
FROM rag_workflow_jobs
WHERE tenant_id = $1
  AND job_id = $2
"""


class HumanReviewError(RuntimeError):
    """Raised when a human review contract is violated."""


class ReviewRequired(HumanReviewError):  # noqa: N818 - public workflow contract name
    """Raised before an effect executes while waiting for a durable decision."""

    def __init__(self, proposal: HumanReviewProposal) -> None:
        super().__init__(f"human review required: {proposal.review_id}")
        self.proposal = proposal


class HumanReviewRejected(HumanReviewError):  # noqa: N818 - pairs with ReviewRequired contract
    """Raised when a reviewed effect was explicitly rejected."""


@dataclass(frozen=True)
class HumanReviewSubjectContext:
    """Server-resolved actor context for review visibility and decisions."""

    tenant_id: str
    subject_id: str
    roles: tuple[str, ...] = ()
    is_admin: bool = False

    @property
    def can_review(self) -> bool:
        return self.is_admin or bool({"reviewer", "admin"}.intersection(self.roles))


@dataclass(frozen=True)
class HumanReviewProposal:
    """One immutable review proposal bound to a workflow job step."""

    review_id: str
    tenant_id: str
    subject_id: str
    job_id: str
    workflow_name: str
    step: str
    action: dict[str, Any]
    evidence: dict[str, Any]
    config: dict[str, Any]
    action_hash: str
    evidence_hash: str
    config_hash: str
    proposal_hash: str
    status: str = HUMAN_REVIEW_STATUS_PENDING
    created_at: str = ""
    updated_at: str = ""
    idempotency_key: str | None = None
    reviewer_subject_id: str | None = None
    decision: str | None = None
    reason: str | None = None
    decision_idempotency_key: str | None = None
    applied_at: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_record(self) -> dict[str, Any]:
        return {
            "review_id": self.review_id,
            "tenant_id": self.tenant_id,
            "subject_id": self.subject_id,
            "job_id": self.job_id,
            "workflow_name": self.workflow_name,
            "step": self.step,
            "action": self.action,
            "evidence": self.evidence,
            "config": self.config,
            "action_hash": self.action_hash,
            "evidence_hash": self.evidence_hash,
            "config_hash": self.config_hash,
            "proposal_hash": self.proposal_hash,
            "status": self.status,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "idempotency_key": self.idempotency_key,
            "reviewer_subject_id": self.reviewer_subject_id,
            "decision": self.decision,
            "reason": self.reason,
            "decision_idempotency_key": self.decision_idempotency_key,
            "applied_at": self.applied_at,
            "metadata": self.metadata,
        }

    def to_public_dict(self, *, include_payload: bool = True) -> dict[str, Any]:
        data = self.to_record()
        if not include_payload:
            data.pop("action", None)
            data.pop("evidence", None)
            data.pop("config", None)
        return data


@dataclass(frozen=True)
class HumanReviewDecision:
    """Review decision written with compare-and-set semantics."""

    review_id: str
    decision: str
    reason: str
    reviewer_subject_id: str
    idempotency_key: str | None = None
    expected_status: str = HUMAN_REVIEW_STATUS_PENDING


class HumanReviewStore:
    """Durable human-review store backed by workflow metadata and audit events."""

    def __init__(self, pool: Any) -> None:
        self.pool = pool

    async def propose(
        self,
        state: WorkflowJobState,
        *,
        step: str,
        subject_id: str,
        action: Mapping[str, Any],
        evidence: Mapping[str, Any],
        config: Mapping[str, Any],
        idempotency_key: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> HumanReviewProposal:
        """Persist or return an idempotent pending proposal before an effect runs."""

        tenant_id = assert_tenant_scope(state.tenant_id)
        proposal = build_human_review_proposal(
            tenant_id=tenant_id,
            subject_id=subject_id,
            job_id=state.job_id,
            workflow_name=state.workflow_name,
            step=step,
            action=action,
            evidence=evidence,
            config=config,
            idempotency_key=idempotency_key,
            metadata=metadata,
        )
        await self._ensure_job_exists(state)
        async with self._tenant_pool(tenant_id).acquire() as conn:
            async with conn.transaction():
                row = await conn.fetchrow(_JOB_SELECT + " FOR UPDATE", tenant_id, state.job_id)
                if row is None:
                    raise HumanReviewError(f"workflow job not found for review: {state.job_id}")
                locked = workflow_state_from_row(row)
                metadata_doc = _copy_metadata(locked.metadata)
                reviews = _review_records(metadata_doc)
                existing = reviews.get(proposal.review_id)
                if existing is not None:
                    existing_proposal = _proposal_from_record(existing)
                    _require_same_proposal(existing_proposal, proposal)
                    _copy_state(locked, state)
                    return existing_proposal
                for existing_record in reviews.values():
                    existing_proposal = _proposal_from_record(existing_record)
                    if (
                        proposal.idempotency_key
                        and existing_proposal.idempotency_key == proposal.idempotency_key
                    ):
                        _require_same_proposal(existing_proposal, proposal, compare_id=False)
                        _copy_state(locked, state)
                        return existing_proposal

                metadata_doc = _checkpoint_metadata_for_review(locked.metadata, state.metadata)
                reviews = _review_records(metadata_doc)
                now = _utcnow_iso()
                proposal = _replace_proposal_times(proposal, created_at=now, updated_at=now)
                reviews[proposal.review_id] = proposal.to_record()
                metadata_doc[HUMAN_REVIEW_METADATA_KEY] = reviews
                pending = _string_map(metadata_doc.get(HUMAN_REVIEW_PENDING_KEY))
                pending[step] = proposal.review_id
                metadata_doc[HUMAN_REVIEW_PENDING_KEY] = pending
                effects = _step_effects(metadata_doc)
                effect = effects.setdefault(step, {})
                effect.update(
                    {
                        "status": STEP_EFFECT_STATUS_REQUIRES_INTERVENTION,
                        "human_review_id": proposal.review_id,
                        "action_hash": proposal.action_hash,
                        "evidence_hash": proposal.evidence_hash,
                        "config_hash": proposal.config_hash,
                    }
                )
                metadata_doc["step_effects"] = effects
                updated = await _update_job_metadata(
                    conn,
                    tenant_id=tenant_id,
                    job_id=state.job_id,
                    metadata=metadata_doc,
                    status=WORKFLOW_STATUS_FAILED,
                    active_step=step,
                    error=f"human_review_required:{proposal.review_id}",
                )
                await _insert_audit_event(
                    conn,
                    tenant_id=tenant_id,
                    event_id=f"human-review-proposal:{proposal.review_id}",
                    actor=subject_id,
                    action=HUMAN_REVIEW_AUDIT_ACTION_PROPOSED,
                    resource_id=state.job_id,
                    outcome=HUMAN_REVIEW_STATUS_PENDING,
                    metadata={"human_review": proposal.to_record()},
                )
                _copy_state(updated, state)
        return proposal

    async def get(
        self,
        *,
        tenant_id: str,
        review_id: str,
    ) -> HumanReviewProposal | None:
        tenant_id = assert_tenant_scope(tenant_id)
        async with self._tenant_pool(tenant_id).acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT metadata
                FROM rag_workflow_jobs
                WHERE tenant_id = $1
                  AND metadata ? $2
                """,
                tenant_id,
                HUMAN_REVIEW_METADATA_KEY,
            )
        for row in rows:
            record = _review_records(_decode_json(row["metadata"], {})).get(review_id)
            if record is not None:
                proposal = _proposal_from_record(record)
                if proposal.tenant_id != tenant_id:
                    raise HumanReviewError("human review tenant metadata mismatch")
                return proposal
        return None

    async def list(
        self,
        *,
        tenant_id: str,
        status: str | None = None,
        job_id: str | None = None,
        subject_id: str | None = None,
    ) -> list[HumanReviewProposal]:
        tenant_id = assert_tenant_scope(tenant_id)
        async with self._tenant_pool(tenant_id).acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT job_id, metadata
                FROM rag_workflow_jobs
                WHERE tenant_id = $1
                  AND metadata ? $2
                ORDER BY updated_at DESC
                """,
                tenant_id,
                HUMAN_REVIEW_METADATA_KEY,
            )
        proposals: list[HumanReviewProposal] = []
        for row in rows:
            if job_id is not None and str(row["job_id"]) != job_id:
                continue
            for record in _review_records(_decode_json(row["metadata"], {})).values():
                proposal = _proposal_from_record(record)
                if proposal.tenant_id != tenant_id:
                    continue
                if status is not None and proposal.status != status:
                    continue
                if subject_id is not None and proposal.subject_id != subject_id:
                    continue
                proposals.append(proposal)
        return sorted(proposals, key=lambda item: item.updated_at or item.created_at, reverse=True)

    async def decide(
        self,
        *,
        tenant_id: str,
        decision: HumanReviewDecision,
    ) -> HumanReviewProposal:
        tenant_id = assert_tenant_scope(tenant_id)
        if decision.decision not in {HUMAN_REVIEW_STATUS_APPROVED, HUMAN_REVIEW_STATUS_REJECTED}:
            raise HumanReviewError("decision must be approved or rejected")
        async with self._tenant_pool(tenant_id).acquire() as conn:
            async with conn.transaction():
                row = await conn.fetchrow(
                    """
                    SELECT job_id, tenant_id, workflow_name, status, active_step,
                           completed_steps, payload, metadata, attempts, error, max_attempts,
                           idempotency_key, lease_owner, lease_expires_at,
                           last_heartbeat_at, checkpoint_version
                    FROM rag_workflow_jobs
                    WHERE tenant_id = $1
                      AND metadata ? $2
                      AND metadata->$2 ? $3
                    FOR UPDATE
                    """,
                    tenant_id,
                    HUMAN_REVIEW_METADATA_KEY,
                    decision.review_id,
                )
                if row is None:
                    raise HumanReviewError(f"unknown human review: {decision.review_id}")
                state = workflow_state_from_row(row)
                metadata_doc = _copy_metadata(state.metadata)
                reviews = _review_records(metadata_doc)
                current = _proposal_from_record(reviews[decision.review_id])
                if current.tenant_id != tenant_id:
                    raise HumanReviewError("human review tenant metadata mismatch")
                decision_key = decision.idempotency_key
                decision_keys = _decision_keys(metadata_doc)
                if decision_key and decision_key in decision_keys:
                    if decision_keys[decision_key] != decision.review_id:
                        raise HumanReviewError(
                            "decision idempotency key conflicts with another review"
                        )
                    return current
                if current.status != decision.expected_status:
                    raise HumanReviewError(
                        f"human review status is {current.status}; expected {decision.expected_status}"
                    )
                now = _utcnow_iso()
                updated_record = current.to_record()
                updated_record.update(
                    {
                        "status": decision.decision,
                        "decision": decision.decision,
                        "reason": decision.reason,
                        "reviewer_subject_id": decision.reviewer_subject_id,
                        "decision_idempotency_key": decision_key,
                        "updated_at": now,
                    }
                )
                reviews[decision.review_id] = updated_record
                metadata_doc[HUMAN_REVIEW_METADATA_KEY] = reviews
                if decision_key:
                    decision_keys[decision_key] = decision.review_id
                    metadata_doc[HUMAN_REVIEW_DECISION_KEYS] = decision_keys
                updated = await _update_job_metadata(
                    conn,
                    tenant_id=tenant_id,
                    job_id=state.job_id,
                    metadata=metadata_doc,
                    status=WORKFLOW_STATUS_FAILED,
                    active_step=current.step,
                    error=f"human_review_{decision.decision}:{decision.review_id}",
                )
                decided = _proposal_from_record(
                    updated.metadata[HUMAN_REVIEW_METADATA_KEY][decision.review_id]
                )
                audit_suffix = decision_key or _hash_text(
                    f"{decision.review_id}:{decision.decision}"
                )
                await _insert_audit_event(
                    conn,
                    tenant_id=tenant_id,
                    event_id=f"human-review-decision:{decision.review_id}:{audit_suffix}",
                    actor=decision.reviewer_subject_id,
                    action=HUMAN_REVIEW_AUDIT_ACTION_DECIDED,
                    resource_id=state.job_id,
                    outcome=decision.decision,
                    metadata={"human_review": decided.to_record()},
                )
        return decided

    async def require_approved_action(
        self,
        state: WorkflowJobState,
        *,
        step: str,
        action: Mapping[str, Any],
        evidence: Mapping[str, Any],
        config: Mapping[str, Any],
    ) -> dict[str, Any]:
        """Return the exact approved action or raise before an effect executes."""

        tenant_id = assert_tenant_scope(state.tenant_id)
        expected = build_human_review_proposal(
            tenant_id=tenant_id,
            subject_id=str(state.metadata.get("subject_id") or ""),
            job_id=state.job_id,
            workflow_name=state.workflow_name,
            step=step,
            action=action,
            evidence=evidence,
            config=config,
        )
        proposal = await self.get(tenant_id=tenant_id, review_id=expected.review_id)
        if proposal is None:
            persisted = await self.list(tenant_id=tenant_id, job_id=state.job_id)
            proposal = _proposal_for_expected_review(
                {item.review_id: item.to_record() for item in persisted}, expected
            )
        _require_same_proposal(proposal, expected, compare_id=False)
        if proposal.status == HUMAN_REVIEW_STATUS_REJECTED:
            raise HumanReviewRejected(f"human review rejected: {proposal.review_id}")
        if proposal.status != HUMAN_REVIEW_STATUS_APPROVED:
            raise ReviewRequired(proposal)
        return dict(proposal.action)

    async def apply_approved_sql_effect(
        self,
        state: WorkflowJobState,
        *,
        step: str,
        action: Mapping[str, Any],
        evidence: Mapping[str, Any],
        config: Mapping[str, Any],
        effect: Callable[[Any, dict[str, Any]], Awaitable[Mapping[str, Any] | None]],
        checkpoint_metadata: Mapping[str, Any] | None = None,
    ) -> Mapping[str, Any] | None:
        """Execute one approved local SQL effect and mark it applied in one transaction.

        Replays after a successful transaction return the stored applied result
        without invoking ``effect`` again. If ``effect`` raises, the candidate
        write, applied marker, audit event, and checkpoint all roll back together.
        """

        tenant_id = assert_tenant_scope(state.tenant_id)
        expected = build_human_review_proposal(
            tenant_id=tenant_id,
            subject_id=str(state.metadata.get("subject_id") or ""),
            job_id=state.job_id,
            workflow_name=state.workflow_name,
            step=step,
            action=action,
            evidence=evidence,
            config=config,
        )
        async with self._tenant_pool(tenant_id).acquire() as conn:
            async with conn.transaction():
                row = await conn.fetchrow(_JOB_SELECT + " FOR UPDATE", tenant_id, state.job_id)
                if row is None:
                    raise HumanReviewError(f"workflow job not found for review: {state.job_id}")
                locked = workflow_state_from_row(row)
                metadata_doc = _copy_metadata(locked.metadata)
                reviews = _review_records(metadata_doc)
                proposal = _proposal_for_expected_review(reviews, expected)
                if proposal.status == HUMAN_REVIEW_STATUS_APPLIED:
                    _copy_state(locked, state)
                    return _mapping(proposal.metadata.get("applied_result"))
                if proposal.status == HUMAN_REVIEW_STATUS_REJECTED:
                    raise HumanReviewRejected(f"human review rejected: {proposal.review_id}")
                if proposal.status != HUMAN_REVIEW_STATUS_APPROVED:
                    raise ReviewRequired(proposal)
                result = await effect(conn, dict(proposal.action))
                result_payload = _json_safe_mapping(result or {}, field_name="effect_result")
                final_metadata = (
                    _copy_metadata(checkpoint_metadata)
                    if checkpoint_metadata is not None
                    else metadata_doc
                )
                final_reviews = _review_records(final_metadata)
                updated_record = proposal.to_record()
                applied_at = _utcnow_iso()
                updated_record["status"] = HUMAN_REVIEW_STATUS_APPLIED
                updated_record["applied_at"] = applied_at
                updated_record["updated_at"] = applied_at
                record_metadata = dict(updated_record.get("metadata") or {})
                record_metadata["applied_result"] = result_payload
                updated_record["metadata"] = record_metadata
                final_reviews[proposal.review_id] = updated_record
                final_metadata[HUMAN_REVIEW_METADATA_KEY] = final_reviews
                pending = _string_map(final_metadata.get(HUMAN_REVIEW_PENDING_KEY))
                if pending.get(proposal.step) == proposal.review_id:
                    pending.pop(proposal.step, None)
                final_metadata[HUMAN_REVIEW_PENDING_KEY] = pending
                updated = await _update_job_metadata(
                    conn,
                    tenant_id=tenant_id,
                    job_id=state.job_id,
                    metadata=final_metadata,
                    status=locked.status,
                    active_step=locked.active_step,
                    error=locked.error,
                )
                applied = _proposal_from_record(
                    updated.metadata[HUMAN_REVIEW_METADATA_KEY][proposal.review_id]
                )
                await _insert_audit_event(
                    conn,
                    tenant_id=tenant_id,
                    event_id=f"human-review-applied:{proposal.review_id}",
                    actor=applied.reviewer_subject_id or applied.subject_id,
                    action=HUMAN_REVIEW_AUDIT_ACTION_APPLIED,
                    resource_id=state.job_id,
                    outcome=HUMAN_REVIEW_STATUS_APPLIED,
                    metadata={"human_review": applied.to_record()},
                )
                _copy_state(updated, state)
                return result_payload

    async def mark_applied(
        self,
        state: WorkflowJobState,
        *,
        review_id: str,
        result: Mapping[str, Any] | None = None,
    ) -> HumanReviewProposal:
        """Mark a previously approved review as applied after its effect succeeds."""

        tenant_id = assert_tenant_scope(state.tenant_id)
        async with self._tenant_pool(tenant_id).acquire() as conn:
            async with conn.transaction():
                row = await conn.fetchrow(_JOB_SELECT + " FOR UPDATE", tenant_id, state.job_id)
                if row is None:
                    raise HumanReviewError(f"workflow job not found for review: {state.job_id}")
                locked = workflow_state_from_row(row)
                metadata_doc = _copy_metadata(locked.metadata)
                reviews = _review_records(metadata_doc)
                if review_id not in reviews:
                    raise HumanReviewError(f"unknown human review: {review_id}")
                current = _proposal_from_record(reviews[review_id])
                if current.status != HUMAN_REVIEW_STATUS_APPROVED:
                    raise HumanReviewError("only approved reviews can be marked applied")
                updated_record = current.to_record()
                updated_record["status"] = HUMAN_REVIEW_STATUS_APPLIED
                updated_record["applied_at"] = _utcnow_iso()
                updated_record["updated_at"] = updated_record["applied_at"]
                if result is not None:
                    record_metadata = dict(updated_record.get("metadata") or {})
                    record_metadata["applied_result"] = _json_safe(result)
                    updated_record["metadata"] = record_metadata
                reviews[review_id] = updated_record
                metadata_doc[HUMAN_REVIEW_METADATA_KEY] = reviews
                pending = _string_map(metadata_doc.get(HUMAN_REVIEW_PENDING_KEY))
                if pending.get(current.step) == review_id:
                    pending.pop(current.step, None)
                metadata_doc[HUMAN_REVIEW_PENDING_KEY] = pending
                updated = await _update_job_metadata(
                    conn,
                    tenant_id=tenant_id,
                    job_id=state.job_id,
                    metadata=metadata_doc,
                    status=locked.status,
                    active_step=locked.active_step,
                    error=locked.error,
                )
                applied = _proposal_from_record(
                    updated.metadata[HUMAN_REVIEW_METADATA_KEY][review_id]
                )
                await _insert_audit_event(
                    conn,
                    tenant_id=tenant_id,
                    event_id=f"human-review-applied:{review_id}",
                    actor=applied.reviewer_subject_id or applied.subject_id,
                    action=HUMAN_REVIEW_AUDIT_ACTION_APPLIED,
                    resource_id=state.job_id,
                    outcome=HUMAN_REVIEW_STATUS_APPLIED,
                    metadata={"human_review": applied.to_record()},
                )
                _copy_state(updated, state)
        return applied

    async def _ensure_job_exists(self, state: WorkflowJobState) -> None:
        store = AsyncDBWorkflowJobStore(self._tenant_pool(state.tenant_id))
        existing = await store.get(state.job_id, tenant_id=state.tenant_id)
        if existing is None:
            await store.save(state)

    def _tenant_pool(self, tenant_id: str) -> TenantScopedPool:
        if isinstance(self.pool, TenantScopedPool):
            return self.pool.for_tenant(tenant_id)
        return TenantScopedPool(self.pool, tenant_id)


async def require_human_review(
    *,
    state: WorkflowJobState,
    step: str,
    subject_id: str,
    action: Mapping[str, Any],
    evidence: Mapping[str, Any],
    config: Mapping[str, Any],
    review_store: HumanReviewStore,
    job_store: WorkflowJobStore | None = None,
    idempotency_key: str | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> None:
    """Persist a checkpointed review proposal and raise before the effect runs."""

    state.active_step = step
    effects = _step_effects(state.metadata)
    effect = effects.setdefault(step, {})
    effect["status"] = STEP_EFFECT_STATUS_REQUIRES_INTERVENTION
    state.metadata["step_effects"] = effects
    if job_store is not None:
        await job_store.save(state)
    proposal = await review_store.propose(
        state,
        step=step,
        subject_id=subject_id,
        action=action,
        evidence=evidence,
        config=config,
        idempotency_key=idempotency_key,
        metadata=metadata,
    )
    raise ReviewRequired(proposal)


async def approved_human_review_action(
    *,
    state: WorkflowJobState,
    step: str,
    action: Mapping[str, Any],
    evidence: Mapping[str, Any],
    config: Mapping[str, Any],
    review_store: HumanReviewStore,
) -> dict[str, Any]:
    """Load and validate the exact approved action immediately before an effect."""

    return await review_store.require_approved_action(
        state,
        step=step,
        action=action,
        evidence=evidence,
        config=config,
    )


def build_human_review_proposal(
    *,
    tenant_id: str,
    subject_id: str,
    job_id: str,
    workflow_name: str,
    step: str,
    action: Mapping[str, Any],
    evidence: Mapping[str, Any],
    config: Mapping[str, Any],
    idempotency_key: str | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> HumanReviewProposal:
    tenant_id = assert_tenant_scope(tenant_id)
    safe_action = _json_safe_mapping(action, field_name="action")
    safe_evidence = _json_safe_mapping(evidence, field_name="evidence")
    safe_config = _json_safe_mapping(config, field_name="config")
    action_hash = stable_json_hash(safe_action)
    evidence_hash = stable_json_hash(safe_evidence)
    config_hash = stable_json_hash(safe_config)
    proposal_hash = stable_json_hash(
        {
            "tenant_id": tenant_id,
            "subject_id": subject_id,
            "job_id": job_id,
            "workflow_name": workflow_name,
            "step": step,
            "action_hash": action_hash,
            "evidence_hash": evidence_hash,
            "config_hash": config_hash,
        }
    )
    review_base = idempotency_key or proposal_hash
    review_id = (
        "hr_"
        + stable_json_hash(
            {
                "tenant_id": tenant_id,
                "job_id": job_id,
                "step": step,
                "review_base": review_base,
                "proposal_hash": proposal_hash,
            }
        )[:40]
    )
    return HumanReviewProposal(
        review_id=review_id,
        tenant_id=tenant_id,
        subject_id=subject_id,
        job_id=job_id,
        workflow_name=workflow_name,
        step=step,
        action=safe_action,
        evidence=safe_evidence,
        config=safe_config,
        action_hash=action_hash,
        evidence_hash=evidence_hash,
        config_hash=config_hash,
        proposal_hash=proposal_hash,
        idempotency_key=idempotency_key,
        metadata=_json_safe_mapping(metadata or {}, field_name="metadata"),
    )


def stable_json_hash(
    value: Mapping[str, Any] | Sequence[Any] | str | int | float | bool | None,
) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _canonical_json(value: object) -> str:
    return json.dumps(_json_safe(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _json_safe_mapping(value: Mapping[str, Any], *, field_name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise HumanReviewError(f"{field_name} must be a JSON object")
    safe = _json_safe(value)
    if not isinstance(safe, dict):
        raise HumanReviewError(f"{field_name} must be a JSON object")
    return safe


def _json_safe(value: object) -> Any:
    if value is None or isinstance(value, str | int | bool):
        return value
    if isinstance(value, float):
        if value != value or value in {float("inf"), float("-inf")}:
            raise HumanReviewError("non-finite numbers are not valid review payloads")
        return value
    if isinstance(value, datetime | date):
        return value.isoformat()
    if isinstance(value, UUID):
        return str(value)
    if isinstance(value, Mapping):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, str | bytes | bytearray):
        return [_json_safe(item) for item in value]
    raise HumanReviewError(f"review payload contains unsupported value: {type(value).__name__}")


def _replace_proposal_times(
    proposal: HumanReviewProposal,
    *,
    created_at: str,
    updated_at: str,
) -> HumanReviewProposal:
    data = proposal.to_record()
    data["created_at"] = created_at
    data["updated_at"] = updated_at
    return _proposal_from_record(data)


def _proposal_for_expected_review(
    reviews: Mapping[str, Mapping[str, Any]], expected: HumanReviewProposal
) -> HumanReviewProposal:
    proposal = (
        _proposal_from_record(reviews[expected.review_id])
        if expected.review_id in reviews
        else None
    )
    same_step_candidate: HumanReviewProposal | None = None
    if proposal is None:
        for record in reviews.values():
            candidate = _proposal_from_record(record)
            if (
                candidate.tenant_id == expected.tenant_id
                and candidate.job_id == expected.job_id
                and candidate.workflow_name == expected.workflow_name
                and candidate.step == expected.step
            ):
                same_step_candidate = candidate
            try:
                _require_same_proposal(candidate, expected, compare_id=False)
            except HumanReviewError:
                continue
            proposal = candidate
            break
    if proposal is None:
        if same_step_candidate is not None:
            _require_same_proposal(same_step_candidate, expected, compare_id=False)
        raise HumanReviewError("human review proposal has not been persisted")
    _require_same_proposal(proposal, expected, compare_id=False)
    return proposal


def _proposal_from_state(state: WorkflowJobState, step: str) -> HumanReviewProposal | None:
    pending = _string_map(state.metadata.get(HUMAN_REVIEW_PENDING_KEY))
    review_id = pending.get(step)
    if not review_id:
        effect = _step_effects(state.metadata).get(step, {})
        raw = effect.get("human_review_id")
        review_id = str(raw) if raw else ""
    if not review_id:
        return None
    record = _review_records(state.metadata).get(review_id)
    if record is None:
        return None
    return _proposal_from_record(record)


def _proposal_from_record(record: Mapping[str, Any]) -> HumanReviewProposal:
    return HumanReviewProposal(
        review_id=str(record["review_id"]),
        tenant_id=str(record["tenant_id"]),
        subject_id=str(record.get("subject_id") or ""),
        job_id=str(record["job_id"]),
        workflow_name=str(record["workflow_name"]),
        step=str(record["step"]),
        action=_json_safe_mapping(_mapping(record.get("action")), field_name="action"),
        evidence=_json_safe_mapping(_mapping(record.get("evidence")), field_name="evidence"),
        config=_json_safe_mapping(_mapping(record.get("config")), field_name="config"),
        action_hash=str(record["action_hash"]),
        evidence_hash=str(record["evidence_hash"]),
        config_hash=str(record["config_hash"]),
        proposal_hash=str(record["proposal_hash"]),
        status=str(record.get("status") or HUMAN_REVIEW_STATUS_PENDING),
        created_at=str(record.get("created_at") or ""),
        updated_at=str(record.get("updated_at") or ""),
        idempotency_key=_optional_str(record.get("idempotency_key")),
        reviewer_subject_id=_optional_str(record.get("reviewer_subject_id")),
        decision=_optional_str(record.get("decision")),
        reason=_optional_str(record.get("reason")),
        decision_idempotency_key=_optional_str(record.get("decision_idempotency_key")),
        applied_at=_optional_str(record.get("applied_at")),
        metadata=_json_safe_mapping(_mapping(record.get("metadata")), field_name="metadata"),
    )


def _require_same_proposal(
    existing: HumanReviewProposal,
    requested: HumanReviewProposal,
    *,
    compare_id: bool = True,
) -> None:
    if compare_id and existing.review_id != requested.review_id:
        raise HumanReviewError("human review id mismatch")
    mismatches = [
        name
        for name in (
            "tenant_id",
            "job_id",
            "workflow_name",
            "step",
            "action_hash",
            "evidence_hash",
            "config_hash",
            "proposal_hash",
        )
        if getattr(existing, name) != getattr(requested, name)
    ]
    if mismatches:
        raise HumanReviewError("human review proposal changed: " + ", ".join(mismatches))


def _copy_metadata(metadata: Mapping[str, Any]) -> dict[str, Any]:
    return _json_safe_mapping(metadata, field_name="metadata")


def _checkpoint_metadata_for_review(
    locked_metadata: Mapping[str, Any], checkpoint_metadata: Mapping[str, Any]
) -> dict[str, Any]:
    """Merge a checkpoint snapshot with review records already persisted on the job row."""

    metadata = _copy_metadata(checkpoint_metadata)
    locked_reviews = _review_records(locked_metadata)
    checkpoint_reviews = _review_records(metadata)
    checkpoint_reviews.update(locked_reviews)
    if checkpoint_reviews:
        metadata[HUMAN_REVIEW_METADATA_KEY] = checkpoint_reviews

    locked_pending = _string_map(locked_metadata.get(HUMAN_REVIEW_PENDING_KEY))
    checkpoint_pending = _string_map(metadata.get(HUMAN_REVIEW_PENDING_KEY))
    checkpoint_pending.update(locked_pending)
    if checkpoint_pending:
        metadata[HUMAN_REVIEW_PENDING_KEY] = checkpoint_pending

    locked_decisions = _decision_keys(locked_metadata)
    checkpoint_decisions = _decision_keys(metadata)
    checkpoint_decisions.update(locked_decisions)
    if checkpoint_decisions:
        metadata[HUMAN_REVIEW_DECISION_KEYS] = checkpoint_decisions
    return metadata


def _review_records(metadata: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    raw = metadata.get(HUMAN_REVIEW_METADATA_KEY)
    if not isinstance(raw, Mapping):
        return {}
    records: dict[str, dict[str, Any]] = {}
    for key, value in raw.items():
        if isinstance(value, Mapping):
            records[str(key)] = _json_safe_mapping(value, field_name="human_review")
    return records


def _decision_keys(metadata: Mapping[str, Any]) -> dict[str, str]:
    return _string_map(metadata.get(HUMAN_REVIEW_DECISION_KEYS))


def _step_effects(metadata: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    raw = metadata.get("step_effects")
    if not isinstance(raw, Mapping):
        return {}
    return {
        str(key): _json_safe_mapping(value, field_name="step_effect")
        for key, value in raw.items()
        if isinstance(value, Mapping)
    }


def _string_map(value: object) -> dict[str, str]:
    if not isinstance(value, Mapping):
        return {}
    return {str(key): str(item) for key, item in value.items() if item is not None}


def _mapping(value: object) -> Mapping[str, Any]:
    return value if isinstance(value, Mapping) else {}


def _optional_str(value: object) -> str | None:
    if value is None:
        return None
    text = str(value)
    return text if text else None


def _decode_json(value: object, default: Any) -> Any:
    if value is None:
        return default
    if isinstance(value, str):
        return json.loads(value)
    return value


def _hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _utcnow_iso() -> str:
    return datetime.now(UTC).isoformat()


async def _update_job_metadata(
    conn: Any,
    *,
    tenant_id: str,
    job_id: str,
    metadata: Mapping[str, Any],
    status: str,
    active_step: str | None,
    error: str | None,
) -> WorkflowJobState:
    row = await conn.fetchrow(
        """
        UPDATE rag_workflow_jobs
        SET metadata = $3::jsonb,
            status = $4,
            active_step = $5,
            error = $6,
            checkpoint_version = checkpoint_version + 1,
            updated_at = CURRENT_TIMESTAMP
        WHERE tenant_id = $1
          AND job_id = $2
        RETURNING job_id, tenant_id, workflow_name, status, active_step,
                  completed_steps, payload, metadata, attempts, error, max_attempts,
                  idempotency_key, lease_owner, lease_expires_at,
                  last_heartbeat_at, checkpoint_version
        """,
        tenant_id,
        job_id,
        _canonical_json(metadata),
        status,
        active_step,
        error,
    )
    if row is None:
        raise HumanReviewError("workflow metadata update failed")
    return workflow_state_from_row(row)


async def _insert_audit_event(
    conn: Any,
    *,
    tenant_id: str,
    event_id: str,
    actor: str,
    action: str,
    resource_id: str,
    outcome: str,
    metadata: Mapping[str, Any],
) -> None:
    await conn.execute(
        """
        INSERT INTO rag_audit_events (
            tenant_id, event_id, action, event_type, resource_type,
            target_table, resource_id, actor, outcome, payload, metadata
        )
        VALUES ($1, $2, $3, $3, 'workflow_job', 'rag_workflow_jobs', $4, $5, $6, $7::jsonb, $7::jsonb)
        ON CONFLICT (tenant_id, event_id) DO UPDATE SET
            outcome = EXCLUDED.outcome,
            metadata = EXCLUDED.metadata,
            payload = EXCLUDED.payload
        """,
        tenant_id,
        event_id,
        action,
        resource_id,
        actor,
        outcome,
        _canonical_json(metadata),
    )


def _copy_state(source: WorkflowJobState, target: WorkflowJobState) -> None:
    target.payload = dict(source.payload)
    target.metadata = dict(source.metadata)
    target.status = source.status
    target.active_step = source.active_step
    target.completed_steps = list(source.completed_steps)
    target.attempts = dict(source.attempts)
    target.error = source.error
    target.max_attempts = source.max_attempts
    target.lease_owner = source.lease_owner
    target.lease_expires_at = source.lease_expires_at
    target.last_heartbeat_at = source.last_heartbeat_at
    target.checkpoint_version = source.checkpoint_version
