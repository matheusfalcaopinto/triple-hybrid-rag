from __future__ import annotations

import pytest

from triple_hybrid_rag.agents.human_review import (
    HUMAN_REVIEW_STATUS_APPROVED,
    HUMAN_REVIEW_STATUS_REJECTED,
    HumanReviewDecision,
    HumanReviewError,
    HumanReviewStore,
    approved_human_review_action,
    build_human_review_proposal,
)
from triple_hybrid_rag.api import human_review as api_human_review
from triple_hybrid_rag.api.human_review import (
    AuthorizedHumanReviewContext,
    HumanReviewDecisionRequest,
    decide_human_review,
    get_human_review,
    list_human_reviews,
)
from triple_hybrid_rag.workflows import WorkflowJobState


def test_human_review_proposal_hashes_are_stable_and_tamper_evident() -> None:
    base = build_human_review_proposal(
        tenant_id="tenant-a",
        subject_id="owner-1",
        job_id="job-1",
        workflow_name="agent-workflow",
        step="publish",
        action={"tool": "send", "args": {"message": "approved text"}},
        evidence={"retrieval_ids": ["doc-1#1"]},
        config={"model": "local", "policy": "review"},
    )
    same = build_human_review_proposal(
        tenant_id="tenant-a",
        subject_id="owner-1",
        job_id="job-1",
        workflow_name="agent-workflow",
        step="publish",
        action={"args": {"message": "approved text"}, "tool": "send"},
        evidence={"retrieval_ids": ["doc-1#1"]},
        config={"policy": "review", "model": "local"},
    )
    tampered = build_human_review_proposal(
        tenant_id="tenant-a",
        subject_id="owner-1",
        job_id="job-1",
        workflow_name="agent-workflow",
        step="publish",
        action={"tool": "send", "args": {"message": "changed"}},
        evidence={"retrieval_ids": ["doc-1#1"]},
        config={"model": "local", "policy": "review"},
    )

    assert same.review_id == base.review_id
    assert same.proposal_hash == base.proposal_hash
    assert tampered.review_id != base.review_id
    assert tampered.action_hash != base.action_hash


def test_human_review_rejects_non_finite_payload_values() -> None:
    with pytest.raises(HumanReviewError):
        build_human_review_proposal(
            tenant_id="tenant-a",
            subject_id="owner-1",
            job_id="job-1",
            workflow_name="agent-workflow",
            step="publish",
            action={"confidence": float("nan")},
            evidence={},
            config={},
        )


@pytest.mark.asyncio
async def test_approved_action_requires_exact_persisted_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = WorkflowJobState(
        job_id="job-1",
        tenant_id="tenant-a",
        workflow_name="agent-workflow",
        metadata={"subject_id": "owner-1"},
    )
    proposal = build_human_review_proposal(
        tenant_id="tenant-a",
        subject_id="owner-1",
        job_id="job-1",
        workflow_name="agent-workflow",
        step="publish",
        action={"tool": "send", "args": {"message": "approved text"}},
        evidence={"retrieval_ids": ["doc-1#1"]},
        config={"model": "local"},
    )
    approved = proposal.to_record()
    approved["status"] = HUMAN_REVIEW_STATUS_APPROVED
    state.metadata["human_reviews"] = {proposal.review_id: approved}
    state.metadata["human_review_pending"] = {"publish": proposal.review_id}

    class LocalReviewStore(HumanReviewStore):
        def __init__(self) -> None:
            pass

        async def get(self, *, tenant_id: str, review_id: str):  # type: ignore[override]
            assert tenant_id == "tenant-a"
            if review_id != proposal.review_id:
                return None
            return build_human_review_proposal(
                tenant_id="tenant-a",
                subject_id="owner-1",
                job_id="job-1",
                workflow_name="agent-workflow",
                step="publish",
                action={"tool": "send", "args": {"message": "approved text"}},
                evidence={"retrieval_ids": ["doc-1#1"]},
                config={"model": "local"},
            ).__class__(**approved)

        async def list(
            self,
            *,
            tenant_id: str,
            status: str | None = None,
            job_id: str | None = None,
            subject_id: str | None = None,
        ):  # type: ignore[override]
            assert tenant_id == "tenant-a"
            return [
                build_human_review_proposal(
                    tenant_id="tenant-a",
                    subject_id="owner-1",
                    job_id="job-1",
                    workflow_name="agent-workflow",
                    step="publish",
                    action={"tool": "send", "args": {"message": "approved text"}},
                    evidence={"retrieval_ids": ["doc-1#1"]},
                    config={"model": "local"},
                ).__class__(**approved)
            ]

    store = LocalReviewStore()

    assert await approved_human_review_action(
        state=state,
        step="publish",
        action={"tool": "send", "args": {"message": "approved text"}},
        evidence={"retrieval_ids": ["doc-1#1"]},
        config={"model": "local"},
        review_store=store,
    ) == {"tool": "send", "args": {"message": "approved text"}}

    with pytest.raises(HumanReviewError, match="proposal changed"):
        await approved_human_review_action(
            state=state,
            step="publish",
            action={"tool": "send", "args": {"message": "changed"}},
            evidence={"retrieval_ids": ["doc-1#1"]},
            config={"model": "local"},
            review_store=store,
        )


@pytest.mark.asyncio
async def test_pending_and_rejected_reviews_stop_effects() -> None:
    state = WorkflowJobState(
        job_id="job-1",
        tenant_id="tenant-a",
        workflow_name="agent-workflow",
        metadata={"subject_id": "owner-1"},
    )
    proposal = build_human_review_proposal(
        tenant_id="tenant-a",
        subject_id="owner-1",
        job_id="job-1",
        workflow_name="agent-workflow",
        step="publish",
        action={"tool": "send"},
        evidence={},
        config={},
    )
    state.metadata["human_reviews"] = {proposal.review_id: proposal.to_record()}
    state.metadata["human_review_pending"] = {"publish": proposal.review_id}

    class NoDBReviewStore(HumanReviewStore):
        def __init__(self) -> None:
            pass

        async def get(self, *, tenant_id: str, review_id: str):  # type: ignore[override]
            return None

        async def list(
            self,
            *,
            tenant_id: str,
            status: str | None = None,
            job_id: str | None = None,
            subject_id: str | None = None,
        ):  # type: ignore[override]
            return []

    with pytest.raises(HumanReviewError, match="not been persisted"):
        await approved_human_review_action(
            state=state,
            step="publish",
            action={"tool": "send"},
            evidence={},
            config={},
            review_store=NoDBReviewStore(),
        )

    rejected = proposal.to_record()
    rejected["status"] = HUMAN_REVIEW_STATUS_REJECTED
    rejected["decision"] = HUMAN_REVIEW_STATUS_REJECTED
    state.metadata["human_reviews"] = {proposal.review_id: rejected}

    with pytest.raises(HumanReviewError, match="not been persisted"):
        await approved_human_review_action(
            state=state,
            step="publish",
            action={"tool": "send"},
            evidence={},
            config={},
            review_store=NoDBReviewStore(),
        )


@pytest.mark.asyncio
async def test_api_uses_server_context_for_visibility_and_decisions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    proposal = build_human_review_proposal(
        tenant_id="tenant-a",
        subject_id="owner-1",
        job_id="job-1",
        workflow_name="agent-workflow",
        step="publish",
        action={"tool": "send"},
        evidence={},
        config={},
    )

    class FakeStore:
        def __init__(self, pool: object) -> None:
            self.pool = pool

        async def list(
            self,
            *,
            tenant_id: str,
            status: str | None = None,
            job_id: str | None = None,
            subject_id: str | None = None,
        ):
            assert tenant_id == "tenant-a"
            if subject_id not in {None, "owner-1"}:
                return []
            return [proposal]

        async def get(self, *, tenant_id: str, review_id: str):
            assert tenant_id == "tenant-a"
            assert review_id == proposal.review_id
            return proposal

        async def decide(self, *, tenant_id: str, decision: HumanReviewDecision):
            assert tenant_id == "tenant-a"
            assert decision.reviewer_subject_id == "reviewer-1"
            assert decision.decision == HUMAN_REVIEW_STATUS_APPROVED
            return proposal

    monkeypatch.setattr(api_human_review, "HumanReviewStore", FakeStore)
    owner = AuthorizedHumanReviewContext(
        tenant_id="tenant-a",
        subject_id="owner-1",
        pool=object(),
        roles=(),
    )
    other = AuthorizedHumanReviewContext(
        tenant_id="tenant-a",
        subject_id="owner-2",
        pool=object(),
        roles=(),
    )
    reviewer = AuthorizedHumanReviewContext(
        tenant_id="tenant-a",
        subject_id="reviewer-1",
        pool=object(),
        roles=("reviewer",),
    )

    assert len(await list_human_reviews(owner)) == 1
    assert await list_human_reviews(other) == []
    with pytest.raises(PermissionError):
        await get_human_review(other, proposal.review_id)
    with pytest.raises(PermissionError):
        await decide_human_review(
            owner,
            proposal.review_id,
            {"decision": "approved", "reason": "ok", "roles": ["reviewer"]},
        )
    result = await decide_human_review(
        reviewer,
        proposal.review_id,
        HumanReviewDecisionRequest(
            decision="approved", reason="reviewed", idempotency_key="decision-1"
        ),
    )
    assert result["review_id"] == proposal.review_id
