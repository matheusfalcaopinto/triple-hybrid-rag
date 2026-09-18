"""Readonly and decision API contracts for durable human reviews."""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Any

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, Field, field_validator

from triple_hybrid_rag.agents.human_review import (
    HUMAN_REVIEW_STATUS_APPROVED,
    HUMAN_REVIEW_STATUS_PENDING,
    HUMAN_REVIEW_STATUS_REJECTED,
    HumanReviewDecision,
    HumanReviewError,
    HumanReviewProposal,
    HumanReviewStore,
)


@dataclass(frozen=True)
class AuthorizedHumanReviewContext:
    """Server-resolved context; request bodies cannot grant roles or tenants."""

    tenant_id: str
    subject_id: str
    pool: Any
    roles: tuple[str, ...] = ()
    is_admin: bool = False

    @property
    def can_review(self) -> bool:
        return self.is_admin or bool({"reviewer", "admin"}.intersection(self.roles))


AuthorizeHumanReviewRequest = Callable[
    [Request], AuthorizedHumanReviewContext | Awaitable[AuthorizedHumanReviewContext]
]


class HumanReviewDecisionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    decision: str = Field(description="approved or rejected")
    reason: str = Field(min_length=1, max_length=2000)
    expected_status: str = Field(default=HUMAN_REVIEW_STATUS_PENDING)
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=240)

    @field_validator("decision")
    @classmethod
    def _decision_valid(cls, value: str) -> str:
        decision = value.strip().lower()
        if decision not in {HUMAN_REVIEW_STATUS_APPROVED, HUMAN_REVIEW_STATUS_REJECTED}:
            raise ValueError("decision must be approved or rejected")
        return decision

    @field_validator("expected_status")
    @classmethod
    def _expected_status_valid(cls, value: str) -> str:
        status_value = value.strip().lower()
        if status_value != HUMAN_REVIEW_STATUS_PENDING:
            raise ValueError("human review decisions may only compare-and-set pending reviews")
        return status_value

    @field_validator("idempotency_key")
    @classmethod
    def _idempotency_key_safe(cls, value: str | None) -> str | None:
        if value is None:
            return None
        key = value.strip()
        if not key:
            return None
        if not all(char.isalnum() or char in "_.:-" for char in key):
            raise ValueError(
                "idempotency_key may only contain letters, digits, underscore, dot, colon, or dash"
            )
        return key


async def list_human_reviews(
    context: AuthorizedHumanReviewContext,
    *,
    status_filter: str | None = None,
    job_id: str | None = None,
) -> list[dict[str, Any]]:
    """List reviews visible to the owner or tenant reviewers."""

    _validate_context(context)
    store = HumanReviewStore(context.pool)
    subject_filter = None if context.can_review else context.subject_id
    proposals = await store.list(
        tenant_id=context.tenant_id,
        status=status_filter,
        job_id=job_id,
        subject_id=subject_filter,
    )
    return [_proposal_response(proposal, context) for proposal in proposals]


async def get_human_review(
    context: AuthorizedHumanReviewContext,
    review_id: str,
) -> dict[str, Any]:
    """Return one visible review detail."""

    _validate_context(context)
    proposal = await HumanReviewStore(context.pool).get(
        tenant_id=context.tenant_id,
        review_id=review_id,
    )
    if proposal is None or not _can_view(context, proposal):
        raise PermissionError("human review is not visible in this tenant context")
    return _proposal_response(proposal, context)


async def decide_human_review(
    context: AuthorizedHumanReviewContext,
    review_id: str,
    body: HumanReviewDecisionRequest | Mapping[str, Any],
) -> dict[str, Any]:
    """Approve or reject a pending review using server-side reviewer context."""

    _validate_context(context)
    if not context.can_review:
        raise PermissionError("human review decisions require reviewer or admin role")
    request = (
        body
        if isinstance(body, HumanReviewDecisionRequest)
        else HumanReviewDecisionRequest(**dict(body))
    )
    try:
        proposal = await HumanReviewStore(context.pool).decide(
            tenant_id=context.tenant_id,
            decision=HumanReviewDecision(
                review_id=review_id,
                decision=request.decision,
                reason=request.reason,
                reviewer_subject_id=context.subject_id,
                idempotency_key=request.idempotency_key,
                expected_status=request.expected_status,
            ),
        )
    except HumanReviewError as exc:
        raise ValueError(str(exc)) from exc
    return _proposal_response(proposal, context)


def build_human_review_router(
    authorize_request: AuthorizeHumanReviewRequest | None = None,
) -> APIRouter:
    """Build a router root can mount under ``/v1/agents/human-reviews``."""

    api = APIRouter(prefix="/v1/agents/human-reviews", tags=["agents", "human-review"])

    async def context_dependency(request: Request) -> AuthorizedHumanReviewContext:
        callback = authorize_request or getattr(
            request.app.state, "human_review_authorize_request", None
        )
        if callback is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Human review API is not mounted with an authorization dependency",
            )
        raw = callback(request)
        context = await raw if inspect.isawaitable(raw) else raw
        if not isinstance(context, AuthorizedHumanReviewContext):
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Human review authorization dependency returned an invalid context",
            )
        _validate_context(context)
        return context

    @api.get("")
    async def list_endpoint(
        request: Request,
        status_filter: str | None = None,
        job_id: str | None = None,
    ) -> dict[str, Any]:
        context = await context_dependency(request)
        try:
            reviews = await list_human_reviews(context, status_filter=status_filter, job_id=job_id)
        except HumanReviewError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        return {"reviews": reviews}

    @api.get("/{review_id}")
    async def detail_endpoint(review_id: str, request: Request) -> dict[str, Any]:
        context = await context_dependency(request)
        try:
            return await get_human_review(context, review_id)
        except PermissionError as exc:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc

    @api.post("/{review_id}/decision")
    async def decision_endpoint(
        review_id: str,
        body: HumanReviewDecisionRequest,
        request: Request,
    ) -> dict[str, Any]:
        context = await context_dependency(request)
        try:
            return await decide_human_review(context, review_id, body)
        except PermissionError as exc:
            raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc

    return api


def _validate_context(context: AuthorizedHumanReviewContext) -> None:
    if not context.tenant_id or not context.subject_id or context.pool is None:
        raise PermissionError(
            "human review API requires tenant, subject, and pool from server context"
        )


def _can_view(context: AuthorizedHumanReviewContext, proposal: HumanReviewProposal) -> bool:
    return proposal.tenant_id == context.tenant_id and (
        context.can_review or proposal.subject_id == context.subject_id
    )


def _proposal_response(
    proposal: HumanReviewProposal,
    context: AuthorizedHumanReviewContext,
) -> dict[str, Any]:
    if not _can_view(context, proposal):
        raise PermissionError("human review is not visible in this tenant context")
    return proposal.to_public_dict(include_payload=True)
