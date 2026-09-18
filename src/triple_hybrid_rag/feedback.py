"""Reusable dashboard feedback persistence primitives.

The dashboard route, CLI adapter, and tests share this module so feedback writes
use the canonical ``rag_dashboard_feedback`` table instead of duplicating SQL in
frontend/backend glue.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from triple_hybrid_rag.observability import redact_payload

DASHBOARD_FEEDBACK_TABLE = "rag_dashboard_feedback"
_MAX_IDENTIFIER_LENGTH = 200
_MAX_TARGET_KIND_LENGTH = 80
_MAX_COMMENT_LENGTH = 8_000
_ALLOWED_TARGET_KIND = re.compile(r"^[A-Za-z0-9_.:-]+$")
_ALLOWED_FEEDBACK_ID = re.compile(r"^[A-Za-z0-9_.:-]+$")


class FeedbackValidationError(ValueError):
    """Raised when feedback cannot be safely associated with tenant data."""


@dataclass(frozen=True)
class FeedbackPersistence:
    status: str
    target: str = DASHBOARD_FEEDBACK_TABLE
    reason: str = "ok"
    error_type: str | None = None

    def to_dict(self) -> dict[str, str]:
        payload = {"status": self.status, "target": self.target, "reason": self.reason}
        if self.error_type:
            payload["error_type"] = self.error_type
        return payload


@dataclass(frozen=True)
class FeedbackSubmission:
    trace_id: str | None = None
    target_kind: str | None = None
    target_id: str | None = None
    rating: float | None = None
    outcome: str | None = None
    tags: tuple[str, ...] = ()
    comment: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class DashboardFeedbackRecord:
    feedback_id: str
    tenant_id: str
    trace_id: str | None
    subject: str
    target_kind: str
    target_id: str
    rating: float | None
    outcome: str | None
    comment: str | None
    metadata: dict[str, Any]
    created_at: datetime
    persistence: FeedbackPersistence

    def to_public_dict(self) -> dict[str, Any]:
        return {
            "feedback_id": self.feedback_id,
            "tenant_id": self.tenant_id,
            "trace_id": self.trace_id,
            "subject": self.subject,
            "target_kind": self.target_kind,
            "target_id": self.target_id,
            "rating": self.rating,
            "outcome": self.outcome,
            "comment": self.comment,
            "persistence": self.persistence.to_dict(),
        }


def validate_feedback_submission(
    submission: FeedbackSubmission,
    *,
    tenant_id: str,
    subject: str,
    feedback_id: str | None = None,
) -> None:
    """Validate feedback fields before opening a database connection."""

    _ResolvedFeedback.from_submission(
        submission,
        tenant_id=tenant_id,
        subject=subject,
        feedback_id=feedback_id,
        created_at=None,
    )


class DashboardFeedbackRepository:
    """Persist feedback into the canonical dashboard feedback table."""

    def __init__(self, pool: Any | None) -> None:
        self._pool = pool

    async def submit(
        self,
        submission: FeedbackSubmission,
        *,
        tenant_id: str,
        subject: str,
        feedback_id: str | None = None,
        created_at: datetime | None = None,
    ) -> DashboardFeedbackRecord:
        resolved = _ResolvedFeedback.from_submission(
            submission,
            tenant_id=tenant_id,
            subject=subject,
            feedback_id=feedback_id,
            created_at=created_at,
        )
        if self._pool is None:
            return resolved.to_record(
                FeedbackPersistence(status="skipped", reason="db_unavailable")
            )

        try:
            async with self._pool.acquire() as conn:
                await _validate_trace_tenant(
                    conn, tenant_id=resolved.tenant_id, trace_id=resolved.trace_id
                )
                await conn.execute(
                    """
                    INSERT INTO rag_dashboard_feedback
                        (feedback_id, tenant_id, trace_id, subject, target_kind, target_id, rating, outcome, comment, metadata, created_at)
                    VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)
                    """,
                    resolved.feedback_id,
                    resolved.tenant_id,
                    resolved.trace_id,
                    resolved.subject,
                    resolved.target_kind,
                    resolved.target_id,
                    resolved.rating,
                    resolved.outcome,
                    resolved.comment_digest,
                    json.dumps(resolved.metadata, sort_keys=True, default=str),
                    resolved.created_at,
                )
            persistence = FeedbackPersistence(status="persisted", reason="ok")
        except FeedbackValidationError:
            raise
        except Exception as exc:
            persistence = feedback_persistence_error(exc)
        return resolved.to_record(persistence)


@dataclass(frozen=True)
class _ResolvedFeedback:
    feedback_id: str
    tenant_id: str
    trace_id: str | None
    subject: str
    target_kind: str
    target_id: str
    rating: float | None
    outcome: str | None
    comment_digest: str | None
    metadata: dict[str, Any]
    created_at: datetime

    @classmethod
    def from_submission(
        cls,
        submission: FeedbackSubmission,
        *,
        tenant_id: str,
        subject: str,
        feedback_id: str | None,
        created_at: datetime | None,
    ) -> _ResolvedFeedback:
        resolved_tenant = _required_identifier(tenant_id, field="tenant_id")
        resolved_subject = _required_identifier(subject, field="subject")
        resolved_feedback_id = _feedback_id(feedback_id)
        trace_id = _optional_identifier(submission.trace_id, field="trace_id")
        target_kind = _target_kind(submission.target_kind)
        target_id = _optional_identifier(submission.target_id, field="target_id") or trace_id
        if target_id is None:
            raise FeedbackValidationError("feedback requires trace_id or target_id")
        rating = _rating(submission.rating)
        outcome = _optional_identifier(submission.outcome, field="outcome")
        tags = tuple(_optional_identifier(tag, field="tag") or "" for tag in submission.tags)
        tags = tuple(tag for tag in tags if tag)
        comment = str(submission.comment or "")
        if len(comment) > _MAX_COMMENT_LENGTH:
            raise FeedbackValidationError("feedback comment is too large")
        comment_digest = (
            f"sha256:{hashlib.sha256(comment.encode('utf-8')).hexdigest()}" if comment else None
        )
        metadata = redact_payload(
            {
                **dict(submission.metadata),
                "trace_id": trace_id,
                "target_kind": target_kind,
                "target_id": target_id,
                "rating": rating,
                "outcome": outcome,
                "tags": list(tags),
                "comment": comment_digest,
            }
        )
        return cls(
            feedback_id=resolved_feedback_id,
            tenant_id=resolved_tenant,
            trace_id=trace_id,
            subject=resolved_subject,
            target_kind=target_kind,
            target_id=target_id,
            rating=rating,
            outcome=outcome,
            comment_digest=comment_digest,
            metadata=metadata,
            created_at=created_at or datetime.now(UTC),
        )

    def to_record(self, persistence: FeedbackPersistence) -> DashboardFeedbackRecord:
        return DashboardFeedbackRecord(
            feedback_id=self.feedback_id,
            tenant_id=self.tenant_id,
            trace_id=self.trace_id,
            subject=self.subject,
            target_kind=self.target_kind,
            target_id=self.target_id,
            rating=self.rating,
            outcome=self.outcome,
            comment=self.comment_digest,
            metadata=self.metadata,
            created_at=self.created_at,
            persistence=persistence,
        )


async def _validate_trace_tenant(conn: Any, *, tenant_id: str, trace_id: str | None) -> None:
    if trace_id is None or not hasattr(conn, "fetchrow"):
        return
    row = await conn.fetchrow(
        """
        SELECT trace_id
        FROM rag_query_traces
        WHERE tenant_id = $1 AND trace_id = $2
        """,
        tenant_id,
        trace_id,
    )
    if row is None:
        raise FeedbackValidationError("trace_id does not belong to tenant")


def feedback_persistence_error(exc: Exception) -> FeedbackPersistence:
    sqlstate = str(getattr(exc, "sqlstate", ""))
    message = str(exc).lower()
    if sqlstate == "42P01" or "undefinedtable" in message or "undefined table" in message:
        return FeedbackPersistence(status="deferred", reason="feedback_table_not_in_schema")
    return FeedbackPersistence(
        status="failed", reason="persistence_error", error_type=type(exc).__name__
    )


def _feedback_id(value: str | None) -> str:
    if value is None or not str(value).strip():
        return str(uuid.uuid4())
    text = _required_identifier(value, field="feedback_id")
    if not _ALLOWED_FEEDBACK_ID.fullmatch(text):
        raise FeedbackValidationError("feedback_id contains unsupported characters")
    return text


def _target_kind(value: str | None) -> str:
    text = str(value or "answer").strip()
    if not text:
        return "answer"
    if len(text) > _MAX_TARGET_KIND_LENGTH or not _ALLOWED_TARGET_KIND.fullmatch(text):
        raise FeedbackValidationError("target_kind contains unsupported characters")
    return text


def _rating(value: float | int | None) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise FeedbackValidationError("rating must be a finite number between -1 and 1")
    rating = float(value)
    if not math.isfinite(rating) or rating < -1.0 or rating > 1.0:
        raise FeedbackValidationError("rating must be a finite number between -1 and 1")
    return rating


def _required_identifier(value: str, *, field: str) -> str:
    text = str(value or "").strip()
    if not text:
        raise FeedbackValidationError(f"{field} is required")
    if len(text) > _MAX_IDENTIFIER_LENGTH or any(ord(char) < 32 for char in text):
        raise FeedbackValidationError(f"{field} contains unsupported characters")
    return text


def _optional_identifier(value: str | None, *, field: str) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if len(text) > _MAX_IDENTIFIER_LENGTH or any(ord(char) < 32 for char in text):
        raise FeedbackValidationError(f"{field} contains unsupported characters")
    return text


__all__ = [
    "DASHBOARD_FEEDBACK_TABLE",
    "DashboardFeedbackRecord",
    "DashboardFeedbackRepository",
    "FeedbackPersistence",
    "FeedbackSubmission",
    "FeedbackValidationError",
    "feedback_persistence_error",
    "validate_feedback_submission",
]
