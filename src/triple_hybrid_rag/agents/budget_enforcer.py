"""Budget enforcement for per-session token and cost tracking.

Tracks cumulative token usage per session, enforces configurable budget limits,
and provides double-threshold review routing for confidence-based decisions.

Features:
- Per-session token and cost budget enforcement
- Double-threshold auto-routing: auto-approve / human review / auto-reject
- In-memory session tracking with optional DB persistence
- Audit log snapshots on budget exceeded events
- Feature-gated behind ``rag_budget_enforcer_enabled`` (default False)
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from triple_hybrid_rag.config import RAGConfig

logger = logging.getLogger(__name__)

# ── Default thresholds (fallback when config fields are absent) ────────────────
DEFAULT_AUTO_APPROVE_THRESHOLD = 0.85
DEFAULT_HUMAN_REVIEW_LOWER = 0.30
DEFAULT_AUTO_REJECT_THRESHOLD = 0.30
DEFAULT_MODEL = "unknown"


@dataclass(frozen=True)
class ReviewAction:
    """Routing decision from confidence-based review.

    ``AUTO_APPROVE``, ``HUMAN_REVIEW``, and ``AUTO_REJECT`` are module-level
    sentinel instances that should be used for identity checks (``is``).

    Args:
        action: Canonical action identifier.
        confidence: The confidence score that produced this routing decision.
        threshold_used: The threshold that triggered this decision.
        metadata: Optional caller-provided metadata carried through to logs.
    """

    action: str
    confidence: float = 0.0
    threshold_used: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def __bool__(self) -> bool:
        """Return ``True`` for auto-approved actions."""
        return self.action == "AUTO_APPROVE"

    def __repr__(self) -> str:
        return (
            f"ReviewAction({self.action!r}, confidence={self.confidence:.4f}, "
            f"threshold={self.threshold_used:.4f})"
        )


# Sentinel instances for identity comparison.
AUTO_APPROVE = ReviewAction("AUTO_APPROVE")
HUMAN_REVIEW = ReviewAction("HUMAN_REVIEW")
AUTO_REJECT = ReviewAction("AUTO_REJECT")


@dataclass
class SessionBudget:
    """Per-session accumulated usage."""

    session_id: str
    total_tokens: int = 0
    total_cost: float = 0.0
    model_tokens: dict[str, int] = field(default_factory=dict)
    started_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    last_updated: datetime = field(default_factory=lambda: datetime.now(UTC))
    budget_exceeded: bool = False
    budget_exceeded_at: datetime | None = None


class BudgetEnforcer:
    """Track per-session token usage and enforce budget limits.

    All budget enforcement is feature-gated behind
    ``rag_budget_enforcer_enabled`` (default ``False``). When disabled, every
    check passes and every review routes to human review.

    Args:
        config: Optional ``RAGConfig`` instance. When omitted, uses the
            singleton returned by ``get_settings()``.
    """

    def __init__(self, config: RAGConfig | None = None) -> None:
        from triple_hybrid_rag.config import get_settings  # noqa: PLC0415

        self._config = config or get_settings()
        self._sessions: dict[str, SessionBudget] = {}
        self._audit_log: list[dict[str, Any]] = []

    # ── Properties ────────────────────────────────────────────────────────────

    @property
    def enabled(self) -> bool:
        """Return whether the budget enforcer feature flag is active."""
        return bool(self._config.rag_budget_enforcer_enabled)

    @property
    def auto_approve_threshold(self) -> float:
        """Confidence threshold above which decisions are auto-approved."""
        return getattr(self._config, "rag_auto_approve_threshold", DEFAULT_AUTO_APPROVE_THRESHOLD)

    @property
    def auto_reject_threshold(self) -> float:
        """Confidence threshold at or below which decisions are auto-rejected."""
        return getattr(self._config, "rag_auto_reject_threshold", DEFAULT_AUTO_REJECT_THRESHOLD)

    @property
    def human_review_lower(self) -> float:
        """Lower bound of the human-review confidence band."""
        return getattr(self._config, "rag_human_review_lower", DEFAULT_HUMAN_REVIEW_LOWER)

    @property
    def max_tokens_per_session(self) -> int | None:
        """Maximum tokens per session (``None`` = unlimited)."""
        return getattr(self._config, "rag_budget_max_tokens_per_session", None)

    @property
    def max_cost_per_session(self) -> float | None:
        """Maximum cost per session (``None`` = unlimited)."""
        return getattr(self._config, "rag_budget_max_cost_per_session", None)

    @property
    def session_count(self) -> int:
        """Number of tracked sessions."""
        return len(self._sessions)

    @property
    def audit_log(self) -> list[dict[str, Any]]:
        """Return a copy of the audit log entries."""
        return list(self._audit_log)

    # ── Session management ────────────────────────────────────────────────────

    def _get_or_create_session(self, session_id: str) -> SessionBudget:
        """Return existing session budget or create a new one."""
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be nonempty text")
        if session_id not in self._sessions:
            self._sessions[session_id] = SessionBudget(session_id=session_id)
        return self._sessions[session_id]

    # ── Usage tracking ────────────────────────────────────────────────────────

    def track_usage(
        self,
        session_id: str,
        tokens_used: int,
        model: str = DEFAULT_MODEL,
        cost: float = 0.0,
    ) -> None:
        """Record token and cost usage for a session.

        Args:
            session_id: Session identifier.
            tokens_used: Number of tokens consumed in this call.
            model: Model identifier for per-model breakdowns.
            cost: Estimated cost for this call (optional).

        When the feature is disabled this is a no-op.
        """
        if type(tokens_used) is not int or tokens_used < 0:
            raise ValueError("tokens_used must be a nonnegative integer")
        if (
            isinstance(cost, bool)
            or not isinstance(cost, (int, float))
            or not math.isfinite(cost)
            or cost < 0
        ):
            raise ValueError("cost must be finite and nonnegative")
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be nonempty text")
        if not isinstance(model, str) or not model.strip():
            raise ValueError("model must be nonempty text")
        if not self.enabled:
            return

        session = self._get_or_create_session(session_id)
        session.total_tokens += tokens_used
        session.total_cost += cost
        session.model_tokens.setdefault(model, 0)
        session.model_tokens[model] += tokens_used
        session.last_updated = datetime.now(UTC)

        logger.debug(
            "Session %s: +%d tokens (model=%s, cost=%.6f) → total=%d",
            session_id,
            tokens_used,
            model,
            cost,
            session.total_tokens,
        )

    # ── Budget checks ─────────────────────────────────────────────────────────

    def check_budget(self, session_id: str) -> bool:
        """Return ``True`` if the session is still within budget.

        When the budget is exceeded, a snapshot is written to the audit log
        and ``budget_exceeded`` is set on the session. Subsequent calls
        for the same session continue to return ``False`` without re-logging.

        Args:
            session_id: Session identifier.

        Returns:
            ``True`` if the session is within budget (or the enforcer is
            disabled), ``False`` if exceeded.
        """
        if not self.enabled:
            return True

        session = self._get_or_create_session(session_id)

        # Already flagged — no need to re-check or re-snapshot.
        if session.budget_exceeded:
            logger.debug("Session %s: budget already exceeded.", session_id)
            return False

        max_tokens = self.max_tokens_per_session
        max_cost = self.max_cost_per_session

        exceeded = False
        reason = ""

        if max_tokens is not None and session.total_tokens > max_tokens:
            exceeded = True
            reason = f"tokens {session.total_tokens} > limit {max_tokens}"
        if max_cost is not None and session.total_cost > max_cost:
            exceeded = True
            cost_reason = f"cost {session.total_cost:.6f} > limit {max_cost:.6f}"
            reason = f"{reason}; {cost_reason}" if reason else cost_reason

        if exceeded:
            session.budget_exceeded = True
            session.budget_exceeded_at = datetime.now(UTC)
            self._snapshot_to_audit_log(session)
            logger.warning(
                "Session %s: budget exceeded — %s",
                session_id,
                reason,
            )
            return False

        return True

    def get_session_usage(self, session_id: str) -> SessionBudget | None:
        """Return the ``SessionBudget`` for *session_id* or ``None``."""
        return self._sessions.get(session_id)

    def reset_session(self, session_id: str) -> None:
        """Remove a session from tracking."""
        self._sessions.pop(session_id, None)

    def reset_all(self) -> None:
        """Clear all tracked sessions and audit log."""
        self._sessions.clear()
        self._audit_log.clear()

    # ── Review routing ────────────────────────────────────────────────────────

    def route_for_review(self, confidence: float) -> ReviewAction:
        """Route a result by confidence score using double-threshold logic.

        - ``confidence >= auto_approve_threshold`` → ``AUTO_APPROVE``
        - ``confidence <= auto_reject_threshold`` → ``AUTO_REJECT``
        - Otherwise → ``HUMAN_REVIEW``

        When the budget enforcer is disabled this always returns
        ``HUMAN_REVIEW`` (no automatic routing).

        Args:
            confidence: Confidence score in the inclusive range [0, 1].

        Returns:
            A ``ReviewAction`` sentinel.
        """
        if (
            isinstance(confidence, bool)
            or not isinstance(confidence, (int, float))
            or not math.isfinite(confidence)
            or not 0 <= confidence <= 1
        ):
            raise ValueError("confidence must be a finite number between zero and one")
        if not self.enabled:
            return HUMAN_REVIEW

        approve = self.auto_approve_threshold
        reject = self.auto_reject_threshold
        if reject >= approve:
            raise ValueError("review rejection threshold must be below approval threshold")

        if confidence >= approve:
            return ReviewAction(
                action="AUTO_APPROVE",
                confidence=confidence,
                threshold_used=approve,
            )
        if confidence <= reject:
            return ReviewAction(
                action="AUTO_REJECT",
                confidence=confidence,
                threshold_used=reject,
            )
        return ReviewAction(
            action="HUMAN_REVIEW",
            confidence=confidence,
            threshold_used=self.human_review_lower,
        )

    # ── Audit log ─────────────────────────────────────────────────────────────

    def _snapshot_to_audit_log(self, session: SessionBudget) -> None:
        """Append a budget-exceeded snapshot to the in-memory audit log.

        This is the **in-memory** audit log. A subclass or decorator may
        add DB persistence without changing this method.
        """
        entry: dict[str, Any] = {
            "event": "budget_exceeded",
            "session_id": session.session_id,
            "total_tokens": session.total_tokens,
            "total_cost": session.total_cost,
            "model_tokens": dict(session.model_tokens),
            "started_at": session.started_at.isoformat(),
            "exceeded_at": (
                session.budget_exceeded_at.isoformat() if session.budget_exceeded_at else None
            ),
            "max_tokens": self.max_tokens_per_session,
            "max_cost": self.max_cost_per_session,
        }
        self._audit_log.append(entry)
        logger.info("Audit snapshot: budget_exceeded session=%s", session.session_id)
