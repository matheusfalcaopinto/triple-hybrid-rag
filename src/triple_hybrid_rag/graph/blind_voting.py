"""Blind voting protocol for claim dispute resolution.

.. deprecated::
    This module is deprecated. Use :mod:`triple_hybrid_rag.graph.voting` instead.
    Blind voting functionality has been superseded by the voting module.

Source-weighted votes, supermajority threshold, time-weighted evidence,
and keep-both semantics for unresolved disputes. Integrates with
claim_chains.py when rag_blind_voting_enabled is True.

Votes are stored in the ``rag_blind_votes`` table (database/schema.sql)
with in-memory fallback for testing.
"""

from __future__ import annotations

import logging
import math
import warnings
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any

warnings.warn(
    "blind_voting is deprecated, use voting instead",
    DeprecationWarning,
    stacklevel=2,
)

logger = logging.getLogger(__name__)


class VoteType(str, Enum):
    """Valid blind ballot choices for claim voting."""

    AGREE = "agree"
    DISAGREE = "disagree"
    ABSTAIN = "abstain"


class ResolutionAction(str, Enum):
    """Possible resolution actions after tallying votes."""

    PROMOTE_WINNER = "promote_winner"
    KEEP_BOTH = "keep_both"
    ESCALATE = "escalate"


@dataclass(frozen=True)
class VotingResult:
    """Outcome of tallying blind votes for a claim.

    Args:
        winner: Which side won ('agree', 'disagree', or None if no winner).
        confidence: Aggregate confidence fraction of the winning side (0.0-1.0).
        is_supermajority: Whether the winning side exceeded the supermajority threshold.
        dissenting_sources: Source identifiers that voted against the winner.
        resolution_action: Recommended action ('promote_winner', 'keep_both', or 'escalate').
    """

    winner: str | None
    confidence: float
    is_supermajority: bool
    dissenting_sources: list[str]
    resolution_action: str
    vote_count: int = 0
    agree_weight: float = 0.0
    disagree_weight: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class _VoteRecord:
    """Internal vote storage matching rag_blind_votes table structure."""

    claim_id: str
    source_id: str
    vote_type: VoteType
    confidence: float
    evidence_links: list[str]
    created_at: datetime


class BlindVotingProtocol:
    """Blind voting protocol with source-weighted votes, supermajority threshold,
    time-weighted evidence, and keep-both semantics.

    Votes are source-weighted using credibility scores and time-weighted
    using exponential decay. When no supermajority is reached, both claim
    versions survive (keep-both). When a supermajority is reached, the
    winner is promoted.

    Args:
        source_credibility: Mapping of source identifiers to credibility
            scores (0.0-1.0). Unknown sources default to 0.5.
        supermajority_threshold: Fraction of weighted votes needed for
            supermajority (default 0.67).
        evidence_half_life_days: Half-life in days for time-weight decay
            (default 30.0). Newer votes receive higher weight.
    """

    DEFAULT_SOURCE_CREDIBILITY: float = 0.5
    DEFAULT_SUPERMAJORITY_THRESHOLD: float = 0.67
    DEFAULT_EVIDENCE_HALF_LIFE_DAYS: float = 30.0

    def __init__(
        self,
        source_credibility: dict[str, float] | None = None,
        supermajority_threshold: float = DEFAULT_SUPERMAJORITY_THRESHOLD,
        evidence_half_life_days: float = DEFAULT_EVIDENCE_HALF_LIFE_DAYS,
    ) -> None:
        if supermajority_threshold <= 0.5 or supermajority_threshold > 1.0:
            raise ValueError(
                f"supermajority_threshold must be > 0.5 and <= 1.0, got {supermajority_threshold}"
            )
        if evidence_half_life_days <= 0:
            raise ValueError(
                f"evidence_half_life_days must be positive, got {evidence_half_life_days}"
            )

        self._source_credibility: dict[str, float] = dict(source_credibility or {})
        self._supermajority_threshold: float = supermajority_threshold
        # decay_lambda: λ = ln(2) / half_life_seconds
        self._decay_lambda: float = math.log(2) / (evidence_half_life_days * 86400.0)
        self._half_life_days: float = evidence_half_life_days
        # In-memory vote store: (claim_id, source_id) -> vote
        self._votes: dict[tuple[str, str], _VoteRecord] = {}

    @property
    def supermajority_threshold(self) -> float:
        """Return the configured supermajority threshold."""
        return self._supermajority_threshold

    @property
    def evidence_half_life_days(self) -> float:
        """Return the configured evidence half-life in days."""
        return self._half_life_days

    def source_credibility(self, source_id: str) -> float:
        """Return the credibility score for a source, defaulting to 0.5."""
        return self._source_credibility.get(source_id, self.DEFAULT_SOURCE_CREDIBILITY)

    # ── public API ──────────────────────────────────────────────────────────

    async def cast_vote(
        self,
        claim_id: str,
        source: str,
        vote_type: str,
        confidence: float,
        evidence_links: list[str] | None = None,
        *,
        now: datetime | None = None,
    ) -> None:
        """Cast a blind vote on a claim.

        Each source may vote only once per claim. Votes are stored
        in-memory; production deployments persist to ``rag_blind_votes``.

        Args:
            claim_id: The claim identifier being voted on.
            source: Source identifier (e.g. 'source-a').
            vote_type: One of 'agree', 'disagree', or 'abstain'.
            confidence: Confidence score (0.0-1.0) for this vote.
            evidence_links: Optional list of evidence URLs or IDs.
            now: Timestamp for the vote (defaults to utcnow).

        Raises:
            ValueError: If the source already voted on this claim,
                the vote_type is invalid, or confidence is out of range.
        """
        if vote_type not in ("agree", "disagree", "abstain"):
            raise ValueError(
                f"Invalid vote_type: {vote_type!r}. Must be 'agree', 'disagree', or 'abstain'."
            )
        if not (0.0 <= confidence <= 1.0):
            raise ValueError(f"confidence must be 0.0-1.0, got {confidence}")

        key = (claim_id, source)
        if key in self._votes:
            raise ValueError(f"Source {source!r} already voted on claim {claim_id!r}")

        vote = _VoteRecord(
            claim_id=claim_id,
            source_id=source,
            vote_type=VoteType(vote_type),
            confidence=confidence,
            evidence_links=list(evidence_links or []),
            created_at=now or datetime.utcnow(),
        )
        self._votes[key] = vote
        logger.debug(
            "Vote cast: claim=%s source=%s type=%s conf=%.2f",
            claim_id,
            source,
            vote_type,
            confidence,
        )

    async def tally_votes(
        self,
        claim_id: str,
        *,
        now: datetime | None = None,
    ) -> VotingResult:
        """Tally all votes for a claim and produce a VotingResult.

        Each vote's weight is calculated as::

            effective_weight = source_credibility * confidence
                               * exp(-λ * max(age_seconds, 0))

        where λ = ln(2) / evidence_half_life_seconds.

        The aggregate agree/disagree fractions are compared against the
        supermajority threshold to determine the outcome.

        Resolution actions:
            * **promote_winner** — a supermajority was reached; the winner
              should be promoted (accepted).
            * **keep_both** — no supermajority; both claim versions survive.
            * **escalate** — no votes have been cast; requires external resolution.

        Args:
            claim_id: The claim to tally.
            now: Reference timestamp for time-decay calculation
                (defaults to utcnow).

        Returns:
            VotingResult with winner, confidence, resolution action, and
            source-level detail.
        """
        t_now = now or datetime.utcnow()
        claim_votes = [v for (cid, _), v in self._votes.items() if cid == claim_id]

        if not claim_votes:
            return VotingResult(
                winner=None,
                confidence=0.0,
                is_supermajority=False,
                dissenting_sources=[],
                resolution_action=ResolutionAction.ESCALATE.value,
                vote_count=0,
            )

        agree_weight = 0.0
        disagree_weight = 0.0
        agree_sources: list[str] = []
        disagree_sources: list[str] = []
        source_details: dict[str, dict[str, Any]] = {}

        for vote in claim_votes:
            credibility = self.source_credibility(vote.source_id)

            # Source-weighted base: credibility * confidence
            base_weight = credibility * vote.confidence

            # Time-weighted decay: exp(-λ * age)
            age_seconds = max((t_now - vote.created_at).total_seconds(), 0.0)
            time_factor = math.exp(-self._decay_lambda * age_seconds)

            effective_weight = base_weight * time_factor

            source_details[vote.source_id] = {
                "vote_type": vote.vote_type.value,
                "confidence": vote.confidence,
                "credibility": credibility,
                "time_factor": round(time_factor, 6),
                "effective_weight": round(effective_weight, 6),
                "age_days": round(age_seconds / 86400.0, 2),
            }

            if vote.vote_type == VoteType.AGREE:
                agree_weight += effective_weight
                agree_sources.append(vote.source_id)
            elif vote.vote_type == VoteType.DISAGREE:
                disagree_weight += effective_weight
                disagree_sources.append(vote.source_id)
            # Abstain votes do not contribute to either side

        total_decisive = agree_weight + disagree_weight

        if total_decisive <= 0.0:
            return VotingResult(
                winner=None,
                confidence=0.0,
                is_supermajority=False,
                dissenting_sources=[],
                resolution_action=ResolutionAction.ESCALATE.value,
                vote_count=len(claim_votes),
                metadata={"source_details": source_details},
            )

        agree_fraction = agree_weight / total_decisive
        disagree_fraction = disagree_weight / total_decisive

        if agree_fraction >= self._supermajority_threshold:
            return VotingResult(
                winner="agree",
                confidence=agree_fraction,
                is_supermajority=True,
                dissenting_sources=disagree_sources,
                resolution_action=ResolutionAction.PROMOTE_WINNER.value,
                vote_count=len(claim_votes),
                agree_weight=agree_weight,
                disagree_weight=disagree_weight,
                metadata={"source_details": source_details},
            )

        if disagree_fraction >= self._supermajority_threshold:
            return VotingResult(
                winner="disagree",
                confidence=disagree_fraction,
                is_supermajority=True,
                dissenting_sources=agree_sources,
                resolution_action=ResolutionAction.PROMOTE_WINNER.value,
                vote_count=len(claim_votes),
                agree_weight=agree_weight,
                disagree_weight=disagree_weight,
                metadata={"source_details": source_details},
            )

        # No supermajority — keep both claim versions
        return VotingResult(
            winner=None,
            confidence=max(agree_fraction, disagree_fraction),
            is_supermajority=False,
            dissenting_sources=list(set(agree_sources + disagree_sources)),
            resolution_action=ResolutionAction.KEEP_BOTH.value,
            vote_count=len(claim_votes),
            agree_weight=agree_weight,
            disagree_weight=disagree_weight,
            metadata={"source_details": source_details},
        )

    def vote_count(self, claim_id: str) -> int:
        """Return the number of votes cast for a claim."""
        return sum(1 for (cid, _) in self._votes if cid == claim_id)

    def votes_for_claim(self, claim_id: str) -> list[dict[str, Any]]:
        """Return detailed vote records for a claim (for inspection)."""
        return [
            {
                "source_id": v.source_id,
                "vote_type": v.vote_type.value,
                "confidence": v.confidence,
                "evidence_links": v.evidence_links,
                "created_at": v.created_at.isoformat(),
            }
            for (cid, _), v in self._votes.items()
            if cid == claim_id
        ]

    def clear(self) -> None:
        """Clear all stored votes (useful for testing)."""
        self._votes.clear()


__all__ = [
    "BlindVotingProtocol",
    "VoteType",
    "ResolutionAction",
    "VotingResult",
]
