"""Evidence chain confidence computation with per-hop decay and weighted evidence nodes.

Provides a high-level ``EvidenceChainConfidence`` service that computes confidence
scores for chains of evidence nodes using per-hop multiplicative decay and
weighted combination. All computation is deterministic and local.

Gated behind ``rag_evidence_chain_confidence_enabled`` (default False).

Features:
    - Per-hop confidence decay: ``confidence * (decay_factor ** hop_distance)``
    - Chain-level confidence from weighted combination of evidence nodes
    - Deterministic, audit-ready result dataclasses
    - Graceful fallback on missing or invalid nodes
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class EvidenceNode:
    """One evidence node in an evidence chain.

    Args:
        node_id: Stable identifier for the evidence node.
        confidence: Intrinsic confidence score for this node [0, 1].
        evidence_weight: Weight applied to this node in the chain (default 1.0).
        evidence_type: Optional classification for the evidence (e.g. 'source', 'fact', 'claim').
        metadata: Additional caller-supplied metadata.
    """

    node_id: str
    confidence: float = 1.0
    evidence_weight: float = 1.0
    evidence_type: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.node_id.strip():
            raise ValueError("node_id is required")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1")
        if not 0.0 <= self.evidence_weight <= 1.0:
            raise ValueError("evidence_weight must be between 0 and 1")


@dataclass(frozen=True)
class ChainConfidenceResult:
    """Deterministic confidence result for one evidence chain.

    Args:
        chain_id: Stable identifier for the chain (auto-generated if not provided).
        node_count: Number of evidence nodes in the chain.
        decay_factor: Per-hop multiplicative decay used.
        per_node_contributions: Individual weighted contributions.
        chain_confidence: Final chain-level confidence [0, 1].
        is_valid: True if no warnings were produced.
        warnings: Diagnostic warnings (e.g. empty chain, zero-weight nodes).
        metadata: Caller-supplied metadata carried through.
    """

    chain_id: str
    node_count: int
    decay_factor: float
    per_node_contributions: tuple[float, ...]
    chain_confidence: float
    is_valid: bool
    warnings: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "per_node_contributions", tuple(self.per_node_contributions))
        object.__setattr__(self, "warnings", tuple(self.warnings))

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible representation."""
        return {
            "chain_id": self.chain_id,
            "node_count": self.node_count,
            "decay_factor": self.decay_factor,
            "per_node_contributions": list(self.per_node_contributions),
            "chain_confidence": self.chain_confidence,
            "is_valid": self.is_valid,
            "warnings": list(self.warnings),
            "metadata": self.metadata,
        }


class EvidenceChainConfidence:
    """Service for computing evidence-chain confidence with per-hop decay.

    Computes confidence from a list of evidence nodes arranged in a chain.
    Each node's effective confidence is multiplied by ``decay_factor ** hop_distance``
    where ``hop_distance`` starts at 0 for the first node. The chain-level
    confidence is the weighted average of all per-node contributions.

    Gated behind ``rag_evidence_chain_confidence_enabled``. When disabled,
    ``compute_chain_confidence`` returns 1.0.

    Args:
        decay_factor: Per-hop multiplicative decay applied to node confidence.
            Must be in [0, 1]. Default 0.85.
        empty_chain_confidence: Confidence returned for an empty chain. Default 0.0.
    """

    def __init__(
        self,
        decay_factor: float = 0.85,
        empty_chain_confidence: float = 0.0,
    ) -> None:
        if not 0.0 <= decay_factor <= 1.0:
            raise ValueError("decay_factor must be between 0 and 1")
        if not 0.0 <= empty_chain_confidence <= 1.0:
            raise ValueError("empty_chain_confidence must be between 0 and 1")
        self._decay_factor: float = decay_factor
        self._empty_chain_confidence: float = empty_chain_confidence

    def _is_enabled(self) -> bool:
        """Check the feature flag without import-time side effects."""
        from triple_hybrid_rag.config import get_settings

        return get_settings().rag_evidence_chain_confidence_enabled

    async def compute_chain_confidence(
        self,
        chain_nodes: list[EvidenceNode],
        *,
        decay_factor: float | None = None,
        chain_id: str = "",
    ) -> ChainConfidenceResult:
        """Compute confidence for an ordered chain of evidence nodes.

        Each node at position ``i`` contributes:
            ``node.confidence * node.evidence_weight * (decay_factor ** i)``

        Chain-level confidence is the weighted average of contributions:
            ``sum(contributions) / sum(weights)``

        When the feature flag ``rag_evidence_chain_confidence_enabled`` is False,
        returns a neutral result with chain_confidence = 1.0.

        Args:
            chain_nodes: Ordered list of evidence nodes (first = root, last = target).
            decay_factor: Optional per-call override. Uses instance default if None.
            chain_id: Optional identifier for the chain. Auto-generated if empty.

        Returns:
            Audit-ready ``ChainConfidenceResult`` with contributions and diagnostics.

        Raises:
            ValueError: If any node does not pass validation.
        """
        if not self._is_enabled():
            logger.debug("Evidence chain confidence is disabled; returning neutral result.")
            return ChainConfidenceResult(
                chain_id=chain_id or "evidence-chain:disabled",
                node_count=len(chain_nodes),
                decay_factor=decay_factor if decay_factor is not None else self._decay_factor,
                per_node_contributions=(),
                chain_confidence=1.0,
                is_valid=True,
                warnings=("feature_disabled",),
            )

        resolved_decay = decay_factor if decay_factor is not None else self._decay_factor
        if not 0.0 <= resolved_decay <= 1.0:
            raise ValueError("decay_factor must be between 0 and 1")

        warnings: list[str] = []

        if not chain_nodes:
            chain_id_str = chain_id or "evidence-chain:empty"
            return ChainConfidenceResult(
                chain_id=chain_id_str,
                node_count=0,
                decay_factor=resolved_decay,
                per_node_contributions=(),
                chain_confidence=self._empty_chain_confidence,
                is_valid=True,
                warnings=("empty_chain",),
            )

        contributions: list[float] = []
        weights: list[float] = []

        for hop_distance, node in enumerate(chain_nodes):
            try:
                decay_term = resolved_decay**hop_distance
                effective_confidence = node.confidence * decay_term
                contribution = effective_confidence * node.evidence_weight
                contributions.append(contribution)
                weights.append(node.evidence_weight)
            except Exception as exc:
                logger.warning("Skipping node %s due to error: %s", node.node_id, exc)
                warnings.append(f"node_error:{node.node_id}")

        if not contributions:
            return ChainConfidenceResult(
                chain_id=chain_id or "evidence-chain:all-failed",
                node_count=0,
                decay_factor=resolved_decay,
                per_node_contributions=(),
                chain_confidence=self._empty_chain_confidence,
                is_valid=False,
                warnings=(*warnings, "all_nodes_failed"),
            )

        total_weight = sum(weights)
        if total_weight <= 0:
            warnings.append("zero_total_weight")
            chain_confidence = self._empty_chain_confidence
        else:
            chain_confidence = _clamp_confidence(sum(contributions) / total_weight)

        confidence_warnings: list[str] = []
        if chain_confidence < 0.3:
            confidence_warnings.append("low_confidence")
        if any(c < 0.1 for c in contributions):
            confidence_warnings.append("weak_contributions_present")

        all_warnings = warnings + confidence_warnings

        return ChainConfidenceResult(
            chain_id=chain_id or _stable_chain_id(chain_nodes, resolved_decay),
            node_count=len(chain_nodes),
            decay_factor=resolved_decay,
            per_node_contributions=tuple(contributions),
            chain_confidence=chain_confidence,
            is_valid=len(all_warnings) == 0,
            warnings=tuple(all_warnings),
        )

    async def compute_weighted_chain_confidence(
        self,
        chains: list[ChainConfidenceResult],
        *,
        chain_weights: list[float] | None = None,
    ) -> float:
        """Combine multiple chain confidences into an aggregate score.

        Args:
            chains: Previously computed chain confidence results.
            chain_weights: Optional per-chain weights. Default equal weights.

        Returns:
            Weighted average confidence across chains [0, 1].
        """
        if not chains:
            return self._empty_chain_confidence

        if chain_weights is None:
            chain_weights = [1.0] * len(chains)

        if len(chain_weights) != len(chains):
            logger.warning(
                "chain_weights length %d != chains length %d; using equal weights",
                len(chain_weights),
                len(chains),
            )
            chain_weights = [1.0] * len(chains)

        total_weight = sum(chain_weights)
        if total_weight <= 0:
            return self._empty_chain_confidence

        weighted_sum = sum(
            chain.chain_confidence * weight
            for chain, weight in zip(chains, chain_weights, strict=False)
        )
        return _clamp_confidence(weighted_sum / total_weight)


def _clamp_confidence(value: float) -> float:
    """Clamp a confidence value to [0, 1]."""
    return max(0.0, min(1.0, float(value)))


def _stable_chain_id(nodes: list[EvidenceNode], decay_factor: float) -> str:
    """Generate a stable chain identifier from node topology."""
    node_ids = ":".join(node.node_id for node in nodes)
    return f"evidence-chain:{node_ids}:d{decay_factor:.2f}"


__all__ = [
    "ChainConfidenceResult",
    "EvidenceChainConfidence",
    "EvidenceNode",
]
