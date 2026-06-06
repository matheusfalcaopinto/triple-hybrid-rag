"""Evidence-chain confidence computation for provenance graph paths.

The helpers in this module intentionally compute confidence from explicit
provenance hop topology instead of agent self-report. Each hop contributes its
own confidence and one configured per-hop decay factor to the final score.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from uuid import NAMESPACE_URL, uuid5


@dataclass(frozen=True)
class EvidenceChainConfig:
    """Configuration for deterministic evidence-chain scoring.

    Args:
        per_hop_decay: Multiplicative decay applied once for every evidence hop.
        empty_chain_confidence: Confidence emitted for a chain with no hops.
    """

    per_hop_decay: float = 0.85
    empty_chain_confidence: float = 0.0

    def __post_init__(self) -> None:
        _validate_unit_interval(self.per_hop_decay, "per_hop_decay")
        _validate_unit_interval(self.empty_chain_confidence, "empty_chain_confidence")


@dataclass(frozen=True)
class EvidenceHop:
    """One directed provenance hop between graph facts, claims, or evidence nodes."""

    tenant_id: str
    source_id: str
    target_id: str
    relation_type: str = "supports"
    confidence: float = 1.0
    evidence_id: str | None = None
    sequence: int = 0
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_required_text(self.tenant_id, "tenant_id")
        _validate_required_text(self.source_id, "source_id")
        _validate_required_text(self.target_id, "target_id")
        _validate_required_text(self.relation_type, "relation_type")
        if self.source_id == self.target_id:
            raise ValueError("evidence hop cannot point to itself")
        if self.sequence < 0:
            raise ValueError("sequence must be greater than or equal to 0")
        _validate_unit_interval(self.confidence, "confidence")
        if self.evidence_id is not None:
            _validate_required_text(self.evidence_id, "evidence_id")
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    @property
    def hop_id(self) -> str:
        """Return a stable identifier derived from immutable hop topology."""

        return _stable_id(
            "evidence-hop",
            self.tenant_id,
            self.source_id,
            self.target_id,
            self.relation_type,
            str(self.sequence),
            self.evidence_id or "",
        )

    @property
    def audit_metadata(self) -> Mapping[str, object]:
        """Return deterministic hop metadata for downstream audit consumers."""

        return MappingProxyType(
            {
                "hop_id": self.hop_id,
                "tenant_id": self.tenant_id,
                "source_id": self.source_id,
                "target_id": self.target_id,
                "relation_type": self.relation_type,
                "confidence": self.confidence,
                "evidence_id": self.evidence_id,
                "sequence": self.sequence,
                "metadata": self.metadata,
            }
        )


@dataclass(frozen=True)
class EvidenceHopContribution:
    """Computed contribution of one hop to an evidence-chain confidence score."""

    hop_id: str
    source_id: str
    target_id: str
    relation_type: str
    sequence: int
    hop_confidence: float
    decay_factor: float
    contribution: float
    cumulative_confidence: float
    evidence_id: str | None = None

    @property
    def audit_metadata(self) -> Mapping[str, object]:
        """Return a deterministic dictionary-shaped contribution payload."""

        return MappingProxyType(
            {
                "hop_id": self.hop_id,
                "source_id": self.source_id,
                "target_id": self.target_id,
                "relation_type": self.relation_type,
                "sequence": self.sequence,
                "hop_confidence": self.hop_confidence,
                "decay_factor": self.decay_factor,
                "contribution": self.contribution,
                "cumulative_confidence": self.cumulative_confidence,
                "evidence_id": self.evidence_id,
            }
        )


@dataclass(frozen=True)
class EvidenceChain:
    """Ordered provenance path used as input to confidence computation."""

    tenant_id: str
    root_id: str
    target_id: str
    hops: tuple[EvidenceHop, ...] = ()
    chain_id: str = ""
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_required_text(self.tenant_id, "tenant_id")
        _validate_required_text(self.root_id, "root_id")
        _validate_required_text(self.target_id, "target_id")
        hops = tuple(self.hops)
        for hop in hops:
            if hop.tenant_id != self.tenant_id:
                raise ValueError("all evidence hops must use the chain tenant_id")
        object.__setattr__(self, "hops", hops)
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))
        if self.chain_id:
            _validate_required_text(self.chain_id, "chain_id")
        else:
            object.__setattr__(self, "chain_id", stable_evidence_chain_id(self))

    @property
    def ordered_hops(self) -> tuple[EvidenceHop, ...]:
        """Return hops in caller-supplied order."""

        return self.hops

    @property
    def topology_path(self) -> tuple[str, ...]:
        """Return the path implied by the supplied hop order."""

        if not self.hops:
            return (self.root_id,)
        return (self.hops[0].source_id, *(hop.target_id for hop in self.hops))


@dataclass(frozen=True)
class EvidenceChainConfidenceResult:
    """Deterministic, audit-ready confidence result for one evidence chain."""

    chain_id: str
    tenant_id: str
    root_id: str
    target_id: str
    hop_count: int
    per_hop_decay: float
    final_confidence: float
    is_valid: bool
    warnings: tuple[str, ...]
    topology_path: tuple[str, ...]
    contributions: tuple[EvidenceHopContribution, ...]
    metadata: Mapping[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _validate_unit_interval(self.per_hop_decay, "per_hop_decay")
        _validate_unit_interval(self.final_confidence, "final_confidence")
        object.__setattr__(self, "warnings", tuple(self.warnings))
        object.__setattr__(self, "topology_path", tuple(self.topology_path))
        object.__setattr__(self, "contributions", tuple(self.contributions))
        object.__setattr__(self, "metadata", MappingProxyType(dict(self.metadata)))

    @property
    def audit_metadata(self) -> Mapping[str, object]:
        """Return cascade and blind-voting compatible result metadata."""

        return MappingProxyType(
            {
                "chain_id": self.chain_id,
                "tenant_id": self.tenant_id,
                "root_id": self.root_id,
                "target_id": self.target_id,
                "hop_count": self.hop_count,
                "per_hop_decay": self.per_hop_decay,
                "final_confidence": self.final_confidence,
                "is_valid": self.is_valid,
                "warnings": self.warnings,
                "topology_path": self.topology_path,
                "contributions": tuple(
                    contribution.audit_metadata for contribution in self.contributions
                ),
                "metadata": self.metadata,
                "evidence_chain_contract": "evidence-chain-confidence/v1",
            }
        )

    @property
    def claim_chain_metadata(self) -> Mapping[str, object]:
        """Return a compact claim-chain payload for audit ingestion."""

        return MappingProxyType(
            {
                "tenant_id": self.tenant_id,
                "owner_type": "evidence_chain",
                "owner_id": self.chain_id,
                "source_type": "provenance_graph_topology",
                "source_event_id": self.chain_id,
                "root_id": self.root_id,
                "target_id": self.target_id,
                "confidence": self.final_confidence,
                "is_valid": self.is_valid,
                "hop_count": self.hop_count,
                "topology_path": self.topology_path,
            }
        )


def evidence_chain(
    *,
    tenant_id: str,
    root_id: str,
    target_id: str,
    hops: Iterable[EvidenceHop] = (),
    chain_id: str = "",
    metadata: Mapping[str, object] | None = None,
) -> EvidenceChain:
    """Create a validated evidence chain from iterable hop input."""

    return EvidenceChain(
        tenant_id=tenant_id,
        root_id=root_id,
        target_id=target_id,
        hops=tuple(hops),
        chain_id=chain_id,
        metadata=MappingProxyType(dict(metadata or {})),
    )


def compute_evidence_chain_confidence(
    chain: EvidenceChain,
    config: EvidenceChainConfig | None = None,
) -> EvidenceChainConfidenceResult:
    """Compute confidence from evidence-hop topology and per-hop decay.

    Args:
        chain: Ordered provenance graph path to score.
        config: Optional scoring configuration. Defaults to ``EvidenceChainConfig``.

    Returns:
        Audit-ready result with final confidence, per-hop contributions, topology,
        validity, and warnings.
    """

    resolved_config = config or EvidenceChainConfig()
    warnings = _topology_warnings(chain)
    if not chain.hops:
        final_confidence = resolved_config.empty_chain_confidence
        if chain.root_id != chain.target_id:
            warnings = (*warnings, "empty_chain_without_target_evidence")
        return EvidenceChainConfidenceResult(
            chain_id=chain.chain_id,
            tenant_id=chain.tenant_id,
            root_id=chain.root_id,
            target_id=chain.target_id,
            hop_count=0,
            per_hop_decay=resolved_config.per_hop_decay,
            final_confidence=final_confidence,
            is_valid=not warnings,
            warnings=warnings,
            topology_path=chain.topology_path,
            contributions=(),
            metadata={"input_metadata": chain.metadata},
        )

    cumulative_confidence = 1.0
    contributions: list[EvidenceHopContribution] = []
    for hop in chain.ordered_hops:
        contribution = hop.confidence * resolved_config.per_hop_decay
        cumulative_confidence *= contribution
        contributions.append(
            EvidenceHopContribution(
                hop_id=hop.hop_id,
                source_id=hop.source_id,
                target_id=hop.target_id,
                relation_type=hop.relation_type,
                sequence=hop.sequence,
                hop_confidence=hop.confidence,
                decay_factor=resolved_config.per_hop_decay,
                contribution=contribution,
                cumulative_confidence=_clamp_confidence(cumulative_confidence),
                evidence_id=hop.evidence_id,
            )
        )

    final_confidence = 0.0 if warnings else _clamp_confidence(cumulative_confidence)
    return EvidenceChainConfidenceResult(
        chain_id=chain.chain_id,
        tenant_id=chain.tenant_id,
        root_id=chain.root_id,
        target_id=chain.target_id,
        hop_count=len(chain.hops),
        per_hop_decay=resolved_config.per_hop_decay,
        final_confidence=final_confidence,
        is_valid=not warnings,
        warnings=warnings,
        topology_path=chain.topology_path,
        contributions=tuple(contributions),
        metadata={
            "input_metadata": chain.metadata,
            "hop_ids": tuple(hop.hop_id for hop in chain.hops),
        },
    )


def stable_evidence_chain_id(chain: EvidenceChain) -> str:
    """Return a stable UUIDv5 chain id from ordered topology fields."""

    return _stable_id(
        "evidence-chain",
        chain.tenant_id,
        chain.root_id,
        chain.target_id,
        *(
            f"{hop.source_id}>{hop.target_id}:{hop.relation_type}:{hop.sequence}:{hop.evidence_id or ''}"
            for hop in chain.hops
        ),
    )


def _topology_warnings(chain: EvidenceChain) -> tuple[str, ...]:
    warnings: list[str] = []
    if chain.hops and chain.hops[0].source_id != chain.root_id:
        warnings.append("first_hop_source_mismatch")
    if chain.hops and chain.hops[-1].target_id != chain.target_id:
        warnings.append("last_hop_target_mismatch")
    for previous, current in zip(chain.hops, chain.hops[1:], strict=False):
        if previous.target_id != current.source_id:
            warnings.append("disconnected_hop_topology")
            break
    return tuple(warnings)


def _stable_id(prefix: str, *parts: str) -> str:
    return f"{prefix}:{uuid5(NAMESPACE_URL, ':'.join(parts))}"


def _validate_required_text(value: object, field_name: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} is required")


def _validate_unit_interval(value: float, field_name: str) -> None:
    if value < 0.0 or value > 1.0:
        raise ValueError(f"{field_name} must be between 0.0 and 1.0")


def _clamp_confidence(value: float) -> float:
    return max(0.0, min(1.0, float(value)))
