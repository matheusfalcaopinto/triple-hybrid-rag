from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import pytest


def _load_evidence_chain_module() -> ModuleType:
    module_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "triple_hybrid_rag"
        / "graph"
        / "evidence_chain.py"
    )
    spec = importlib.util.spec_from_file_location(
        "triple_hybrid_rag.graph.evidence_chain", module_path
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


evidence_chain_module = _load_evidence_chain_module()
EvidenceChain = cast(Any, evidence_chain_module).EvidenceChain
EvidenceChainConfig = cast(Any, evidence_chain_module).EvidenceChainConfig
EvidenceHop = cast(Any, evidence_chain_module).EvidenceHop
compute_evidence_chain_confidence = cast(
    Any, evidence_chain_module
).compute_evidence_chain_confidence
evidence_chain = cast(Any, evidence_chain_module).evidence_chain


def test_single_hop_confidence_multiplies_hop_by_decay() -> None:
    chain = evidence_chain(
        tenant_id="tenant-a",
        root_id="claim-root",
        target_id="claim-target",
        hops=(
            _hop("claim-root", "claim-target", confidence=0.8, evidence_id="source-doc-1"),
        ),
    )

    result = compute_evidence_chain_confidence(chain, EvidenceChainConfig(per_hop_decay=0.9))

    assert result.is_valid is True
    assert result.hop_count == 1
    assert result.final_confidence == pytest.approx(0.8 * 0.9)
    assert result.contributions[0].contribution == pytest.approx(0.72)
    assert result.contributions[0].cumulative_confidence == pytest.approx(0.72)


def test_multi_hop_decay_math_compounds_per_hop_deterministically() -> None:
    chain = evidence_chain(
        tenant_id="tenant-a",
        root_id="root",
        target_id="leaf",
        hops=(
            _hop("root", "middle", confidence=0.9, sequence=0),
            _hop("middle", "leaf", confidence=0.5, sequence=1),
        ),
    )

    result = compute_evidence_chain_confidence(chain, EvidenceChainConfig(per_hop_decay=0.8))

    expected = 0.9 * 0.8 * 0.5 * 0.8

    assert result.final_confidence == pytest.approx(expected)
    assert [item.sequence for item in result.contributions] == [0, 1]
    assert [item.cumulative_confidence for item in result.contributions] == pytest.approx(
        [0.72, expected]
    )


def test_zero_and_low_confidence_hops_reduce_final_confidence() -> None:
    zero_chain = evidence_chain(
        tenant_id="tenant-a",
        root_id="root",
        target_id="leaf",
        hops=(
            _hop("root", "middle", confidence=0.3),
            _hop("middle", "leaf", confidence=0.0),
        ),
    )
    low_chain = evidence_chain(
        tenant_id="tenant-a",
        root_id="root",
        target_id="leaf",
        hops=(
            _hop("root", "middle", confidence=0.1),
            _hop("middle", "leaf", confidence=0.2),
        ),
    )

    zero_result = compute_evidence_chain_confidence(zero_chain)
    low_result = compute_evidence_chain_confidence(low_chain, EvidenceChainConfig(per_hop_decay=0.5))

    assert zero_result.final_confidence == 0.0
    assert zero_result.is_valid is True
    assert low_result.final_confidence == pytest.approx(0.1 * 0.5 * 0.2 * 0.5)


def test_invalid_confidence_bounds_are_rejected() -> None:
    with pytest.raises(ValueError, match="confidence"):
        _hop("root", "leaf", confidence=-0.01)

    with pytest.raises(ValueError, match="confidence"):
        _hop("root", "leaf", confidence=1.01)


def test_invalid_decay_bounds_are_rejected() -> None:
    with pytest.raises(ValueError, match="per_hop_decay"):
        EvidenceChainConfig(per_hop_decay=-0.01)

    with pytest.raises(ValueError, match="per_hop_decay"):
        EvidenceChainConfig(per_hop_decay=1.01)


def test_empty_chain_returns_deterministic_invalid_result_for_missing_target_evidence() -> None:
    chain = evidence_chain(
        tenant_id="tenant-a",
        root_id="root",
        target_id="leaf",
        hops=(),
    )

    result = compute_evidence_chain_confidence(
        chain, EvidenceChainConfig(per_hop_decay=0.8, empty_chain_confidence=0.0)
    )

    assert result.hop_count == 0
    assert result.final_confidence == 0.0
    assert result.is_valid is False
    assert result.warnings == ("empty_chain_without_target_evidence",)
    assert result.topology_path == ("root",)
    assert result.contributions == ()


def test_empty_chain_for_same_root_and_target_can_be_valid_with_configured_confidence() -> None:
    chain = evidence_chain(
        tenant_id="tenant-a",
        root_id="claim-1",
        target_id="claim-1",
        hops=(),
    )

    result = compute_evidence_chain_confidence(
        chain, EvidenceChainConfig(per_hop_decay=0.7, empty_chain_confidence=1.0)
    )

    assert result.is_valid is True
    assert result.final_confidence == 1.0
    assert result.warnings == ()


def test_disconnected_topology_is_flagged_and_not_trusted() -> None:
    chain = evidence_chain(
        tenant_id="tenant-a",
        root_id="root",
        target_id="leaf",
        hops=(
            _hop("root", "first", confidence=0.9),
            _hop("unrelated", "leaf", confidence=0.9),
        ),
    )

    result = compute_evidence_chain_confidence(chain, EvidenceChainConfig(per_hop_decay=0.9))

    assert result.is_valid is False
    assert result.final_confidence == 0.0
    assert result.warnings == ("disconnected_hop_topology",)
    assert result.topology_path == ("root", "first", "leaf")
    assert result.contributions[-1].cumulative_confidence == pytest.approx(0.9 * 0.9 * 0.9 * 0.9)


def test_supplied_order_controls_topology_and_stable_chain_id() -> None:
    first = _hop("root", "middle", confidence=0.9, sequence=2, evidence_id="ev-a")
    second = _hop("middle", "leaf", confidence=0.8, sequence=1, evidence_id="ev-b")
    chain = evidence_chain(
        tenant_id="tenant-a",
        root_id="root",
        target_id="leaf",
        hops=(first, second),
    )
    repeated_chain = evidence_chain(
        tenant_id="tenant-a",
        root_id="root",
        target_id="leaf",
        hops=(first, second),
    )
    reordered_chain = evidence_chain(
        tenant_id="tenant-a",
        root_id="root",
        target_id="leaf",
        hops=(second, first),
    )

    result = compute_evidence_chain_confidence(chain)

    assert [item.evidence_id for item in result.contributions] == ["ev-a", "ev-b"]
    assert chain.chain_id == repeated_chain.chain_id
    assert reordered_chain.chain_id != chain.chain_id
    assert compute_evidence_chain_confidence(reordered_chain).warnings == (
        "first_hop_source_mismatch",
        "last_hop_target_mismatch",
        "disconnected_hop_topology",
    )


def test_result_shape_is_downstream_audit_compatible() -> None:
    chain = evidence_chain(
        tenant_id="tenant-a",
        root_id="root",
        target_id="leaf",
        hops=(
            _hop("root", "leaf", confidence=0.75, relation_type="derived_from"),
        ),
        metadata={"source": "unit-test"},
    )

    result = compute_evidence_chain_confidence(chain, EvidenceChainConfig(per_hop_decay=0.8))
    audit = result.audit_metadata
    claim_chain = result.claim_chain_metadata

    assert audit["evidence_chain_contract"] == "evidence-chain-confidence/v1"
    assert audit["chain_id"] == chain.chain_id
    assert audit["hop_count"] == 1
    assert audit["final_confidence"] == pytest.approx(0.6)
    assert audit["is_valid"] is True
    assert audit["warnings"] == ()
    assert audit["topology_path"] == ("root", "leaf")
    assert audit["contributions"][0]["relation_type"] == "derived_from"
    assert claim_chain == {
        "tenant_id": "tenant-a",
        "owner_type": "evidence_chain",
        "owner_id": chain.chain_id,
        "source_type": "provenance_graph_topology",
        "source_event_id": chain.chain_id,
        "root_id": "root",
        "target_id": "leaf",
        "confidence": pytest.approx(0.6),
        "is_valid": True,
        "hop_count": 1,
        "topology_path": ("root", "leaf"),
    }


def test_chain_rejects_cross_tenant_hops() -> None:
    with pytest.raises(ValueError, match="tenant_id"):
        EvidenceChain(
            tenant_id="tenant-a",
            root_id="root",
            target_id="leaf",
            hops=(
                EvidenceHop(
                    tenant_id="tenant-b",
                    source_id="root",
                    target_id="leaf",
                    confidence=1.0,
                ),
            ),
        )


def _hop(
    source_id: str,
    target_id: str,
    *,
    confidence: float,
    tenant_id: str = "tenant-a",
    relation_type: str = "supports",
    evidence_id: str | None = None,
    sequence: int = 0,
) -> Any:
    return EvidenceHop(
        tenant_id=tenant_id,
        source_id=source_id,
        target_id=target_id,
        relation_type=relation_type,
        confidence=confidence,
        evidence_id=evidence_id,
        sequence=sequence,
        metadata={"source": "unit-test"},
    )
