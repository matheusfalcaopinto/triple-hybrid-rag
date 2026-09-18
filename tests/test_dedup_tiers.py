from __future__ import annotations

import importlib.util
import sys
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType
from typing import cast

import pytest

from triple_hybrid_rag.config import RAGConfig


def _load_dedup_module() -> ModuleType:
    module_path = (
        Path(__file__).resolve().parents[1] / "src" / "triple_hybrid_rag" / "ingestion" / "dedup.py"
    )
    spec = importlib.util.spec_from_file_location("dedup_under_test", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Unable to load dedup module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


dedup_module = _load_dedup_module()
DedupConfig = dedup_module.DedupConfig
DedupDocument = dedup_module.DedupDocument
DedupMatch = dedup_module.DedupMatch
DedupOrchestrator = dedup_module.DedupOrchestrator
DedupTier = dedup_module.DedupTier


class FakeSemanticStore:
    def __init__(self, matches: Sequence[DedupMatch]) -> None:
        self.matches = list(matches)
        self.calls: list[tuple[str, float, int]] = []

    async def find_semantic_duplicates(
        self,
        *,
        tenant_id: str,
        embedding: Sequence[float],
        threshold: float,
        limit: int,
    ) -> Sequence[DedupMatch]:
        self.calls.append((tenant_id, threshold, limit))
        return [match for match in self.matches if match.score >= threshold][:limit]


def _document(document_id: str, text: str, tenant_id: str = "tenant-a") -> object:
    return cast(object, DedupDocument(document_id=document_id, tenant_id=tenant_id, text=text))


@pytest.mark.asyncio
async def test_tier1_catches_exact_sha256_duplicate() -> None:
    orchestrator = DedupOrchestrator(config=DedupConfig(tier2_enabled=False))
    first = _document("doc-1", "identical body")
    second = _document("doc-2", "identical body")

    first_decision = await orchestrator.check_and_record(first)
    second_decision = await orchestrator.check(second)

    assert first_decision.should_ingest is True
    assert second_decision.should_ingest is False
    assert second_decision.tier == DedupTier.TIER_1_EXACT_HASH
    assert second_decision.match is not None
    assert second_decision.match.document_id == "doc-1"
    assert second_decision.match.score == 1.0


@pytest.mark.asyncio
async def test_tier2_catches_ninety_percent_similar_rewrite_without_required_datasketch() -> None:
    orchestrator = DedupOrchestrator(
        config=DedupConfig(tier2_threshold=0.80, tier3_enabled=False),
    )
    original = _document("doc-1", "alpha beta gamma delta epsilon zeta eta theta iota kappa")
    rewrite = _document("doc-2", "alpha beta gamma delta epsilon zeta eta theta iota lambda")

    await orchestrator.check_and_record(original)
    decision = await orchestrator.check(rewrite)

    assert decision.should_ingest is False
    assert decision.tier == DedupTier.TIER_2_MINHASH
    assert decision.match is not None
    assert decision.match.document_id == "doc-1"
    assert decision.match.score == pytest.approx(9 / 11)


@pytest.mark.asyncio
async def test_tier3_catches_semantic_duplicate_through_injected_vector_seam() -> None:
    semantic_store = FakeSemanticStore(
        [
            DedupMatch(
                document_id="semantic-doc",
                tenant_id="tenant-a",
                tier=DedupTier.TIER_3_SEMANTIC,
                score=0.94,
                reason="pgvector cosine similarity match",
            )
        ]
    )
    orchestrator = DedupOrchestrator(
        config=DedupConfig(tier1_enabled=False, tier2_enabled=False, tier3_enabled=True),
        semantic_store=semantic_store,
    )

    decision = await orchestrator.check(
        DedupDocument(
            document_id="incoming",
            tenant_id="tenant-a",
            text="different wording",
            embedding=[0.1, 0.2, 0.3],
        )
    )

    assert decision.should_ingest is False
    assert decision.tier == DedupTier.TIER_3_SEMANTIC
    assert decision.match is not None
    assert decision.match.document_id == "semantic-doc"
    assert semantic_store.calls == [("tenant-a", 0.90, 5)]


@pytest.mark.asyncio
async def test_disabled_or_fallback_preserves_ingest_when_datasketch_missing_or_feature_disabled() -> (
    None
):
    disabled = DedupOrchestrator(config=DedupConfig(enabled=False))
    disabled_decision = await disabled.check(_document("doc-disabled", "same body"))

    assert disabled_decision.should_ingest is True
    assert disabled_decision.tier == DedupTier.DISABLED
    assert disabled_decision.reason == "deduplication disabled"

    fallback = DedupOrchestrator(config=DedupConfig(tier1_enabled=False, tier2_enabled=True))
    fallback._datasketch_checked = True
    fallback._datasketch_module = None
    fallback._datasketch_available = False
    await fallback.check_and_record(_document("doc-1", "alpha beta gamma delta epsilon"))
    unique_decision = await fallback.check(_document("doc-2", "zeta eta theta iota kappa"))

    assert unique_decision.should_ingest is True
    assert unique_decision.tier == DedupTier.UNIQUE
    assert unique_decision.fallback_used is True
    assert fallback.datasketch_available is False


@pytest.mark.asyncio
async def test_missing_dep_semantic_tier_without_store_preserves_ingest() -> None:
    orchestrator = DedupOrchestrator(
        config=DedupConfig(tier1_enabled=False, tier2_enabled=False, tier3_enabled=True),
    )

    decision = await orchestrator.check(
        DedupDocument(
            document_id="doc-1",
            tenant_id="tenant-a",
            text="semantic candidate",
            embedding=[1.0, 0.0],
        )
    )

    assert decision.should_ingest is True
    assert decision.tier == DedupTier.UNIQUE


@pytest.mark.asyncio
async def test_tenant_isolation_prevents_cross_tenant_duplicate_leakage() -> None:
    orchestrator = DedupOrchestrator(config=DedupConfig(tier2_threshold=0.80))
    await orchestrator.check_and_record(_document("doc-a", "alpha beta gamma delta", "tenant-a"))

    tenant_b_decision = await orchestrator.check(
        _document("doc-b", "alpha beta gamma delta", "tenant-b")
    )
    tenant_a_decision = await orchestrator.check(
        _document("doc-a-2", "alpha beta gamma delta", "tenant-a")
    )

    assert tenant_b_decision.should_ingest is True
    assert tenant_b_decision.tier == DedupTier.UNIQUE
    assert tenant_a_decision.should_ingest is False
    assert tenant_a_decision.match is not None
    assert tenant_a_decision.match.tenant_id == "tenant-a"


def test_config_fields_drive_dedup_config_without_infrastructure() -> None:
    config = RAGConfig(
        _env_file=None,
        rag_dedup_enabled=False,
        rag_dedup_tier2_threshold=0.75,
        rag_dedup_tier3_enabled=True,
        rag_dedup_semantic_limit=3,
    )

    dedup_config = DedupConfig.from_rag_config(config)

    assert dedup_config.enabled is False
    assert dedup_config.tier2_threshold == 0.75
    assert dedup_config.tier3_enabled is True
    assert dedup_config.semantic_limit == 3
