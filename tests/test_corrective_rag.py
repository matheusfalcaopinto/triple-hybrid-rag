"""Focused no-network tests for hardened Corrective RAG."""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from triple_hybrid_rag.capabilities import CAPABILITY_REGISTRY, CapabilityLifecycle, GateStatus
from triple_hybrid_rag.evaluation.harness import latest_gate_status, run_feature_eval

REPO_ROOT = Path(__file__).resolve().parents[1]
CORRECTIVE_RAG_PATH = REPO_ROOT / "src" / "triple_hybrid_rag" / "retrieval" / "corrective_rag.py"


def _load_corrective_rag_module() -> Any:
    spec = importlib.util.spec_from_file_location("focused_corrective_rag_module", CORRECTIVE_RAG_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["focused_corrective_rag_module"] = module
    spec.loader.exec_module(module)
    return module


corrective_rag_module = _load_corrective_rag_module()
CorrectiveRAG = corrective_rag_module.CorrectiveRAG
CRAGConfig = corrective_rag_module.CRAGConfig
RetrievalQuality = corrective_rag_module.RetrievalQuality
CorrectionAction = corrective_rag_module.CorrectionAction


@dataclass(frozen=True)
class FakeChunk:
    """Minimal retrieved chunk shape for Corrective RAG tests."""

    doc_id: str
    text: str
    score: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)


async def _generate_answer(prompt: str) -> str:
    if "Rewrite this query" in prompt:
        return "refined query"
    if "Rate how relevant" in prompt:
        raise AssertionError("deterministic CRAG scoring should not call generator grading")
    return f"answer from {prompt[:32]}"


async def test_corrective_rag_scores_chunk_confidence_and_source_authority() -> None:
    async def retrieve(query: str) -> list[FakeChunk]:
        del query
        return [
            FakeChunk(
                doc_id="trusted",
                text="Python automation uses scripts for data analysis and workflow orchestration.",
                score=0.72,
                metadata={"source_authority": 1.0, "source": "docs"},
            ),
            FakeChunk(
                doc_id="unknown",
                text="Python automation is mentioned in a short note.",
                score=0.72,
                metadata={"source_authority": 0.3, "source": "blog"},
            ),
        ]

    crag = CorrectiveRAG(
        retrieve_fn=retrieve,
        generate_fn=_generate_answer,
        config=CRAGConfig(correct_threshold=0.6, ambiguous_threshold=0.35),
    )

    result = await crag.generate_with_correction("How does Python automation support data analysis?")

    confidences = result.assessment.chunk_confidences
    assert result.assessment.quality == RetrievalQuality.CORRECT
    assert len(confidences) == 2
    assert confidences[0].doc_id == "trusted"
    assert confidences[0].confidence > confidences[1].confidence
    assert confidences[0].source_authority == 1.0
    assert result.metadata["retrieval_confidence"] == result.assessment.confidence
    assert result.metadata["source_authority_weighted"] is True


async def test_corrective_rag_detects_contradictions_between_chunks() -> None:
    async def retrieve(query: str) -> list[FakeChunk]:
        del query
        return [
            FakeChunk(
                doc_id="a",
                text="Acme was founded in 2010 and is based in Seattle.",
                score=0.9,
                metadata={"source_authority": 1.0},
            ),
            FakeChunk(
                doc_id="b",
                text="Acme was founded in 2012 and is based in Seattle.",
                score=0.9,
                metadata={"source_authority": 0.9},
            ),
        ]

    crag = CorrectiveRAG(
        retrieve_fn=retrieve,
        generate_fn=_generate_answer,
        config=CRAGConfig(correct_threshold=0.6),
    )

    result = await crag.generate_with_correction("When was Acme founded?")

    assert result.assessment.contradictions
    finding = result.assessment.contradictions[0]
    assert finding.kind == "conflicting_year"
    assert set(finding.doc_ids) == {"a", "b"}
    assert result.metadata["contradiction_count"] == 1
    assert result.metadata["has_contradictions"] is True


async def test_corrective_rag_uses_injected_web_fallback_only_for_low_confidence() -> None:
    web_calls: list[dict[str, Any]] = []

    async def retrieve(query: str) -> list[FakeChunk]:
        del query
        return [FakeChunk(doc_id="bad", text="Ocean tides and lunar gravity.", score=0.1)]

    async def web_search(query: str, *, tenant_id: str, top_k: int) -> list[FakeChunk]:
        web_calls.append({"query": query, "tenant_id": tenant_id, "top_k": top_k})
        return [FakeChunk(doc_id="web", text="Python automation supports data analysis.", score=0.8)]

    crag = CorrectiveRAG(
        retrieve_fn=retrieve,
        generate_fn=_generate_answer,
        web_search_fn=web_search,
        config=CRAGConfig(
            correct_threshold=0.7,
            ambiguous_threshold=0.4,
            enable_query_refinement=False,
            enable_web_search=True,
            web_search_top_k=2,
            web_search_tenant_id="tenant-a",
        ),
    )

    result = await crag.generate_with_correction("How does Python automation support data analysis?")

    assert result.correction_applied is True
    assert result.assessment.action == CorrectionAction.WEB_SEARCH
    assert [chunk.doc_id for chunk in result.used_documents] == ["web"]
    assert web_calls == [{"query": result.query, "tenant_id": "tenant-a", "top_k": 2}]
    assert result.metadata["web_search_trace"]["outputs"]["result_count"] == 1


async def test_corrective_rag_safe_default_disables_live_fallback() -> None:
    async def retrieve(query: str) -> list[FakeChunk]:
        del query
        return [FakeChunk(doc_id="bad", text="Ocean tides and lunar gravity.", score=0.1)]

    async def web_search(*args: Any, **kwargs: Any) -> list[FakeChunk]:
        del args, kwargs
        raise AssertionError("web fallback must be disabled unless explicitly enabled")

    crag = CorrectiveRAG(
        retrieve_fn=retrieve,
        generate_fn=_generate_answer,
        web_search_fn=web_search,
        config=CRAGConfig(enable_query_refinement=False),
    )

    result = await crag.generate_with_correction("How does Python automation support data analysis?")

    assert result.correction_applied is True
    assert result.assessment.action == CorrectionAction.KNOWLEDGE_ONLY
    assert result.used_documents == []
    assert "web_search_trace" not in result.metadata


def test_corrective_rag_capability_is_production_ready_with_evidence_metadata() -> None:
    capability = CAPABILITY_REGISTRY["corrective_rag"]

    assert capability.lifecycle_state == CapabilityLifecycle.PRODUCTION_READY
    assert capability.rollback_state == CapabilityLifecycle.IMPLEMENTED_DISABLED
    assert capability.metadata is not None
    assert capability.metadata["safe_default"] == "disabled_or_eval_gated_no_network_fallback"
    assert capability.metadata["eval_gate_evidence_status"] == GateStatus.PASSING.value
    assert capability.metadata["eval_gate_evidence_source"] == "tests/test_corrective_rag.py"
    assert capability.metadata["evidence_file"] == ".sisyphus/evidence/task-7.7-corrective-rag.txt"
    assert "disable rag_corrective_rag_enabled" in capability.metadata["rollback_metadata"]


def test_corrective_rag_deterministic_feature_eval_publishes_answer_quality_gate() -> None:
    metrics = run_feature_eval("corrective_rag", {"rag_corrective_rag_enabled": "true"})

    assert metrics["pass"] is True
    assert metrics["ndcg@5"] == 1.0

    from triple_hybrid_rag.evaluation.harness import published_eval_gates

    assert latest_gate_status(published_eval_gates())["eval.corrective_rag.answer_quality"] == "passing"
