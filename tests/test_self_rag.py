"""Focused no-network tests for hardened Self-RAG reflection."""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import pytest

from triple_hybrid_rag.capabilities import CAPABILITY_REGISTRY, CapabilityLifecycle, GateStatus
from triple_hybrid_rag.evaluation.harness import latest_gate_status, run_feature_eval

REPO_ROOT = Path(__file__).resolve().parents[1]
SELF_RAG_PATH = REPO_ROOT / "src" / "triple_hybrid_rag" / "retrieval" / "self_rag.py"


def _load_self_rag_module() -> Any:
    spec = importlib.util.spec_from_file_location("focused_self_rag_module", SELF_RAG_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["focused_self_rag_module"] = module
    spec.loader.exec_module(module)
    return module


self_rag_module = _load_self_rag_module()
SelfRAG = self_rag_module.SelfRAG
SelfRAGConfig = self_rag_module.SelfRAGConfig
SelfRAGReflection = self_rag_module.SelfRAGReflection
ReflectionCheckResult = self_rag_module.ReflectionCheckResult
PassageEvaluation = self_rag_module.PassageEvaluation
RelevanceLevel = self_rag_module.RelevanceLevel


@dataclass(frozen=True)
class FakeDocument:
    """Minimal retrieved document shape for Self-RAG tests."""

    doc_id: str
    text: str


async def _retrieve_python(query: str) -> list[FakeDocument]:
    del query
    return [
        FakeDocument(
            doc_id="python",
            text="Python is a programming language used for automation and data analysis.",
        )
    ]


async def _generate_grounded(prompt: str) -> str:
    if "requires retrieving" in prompt:
        return "YES"
    if "Rate the relevance" in prompt:
        return "9"
    if "Evaluate how well" in prompt:
        return "FULLY_SUPPORTED"
    if "Revise this response" in prompt:
        return "Python is a programming language used for automation and data analysis."
    return "Python is a programming language used for automation and data analysis."


async def _retrieve_irrelevant(query: str) -> list[FakeDocument]:
    del query
    return [FakeDocument(doc_id="ocean", text="Ocean tides are influenced by lunar gravity.")]


async def _generate_ungrounded(prompt: str) -> str:
    if "requires retrieving" in prompt:
        return "YES"
    if "Rate the relevance" in prompt:
        return "8"
    if "Evaluate how well" in prompt:
        return "FULLY_SUPPORTED"
    if "Revise this response" in prompt:
        return "The answer is not supported by the retrieved evidence."
    return "Python was invented on Mars and is powered by moon crystals."


async def test_self_rag_reflection_happy_path_is_structured_and_grounded() -> None:
    self_rag = SelfRAG(
        retrieve_fn=_retrieve_python,
        generate_fn=_generate_grounded,
        config=SelfRAGConfig(critique_threshold=0.6),
        enable_reflection_checks=True,
    )

    result = await self_rag.generate_with_reflection("What is Python used for?")

    reflection = result.metadata["reflection"]
    assert result.needs_revision is False
    assert result.critique_score >= 0.6
    assert reflection["reflection_mode"] == "deterministic_checkers"
    assert reflection["factuality"]["passed"] is True
    assert reflection["relevance"]["passed"] is True
    assert reflection["hallucination"]["passed"] is True


async def test_self_rag_flags_low_relevance_and_hallucination_for_revision() -> None:
    self_rag = SelfRAG(
        retrieve_fn=_retrieve_irrelevant,
        generate_fn=_generate_ungrounded,
        config=SelfRAGConfig(critique_threshold=0.8),
        enable_reflection_checks=True,
    )

    result = await self_rag.generate_with_reflection(
        "What Python automation data analysis uses are supported?"
    )

    reflection = result.metadata["reflection"]
    assert result.needs_revision is True
    assert result.metadata["revised"] is True
    assert reflection["factuality"]["passed"] is False
    assert reflection["relevance"]["passed"] is False
    assert reflection["hallucination"]["passed"] is False


async def test_self_rag_default_critique_uses_legacy_generator_path() -> None:
    prompts: list[str] = []

    async def generate(prompt: str) -> str:
        prompts.append(prompt)
        if "requires retrieving" in prompt:
            return "YES"
        if "Rate the relevance" in prompt:
            return "9"
        if "Evaluate how well" in prompt:
            return "FULLY_SUPPORTED"
        if "Critique this response" in prompt:
            return "Overall score: 9\nNo issues."
        return "Python is a programming language used for automation and data analysis."

    self_rag = SelfRAG(
        retrieve_fn=_retrieve_python,
        generate_fn=generate,
        config=SelfRAGConfig(critique_threshold=0.8),
    )

    result = await self_rag.generate_with_reflection("What is Python used for?")

    assert result.needs_revision is False
    assert result.critique_score == 0.9
    assert "reflection" not in result.metadata
    assert any("Critique this response" in prompt for prompt in prompts)


async def test_self_rag_critique_disabled_avoids_reflection_network_path() -> None:
    async def fail_if_called(
        *,
        query: str,
        response: str,
        passages: list[Any],
    ) -> Any:
        del query, response, passages
        raise AssertionError("reflection checker should not run when critique is disabled")

    self_rag = SelfRAG(
        retrieve_fn=_retrieve_python,
        generate_fn=_generate_grounded,
        config=SelfRAGConfig(enable_critique=False),
        factuality_checker=fail_if_called,
    )

    result = await self_rag.generate_with_reflection("What is Python used for?")

    assert result.response
    assert result.critique_score == 0.0
    assert "reflection" not in result.metadata


async def test_self_rag_accepts_pluggable_checker_injection() -> None:
    async def factuality_checker(
        *,
        query: str,
        response: str,
        passages: list[Any],
    ) -> Any:
        del query, response, passages
        return ReflectionCheckResult(score=0.1, passed=False, reason="forced failure")

    self_rag = SelfRAG(
        retrieve_fn=_retrieve_python,
        generate_fn=_generate_grounded,
        config=SelfRAGConfig(critique_threshold=0.5),
        factuality_checker=factuality_checker,
    )

    result = await self_rag.generate_with_reflection("What is Python used for?")

    assert result.needs_revision is True
    assert result.metadata["reflection"]["factuality"]["reason"] == "forced failure"


async def test_structured_output_provider_path_uses_validated_json() -> None:
    async def structured_provider(prompt: str) -> str:
        assert "Evaluate this Self-RAG answer as JSON" in prompt
        return """
        {
          "factuality_score": 0.92,
          "relevance_score": 0.88,
          "hallucination_score": 0.05,
          "feedback": "grounded",
          "metadata": {"source": "fake"}
        }
        """

    reflection = SelfRAGReflection(structured_provider=structured_provider)
    passages = [
        PassageEvaluation(
            passage_id="python",
            text="Python is a programming language.",
            relevance=RelevanceLevel.RELEVANT,
            relevance_score=1.0,
        )
    ]

    evaluation = await reflection.evaluate(
        query="What is Python?",
        response="Python is a programming language.",
        passages=cast(list[Any], passages),
    )

    assert evaluation.needs_revision is False
    assert evaluation.metadata["reflection_mode"] == "structured_output"
    assert evaluation.metadata["source"] == "fake"


def test_self_rag_capability_is_production_ready_with_evidence_metadata() -> None:
    capability = CAPABILITY_REGISTRY["self_rag"]

    assert capability.lifecycle_state == CapabilityLifecycle.PRODUCTION_READY
    assert capability.rollback_state == CapabilityLifecycle.IMPLEMENTED_DISABLED
    assert capability.metadata is not None
    assert capability.metadata["safe_default"] == "disabled_or_eval_gated_no_network_fallback"
    assert capability.metadata["eval_gate_evidence_status"] == GateStatus.PASSING.value
    assert capability.metadata["eval_gate_evidence_source"] == "tests/test_self_rag.py"
    assert capability.metadata["evidence_file"] == ".sisyphus/evidence/task-7.6-self-rag.txt"


def test_self_rag_feature_eval_requires_explicit_runtime_context() -> None:
    gate_status = latest_gate_status(self_rag_module.__dict__.get("_unused", ()) or [])
    assert gate_status == {}

    with pytest.raises(ValueError, match="explicit runtime_context"):
        run_feature_eval("self_rag", {"rag_self_rag_enabled": "true"})
