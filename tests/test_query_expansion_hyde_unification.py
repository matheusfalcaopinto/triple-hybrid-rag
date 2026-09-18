"""Focused tests for unified Query Expansion and HyDE generation."""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path
from typing import Any, cast

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_module(module_name: str, relative_path: str) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, REPO_ROOT / relative_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load {relative_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


retrieval_package = types.ModuleType("triple_hybrid_rag.retrieval")
retrieval_package.__path__ = [str(REPO_ROOT / "src" / "triple_hybrid_rag" / "retrieval")]
sys.modules.setdefault("triple_hybrid_rag.retrieval", retrieval_package)

query_expansion_module = _load_module(
    "triple_hybrid_rag.retrieval.query_expansion",
    "src/triple_hybrid_rag/retrieval/query_expansion.py",
)
hyde_module = _load_module(
    "triple_hybrid_rag.retrieval.hyde",
    "src/triple_hybrid_rag/retrieval/hyde.py",
)

QueryExpander = query_expansion_module.QueryExpander
QueryExpansionConfig = query_expansion_module.QueryExpansionConfig
HyDEGenerator = hyde_module.HyDEGenerator
HyDEConfig = hyde_module.HyDEConfig


class _FakeCompletions:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        return {"choices": [{"message": {"content": json.dumps(self.payload)}}]}


class _FakeClient:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.completions = _FakeCompletions(payload)
        self.chat = types.SimpleNamespace(completions=self.completions)


def _config() -> types.SimpleNamespace:
    return types.SimpleNamespace(
        openai_api_key="test-key", openai_base_url="https://localhost:8087/v1"
    )


@pytest.mark.asyncio
async def test_unified_generation_returns_expansions_and_hypothetical_in_one_call() -> None:
    client = _FakeClient(
        {
            "expanded_queries": ["refund window", "return policy"],
            "sub_queries": ["refund exceptions"],
            "hypothetical_document": "Customers can request refunds within thirty days.",
        }
    )
    expander = QueryExpander(
        config=cast(Any, _config()),
        expansion_config=QueryExpansionConfig(max_expansions=3, max_tokens=80),
        client=client,
    )

    result = await expander.generate_unified(
        "What is the refund policy?",
        intent="factual",
        num_expansions=2,
        num_sub_queries=1,
    )

    assert result.expanded_queries == ["refund window", "return policy"]
    assert result.sub_queries == ["refund exceptions"]
    assert result.hypothetical_document == "Customers can request refunds within thirty days."
    assert result.metadata["unified_generation"] is True
    assert len(client.completions.calls) == 1
    assert client.completions.calls[0]["response_format"] == {"type": "json_object"}


@pytest.mark.asyncio
async def test_unified_generation_cache_reuses_output_without_provider_call() -> None:
    client = _FakeClient(
        {
            "expanded_queries": ["cached query"],
            "sub_queries": [],
            "hypothetical_document": "Cached hypothetical document.",
        }
    )
    expander = QueryExpander(
        config=cast(Any, _config()),
        expansion_config=QueryExpansionConfig(cache_enabled=True, max_expansions=2),
        client=client,
    )

    first = await expander.generate_unified("cache this query")
    second = await expander.generate_unified("cache this query")

    assert first.cache_hit is False
    assert second.cache_hit is True
    assert second.expanded_queries == ["cached query"]
    assert len(client.completions.calls) == 1


@pytest.mark.asyncio
async def test_unified_generation_enforces_expansion_and_text_limits() -> None:
    client = _FakeClient(
        {
            "expanded_queries": ["query one", "query two", "query three"],
            "sub_queries": ["sub one", "sub two", "sub three"],
            "hypothetical_document": "x" * 200,
        }
    )
    expander = QueryExpander(
        config=cast(Any, _config()),
        expansion_config=QueryExpansionConfig(
            max_expansions=2, max_tokens=5, max_hypothetical_chars=100
        ),
        client=client,
    )

    result = await expander.generate_unified(
        "limit generated output",
        num_expansions=1,
        num_sub_queries=2,
    )

    assert result.expanded_queries == ["query one"]
    assert result.sub_queries == ["sub one"]
    assert result.hypothetical_document == "x" * 20
    assert client.completions.calls[0]["max_tokens"] == 5


@pytest.mark.asyncio
async def test_hyde_generator_uses_unified_generation_and_cache() -> None:
    client = _FakeClient(
        {
            "expanded_queries": ["ignored expansion"],
            "sub_queries": ["ignored sub-query"],
            "hypothetical_document": "Unified HyDE document.",
        }
    )
    generator = HyDEGenerator(
        config=cast(Any, _config()),
        hyde_config=HyDEConfig(cache_enabled=True, max_tokens=20),
        client=client,
    )

    first = await generator.generate("What is HyDE?", intent="factual")
    second = await generator.generate("What is HyDE?", intent="factual")

    assert first.hypothetical_documents == ["Unified HyDE document."]
    assert second.cache_hit is True
    assert first.metadata["unified_generation"] is True
    assert len(client.completions.calls) == 1


@pytest.mark.asyncio
async def test_missing_or_disabled_provider_uses_safe_local_fallback() -> None:
    expander = QueryExpander(
        config=cast(Any, _config()),
        expansion_config=QueryExpansionConfig(enabled=True),
        client=None,
    )
    expander._client = None

    unified = await expander.generate_unified("no provider query")
    disabled_hyde = HyDEGenerator(
        config=cast(Any, _config()),
        hyde_config=HyDEConfig(enabled=False),
        client=None,
    )
    hyde_result = await disabled_hyde.generate("disabled query")

    assert unified.expanded_queries == []
    assert unified.hypothetical_document == "no provider query"
    assert unified.error is not None
    assert hyde_result.hypothetical_documents == ["disabled query"]
    assert hyde_result.metadata["hyde_disabled"] is True


def test_capability_registry_marks_unified_generation_gated() -> None:
    capabilities = _load_module(
        "triple_hybrid_rag.capabilities",
        "src/triple_hybrid_rag/capabilities.py",
    )

    for capability_id in ("hyde", "query_expansion"):
        definition = capabilities.CAPABILITY_REGISTRY[capability_id]
        assert definition.lifecycle_state.value == "implemented_gated"
        assert definition.metadata["eval_gate_evidence_status"] == "passing"
        assert definition.metadata["eval_gate_evidence_source"] == (
            "tests/test_query_expansion_hyde_unification.py"
        )
        assert definition.metadata["unified_generation_path"] == "QueryExpander.generate_unified"
