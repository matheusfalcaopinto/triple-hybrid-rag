from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.contracts import WebSearchProviderProtocol, WebSearchResult
from triple_hybrid_rag.providers import (
    FACTORY_WEB_SEARCH,
    build_test_provider_registry,
    create_provider,
)
from triple_hybrid_rag.web_search import FakeWebSearchProvider, query_hash


def _load_corrective_rag_module() -> ModuleType:
    module_path = (
        Path(__file__).parents[2] / "src" / "triple_hybrid_rag" / "retrieval" / "corrective_rag.py"
    )
    spec = importlib.util.spec_from_file_location("test_web_search_corrective_rag", module_path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_corrective_rag = _load_corrective_rag_module()
CRAGConfig = _corrective_rag.CRAGConfig
CorrectionAction = _corrective_rag.CorrectionAction
CorrectiveRAG = _corrective_rag.CorrectiveRAG


@pytest.mark.asyncio
async def test_fake_web_search_provider_returns_bounded_contract_records() -> None:
    provider = FakeWebSearchProvider(result_cap=2)

    results = await provider.search("refund policy", tenant_id="tenant-a", top_k=99)

    assert isinstance(provider, WebSearchProviderProtocol)
    assert len(results) == 2
    assert all(isinstance(result, WebSearchResult) for result in results)
    assert results[0].provider == "fake"
    assert results[0].metadata["query_hash"] == query_hash("refund policy")
    assert "refund policy" not in str(provider.last_audit)
    assert "refund policy" not in str([result.to_dict() for result in results])


@pytest.mark.asyncio
async def test_default_web_search_factory_is_disabled() -> None:
    provider: Any = create_provider(FACTORY_WEB_SEARCH, config=RAGConfig())

    results = await provider.search("raw query", tenant_id="tenant-a", top_k=3)

    assert provider.capabilities.provider_name == "disabled"
    assert provider.capabilities.requires_network is False
    assert results == []
    assert "raw query" not in str(provider.last_audit)


@pytest.mark.asyncio
async def test_explicit_fake_web_search_factory_is_no_network_safe() -> None:
    provider: Any = create_provider(
        FACTORY_WEB_SEARCH,
        provider_name="fake",
        config=RAGConfig(),
        registry=build_test_provider_registry(),
    )

    results = await provider.search("tenant query", tenant_id="tenant-a", top_k=2)

    assert provider.capabilities.provider_name == "fake"
    assert provider.capabilities.requires_network is False
    assert len(results) == 2
    assert all(result.tenant_id == "tenant-a" for result in results)


@pytest.mark.asyncio
async def test_corrective_rag_uses_enabled_fake_web_provider() -> None:
    async def retrieve(_query: str) -> list[object]:
        return []

    async def generate(prompt: str) -> str:
        if "Rate how relevant" in prompt:
            return "0"
        return "answer from supplied context"

    provider = FakeWebSearchProvider(result_cap=2)
    crag = CorrectiveRAG(
        retrieve_fn=retrieve,
        generate_fn=generate,
        web_search_fn=provider.search,
        config=CRAGConfig(
            enable_web_search=True,
            enable_query_refinement=False,
            web_search_top_k=2,
            web_search_tenant_id="tenant-a",
            route_policy=("web_search",),
        ),
    )

    result = await crag.generate_with_correction("private user query")

    trace = result.metadata["web_search_trace"]
    assert result.assessment.action == CorrectionAction.WEB_SEARCH
    assert result.correction_applied is True
    assert len(result.used_documents) == 2
    assert trace["inputs"] == {"query_hash": query_hash("private user query")}
    assert trace["outputs"] == {"result_count": 2}
    assert "private user query" not in str(result.metadata)


@pytest.mark.asyncio
async def test_corrective_rag_does_not_call_web_search_without_policy_route() -> None:
    calls: list[str] = []

    async def retrieve(_query: str) -> list[object]:
        return []

    async def generate(_prompt: str) -> str:
        return "knowledge only"

    async def web_search(query: str, **_kwargs: object) -> list[object]:
        calls.append(query)
        return [object()]

    crag = CorrectiveRAG(
        retrieve_fn=retrieve,
        generate_fn=generate,
        web_search_fn=web_search,
        config=CRAGConfig(enable_web_search=True, route_policy=("knowledge_only",)),
    )

    result = await crag.generate_with_correction("do not search")

    assert calls == []
    assert result.used_documents == []
    assert "web_search_trace" not in result.metadata
