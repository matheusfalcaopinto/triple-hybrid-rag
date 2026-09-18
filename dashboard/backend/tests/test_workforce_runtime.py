from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, cast
from uuid import uuid4

import pytest

from dashboard.backend.workforce_runtime import (
    build_dashboard_workforce_executor,
    build_dashboard_workforce_tool_registry,
)
from triple_hybrid_rag.agents.workforce import WorkforceTask
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.types import QueryPlan, RetrievalResult, SearchChannel, SearchResult


class FakePool:
    def acquire(self) -> None:
        return None


class FakeLLMProvider:
    def __init__(self) -> None:
        self.prompts: list[str] = []

    async def generate(self, prompt: str, *, tenant_id: str, context: tuple[str, ...] = ()) -> str:
        self.prompts.append(prompt)
        assert tenant_id == "tenant-a"
        assert context == ("collection:docs",)
        if "Observation:" in prompt:
            return "Final Answer: hybrid evidence confirmed"
        return "Thought: retrieve evidence\nAction: hybrid_search\nAction Input: Aurora"


@dataclass
class FakeSearchItem:
    id: str = "doc-1"
    title: str = "Aurora"
    content: str = "Aurora evidence"
    score: float = 0.91
    channel: str = "lexical"
    metadata: dict[str, Any] = field(default_factory=lambda: {"source": "test"})


@dataclass
class FakeRetrievalResult:
    query: str
    results: list[FakeSearchItem]
    metadata: dict[str, Any]


class FakeRetrievalService:
    requests: list[Any] = []

    def __init__(self, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self.closed = False

    async def retrieve(self, request: Any) -> FakeRetrievalResult:
        self.__class__.requests.append(request)
        assert request.tenant_id == "tenant-a"
        assert request.collection == "docs"
        assert request.subject.subject_id == "user-a"
        assert request.subject.allowed_tenant_ids == ("tenant-a",)
        return FakeRetrievalResult(
            query=request.query,
            results=[
                FakeSearchItem(
                    id="code-1",
                    title="app.py",
                    content="def handler(): return 'Aurora'",
                    metadata={"source_type": "code", "file_path": "pkg/app.py"},
                ),
                FakeSearchItem(
                    id="doc-1",
                    title="manual.pdf",
                    content="Aurora manual evidence",
                    metadata={"source_type": "document", "file_type": "pdf"},
                ),
                FakeSearchItem(id="doc-2", title="overflow", metadata={"source_type": "document"}),
                FakeSearchItem(id="doc-3", title="overflow", metadata={"source_type": "document"}),
            ],
            metadata={"trace_id": "trace-1"},
        )

    async def close(self) -> None:
        self.closed = True


@pytest.mark.asyncio
async def test_workforce_search_preserves_canonical_text_and_occurrence_identity() -> None:
    chunk_id, document_id, occurrence_id = uuid4(), uuid4(), uuid4()
    result = SearchResult(
        chunk_id=chunk_id,
        parent_id=chunk_id,
        document_id=document_id,
        occurrence_id=occurrence_id,
        text="The synthetic evidence beacon is cerulean velociraptor.",
        final_score=0.85,
        source_channel=SearchChannel.SEMANTIC,
        metadata={"title": "Evidence", "tenant_id": "tenant-a"},
    )

    class CanonicalResultService(FakeRetrievalService):
        async def retrieve(self, request: Any) -> Any:
            return RetrievalResult(
                query=request.query,
                query_plan=QueryPlan(original_query=request.query),
                results=[result],
                metadata={"evidence": {"ev-1": {"occurrence_id": str(occurrence_id)}}},
            )

    registry = build_dashboard_workforce_tool_registry(
        config=cast(Any, RAGConfig)(_env_file=None, rag_config_toml_path=""),
        tenant_id="tenant-a",
        collection="docs",
        pool=FakePool(),
        subject_id="user-a",
        retrieval_service_factory=CanonicalResultService,
    )
    registered = registry.get("hybrid_search")
    payload = await registered.handler("evidence beacon")
    item = payload["results"][0]
    assert item["content"] == result.text
    assert item["id"] == item["chunk_id"] == str(chunk_id)
    assert item["document_id"] == str(document_id)
    assert item["occurrence_id"] == str(occurrence_id)
    assert item["score"] == 0.85
    assert item["channel"] == "semantic"
    assert payload["metadata"]["evidence"]["ev-1"]["occurrence_id"] == str(occurrence_id)


@pytest.mark.asyncio
async def test_dashboard_workforce_executor_uses_provider_runtime_and_real_search_tool() -> None:
    provider = FakeLLMProvider()
    config = RAGConfig.model_validate({}).model_copy(
        update={
            "rag_agentic_rag_enabled": True,
            "rag_agentic_rag_checkpointing_enabled": False,
            "rag_runtime_max_agent_steps": 3,
            "rag_runtime_max_api_calls": 3,
            "rag_runtime_max_llm_calls": 3,
            "rag_runtime_max_total_candidates": 16,
            "rag_runtime_max_latency_ms": 5000,
        }
    )
    executor = build_dashboard_workforce_executor(
        config=config,
        tenant_id="tenant-a",
        collection="docs",
        pool=FakePool(),
        subject_id="user-a",
        llm_provider_factory=lambda **_kwargs: provider,
        retrieval_service_factory=FakeRetrievalService,
    )

    result = await executor.run(
        (WorkforceTask(task_id="s1", task_type="search", objective="Find Aurora"),),
        run_id="wf-runtime-1",
    )

    assert result.success is True
    assert result.results[0].output == "hybrid evidence confirmed"
    assert result.results[0].tool_names == ("hybrid_search",)
    assert result.results[0].metadata["tenant_id"] == "tenant-a"
    assert result.results[0].metadata["collection"] == "docs"
    assert provider.prompts


def test_dashboard_workforce_executor_requires_durable_pool() -> None:
    config = RAGConfig.model_validate({}).model_copy(update={"rag_agentic_rag_enabled": True})

    with pytest.raises(RuntimeError, match="tenant-scoped DB pool"):
        build_dashboard_workforce_executor(
            config=config,
            tenant_id="tenant-a",
            collection="docs",
            pool=None,
            subject_id="user-a",
            llm_provider_factory=lambda **_kwargs: FakeLLMProvider(),
        )


@pytest.mark.asyncio
async def test_dashboard_workforce_code_and_document_tools_use_filtered_canonical_retrieval() -> (
    None
):
    config = RAGConfig.model_validate({}).model_copy(update={"rag_agentic_rag_enabled": True})
    registry = build_dashboard_workforce_tool_registry(
        config=config,
        tenant_id="tenant-a",
        collection="docs",
        pool=FakePool(),
        subject_id="user-a",
        retrieval_service_factory=FakeRetrievalService,
    )

    code_payload = await registry.get("code_search").handler("Aurora handler")
    document_payload = await registry.get("document_extract").handler("Aurora manual")

    assert code_payload["tool"] == "code_search"
    assert code_payload["filter"] == {"kind": "code", "fallback_to_unfiltered": False}
    assert [item["id"] for item in code_payload["results"]] == ["code-1"]
    assert document_payload["tool"] == "document_extract"
    assert document_payload["filter"] == {"kind": "document", "fallback_to_unfiltered": False}
    assert [item["id"] for item in document_payload["results"]] == ["doc-1", "doc-2", "doc-3"]


def test_dashboard_workforce_code_review_uses_supplied_text_without_server_paths() -> None:
    config = RAGConfig.model_validate({}).model_copy(update={"rag_agentic_rag_enabled": True})
    registry = build_dashboard_workforce_tool_registry(
        config=config,
        tenant_id="tenant-a",
        collection="docs",
        pool=FakePool(),
        subject_id="user-a",
    )

    valid = cast(
        dict[str, Any],
        registry.get("code_review").handler(
            "import os\nclass Aurora:\n    def run(self):\n        return os.getcwd()\n"
        ),
    )
    invalid = cast(dict[str, Any], registry.get("code_review").handler("def broken(:\n    pass"))

    assert valid["tool"] == "code_review"
    assert valid["syntax_ok"] is True
    assert valid["summary"] == {
        "line_count": 4,
        "function_count": 1,
        "class_count": 1,
        "import_count": 1,
    }
    assert valid["symbols"]["classes"] == ["Aurora"]
    assert invalid["syntax_ok"] is False
    assert invalid["diagnostics"][0]["severity"] == "error"


@pytest.mark.asyncio
async def test_dashboard_workforce_tools_enforce_runtime_candidate_and_graph_limits() -> None:
    FakeRetrievalService.requests.clear()
    graph_calls: list[dict[str, Any]] = []

    async def graph_builder(**kwargs: Any) -> dict[str, Any]:
        graph_calls.append(kwargs)
        return {
            "nodes": [{"id": f"n-{idx}"} for idx in range(6)],
            "edges": [{"id": f"e-{idx}"} for idx in range(6)],
            "stats": {"ok": True},
        }

    config = RAGConfig.model_validate({}).model_copy(
        update={
            "rag_agentic_rag_enabled": True,
            "rag_runtime_max_candidates_per_route": 2,
            "rag_runtime_max_graph_paths": 3,
            "rag_runtime_max_graph_depth": 1,
        }
    )
    registry = build_dashboard_workforce_tool_registry(
        config=config,
        tenant_id="tenant-a",
        collection="docs",
        pool=FakePool(),
        subject_id="user-a",
        retrieval_service_factory=FakeRetrievalService,
        graph_payload_builder=graph_builder,
    )

    search_payload = await registry.get("hybrid_search").handler("Aurora")
    graph_payload = await registry.get("graph_lookup").handler("Aurora")

    assert FakeRetrievalService.requests[-1].top_k == 2
    assert search_payload["count"] == 2
    assert len(search_payload["results"]) == 2
    assert graph_calls[0]["limit"] == 3
    assert graph_calls[0]["filters"] == {"query": "Aurora", "max_depth": 1}
    assert graph_calls[0]["graph_store_metadata"] == {"max_depth": 1}
    assert len(graph_payload["nodes"]) == 3
    assert len(graph_payload["edges"]) == 3


def test_dashboard_workforce_tool_schemas_expose_honest_availability_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dashboard.backend import workforce_runtime as dashboard_workforce_runtime

    monkeypatch.setattr(dashboard_workforce_runtime.shutil, "which", lambda name: None)
    config = RAGConfig.model_validate({}).model_copy(
        update={"rag_agentic_rag_enabled": True, "rag_graph_enabled": False}
    )
    registry = build_dashboard_workforce_tool_registry(
        config=config,
        tenant_id="tenant-a",
        collection="docs",
        pool=FakePool(),
        subject_id="user-a",
    )

    assert registry.get("hybrid_search").schema.metadata == {"available": True}
    assert registry.get("code_review").schema.category.value == "retrieval"
    assert registry.get("graph_lookup").schema.metadata == {
        "available": False,
        "unavailable_reason": "rag_graph_enabled is disabled",
    }
    assert registry.get("document_summarize").schema.metadata == {"available": True}
    for name in ("image_describe", "pdf_visual_extract"):
        metadata = registry.get(name).schema.metadata
        assert metadata["available"] is False
        assert metadata["unavailable_reason"]


def test_dashboard_workforce_multimodal_registry_uses_structured_schemas_and_tesseract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dashboard.backend import workforce_runtime as dashboard_workforce_runtime

    monkeypatch.setattr(
        dashboard_workforce_runtime.shutil, "which", lambda name: "/usr/bin/tesseract"
    )
    config = RAGConfig.model_validate({}).model_copy(update={"rag_agentic_rag_enabled": True})

    registry = build_dashboard_workforce_tool_registry(
        config=config,
        tenant_id="tenant-a",
        collection="docs",
        pool=FakePool(),
        subject_id="user-a",
    )

    image_schema = registry.get("image_describe").schema
    pdf_schema = registry.get("pdf_visual_extract").schema
    assert image_schema.parameters_schema["required"] == ["document_id"]
    assert pdf_schema.parameters_schema["required"] == ["document_id", "page"]
    assert "input" not in image_schema.parameters_schema["properties"]
    assert image_schema.metadata == {
        "available": False,
        "unavailable_reason": "rag_workforce_visual_enabled is disabled",
    }
    assert pdf_schema.metadata == {"available": True, "unavailable_reason": None}


@pytest.mark.asyncio
async def test_dashboard_workforce_image_describe_requires_explicit_visual_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dashboard.backend import workforce_runtime as dashboard_workforce_runtime

    monkeypatch.setattr(
        dashboard_workforce_runtime.shutil, "which", lambda name: "/usr/bin/tesseract"
    )
    config = RAGConfig.model_validate({}).model_copy(
        update={
            "rag_agentic_rag_enabled": True,
            "rag_ollama_base_url": "http://127.0.0.1:11434",
        }
    )
    registry = build_dashboard_workforce_tool_registry(
        config=config,
        tenant_id="tenant-a",
        collection="docs",
        pool=FakePool(),
        subject_id="user-a",
    )

    with pytest.raises(RuntimeError, match="rag_workforce_visual_enabled is disabled"):
        await registry.invoke(
            "image_describe", {"document_id": "00000000-0000-0000-0000-000000000001"}
        )


def test_dashboard_workforce_image_describe_uses_explicit_visual_factory_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dashboard.backend import workforce_runtime as dashboard_workforce_runtime

    monkeypatch.setattr(
        dashboard_workforce_runtime.shutil, "which", lambda name: "/usr/bin/tesseract"
    )
    calls: list[dict[str, Any]] = []

    class FakeVisualProvider:
        pass

    def factory(**kwargs: Any) -> FakeVisualProvider:
        calls.append(dict(kwargs))
        return FakeVisualProvider()

    config = RAGConfig.model_validate({}).model_copy(
        update={
            "rag_agentic_rag_enabled": True,
            "rag_workforce_visual_enabled": True,
            "rag_workforce_visual_provider": "ollama",
            "rag_workforce_ollama_visual_base_url": "http://127.0.0.1:11435",
            "rag_workforce_ollama_visual_model": "llava-phi3:latest",
            "rag_workforce_ollama_visual_timeout": 11.0,
            "rag_ollama_base_url": "http://127.0.0.1:11434",
        }
    )

    registry = build_dashboard_workforce_tool_registry(
        config=config,
        tenant_id="tenant-a",
        collection="docs",
        pool=FakePool(),
        subject_id="user-a",
        visual_provider_factory=cast(Any, factory),
    )

    assert registry.get("image_describe").schema.metadata == {
        "available": True,
        "unavailable_reason": None,
    }
    assert calls == [
        {
            "base_url": "http://127.0.0.1:11435",
            "model": "llava-phi3:latest",
            "timeout": 11.0,
            "response_format": "json",
            "tenant_id": "tenant-a",
        }
    ]


@pytest.mark.asyncio
async def test_dashboard_workforce_pdf_tool_is_unavailable_without_tesseract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dashboard.backend import workforce_runtime as dashboard_workforce_runtime

    monkeypatch.setattr(dashboard_workforce_runtime.shutil, "which", lambda name: None)
    config = RAGConfig.model_validate({}).model_copy(update={"rag_agentic_rag_enabled": True})
    registry = build_dashboard_workforce_tool_registry(
        config=config,
        tenant_id="tenant-a",
        collection="docs",
        pool=FakePool(),
        subject_id="user-a",
    )

    assert registry.get("pdf_visual_extract").schema.metadata == {
        "available": False,
        "unavailable_reason": "tesseract binary is not available",
    }
    with pytest.raises(RuntimeError, match="tesseract binary is not available"):
        await registry.invoke(
            "pdf_visual_extract",
            {"document_id": "00000000-0000-0000-0000-000000000001", "page": 1},
        )
