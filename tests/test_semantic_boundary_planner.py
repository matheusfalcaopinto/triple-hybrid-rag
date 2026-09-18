"""Focused tests for Semantic Boundary Planning production readiness."""

from __future__ import annotations

import sys
from collections.abc import Sequence
from contextlib import asynccontextmanager
from types import ModuleType
from typing import Any, cast
from uuid import uuid4

import pytest

pytestmark = pytest.mark.usefixtures("local_tiktoken_encoding")


class _FakeEncoding:
    def encode(self, text: str) -> list[str]:
        return text.split()

    def decode(self, tokens: list[str]) -> str:
        return " ".join(tokens)


def _install_tiktoken_stub() -> None:
    if "tiktoken" in sys.modules:
        return
    fake_tiktoken = ModuleType("tiktoken")
    fake_tiktoken_any = cast(Any, fake_tiktoken)
    fake_tiktoken_any.get_encoding = lambda _encoding: _FakeEncoding()
    sys.modules["tiktoken"] = fake_tiktoken


def _install_openai_stub() -> None:
    if "openai" in sys.modules:
        return
    fake_openai = ModuleType("openai")

    class APIStatusError(Exception):
        pass

    class AsyncOpenAI:
        pass

    fake_openai_any = cast(Any, fake_openai)
    fake_openai_any.APIStatusError = APIStatusError
    fake_openai_any.AsyncOpenAI = AsyncOpenAI
    sys.modules["openai"] = fake_openai


def _install_tenacity_stub() -> None:
    if "tenacity" in sys.modules:
        return
    fake_tenacity = ModuleType("tenacity")

    class _RetryState:
        attempt_number = 1

    class _Attempt:
        retry_state = _RetryState()

        def __enter__(self) -> _Attempt:
            return self

        def __exit__(self, *_args: object) -> None:
            return None

    class AsyncRetrying:
        def __init__(self, **_kwargs: object) -> None:
            self._used = False

        def __aiter__(self) -> AsyncRetrying:
            self._used = False
            return self

        async def __anext__(self) -> _Attempt:
            if self._used:
                raise StopAsyncIteration
            self._used = True
            return _Attempt()

    def retry_if_exception_type(_exception_type: object) -> object:
        return object()

    def stop_after_attempt(_attempts: int) -> object:
        return object()

    def wait_exponential(**_kwargs: object) -> object:
        return object()

    def retry(*_args: object, **_kwargs: object) -> Any:
        def decorator(func: Any) -> Any:
            return func

        return decorator

    fake_tenacity_any = cast(Any, fake_tenacity)
    fake_tenacity_any.AsyncRetrying = AsyncRetrying
    fake_tenacity_any.retry = retry
    fake_tenacity_any.retry_if_exception_type = retry_if_exception_type
    fake_tenacity_any.stop_after_attempt = stop_after_attempt
    fake_tenacity_any.wait_exponential = wait_exponential
    sys.modules["tenacity"] = fake_tenacity


_install_tiktoken_stub()
_install_openai_stub()
_install_tenacity_stub()

from triple_hybrid_rag.capabilities import (  # noqa: E402
    CAPABILITY_REGISTRY,
    CapabilityLifecycle,
    GateStatus,
)
from triple_hybrid_rag.config import RAGConfig  # noqa: E402
from triple_hybrid_rag.core.chunker import HierarchicalChunker  # noqa: E402
from triple_hybrid_rag.core.semantic_boundary_planner import (  # noqa: E402
    SemanticBoundaryPlanner,
)
from triple_hybrid_rag.ingestion.ingest import Ingestor, IngestStats  # noqa: E402
from triple_hybrid_rag.types import ChildChunk, ParentChunk  # noqa: E402


class FakeEmbedder:
    storage_dimensions = 3

    async def embed_texts(
        self,
        texts: list[str],
        raise_on_error: bool = False,
    ) -> list[list[float]]:
        _ = raise_on_error
        return [[0.1, 0.2, 0.3] for _ in texts]

    async def close(self) -> None:
        pass


def _config(*, enabled: bool = True) -> RAGConfig:
    return RAGConfig(
        _env_file=None,
        rag_semantic_chunking_enabled=enabled,
        rag_semantic_chunking_embedding_boundary_enabled=False,
        rag_semantic_chunking_min_tokens=1,
        rag_semantic_chunking_max_tokens=200,
        rag_parent_chunk_tokens=120,
        rag_parent_chunk_max_tokens=120,
        rag_child_chunk_tokens=18,
        rag_chunk_overlap_tokens=0,
    )


@asynccontextmanager
async def _captured_store(
    captured: dict[str, list[ParentChunk] | list[ChildChunk]],
):
    async def fake_store_chunks(
        *,
        parent_chunks: list[ParentChunk],
        child_chunks: list[ChildChunk],
        document_id: object,
        file_name: str,
        file_hash: str,
        file_path: str | None,
        title: str,
        collection: str,
        knowledge_base_id: str | None,
        stats: IngestStats,
        progress_callback: object | None = None,
    ) -> tuple[list[str], list[str]]:
        _ = (
            document_id,
            file_name,
            file_hash,
            file_path,
            title,
            collection,
            knowledge_base_id,
            progress_callback,
        )
        captured["parents"] = parent_chunks
        captured["children"] = child_chunks
        stats.chunks_stored = len(parent_chunks) + len(child_chunks)
        return (
            [f"parent-{index}" for index, _parent in enumerate(parent_chunks)],
            [f"child-{index}" for index, _child in enumerate(child_chunks)],
        )

    yield fake_store_chunks


async def _ingest_and_capture(
    config: RAGConfig,
    text: str,
) -> dict[str, list[ParentChunk] | list[ChildChunk]]:
    captured: dict[str, list[ParentChunk] | list[ChildChunk]] = {}
    ingestor = Ingestor(config=config, embedder=FakeEmbedder(), dedup_enabled=False)
    async with _captured_store(captured) as store_chunks:
        cast(Any, ingestor)._store_chunks = store_chunks
        result = await ingestor.ingest_text(text=text, title="Semantic Boundary Test")
    assert result.success
    return captured


def _quality(chunks: Sequence[str], queries: Sequence[tuple[str, str]]) -> float:
    hits = 0
    for query, expected_phrase in queries:
        query_terms = {term.lower() for term in query.split()}
        best = max(
            chunks,
            key=lambda chunk: len(
                query_terms.intersection(chunk.lower().replace("|", " ").split())
            ),
        )
        if expected_phrase.lower() in best.lower():
            hits += 1
    return hits / len(queries)


def _fixed_token_windows(text: str, window_tokens: int) -> list[str]:
    words = text.split()
    return [
        " ".join(words[index : index + window_tokens])
        for index in range(0, len(words), window_tokens)
    ]


def test_config_defaults_semantic_boundary_planning_off_with_explicit_opt_in() -> None:
    default_config = RAGConfig(_env_file=None)
    enabled_config = RAGConfig(_env_file=None, rag_semantic_chunking_enabled=True)

    assert default_config.rag_semantic_chunking_enabled is False
    assert enabled_config.rag_semantic_chunking_enabled is True


@pytest.mark.asyncio
async def test_ingestion_uses_fixed_planning_by_default_and_semantic_opt_in() -> None:
    text = "# Revenue\n\nAlpha revenue improved in Q1. Beta margin improved in Q2."

    default_captured = await _ingest_and_capture(RAGConfig(_env_file=None), text)
    semantic_captured = await _ingest_and_capture(_config(enabled=True), text)

    semantic_parents = semantic_captured["parents"]
    semantic_children = semantic_captured["children"]
    default_parents = default_captured["parents"]
    default_children = default_captured["children"]

    assert all(
        parent.metadata["chunking_strategy"] == "boundary_planner" for parent in semantic_parents
    )
    assert all(
        child.metadata["chunking_strategy"] == "boundary_planner" for child in semantic_children
    )
    assert all("chunking_strategy" not in parent.metadata for parent in default_parents)
    assert all("chunking_strategy" not in child.metadata for child in default_children)


def test_semantic_chunks_respect_token_caps_and_preserve_boundary_metadata() -> None:
    chunker = HierarchicalChunker(
        config=_config(enabled=True),
        parent_chunk_tokens=60,
        parent_chunk_max_tokens=60,
        child_chunk_tokens=18,
    )
    text = (
        "# Incident Runbook\n\n"
        "First sentence explains detection. Second sentence explains mitigation.\n\n"
        "```python\nprint('safe rollback')\n```"
    )

    parents, children = chunker.split_document(text=text, document_id=uuid4())

    assert parents
    assert children
    assert all(chunker.count_tokens_exact(parent.text) <= 60 for parent in parents)
    assert all(chunker.count_tokens_exact(child.text) <= 21 for child in children)
    assert any("heading" in parent.metadata["semantic_boundary_unit_types"] for parent in parents)
    assert any("code" in parent.metadata["semantic_boundary_unit_types"] for parent in parents)
    assert all("semantic_boundary_reason" in child.metadata for child in children)
    assert all("semantic_boundary_unit_types" in child.metadata for child in children)


def test_deterministic_eval_semantic_boundary_planning_beats_fixed_windows() -> None:
    config = _config(enabled=True)
    chunker = HierarchicalChunker(config=config)
    planner = SemanticBoundaryPlanner(
        config=config,
        token_counter=chunker.count_tokens_exact,
        token_splitter=chunker._split_by_tokens,  # pyright: ignore[reportPrivateUsage]
    )
    corpus = (
        "Quarterly facts.\n\n"
        "| Account | Quarter | Metric | Value |\n"
        "| --- | --- | --- | --- |\n"
        "| Alpha | Q1 | Revenue | 42M |\n"
        "| Beta | Q2 | Margin | 18 percent |\n\n"
        "Operational facts.\n\n"
        "| Service | Region | Status | Owner |\n"
        "| --- | --- | --- | --- |\n"
        "| Search | EU | Green | Ada |\n"
        "| Graph | US | Amber | Lin |"
    )
    queries = (
        ("Alpha Q1 Revenue 42M", "Alpha | Q1 | Revenue | 42M"),
        ("Beta Q2 Margin 18 percent", "Beta | Q2 | Margin | 18 percent"),
        ("Search EU Green Ada", "Search | EU | Green | Ada"),
        ("Graph US Amber Lin", "Graph | US | Amber | Lin"),
    )

    semantic_chunks = [plan.text for plan in planner.plan(corpus, target_tokens=18, max_tokens=80)]
    fixed_chunks = _fixed_token_windows(corpus, window_tokens=5)
    semantic_quality = _quality(semantic_chunks, queries)
    fixed_quality = _quality(fixed_chunks, queries)

    assert semantic_quality == pytest.approx(1.0)
    assert fixed_quality < semantic_quality


def test_capability_metadata_records_gated_readiness_and_evidence() -> None:
    capability = CAPABILITY_REGISTRY["semantic_boundary_planning"]
    metadata = dict(capability.metadata or {})

    assert capability.lifecycle_state == CapabilityLifecycle.IMPLEMENTED_GATED
    assert capability.config_flag == "rag_semantic_chunking_enabled"
    assert capability.rollback_state == CapabilityLifecycle.IMPLEMENTED_DISABLED
    assert metadata["eval_gate_evidence_status"] == GateStatus.PASSING.value
    assert (
        metadata["evidence_file"] == ".sisyphus/evidence/task-7.13-semantic-boundary-planning.txt"
    )
    assert "rag_semantic_chunking_enabled=false" in metadata["rollback_path"]
