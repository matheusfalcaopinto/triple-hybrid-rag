# ruff: noqa: E402

"""Compatibility tests for public CLI entrypoints and legacy command behavior."""

from __future__ import annotations

import argparse
import tomllib
from pathlib import Path
from typing import Any, cast
from uuid import uuid4

import pytest

pytest.importorskip("openai")

from triple_hybrid_rag import cli
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.dev import main as dashboard_main
from triple_hybrid_rag.ingestion import service as ingestion_service
from triple_hybrid_rag.ingestion.ingest import IngestStats
from triple_hybrid_rag.retrieval import service as retrieval_service
from triple_hybrid_rag.types import Modality, RetrievalResult, SearchChannel, SearchResult

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_public_console_entrypoints_are_preserved() -> None:
    pyproject = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8"))

    assert pyproject["project"]["scripts"]["thr"] == "triple_hybrid_rag.cli:main"
    assert pyproject["project"]["scripts"]["thr-dashboard"] == "triple_hybrid_rag.dev:main"


def test_thr_help_lists_legacy_commands(capsys: pytest.CaptureFixture[str]) -> None:
    parser = cli._build_parser()

    with pytest.raises(SystemExit) as exc_info:
        parser.parse_args(["--help"])

    output = capsys.readouterr().out
    assert exc_info.value.code == 0
    assert "ingest" in output
    assert "retrieve" in output


def test_thr_dashboard_help_is_actionable_and_does_not_start_services(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    def fail_if_started() -> None:
        raise AssertionError("dashboard help must not start infrastructure")

    monkeypatch.setattr("triple_hybrid_rag.dev._start_infrastructure", fail_if_started)

    with pytest.raises(SystemExit) as exc_info:
        dashboard_main(["--help"])

    output = capsys.readouterr().out
    assert exc_info.value.code == 0
    assert "Start the Triple-Hybrid-RAG dashboard" in output
    assert "--print-command" in output


def test_thr_dashboard_print_command_is_actionable(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = dashboard_main(["--print-command"])

    output = capsys.readouterr().out
    assert exit_code == 0
    assert "uv run python -m dashboard.backend.main" in output
    assert "uv run thr-dashboard" in output


@pytest.mark.asyncio
async def test_legacy_thr_ingest_routes_to_canonical_service(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    source = tmp_path / "legacy.md"
    source.write_text("legacy ingest", encoding="utf-8")
    calls: list[ingestion_service.IngestionServiceRequest] = []

    class FakeCanonicalIngestionService:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        async def ingest_file(
            self,
            request: ingestion_service.IngestionServiceRequest,
            progress_callback: ingestion_service.StageProgressCallback | None = None,
        ) -> ingestion_service.IngestionServiceResult:
            _ = progress_callback
            calls.append(request)
            return ingestion_service.IngestionServiceResult(
                success=True,
                source_document=Path(request.file_path).name,
                stats=IngestStats(documents_processed=1, pages_processed=1, child_chunks=1),
                job_id="job-1",
                chunk_ids=["chunk-1"],
                metadata={"document_id": "doc-1"},
            )

        async def count_tenant_documents(self) -> int:
            return 0

        async def check_already_ingested(self, _file_paths: list[str]) -> set[str]:
            return set()

        async def close(self) -> None:
            pass

    monkeypatch.setattr(
        ingestion_service, "CanonicalIngestionService", FakeCanonicalIngestionService
    )
    monkeypatch.setattr(cli, "_interrupted", False)

    args = cli._build_parser().parse_args(
        ["ingest", str(source), "--tenant", "tenant-a", "--collection", "legacy-docs"]
    )
    await cli._run_ingest(args)

    assert len(calls) == 1
    assert calls[0].tenant_id == "tenant-a"
    assert calls[0].collection == "legacy-docs"
    assert calls[0].file_path == source.resolve()


@pytest.mark.asyncio
async def test_legacy_thr_retrieve_routes_to_canonical_service(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls: list[retrieval_service.RetrievalServiceRequest] = []

    class _NoopComponent:
        async def close(self) -> None:
            pass

    class FakeCanonicalRetrievalService:
        def __init__(self, **_kwargs: Any) -> None:
            pass

        async def retrieve(
            self,
            request: retrieval_service.RetrievalServiceRequest,
        ) -> RetrievalResult:
            calls.append(request)
            search_result = SearchResult(
                chunk_id=uuid4(),
                parent_id=uuid4(),
                document_id=uuid4(),
                text="canonical result",
                page=1,
                modality=Modality.TEXT,
                source_channel=SearchChannel.SEMANTIC,
            )
            search_result.semantic_score = 0.9
            return RetrievalResult(
                query=request.query,
                results=[search_result],
                semantic_results=[search_result],
                metadata={"trace_id": "trace-compat"},
            )

    from triple_hybrid_rag.rag import RAG

    def fake_rag_init(self: RAG, config: RAGConfig | None = None, pool: Any | None = None) -> None:
        fake_self = cast(Any, self)
        fake_self.config = config or RAGConfig(rag_rerank_enabled=False)
        fake_self.embedder = _NoopComponent()
        fake_self.query_planner = _NoopComponent()
        fake_self.fusion = _NoopComponent()
        fake_self.reranker = _NoopComponent()
        fake_self.entity_store = _NoopComponent()
        fake_self._pool = pool
        fake_self._owns_pool = False

    async def fake_get_pool(self: RAG) -> None:
        _ = self
        return None

    async def fake_close(self: RAG) -> None:
        _ = self

    monkeypatch.setattr(
        retrieval_service, "CanonicalRetrievalService", FakeCanonicalRetrievalService
    )
    monkeypatch.setattr(RAG, "__init__", fake_rag_init)
    monkeypatch.setattr(RAG, "_get_pool", fake_get_pool)
    monkeypatch.setattr(RAG, "close", fake_close)

    await cli._run_retrieve(
        argparse.Namespace(query="legacy query", tenant="tenant-a", collection="docs", top_k=3)
    )

    output = capsys.readouterr().out
    assert len(calls) == 1
    assert calls[0].query == "legacy query"
    assert calls[0].tenant_id == "tenant-a"
    assert calls[0].collection == "docs"
    assert calls[0].top_k == 3
    assert "trace-compat" in output
