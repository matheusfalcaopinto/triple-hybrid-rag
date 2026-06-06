# pyright: reportMissingImports=false, reportMissingTypeStubs=false, reportUnknownArgumentType=false, reportUnknownMemberType=false, reportUnknownVariableType=false

"""End-to-end no-infrastructure regression for code-aware ingestion v1."""

from __future__ import annotations

import hashlib
import importlib
import socket
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import NoReturn, cast

import pytest

from triple_hybrid_rag.code_ast_chunker import CodeAstChunkingResult, chunk_code_source_file
from triple_hybrid_rag.code_blast_radius import (
    CodeBlastRadiusService,
    CodeBlastRadiusTarget,
    CodeGraphStoreSnapshotRepository,
)
from triple_hybrid_rag.code_graph import (
    CodeGraphRecords,
    InMemoryCodeGraphStore,
    build_code_graph_records,
)
from triple_hybrid_rag.code_source_scanner import (
    CodeSourceFile,
    CodeSourceManifest,
    scan_local_code_source,
)
from triple_hybrid_rag.config import RAGConfig
from triple_hybrid_rag.export.wiki import WikiExportSnapshot, build_wiki_export_bundle

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_CODEBASE = PROJECT_ROOT / "tests" / "fixtures" / "codebase_sample"
MAIN_PATH = "python_app/src/sample_app/main.py"
MATH_PATH = "python_app/src/sample_app/math_utils.py"
BROKEN_PATH = "python_app/src/sample_app/broken.py"
TS_PATH = "web/app.ts"
JS_PATH = "web/util.js"
RUBY_PATH = "lib/tool.rb"


def _config() -> RAGConfig:
    return RAGConfig(
        rag_code_ingestion_enabled=True,
        rag_code_ingestion_mode="code",
        rag_code_allowed_roots=str(SAMPLE_CODEBASE.parent),
        rag_code_max_files=100,
        rag_code_max_file_bytes=1024,
        rag_code_max_total_bytes=32 * 1024,
        rag_code_max_archive_uncompressed_bytes=32 * 1024,
        rag_code_max_depth=8,
        rag_code_ignore_globs=".git/**,node_modules/**,dist/**,build/**,.venv/**,venv/**,__pycache__/**",
    )


def _manifest_file(manifest: CodeSourceManifest, path: str) -> CodeSourceFile:
    return next(file for file in manifest.files if file.path == path)


def _chunkable_source_file(manifest: CodeSourceManifest, path: str) -> CodeSourceFile:
    scanned = _manifest_file(manifest, path)
    content = (SAMPLE_CODEBASE / path).read_bytes()
    return CodeSourceFile(
        path=scanned.path,
        size_bytes=scanned.size_bytes,
        sha256=scanned.sha256 or hashlib.sha256(content).hexdigest(),
        language=scanned.language,
        parser_eligible=scanned.parser_eligible,
        parse_status=scanned.parse_status,
        source_root_id=scanned.source_root_id,
    )


def _chunk(manifest: CodeSourceManifest, path: str) -> CodeAstChunkingResult:
    return chunk_code_source_file(
        _chunkable_source_file(manifest, path),
        (SAMPLE_CODEBASE / path).read_text(encoding="utf-8"),
    )


def _forbidden_runtime_call(*_args: object, **_kwargs: object) -> NoReturn:
    raise AssertionError(
        "code-aware fixture regression must not execute source, network, hooks, or tools"
    )


@pytest.mark.asyncio
async def test_code_aware_fixture_pipeline_is_safe_tenant_scoped_and_exportable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(subprocess, "run", _forbidden_runtime_call)
    monkeypatch.setattr(subprocess, "Popen", _forbidden_runtime_call)
    monkeypatch.setattr(socket, "create_connection", _forbidden_runtime_call)
    monkeypatch.setattr(socket.socket, "connect", _forbidden_runtime_call)
    monkeypatch.setattr(importlib, "import_module", _forbidden_runtime_call)

    manifest = scan_local_code_source(
        SAMPLE_CODEBASE,
        source_root_id="sample-repo",
        config=_config(),
    )
    manifest_payload = manifest.to_public_dict()

    assert _manifest_file(manifest, MAIN_PATH).language == "python"
    assert _manifest_file(manifest, TS_PATH).language == "typescript"
    assert _manifest_file(manifest, JS_PATH).language == "javascript"
    assert _manifest_file(manifest, RUBY_PATH).parse_status == "unsupported"
    assert _manifest_file(manifest, ".env.local").parse_status == "skipped_secret"
    assert _manifest_file(manifest, "vendor/lib.js").parse_status == "skipped_ignored"
    assert _manifest_file(manifest, "build/app.map").parse_status == "skipped_ignored"
    assert "fixture-token-must-not-leak" not in str(manifest_payload)
    assert str(SAMPLE_CODEBASE) not in str(manifest_payload)

    chunking_results = [
        _chunk(manifest, MAIN_PATH),
        _chunk(manifest, MATH_PATH),
        _chunk(manifest, BROKEN_PATH),
        _chunk(manifest, TS_PATH),
        _chunk(manifest, JS_PATH),
        _chunk(manifest, RUBY_PATH),
    ]
    by_path = {result.path: result for result in chunking_results}
    assert by_path[MATH_PATH].parse_status == "parsed"
    assert any(
        symbol.qualified_name == "sample_app.math_utils.add"
        for symbol in by_path[MATH_PATH].symbols
    )
    assert by_path[BROKEN_PATH].parse_status == "parse_error"
    assert by_path[TS_PATH].parse_status == "parsed"
    assert by_path[JS_PATH].parse_status == "parsed"
    assert by_path[RUBY_PATH].parse_status == "unsupported"
    assert by_path[TS_PATH].symbols
    assert by_path[JS_PATH].symbols

    contents: dict[str, str | bytes] = {
        MAIN_PATH: (SAMPLE_CODEBASE / MAIN_PATH).read_text(encoding="utf-8"),
        MATH_PATH: (SAMPLE_CODEBASE / MATH_PATH).read_text(encoding="utf-8"),
        TS_PATH: (SAMPLE_CODEBASE / TS_PATH).read_text(encoding="utf-8"),
        JS_PATH: (SAMPLE_CODEBASE / JS_PATH).read_text(encoding="utf-8"),
    }
    tenant_a_records = build_code_graph_records(
        tenant_id="tenant-a",
        chunking_results=chunking_results,
        file_contents=contents,
    )
    tenant_b_records = build_code_graph_records(
        tenant_id="tenant-b",
        chunking_results=chunking_results,
        file_contents=contents,
    )
    assert {file.relative_path for file in tenant_a_records.files} == {
        MAIN_PATH,
        MATH_PATH,
        TS_PATH,
        JS_PATH,
    }
    assert all(file.parse_status == "parsed" for file in tenant_a_records.files)
    assert not {module.module_id for module in tenant_a_records.modules} & {
        module.module_id for module in tenant_b_records.modules
    }

    store = InMemoryCodeGraphStore()
    await store.persist(tenant_a_records)
    await store.persist(tenant_b_records)
    assert {module.tenant_id for module in await store.list_modules("tenant-a")} == {"tenant-a"}
    assert {module.tenant_id for module in await store.list_modules("tenant-b")} == {"tenant-b"}

    blast_service = CodeBlastRadiusService(CodeGraphStoreSnapshotRepository(store))
    report = await blast_service.report(
        tenant_id="tenant-a",
        target=CodeBlastRadiusTarget(kind="symbol", value="sample_app.math_utils.add"),
    )
    report_payload = report.to_dict()
    impacted_files = cast(list[Mapping[str, object]], report_payload["impacted_files"])
    impacted_paths = {str(item["relative_path"]) for item in impacted_files}
    assert {MAIN_PATH, MATH_PATH}.issubset(impacted_paths)
    assert "does not claim runtime behavior" in report.to_markdown()

    bundle = build_wiki_export_bundle(
        WikiExportSnapshot(
            tenant_id="tenant-a",
            collection="code-e2e",
            code_files=tenant_a_records.files,
            code_modules=tenant_a_records.modules,
            code_symbols=tenant_a_records.symbols,
            code_edges=tenant_a_records.edges,
        ),
        generated_at="2026-05-06T00:00:00Z",
    )
    combined_export = b"\n".join(
        bundle.logical_files[path] for path in sorted(bundle.logical_files)
    )
    assert "code/file-tree.md" in bundle.logical_files
    assert any(path.startswith("code/blast-radius/symbol/") for path in bundle.logical_files)
    assert b"sample_app.math_utils.add" in combined_export
    assert b"fixture-token-must-not-leak" not in combined_export
    assert str(SAMPLE_CODEBASE).encode("utf-8") not in combined_export

    empty_bundle = build_wiki_export_bundle(
        WikiExportSnapshot(tenant_id="tenant-a", collection="docs-only"),
        generated_at="2026-05-06T00:00:00Z",
    )
    assert all(not path.startswith("code/") for path in empty_bundle.logical_files)

    assert tenant_a_records.files
    assert isinstance(tenant_a_records, CodeGraphRecords)
