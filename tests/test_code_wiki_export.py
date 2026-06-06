# pyright: reportMissingImports=false, reportMissingTypeStubs=false

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from triple_hybrid_rag.code_ast_chunker import chunk_code_source_file
from triple_hybrid_rag.code_graph import (
    CODE_GRAPH_CONFIDENCE,
    CODE_GRAPH_PARSER_ID,
    CODE_GRAPH_PARSER_VERSION,
    CODE_GRAPH_SOURCE,
    CodeFileRecord,
    CodeGraphRecords,
    build_code_graph_records,
)
from triple_hybrid_rag.code_source_scanner import CodeSourceFile
from triple_hybrid_rag.export.wiki import WikiExportSnapshot, build_wiki_export_bundle

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_CODEBASE = PROJECT_ROOT / "tests" / "fixtures" / "codebase_sample"
MAIN_PATH = "python_app/src/sample_app/main.py"
MATH_PATH = "python_app/src/sample_app/math_utils.py"
DEGRADED_PATH = "typescript_app/src/sample_app/math_utils.ts"


def _source_file(path: str) -> CodeSourceFile:
    content = (SAMPLE_CODEBASE / path).read_bytes()
    return CodeSourceFile(
        path=path,
        size_bytes=len(content),
        sha256=hashlib.sha256(content).hexdigest(),
        language="python",
        parser_eligible=True,
        parse_status="degraded",
        source_root_id="sample-repo",
    )


def _chunked_records(tenant_id: str) -> CodeGraphRecords:
    contents: dict[str, str | bytes] = {
        MAIN_PATH: (SAMPLE_CODEBASE / MAIN_PATH).read_text(encoding="utf-8"),
        MATH_PATH: (SAMPLE_CODEBASE / MATH_PATH).read_text(encoding="utf-8"),
    }
    results = [
        chunk_code_source_file(_source_file(MAIN_PATH), contents[MAIN_PATH]),
        chunk_code_source_file(_source_file(MATH_PATH), contents[MATH_PATH]),
    ]
    return build_code_graph_records(
        tenant_id=tenant_id,
        chunking_results=results,
        file_contents=contents,
        provenance_evidence_ids={
            MAIN_PATH: ("evidence-main",),
            MATH_PATH: ("evidence-math",),
        },
    )


def _skipped_file(
    tenant_id: str, *, file_id: str, relative_path: str, parser_status: str
) -> CodeFileRecord:
    return CodeFileRecord(
        file_id=file_id,
        tenant_id=tenant_id,
        source_root_id="sample-repo",
        relative_path=relative_path,
        language="python" if relative_path.endswith(".py") else "typescript",
        parse_status=parser_status,
        file_checksum=f"sha256:{file_id}",
        size_bytes=48,
        source_span={
            "start_line": 1,
            "end_line": 1,
            "start_column": 0,
            "end_column": 48,
            "start_char": 0,
            "end_char": 48,
            "start_byte": 0,
            "end_byte": 48,
        },
        content_hash=f"sha256:{file_id}-content",
        parser_id=CODE_GRAPH_PARSER_ID,
        parser_version=CODE_GRAPH_PARSER_VERSION,
        parser_status=parser_status,
        confidence=CODE_GRAPH_CONFIDENCE,
        source=CODE_GRAPH_SOURCE,
        provenance_evidence_ids=(f"evidence-{file_id}",),
        metadata={"node_type": "code_file", "degraded_reason": parser_status},
    )


def _snapshot(*, include_skipped: bool = False) -> WikiExportSnapshot:
    records = _chunked_records("tenant-a")
    files = records.files
    if include_skipped:
        files = files + (
            _skipped_file(
                "tenant-a",
                file_id="degraded-file-ts",
                relative_path=DEGRADED_PATH,
                parser_status="degraded",
            ),
            _skipped_file(
                "tenant-a",
                file_id="ignored-fixture",
                relative_path="node_modules/pkg/index.js",
                parser_status="skipped_ignored",
            ),
            _skipped_file(
                "tenant-a",
                file_id="secret-fixture",
                relative_path=".env.local",
                parser_status="skipped_secret",
            ),
        )
    return WikiExportSnapshot(
        tenant_id="tenant-a",
        collection="code",
        code_files=files,
        code_modules=records.modules,
        code_symbols=records.symbols,
        code_edges=records.edges,
    )


def test_codebase_wiki_exports_symbol_and_file_indexes() -> None:
    bundle = build_wiki_export_bundle(_snapshot(), generated_at="2026-05-06T00:00:00Z")
    paths = set(bundle.logical_files)

    assert "code/file-tree.md" in paths
    assert "code/modules/index.md" in paths
    assert "code/symbols/index.md" in paths
    assert "code/dependencies.md" in paths
    assert "code/parser-coverage.json" in paths
    assert any(path.startswith("code/files/") and path.endswith("main-py.md") for path in paths)
    assert any(
        path.startswith("code/modules/") and path.endswith("sample-app-main.md") for path in paths
    )
    assert any(
        path.startswith("code/symbols/") and path.endswith("sample-app-math-utils-add.md")
        for path in paths
    )

    symbol_index = bundle.logical_files["code/symbols/index.md"].decode("utf-8")
    module_index = bundle.logical_files["code/modules/index.md"].decode("utf-8")
    dependencies = bundle.logical_files["code/dependencies.md"].decode("utf-8")

    assert "sample_app.math_utils.add" in symbol_index
    assert "sample_app.main.run" in symbol_index
    assert "evidence-math" in symbol_index
    assert "sample_app.main" in module_index
    assert "depends_on" in dependencies
    assert "sample_app.main" in dependencies
    assert "sample_app.math_utils" in dependencies
    assert "Static code graph only" in dependencies
    assert any(path.startswith("code/blast-radius/symbol/") for path in paths)


def test_codebase_wiki_deterministic_and_secret_safe() -> None:
    first = build_wiki_export_bundle(
        _snapshot(include_skipped=True), generated_at="2026-05-06T00:00:00Z"
    )
    second = build_wiki_export_bundle(
        _snapshot(include_skipped=True), generated_at="2026-05-07T00:00:00Z"
    )
    comparable_paths = sorted(path for path in first.logical_files if path != "manifest.json")

    assert comparable_paths == sorted(
        path for path in second.logical_files if path != "manifest.json"
    )
    assert [first.logical_files[path] for path in comparable_paths] == [
        second.logical_files[path] for path in comparable_paths
    ]
    assert first.content_hash == second.content_hash
    assert first.manifest_hash != second.manifest_hash

    combined = b"\n".join(first.logical_files[path] for path in sorted(first.logical_files))
    assert b"fixture-token-must-not-leak" not in combined
    assert b"fixture-private-key-must-not-leak" not in combined
    assert b"fixture-credential-must-not-leak" not in combined
    assert b".env.local" not in combined
    assert b"node_modules/pkg/index.js" not in combined
    assert str(SAMPLE_CODEBASE).encode("utf-8") not in combined

    coverage = json.loads(first.logical_files["code/parser-coverage.json"])
    assert coverage["safe_skipped_counts"] == {"skipped_ignored": 1, "skipped_secret": 1}
    assert coverage["by_parser_status"]["degraded"] == 1
    parser_page = first.logical_files["code/parser-coverage.md"].decode("utf-8")
    assert DEGRADED_PATH in parser_page
    assert "symbol_complete=`false`" in parser_page
