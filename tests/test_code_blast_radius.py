# pyright: reportMissingImports=false, reportMissingTypeStubs=false, reportUnknownArgumentType=false, reportUnknownMemberType=false, reportUnknownParameterType=false, reportUnknownVariableType=false

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from triple_hybrid_rag.code_ast_chunker import chunk_code_source_file
from triple_hybrid_rag.code_blast_radius import (
    BLAST_RADIUS_EVIDENCE_POLICY,
    CodeBlastRadiusService,
    CodeBlastRadiusTarget,
    CodeGraphStoreSnapshotRepository,
)
from triple_hybrid_rag.code_graph import (
    CODE_GRAPH_CONFIDENCE,
    CODE_GRAPH_PARSER_ID,
    CODE_GRAPH_PARSER_VERSION,
    CODE_GRAPH_SOURCE,
    CodeFileRecord,
    CodeGraphRecords,
    InMemoryCodeGraphStore,
    build_code_graph_records,
)
from triple_hybrid_rag.code_source_scanner import CodeSourceFile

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


def _degraded_file(tenant_id: str) -> CodeFileRecord:
    return CodeFileRecord(
        file_id="degraded-file-ts",
        tenant_id=tenant_id,
        source_root_id="sample-repo",
        relative_path=DEGRADED_PATH,
        language="typescript",
        parse_status="degraded",
        file_checksum="sha256:degraded",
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
        content_hash="sha256:degraded-content",
        parser_id=CODE_GRAPH_PARSER_ID,
        parser_version=CODE_GRAPH_PARSER_VERSION,
        parser_status="degraded",
        confidence=CODE_GRAPH_CONFIDENCE,
        source=CODE_GRAPH_SOURCE,
        provenance_evidence_ids=("evidence-degraded",),
        metadata={"node_type": "code_file", "degraded_reason": "unsupported_parser"},
    )


async def _service(records: CodeGraphRecords) -> CodeBlastRadiusService:
    store = InMemoryCodeGraphStore()
    await store.persist(records)
    return CodeBlastRadiusService(CodeGraphStoreSnapshotRepository(store))


@pytest.mark.asyncio
async def test_symbol_blast_radius_reports_resolved_dependents() -> None:
    service = await _service(_chunked_records("tenant-a"))

    report = await service.report(
        tenant_id="tenant-a",
        target=CodeBlastRadiusTarget(kind="symbol", value="sample_app.math_utils.add"),
    )
    payload = report.to_dict()

    assert payload["schema_version"] == "code_blast_radius.v1"
    assert payload["evidence_policy"] == BLAST_RADIUS_EVIDENCE_POLICY
    assert str(payload["report_hash"]).startswith("sha256:")
    impacted_paths = {item["relative_path"] for item in payload["impacted_files"]}  # type: ignore[index]
    assert MATH_PATH in impacted_paths
    assert MAIN_PATH in impacted_paths

    dependents = payload["local_dependents"]
    assert isinstance(dependents, list)
    assert any(
        edge["relation_type"] == "depends_on"
        and edge["source"] == "sample_app.main"
        and edge["target"] == "sample_app.math_utils"
        and edge["target_status"] == "resolved"
        and edge["confidence"] == 1.0
        and edge["source_evidence"] == "code_ast_chunker"
        for edge in dependents
    )
    impacted_symbols = {item["symbol_path"] for item in payload["impacted_symbols"]}  # type: ignore[index]
    assert "sample_app.math_utils.add" in impacted_symbols
    assert "sample_app.main.run" in impacted_symbols
    assert "does not claim runtime behavior" in report.to_markdown()
    assert "/mnt/" not in report.to_json()


@pytest.mark.asyncio
async def test_report_marks_unresolved_and_degraded_edges() -> None:
    records = _chunked_records("tenant-a")
    records = CodeGraphRecords(
        files=records.files + (_degraded_file("tenant-a"),),
        modules=records.modules,
        symbols=records.symbols,
        edges=records.edges,
    )
    service = await _service(records)

    report = await service.report(
        tenant_id="tenant-a",
        target=CodeBlastRadiusTarget(kind="module", value="sample_app.main"),
    )
    payload = report.to_dict()

    unresolved = payload["unresolved_external_imports"]
    assert isinstance(unresolved, list)
    assert any(
        item["import_name"] == "json" and item["target_status"] == "external" for item in unresolved
    )
    assert all(item["target_status"] != "resolved" for item in unresolved)
    parser_coverage = payload["parser_coverage"]
    assert isinstance(parser_coverage, dict)
    assert parser_coverage["by_parser_status"] == {"degraded": 1, "parsed": 2}
    degraded = payload["skipped_degraded_files"]
    assert isinstance(degraded, list)
    assert degraded == [
        {
            "file_id": "degraded-file-ts",
            "relative_path": DEGRADED_PATH,
            "language": "typescript",
            "parser_status": "degraded",
            "limitation": "no symbol-level impact is inferred for degraded or skipped files",
        }
    ]
    limitations = payload["limitations"]
    assert isinstance(limitations, list)
    assert any("Unresolved or external imports" in item for item in limitations)
    assert any("Skipped or degraded files" in item for item in limitations)


@pytest.mark.asyncio
async def test_blast_radius_report_generation_is_byte_identical() -> None:
    service = await _service(_chunked_records("tenant-a"))
    target = CodeBlastRadiusTarget(kind="file", value=MATH_PATH)

    first = await service.report(tenant_id="tenant-a", target=target)
    second = await service.report(tenant_id="tenant-a", target=target)

    assert first.to_json() == second.to_json()
    assert first.to_markdown() == second.to_markdown()
    assert json.loads(first.to_json())["report_hash"] == first.report_hash
    assert first.report_hash == second.report_hash
