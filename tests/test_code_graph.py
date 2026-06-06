# pyright: reportMissingImports=false, reportMissingTypeStubs=false

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest

from triple_hybrid_rag.code_ast_chunker import chunk_code_source_file
from triple_hybrid_rag.code_graph import (
    CODE_GRAPH_PARSER_VERSION,
    InMemoryCodeGraphStore,
    build_code_graph_records,
)
from triple_hybrid_rag.code_source_scanner import CodeSourceFile

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_CODEBASE = PROJECT_ROOT / "tests" / "fixtures" / "codebase_sample"
MAIN_PATH = "python_app/src/sample_app/main.py"
MATH_PATH = "python_app/src/sample_app/math_utils.py"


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


def _chunked_records(tenant_id: str):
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


@pytest.mark.asyncio
async def test_python_fixture_emits_file_module_symbol_and_dependency_edges() -> None:
    records = _chunked_records("tenant-a")
    store = InMemoryCodeGraphStore()

    await store.persist(records)
    modules = await store.list_modules("tenant-a")
    symbols = await store.list_symbols("tenant-a")
    edges = await store.list_edges("tenant-a")

    module_by_path = {module.module_path: module for module in modules}
    symbol_paths = {symbol.symbol_path for symbol in symbols}

    assert set(module_by_path) == {"sample_app.main", "sample_app.math_utils"}
    assert "sample_app.main.run" in symbol_paths
    assert "sample_app.math_utils.add" in symbol_paths
    assert len(records.files) == 2

    main_module = module_by_path["sample_app.main"]
    math_module = module_by_path["sample_app.math_utils"]
    defines_edges = [edge for edge in edges if edge.relation_type == "defines"]
    imports_edges = [edge for edge in edges if edge.relation_type == "imports"]
    depends_edges = [edge for edge in edges if edge.relation_type == "depends_on"]

    assert any(
        edge.source_node_type == "code_file" and edge.target_node_id == main_module.module_id
        for edge in defines_edges
    )
    assert any(
        edge.source_node_type == "code_module" and edge.target_node_type == "code_symbol"
        for edge in defines_edges
    )
    assert any(
        edge.source_node_id == main_module.module_id
        and edge.target_node_id == math_module.module_id
        and edge.metadata["target_status"] == "resolved"
        for edge in imports_edges
    )
    assert any(
        edge.source_node_id == main_module.module_id
        and edge.target_node_id == math_module.module_id
        and edge.metadata["target_module"] == "sample_app.math_utils"
        for edge in depends_edges
    )

    assert all(edge.relation_type != "calls" for edge in edges)
    assert all(edge.storage_metadata()["tenant_id"] == "tenant-a" for edge in edges)
    assert all(edge.storage_metadata()["source_root_id"] == "sample-repo" for edge in edges)
    assert all(
        edge.storage_metadata()["parser_version"] == CODE_GRAPH_PARSER_VERSION for edge in edges
    )


def test_code_graph_records_carry_required_metadata_without_domain_tables() -> None:
    records = _chunked_records("tenant-a")

    file_record = next(record for record in records.files if record.relative_path == MAIN_PATH)
    module_record = next(
        record for record in records.modules if record.module_path == "sample_app.main"
    )
    symbol_record = next(
        record for record in records.symbols if record.symbol_path == "sample_app.main.run"
    )
    edge_record = next(edge for edge in records.edges if edge.relation_type == "depends_on")

    for record in (file_record, module_record, symbol_record, edge_record):
        metadata = record.storage_metadata()
        assert metadata["tenant_id"] == "tenant-a"
        assert metadata["source_root_id"] == "sample-repo"
        assert metadata["relative_path"] == MAIN_PATH
        assert metadata["file_checksum"] == file_record.file_checksum
        assert metadata["parser_id"] == "python-ast"
        assert metadata["parser_version"] == CODE_GRAPH_PARSER_VERSION
        assert metadata["parser_status"] == "parsed"
        source_span = metadata["source_span"]
        assert isinstance(source_span, dict)
        assert source_span["start_line"] >= 1
        assert str(metadata["content_hash"]).startswith("sha256:")
        assert metadata["confidence"] == 1.0
        assert metadata["source"] == "code_ast_chunker"
        assert metadata["provenance_evidence_ids"] == ["evidence-main"]

    assert file_record.file_id != module_record.module_id
    assert module_record.module_id != symbol_record.symbol_id
    assert "rag_entities" not in repr(records)
    assert "rag_relations" not in repr(records)


def test_unresolved_external_imports_are_metadata_not_fake_nodes() -> None:
    records = _chunked_records("tenant-a")

    main_module = next(
        module for module in records.modules if module.module_path == "sample_app.main"
    )
    unresolved_names = {item["import_name"]: item for item in main_module.unresolved_imports}

    assert unresolved_names["json"]["target_status"] == "external"
    assert all(module.module_path != "json" for module in records.modules)
    assert all(symbol.symbol_path != "json" for symbol in records.symbols)
    assert all(edge.metadata.get("target_module") != "json" for edge in records.edges)


def test_deterministic_ids_include_tenant_source_path_module_symbol_and_parser_version() -> None:
    tenant_a_first = _chunked_records("tenant-a")
    tenant_a_second = _chunked_records("tenant-a")
    tenant_b = _chunked_records("tenant-b")

    assert [record.file_id for record in tenant_a_first.files] == [
        record.file_id for record in tenant_a_second.files
    ]
    assert [record.module_id for record in tenant_a_first.modules] == [
        record.module_id for record in tenant_a_second.modules
    ]
    assert [record.symbol_id for record in tenant_a_first.symbols] == [
        record.symbol_id for record in tenant_a_second.symbols
    ]
    assert [record.edge_id for record in tenant_a_first.edges] == [
        record.edge_id for record in tenant_a_second.edges
    ]
    assert {record.module_id for record in tenant_a_first.modules}.isdisjoint(
        {record.module_id for record in tenant_b.modules}
    )


@pytest.mark.asyncio
async def test_code_graph_tenant_isolation() -> None:
    store = InMemoryCodeGraphStore()
    tenant_a = _chunked_records("tenant-a")
    tenant_b = _chunked_records("tenant-b")

    await store.persist(tenant_a)
    await store.persist(tenant_b)

    tenant_a_modules = await store.list_modules("tenant-a")
    tenant_a_edges = await store.list_edges("tenant-a")
    tenant_b_modules = await store.list_modules("tenant-b")
    tenant_b_edges = await store.list_edges("tenant-b")

    assert tenant_a_modules
    assert tenant_a_edges
    assert tenant_b_modules
    assert tenant_b_edges
    assert {module.tenant_id for module in tenant_a_modules} == {"tenant-a"}
    assert {edge.tenant_id for edge in tenant_a_edges} == {"tenant-a"}
    assert {module.tenant_id for module in tenant_b_modules} == {"tenant-b"}
    assert {edge.tenant_id for edge in tenant_b_edges} == {"tenant-b"}
    assert {module.module_id for module in tenant_a_modules}.isdisjoint(
        {module.module_id for module in tenant_b_modules}
    )
