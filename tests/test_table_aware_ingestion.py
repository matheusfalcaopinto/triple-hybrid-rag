from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any


def _load_table_aware_module() -> ModuleType:
    module_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "triple_hybrid_rag"
        / "ingestion"
        / "table_aware.py"
    )
    spec = importlib.util.spec_from_file_location("table_aware_under_test", module_path)
    assert spec is not None
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


table_aware = _load_table_aware_module()
TableAwareIngestor: Any = table_aware.TableAwareIngestor


def test_detects_markdown_table_and_generates_context() -> None:
    text = """# Results

The benchmark summary is below.

| Metric | Value |
| --- | --- |
| Recall | 0.91 |
| MRR | 0.82 |

These values passed the threshold.
"""
    ingestor = TableAwareIngestor()

    tables = ingestor.detect_tables(text, source_format="markdown", page_number=3)

    assert len(tables) == 1
    table = tables[0]
    assert table.table.headers == ["Metric", "Value"]
    assert table.table.rows == [["Recall", "0.91"], ["MRR", "0.82"]]
    assert table.table.page_number == 3
    assert "Table with 2 rows and 2 columns" in table.table_context
    assert "headers: Metric, Value" in table.table_context
    assert "benchmark summary" in table.table_context
    assert "passed the threshold" in table.table_context


def test_detects_html_table_and_preserves_structured_json() -> None:
    text = """<p>Quarterly revenue:</p>
<table><caption>Revenue</caption><tr><th>Quarter</th><th>Total</th></tr>
<tr><td>Q1</td><td>$10</td></tr><tr><td>Q2</td><td>$12</td></tr></table>
<p>End.</p>"""
    ingestor = TableAwareIngestor()

    tables = ingestor.detect_tables(text, source_format="html", page_number=1)

    assert len(tables) == 1
    payload = tables[0].table.to_json_dict()
    assert payload["caption"] == "Revenue"
    assert payload["headers"] == ["Quarter", "Total"]
    assert payload["rows"] == [["Q1", "$10"], ["Q2", "$12"]]
    assert payload["row_count"] == 2
    assert '"source_format":"html"' in tables[0].structured_json()


def test_detects_csv_like_table_without_optional_dependencies() -> None:
    text = "city,population\nOslo,709000\nBergen,290000\n"
    ingestor = TableAwareIngestor()

    tables = ingestor.detect_tables(text, source_format="csv", page_number=1)

    assert len(tables) == 1
    assert tables[0].table.headers == ["city", "population"]
    assert tables[0].table.rows == [["Oslo", "709000"], ["Bergen", "290000"]]
    assert tables[0].table.to_markdown().startswith("| city | population |")


def test_build_chunks_keeps_text_and_table_metadata_sidecar() -> None:
    table = "| Name | Score |\n| --- | --- |\n| Ada | 98 |"
    text = f"Leaderboard before table.\n\n{table}\n\nNarrative after table."
    ingestor = TableAwareIngestor()

    chunks = ingestor.build_chunks(
        text,
        document_id="doc-table-1",
        source_format="markdown",
        page_number=2,
    )

    assert [chunk.content_type for chunk in chunks] == ["text", "table", "text"]
    table_chunk = chunks[1]
    assert table_chunk.metadata["atomic"] is True
    assert table_chunk.metadata["modality"] == "table"
    assert table_chunk.metadata["page_number"] == 2
    assert table_chunk.metadata["table_json"]["headers"] == ["Name", "Score"]
    assert '"rows":[["Ada","98"]]' in table_chunk.metadata["structured_json"]
    assert "Leaderboard before table" in table_chunk.metadata["table_context"]
    assert "Narrative after table" in table_chunk.metadata["table_context"]


def test_pdf_docx_adapter_seam_preserves_parser_provided_rows() -> None:
    ingestor = TableAwareIngestor()
    structured_tables = [
        {
            "headers": ["Clause", "Limit"],
            "rows": [["Warranty", "12 months"], ["Liability", "$5000"]],
            "caption": "Contract terms",
            "metadata": {"parser": "docx-table"},
        }
    ]

    chunks = ingestor.build_chunks(
        "Contract summary text with parser extracted tables.",
        document_id="doc-docx-1",
        source_format="docx",
        page_number=1,
        structured_tables=structured_tables,
    )

    assert [chunk.content_type for chunk in chunks] == ["text", "table"]
    table_chunk = chunks[1]
    assert table_chunk.table is not None
    assert table_chunk.table.caption == "Contract terms"
    assert table_chunk.table.metadata == {"parser": "docx-table"}
    assert table_chunk.metadata["source_format"] == "docx"
    assert "Clause" in table_chunk.text
    assert "Warranty" in table_chunk.text


def test_loaded_document_like_pages_can_preserve_existing_page_tables() -> None:
    ingestor = TableAwareIngestor()
    document = SimpleNamespace(
        file_type=SimpleNamespace(value="pdf"),
        pages=[
            SimpleNamespace(
                page_number=4,
                text="Extracted PDF text.",
                tables=["| Item | Qty |\n| --- | --- |\n| Bolt | 7 |"],
            )
        ],
    )

    chunks = ingestor.build_from_document(document, document_id="doc-pdf-1")

    assert [chunk.content_type for chunk in chunks] == ["text", "table"]
    assert chunks[1].metadata["page_number"] == 4
    assert chunks[1].metadata["source_format"] == "pdf"
    assert chunks[1].metadata["table_json"]["rows"] == [["Bolt", "7"]]


def test_table_aware_retrieval_matches_table_content_and_context() -> None:
    table = "| Product | Revenue |\n| --- | --- |\n| Atlas | 1200 |\n| Boreal | 900 |"
    text = f"Sales report.\n\n{table}\n\nRevenue totals are final."
    ingestor = TableAwareIngestor()
    chunks = ingestor.build_chunks(text, document_id="doc-sales-1", source_format="markdown")

    matches = ingestor.retrieve("Atlas revenue", chunks, top_k=3)

    assert matches
    assert matches[0].metadata["modality"] == "table"
    assert matches[0].table_json is not None
    assert matches[0].matched_terms == ["atlas", "revenue"]
    assert matches[0].score > 0.9
