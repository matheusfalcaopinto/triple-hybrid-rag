"""Dependency-light table-aware ingestion helpers.

This module detects practical table forms during ingestion without requiring PDF,
DOCX, browser, OCR, database, or provider dependencies. It preserves each table as
structured JSON beside text chunks and offers a deterministic table-aware matcher
for retrieval tests and local fallbacks.
"""

from __future__ import annotations

import csv
import hashlib
import html
import json
import re
from dataclasses import dataclass, field
from html.parser import HTMLParser
from io import StringIO
from typing import Any


@dataclass(frozen=True)
class TableData:
    """Structured representation of an extracted table.

    Args:
        headers: Header cells for the table. Empty when no header could be inferred.
        rows: Body rows with cells normalized to strings.
        caption: Optional table caption or nearby title.
        source_format: Origin format such as ``markdown``, ``html``, ``csv``, ``pdf``, or ``docx``.
        page_number: One-based page or section number when available.
        table_index: Zero-based table index within the source page or document.
        metadata: Additional parser-provided metadata to preserve beside chunks.
    """

    headers: list[str]
    rows: list[list[str]]
    caption: str | None = None
    source_format: str = "unknown"
    page_number: int | None = None
    table_index: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_json_dict(self) -> dict[str, Any]:
        """Return a JSON-compatible table payload.

        Returns:
            Stable dictionary preserving the table's cells and provenance metadata.
        """

        return {
            "caption": self.caption,
            "headers": list(self.headers),
            "metadata": dict(self.metadata),
            "page_number": self.page_number,
            "row_count": len(self.rows),
            "rows": [list(row) for row in self.rows],
            "source_format": self.source_format,
            "table_index": self.table_index,
        }

    def to_json(self) -> str:
        """Serialize the table payload with stable key ordering.

        Returns:
            JSON string suitable for storage in chunk metadata or sidecar columns.
        """

        return json.dumps(self.to_json_dict(), sort_keys=True, separators=(",", ":"))

    def to_markdown(self) -> str:
        """Render the structured table as a deterministic Markdown table.

        Returns:
            Markdown table text, or an empty string when no cells are present.
        """

        if not self.headers and not self.rows:
            return ""

        column_count = max(
            [len(self.headers), *(len(row) for row in self.rows)] or [0],
        )
        headers = _pad_row(self.headers, column_count)
        rows = [_pad_row(row, column_count) for row in self.rows]
        if not headers and rows:
            headers = [f"Column {index + 1}" for index in range(column_count)]

        lines = [
            "| " + " | ".join(headers) + " |",
            "| " + " | ".join(["---"] * column_count) + " |",
        ]
        lines.extend("| " + " | ".join(row) + " |" for row in rows)
        return "\n".join(lines)

    def searchable_text(self) -> str:
        """Flatten the table into deterministic text for lexical matching.

        Returns:
            Caption, headers, and row cells joined as readable text.
        """

        parts: list[str] = []
        if self.caption:
            parts.append(self.caption)
        if self.headers:
            parts.append(" ".join(self.headers))
        parts.extend(" ".join(row) for row in self.rows)
        return "\n".join(part for part in parts if part.strip())


@dataclass(frozen=True)
class DetectedTable:
    """Table detected in source content with context and source offsets.

    Args:
        table_id: Stable content-derived table identifier.
        table: Structured table data.
        start_char: Inclusive source text start offset when known.
        end_char: Exclusive source text end offset when known.
        raw_text: Original table text when available.
        table_context: Deterministic summary of the table's shape and nearby context.
    """

    table_id: str
    table: TableData
    start_char: int | None
    end_char: int | None
    raw_text: str
    table_context: str

    def structured_json(self) -> str:
        """Return stable JSON for the detected table.

        Returns:
            Serialized table data.
        """

        return self.table.to_json()


@dataclass(frozen=True)
class TableAwareChunk:
    """Ingestion chunk that can carry structured table sidecar data.

    Args:
        chunk_id: Stable chunk identifier.
        text: Chunk text used by normal retrieval paths.
        content_type: ``text`` or ``table``.
        chunk_index: Zero-based index in the mixed chunk stream.
        metadata: Chunk metadata including table context and sidecar JSON when applicable.
        table: Structured table payload for table chunks.
    """

    chunk_id: str
    text: str
    content_type: str
    chunk_index: int
    metadata: dict[str, Any] = field(default_factory=dict)
    table: TableData | None = None


@dataclass(frozen=True)
class TableRetrievalMatch:
    """Deterministic match produced by table-aware retrieval.

    Args:
        chunk_id: Matching chunk id.
        score: Token-overlap score with a small boost for table content.
        text: Text used for matching.
        metadata: Source chunk metadata.
        table_json: Structured table JSON for table matches.
        matched_terms: Query terms found in the chunk or table.
    """

    chunk_id: str
    score: float
    text: str
    metadata: dict[str, Any]
    table_json: str | None = None
    matched_terms: list[str] = field(default_factory=list)


class TableAwareIngestor:
    """Detect, preserve, chunk, and retrieve table-aware content locally."""

    def detect_tables(
        self,
        text: str,
        *,
        source_format: str = "auto",
        page_number: int | None = 1,
        structured_tables: list[dict[str, Any] | TableData] | None = None,
    ) -> list[DetectedTable]:
        """Detect tables from text plus optional parser-provided structured rows.

        Args:
            text: Source text, possibly containing HTML, Markdown, CSV-like, or plain text.
            source_format: Source hint for generated metadata.
            page_number: Page or section number attached to detected tables.
            structured_tables: Adapter seam for PDF/DOCX/other parsers that already extracted rows.

        Returns:
            List of detected structured tables.
        """

        tables: list[DetectedTable] = []
        if structured_tables:
            for table_index, structured_table in enumerate(structured_tables):
                table = _coerce_table_data(
                    structured_table,
                    source_format=source_format,
                    page_number=page_number,
                    table_index=table_index,
                )
                tables.append(
                    self._detected_table(
                        table,
                        text=text,
                        start_char=None,
                        end_char=None,
                        raw_text=table.to_markdown(),
                    )
                )

        html_tables = _extract_html_tables(
            text, source_format=source_format, page_number=page_number
        )
        for table, start_char, end_char, raw_text in html_tables:
            tables.append(
                self._detected_table(
                    table,
                    text=text,
                    start_char=start_char,
                    end_char=end_char,
                    raw_text=raw_text,
                )
            )
        if html_tables:
            return tables

        markdown_tables = _extract_markdown_tables(
            text,
            source_format=source_format,
            page_number=page_number,
        )
        for table, start_char, end_char, raw_text in markdown_tables:
            tables.append(
                self._detected_table(
                    table,
                    text=text,
                    start_char=start_char,
                    end_char=end_char,
                    raw_text=raw_text,
                )
            )
        if markdown_tables:
            return tables

        csv_table = _extract_csv_like_table(
            text,
            source_format=source_format,
            page_number=page_number,
        )
        if csv_table is not None:
            table, start_char, end_char, raw_text = csv_table
            tables.append(
                self._detected_table(
                    table,
                    text=text,
                    start_char=start_char,
                    end_char=end_char,
                    raw_text=raw_text,
                )
            )
        return tables

    def build_chunks(
        self,
        text: str,
        *,
        document_id: str,
        source_format: str = "auto",
        page_number: int | None = 1,
        structured_tables: list[dict[str, Any] | TableData] | None = None,
    ) -> list[TableAwareChunk]:
        """Build mixed text/table chunks with structured table sidecars.

        Args:
            text: Source text to chunk.
            document_id: Stable document id used to derive chunk ids.
            source_format: Source hint preserved in table metadata.
            page_number: Page or section number attached to chunks.
            structured_tables: Optional parser-provided table rows for PDF/DOCX adapters.

        Returns:
            Ordered text and table chunks.
        """

        tables = self.detect_tables(
            text,
            source_format=source_format,
            page_number=page_number,
            structured_tables=structured_tables,
        )
        chunks: list[TableAwareChunk] = []
        cursor = 0
        for table in sorted(
            [item for item in tables if item.start_char is not None and item.end_char is not None],
            key=lambda item: item.start_char or 0,
        ):
            assert table.start_char is not None
            assert table.end_char is not None
            before = text[cursor : table.start_char].strip()
            if before:
                chunks.append(_text_chunk(document_id, before, len(chunks), page_number))
            chunks.append(_table_chunk(document_id, table, len(chunks), page_number))
            cursor = table.end_char

        trailing = text[cursor:].strip()
        if trailing:
            chunks.append(_text_chunk(document_id, trailing, len(chunks), page_number))

        for table in tables:
            if table.start_char is None or table.end_char is None:
                chunks.append(_table_chunk(document_id, table, len(chunks), page_number))

        return chunks

    def build_from_document(self, document: Any, *, document_id: str) -> list[TableAwareChunk]:
        """Build table-aware chunks from a LoadedDocument-like object.

        Args:
            document: Object with ``pages`` containing ``text``, ``tables``, and ``page_number`` fields.
            document_id: Stable document id used to derive chunk ids.

        Returns:
            Mixed chunks for every page, preserving parser-provided page tables.
        """

        chunks: list[TableAwareChunk] = []
        file_type = getattr(getattr(document, "file_type", None), "value", "document")
        for page in getattr(document, "pages", []):
            page_number = int(getattr(page, "page_number", len(chunks) + 1))
            page_text = str(getattr(page, "text", ""))
            structured_tables: list[dict[str, Any] | TableData] = [
                {"rows": _rows_from_markdown(str(table)), "source_format": file_type}
                for table in getattr(page, "tables", [])
            ]
            page_chunks = self.build_chunks(
                page_text,
                document_id=document_id,
                source_format=file_type,
                page_number=page_number,
                structured_tables=structured_tables or None,
            )
            for page_chunk in page_chunks:
                chunks.append(
                    TableAwareChunk(
                        chunk_id=page_chunk.chunk_id,
                        text=page_chunk.text,
                        content_type=page_chunk.content_type,
                        chunk_index=len(chunks),
                        metadata=page_chunk.metadata,
                        table=page_chunk.table,
                    )
                )
        return chunks

    def retrieve(
        self,
        query: str,
        chunks: list[TableAwareChunk],
        *,
        top_k: int = 10,
    ) -> list[TableRetrievalMatch]:
        """Match a query against text chunks and structured table content.

        Args:
            query: User query.
            chunks: Chunks produced by ``build_chunks`` or compatible callers.
            top_k: Maximum results to return.

        Returns:
            Ranked deterministic matches.
        """

        query_terms = _tokenize(query)
        matches: list[TableRetrievalMatch] = []
        for chunk in chunks:
            table_text = chunk.table.searchable_text() if chunk.table else ""
            searchable = "\n".join(
                part
                for part in [chunk.text, table_text, str(chunk.metadata.get("table_context", ""))]
                if part
            )
            text_terms = _tokenize(searchable)
            matched_terms = sorted(query_terms & text_terms)
            if not matched_terms:
                continue
            base_score = len(matched_terms) / max(len(query_terms), 1)
            score = min(1.0, base_score + (0.15 if chunk.table else 0.0))
            matches.append(
                TableRetrievalMatch(
                    chunk_id=chunk.chunk_id,
                    score=score,
                    text=chunk.text,
                    metadata=dict(chunk.metadata),
                    table_json=chunk.table.to_json() if chunk.table else None,
                    matched_terms=matched_terms,
                )
            )

        matches.sort(key=lambda match: (-match.score, match.chunk_id))
        return matches[:top_k]

    def _detected_table(
        self,
        table: TableData,
        *,
        text: str,
        start_char: int | None,
        end_char: int | None,
        raw_text: str,
    ) -> DetectedTable:
        table_context = _table_context(table, text=text, start_char=start_char, end_char=end_char)
        table_id = _stable_id(
            "table",
            table.to_json(),
            str(start_char),
            str(end_char),
            table_context,
        )
        return DetectedTable(
            table_id=table_id,
            table=table,
            start_char=start_char,
            end_char=end_char,
            raw_text=raw_text,
            table_context=table_context,
        )


class _HTMLTableParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.tables: list[tuple[str | None, list[str], list[list[str]]]] = []
        self._in_table = False
        self._in_caption = False
        self._in_cell = False
        self._current_caption: list[str] = []
        self._current_headers: list[str] = []
        self._current_rows: list[list[str]] = []
        self._current_row: list[str] = []
        self._current_cell: list[str] = []
        self._current_cell_is_header = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        del attrs
        if tag == "table":
            self._in_table = True
            self._current_caption = []
            self._current_headers = []
            self._current_rows = []
        elif self._in_table and tag == "caption":
            self._in_caption = True
        elif self._in_table and tag == "tr":
            self._current_row = []
        elif self._in_table and tag in {"th", "td"}:
            self._in_cell = True
            self._current_cell = []
            self._current_cell_is_header = tag == "th"

    def handle_endtag(self, tag: str) -> None:
        if tag == "table" and self._in_table:
            caption = _clean_cell(" ".join(self._current_caption)) or None
            self.tables.append((caption, self._current_headers, self._current_rows))
            self._in_table = False
        elif self._in_table and tag == "caption":
            self._in_caption = False
        elif self._in_table and tag in {"th", "td"} and self._in_cell:
            cell = _clean_cell(" ".join(self._current_cell))
            self._current_row.append(cell)
            if self._current_cell_is_header:
                self._current_headers.append(cell)
            self._in_cell = False
        elif self._in_table and tag == "tr" and self._current_row:
            if self._current_row != self._current_headers:
                self._current_rows.append(self._current_row)
            self._current_row = []

    def handle_data(self, data: str) -> None:
        if self._in_caption:
            self._current_caption.append(data)
        elif self._in_cell:
            self._current_cell.append(data)


def _extract_html_tables(
    text: str,
    *,
    source_format: str,
    page_number: int | None,
) -> list[tuple[TableData, int, int, str]]:
    matches = list(re.finditer(r"(?is)<table\b.*?</table>", text))
    extracted: list[tuple[TableData, int, int, str]] = []
    for table_index, match in enumerate(matches):
        parser = _HTMLTableParser()
        parser.feed(match.group(0))
        for caption, headers, rows in parser.tables:
            if headers or rows:
                table = TableData(
                    headers=headers,
                    rows=rows,
                    caption=caption,
                    source_format="html" if source_format == "auto" else source_format,
                    page_number=page_number,
                    table_index=table_index,
                )
                extracted.append((table, match.start(), match.end(), match.group(0)))
    return extracted


def _extract_markdown_tables(
    text: str,
    *,
    source_format: str,
    page_number: int | None,
) -> list[tuple[TableData, int, int, str]]:
    lines = text.splitlines(keepends=True)
    line_starts: list[int] = []
    offset = 0
    for line in lines:
        line_starts.append(offset)
        offset += len(line)

    extracted: list[tuple[TableData, int, int, str]] = []
    index = 0
    while index < len(lines):
        if not _looks_like_markdown_row(lines[index]):
            index += 1
            continue
        start_index = index
        table_lines: list[str] = []
        while index < len(lines) and _looks_like_markdown_row(lines[index]):
            table_lines.append(lines[index].strip())
            index += 1
        if len(table_lines) >= 2 and _is_markdown_separator(table_lines[1]):
            headers = _split_markdown_row(table_lines[0])
            rows = [_split_markdown_row(line) for line in table_lines[2:]]
            start_char = line_starts[start_index]
            end_char = line_starts[index - 1] + len(lines[index - 1])
            table = TableData(
                headers=headers,
                rows=rows,
                source_format="markdown" if source_format == "auto" else source_format,
                page_number=page_number,
                table_index=len(extracted),
            )
            extracted.append((table, start_char, end_char, "\n".join(table_lines)))
        index += 1
    return extracted


def _extract_csv_like_table(
    text: str,
    *,
    source_format: str,
    page_number: int | None,
) -> tuple[TableData, int, int, str] | None:
    stripped = text.strip()
    if not stripped or "\n" not in stripped:
        return None
    delimiter = "\t" if "\t" in stripped and stripped.count("\t") >= stripped.count(",") else ","
    if delimiter not in stripped:
        return None
    rows = [
        [_clean_cell(cell) for cell in row]
        for row in csv.reader(StringIO(stripped), delimiter=delimiter)
    ]
    rows = [row for row in rows if any(cell for cell in row)]
    if len(rows) < 2 or max(len(row) for row in rows) < 2:
        return None
    row_widths = [len(row) for row in rows]
    common_width = max({len(row) for row in rows}, key=row_widths.count)
    normalized = [_pad_row(row, common_width) for row in rows if len(row) >= 2]
    if len(normalized) < 2:
        return None
    table = TableData(
        headers=normalized[0],
        rows=normalized[1:],
        source_format="csv" if source_format == "auto" else source_format,
        page_number=page_number,
        table_index=0,
    )
    start_char = text.index(stripped)
    return table, start_char, start_char + len(stripped), stripped


def _coerce_table_data(
    value: dict[str, Any] | TableData,
    *,
    source_format: str,
    page_number: int | None,
    table_index: int,
) -> TableData:
    if isinstance(value, TableData):
        return value

    rows_value = value.get("rows", [])
    rows = [[_clean_cell(cell) for cell in row] for row in rows_value]
    headers_value = value.get("headers")
    if headers_value is None and rows:
        headers = rows[0]
        body_rows = rows[1:]
    else:
        headers = [_clean_cell(cell) for cell in headers_value or []]
        body_rows = rows
    return TableData(
        headers=headers,
        rows=body_rows,
        caption=str(value["caption"]) if value.get("caption") is not None else None,
        source_format=str(value.get("source_format") or source_format),
        page_number=int(value.get("page_number") or page_number or 0) or None,
        table_index=int(value.get("table_index", table_index)),
        metadata=dict(value.get("metadata") or {}),
    )


def _rows_from_markdown(markdown_table: str) -> list[list[str]]:
    rows = [_split_markdown_row(line) for line in markdown_table.splitlines()]
    return [row for row in rows if row and not all(_is_separator_cell(cell) for cell in row)]


def _table_context(
    table: TableData,
    *,
    text: str,
    start_char: int | None,
    end_char: int | None,
) -> str:
    columns = len(table.headers) or max((len(row) for row in table.rows), default=0)
    context_parts = [f"Table with {len(table.rows)} rows and {columns} columns"]
    if table.caption:
        context_parts.append(f"caption: {table.caption}")
    if table.headers:
        context_parts.append("headers: " + ", ".join(table.headers))
    if start_char is not None and end_char is not None:
        before = _nearest_sentence(text[:start_char], from_end=True)
        after = _nearest_sentence(text[end_char:], from_end=False)
        if before:
            context_parts.append(f"before: {before}")
        if after:
            context_parts.append(f"after: {after}")
    return "; ".join(context_parts)


def _nearest_sentence(text: str, *, from_end: bool) -> str:
    cleaned = re.sub(r"\s+", " ", html.unescape(text)).strip()
    if not cleaned:
        return ""
    sentences = [part.strip() for part in re.split(r"(?<=[.!?])\s+", cleaned) if part.strip()]
    selected = sentences[-1] if from_end and sentences else sentences[0]
    return selected[:160]


def _text_chunk(
    document_id: str,
    text: str,
    chunk_index: int,
    page_number: int | None,
) -> TableAwareChunk:
    return TableAwareChunk(
        chunk_id=_stable_id(document_id, "text", str(chunk_index), text),
        text=text,
        content_type="text",
        chunk_index=chunk_index,
        metadata={"content_type": "text", "modality": "text", "page_number": page_number},
    )


def _table_chunk(
    document_id: str,
    table: DetectedTable,
    chunk_index: int,
    page_number: int | None,
) -> TableAwareChunk:
    table_json = table.structured_json()
    return TableAwareChunk(
        chunk_id=_stable_id(document_id, "table", str(chunk_index), table.table_id),
        text=table.table.to_markdown() or table.raw_text,
        content_type="table",
        chunk_index=chunk_index,
        metadata={
            "atomic": True,
            "content_type": "table",
            "modality": "table",
            "page_number": page_number,
            "source_format": table.table.source_format,
            "structured_json": table_json,
            "table_context": table.table_context,
            "table_id": table.table_id,
            "start_char": table.start_char,
            "end_char": table.end_char,
            "table_json": table.table.to_json_dict(),
        },
        table=table.table,
    )


def _looks_like_markdown_row(line: str) -> bool:
    stripped = line.strip()
    return stripped.startswith("|") and stripped.endswith("|") and stripped.count("|") >= 2


def _is_markdown_separator(line: str) -> bool:
    cells = _split_markdown_row(line)
    return bool(cells) and all(_is_separator_cell(cell) for cell in cells)


def _is_separator_cell(cell: str) -> bool:
    stripped = cell.strip()
    return bool(stripped) and set(stripped) <= {"-", ":"} and "-" in stripped


def _split_markdown_row(line: str) -> list[str]:
    stripped = line.strip().strip("|")
    return [_clean_cell(cell) for cell in stripped.split("|")]


def _pad_row(row: list[str], width: int) -> list[str]:
    return [*row, *("" for _ in range(max(width - len(row), 0)))]


def _clean_cell(value: Any) -> str:
    return re.sub(r"\s+", " ", html.unescape(str(value))).strip()


def _tokenize(text: str) -> set[str]:
    return {token for token in re.findall(r"[a-z0-9]+", text.lower()) if token}


def _stable_id(*parts: str) -> str:
    digest = hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()[:16]
    return f"tbl-{digest}"
