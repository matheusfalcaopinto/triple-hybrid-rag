# pyright: reportMissingImports=false, reportMissingTypeStubs=false, reportUnknownArgumentType=false, reportUnknownMemberType=false, reportUnknownParameterType=false, reportUnknownVariableType=false

"""AST-aware chunking for optional code-aware ingestion.

This module consumes Task 55 source manifest entries plus caller-provided file
content. It never imports or executes scanned source code.
"""

from __future__ import annotations

import ast
import hashlib
import re
from dataclasses import asdict, dataclass, field
from pathlib import PurePosixPath

from triple_hybrid_rag.code_ingestion_contract import CODE_INGESTION_PARSE_STATUSES
from triple_hybrid_rag.code_source_scanner import CodeSourceFile

PARSED_STATUS = "parsed"
DEGRADED_STATUS = "degraded"
UNSUPPORTED_STATUS = "unsupported"
PARSE_ERROR_STATUS = "parse_error"

VALID_PARSE_STATUSES = set(CODE_INGESTION_PARSE_STATUSES)
type PythonSymbolNode = ast.AsyncFunctionDef | ast.ClassDef | ast.FunctionDef
PYTHON_SYMBOL_NODES = (ast.AsyncFunctionDef, ast.ClassDef, ast.FunctionDef)
JAVASCRIPT_METHOD_EXCLUSIONS = {
    "catch",
    "do",
    "for",
    "function",
    "if",
    "switch",
    "while",
}
JS_CLASS_PATTERN = re.compile(
    r"(?m)^(?P<prefix>\s*(?:export\s+default\s+|export\s+)?)class\s+(?P<name>[A-Za-z_$][\w$]*)\b"
)
JS_FUNCTION_PATTERN = re.compile(
    r"(?m)^\s*(?:export\s+)?(?:async\s+)?function\s+(?P<name>[A-Za-z_$][\w$]*)\s*\("
)
JS_ARROW_PATTERN = re.compile(
    r"(?m)^\s*(?:export\s+)?(?:const|let|var)\s+(?P<name>[A-Za-z_$][\w$]*)\s*=\s*(?:async\s*)?(?:\([^)]*\)|[A-Za-z_$][\w$]*)\s*=>"
)
JS_CONST_PATTERN = re.compile(
    r"(?m)^\s*(?:export\s+)?(?:const|let|var)\s+(?P<name>[A-Za-z_$][\w$]*)\b"
)
JS_METHOD_PATTERN = re.compile(
    r"(?m)^\s*(?:async\s+)?(?P<name>[A-Za-z_$][\w$]*)\s*\([^;{}]*\)\s*\{"
)


@dataclass(frozen=True)
class CodeSpan:
    """Exact source span using one-based lines plus char and byte offsets."""

    start_line: int
    end_line: int
    start_column: int
    end_column: int
    start_char: int
    end_char: int
    start_byte: int
    end_byte: int

    def to_public_dict(self) -> dict[str, int]:
        """Return a JSON-safe span dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class CodeChunk:
    """One code-aware retrieval chunk."""

    chunk_id: str
    chunk_type: str
    text: str
    path: str
    language: str
    source_root_id: str
    sha256: str | None
    module_name: str | None
    symbol_name: str | None
    qualified_name: str | None
    symbol_type: str | None
    span: CodeSpan
    metadata: dict[str, object] = field(default_factory=dict)

    def to_public_dict(self) -> dict[str, object]:
        """Return a JSON-safe chunk dictionary."""
        payload = asdict(self)
        payload["span"] = self.span.to_public_dict()
        return payload


@dataclass(frozen=True)
class CodeAstChunkingResult:
    """Chunking result for one scanned source file."""

    path: str
    language: str | None
    source_root_id: str
    sha256: str | None
    parser_eligible: bool
    parse_status: str
    chunks: list[CodeChunk]
    symbols: list[CodeChunk]
    error: str | None = None
    metadata: dict[str, object] = field(default_factory=dict)

    def to_public_dict(self) -> dict[str, object]:
        """Return a JSON-safe result dictionary."""
        return {
            "path": self.path,
            "language": self.language,
            "source_root_id": self.source_root_id,
            "sha256": self.sha256,
            "parser_eligible": self.parser_eligible,
            "parse_status": self.parse_status,
            "chunks": [chunk.to_public_dict() for chunk in self.chunks],
            "symbols": [symbol.to_public_dict() for symbol in self.symbols],
            "error": self.error,
            "metadata": self.metadata,
        }


def chunk_code_source_file(
    source_file: CodeSourceFile, content: str | bytes
) -> CodeAstChunkingResult:
    """Chunk one scanned source file using the approved parser path.

    Args:
        source_file: Task 55 manifest entry with repo-relative path metadata.
        content: Source bytes or decoded source text supplied by the caller.

    Returns:
        Code-aware chunking result. Only Python files that parse successfully
        emit symbol chunks; unsupported/degraded/error files emit no symbols.
    """
    if source_file.parse_status.startswith("skipped_"):
        return _empty_result(source_file, source_file.parse_status)
    if source_file.language in {"typescript", "javascript"}:
        return _chunk_javascript_like_source_file(source_file, content)
    if source_file.language != "python":
        status = DEGRADED_STATUS if source_file.parser_eligible else UNSUPPORTED_STATUS
        return _empty_result(
            source_file,
            status,
            metadata={"reason": "unsupported_language", "parser": None},
        )

    source_text = _decode_source(content)
    try:
        module = ast.parse(source_text, filename=source_file.path)
    except SyntaxError as exc:
        return _empty_result(
            source_file,
            PARSE_ERROR_STATUS,
            error=f"{exc.__class__.__name__}: {exc.msg} at line {exc.lineno}",
            metadata={"reason": "python_syntax_error"},
        )

    line_index = _LineIndex(source_text)
    module_name = python_module_name_from_path(source_file.path)
    module_span = line_index.module_span()
    chunks = [
        CodeChunk(
            chunk_id=_chunk_id(source_file, "module", module_name),
            chunk_type="module_overview",
            text=source_text,
            path=source_file.path,
            language="python",
            source_root_id=source_file.source_root_id,
            sha256=source_file.sha256,
            module_name=module_name,
            symbol_name=module_name,
            qualified_name=module_name,
            symbol_type="module",
            span=module_span,
            metadata={"parse_status": PARSED_STATUS},
        )
    ]
    symbols = _python_symbol_chunks(module, source_file, source_text, line_index, module_name)
    chunks.extend(symbols)
    return CodeAstChunkingResult(
        path=source_file.path,
        language="python",
        source_root_id=source_file.source_root_id,
        sha256=source_file.sha256,
        parser_eligible=source_file.parser_eligible,
        parse_status=PARSED_STATUS,
        chunks=chunks,
        symbols=symbols,
        metadata={"module_name": module_name, "symbol_count": len(symbols)},
    )


def python_module_name_from_path(path: str) -> str:
    """Derive a stable Python module name from a repo-relative POSIX path."""
    pure_path = PurePosixPath(path)
    parts = list(pure_path.with_suffix("").parts)
    if "src" in parts:
        parts = parts[parts.index("src") + 1 :]
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def code_module_name_from_path(path: str) -> str:
    """Derive a stable module name for Python, TypeScript, and JavaScript paths."""

    pure_path = PurePosixPath(path)
    parts = list(pure_path.with_suffix("").parts)
    if "src" in parts:
        parts = parts[parts.index("src") + 1 :]
    if parts and parts[-1] in {"__init__", "index"}:
        parts = parts[:-1]
    return ".".join(parts)


def _chunk_javascript_like_source_file(
    source_file: CodeSourceFile, content: str | bytes
) -> CodeAstChunkingResult:
    source_text = _decode_source(content)
    line_index = _LineIndex(source_text)
    module_name = code_module_name_from_path(source_file.path)
    language = source_file.language or "javascript"
    module_span = line_index.module_span()
    chunks = [
        CodeChunk(
            chunk_id=_chunk_id(source_file, "module", module_name),
            chunk_type="module_overview",
            text=source_text,
            path=source_file.path,
            language=language,
            source_root_id=source_file.source_root_id,
            sha256=source_file.sha256,
            module_name=module_name,
            symbol_name=module_name,
            qualified_name=module_name,
            symbol_type="module",
            span=module_span,
            metadata={"parse_status": PARSED_STATUS, "parser": "dependency_light_scanner"},
        )
    ]
    symbols = _javascript_like_symbol_chunks(
        source_file, source_text, line_index, module_name, language
    )
    chunks.extend(symbols)
    return CodeAstChunkingResult(
        path=source_file.path,
        language=language,
        source_root_id=source_file.source_root_id,
        sha256=source_file.sha256,
        parser_eligible=source_file.parser_eligible,
        parse_status=PARSED_STATUS,
        chunks=chunks,
        symbols=symbols,
        metadata={
            "module_name": module_name,
            "symbol_count": len(symbols),
            "parser": "dependency_light_scanner",
        },
    )


def _javascript_like_symbol_chunks(
    source_file: CodeSourceFile,
    source_text: str,
    line_index: _LineIndex,
    module_name: str,
    language: str,
) -> list[CodeChunk]:
    candidates: list[tuple[int, int, str, str, str]] = []
    class_ranges: list[tuple[int, int, str]] = []

    for match in JS_CLASS_PATTERN.finditer(source_text):
        name = match.group("name")
        start, end = _js_declaration_bounds(source_text, match.start())
        class_ranges.append((start, end, name))
        candidates.append((start, end, name, f"{module_name}.{name}", "class"))

    for pattern, symbol_type in (
        (JS_FUNCTION_PATTERN, "function"),
        (JS_ARROW_PATTERN, "function"),
    ):
        for match in pattern.finditer(source_text):
            if _offset_inside_ranges(match.start(), class_ranges):
                continue
            name = match.group("name")
            start, end = _js_declaration_bounds(source_text, match.start())
            candidates.append((start, end, name, f"{module_name}.{name}", symbol_type))

    existing_starts = {start for start, _end, _name, _qualified_name, _type in candidates}
    for match in JS_CONST_PATTERN.finditer(source_text):
        if match.start() in existing_starts or _offset_inside_ranges(match.start(), class_ranges):
            continue
        name = match.group("name")
        start = match.start()
        line_end = source_text.find("\n", start)
        end = len(source_text) if line_end == -1 else line_end
        candidates.append((start, end, name, f"{module_name}.{name}", "constant"))

    for class_start, class_end, class_name in class_ranges:
        class_body = source_text[class_start:class_end]
        for match in JS_METHOD_PATTERN.finditer(class_body):
            name = match.group("name")
            if name in JAVASCRIPT_METHOD_EXCLUSIONS:
                continue
            start = class_start + match.start()
            end = _js_declaration_bounds(source_text, start)[1]
            candidates.append(
                (start, end, name, f"{module_name}.{class_name}.{name}", "method")
            )

    deduped: dict[tuple[str, int], tuple[int, int, str, str, str]] = {}
    for candidate in candidates:
        deduped[(candidate[3], candidate[0])] = candidate

    chunks: list[CodeChunk] = []
    for start, end, symbol_name, qualified_name, symbol_type in sorted(deduped.values()):
        span = line_index.offset_span(start, end)
        chunks.append(
            CodeChunk(
                chunk_id=_chunk_id(source_file, "symbol", qualified_name),
                chunk_type="symbol",
                text=source_text[start:end],
                path=source_file.path,
                language=language,
                source_root_id=source_file.source_root_id,
                sha256=source_file.sha256,
                module_name=module_name,
                symbol_name=symbol_name,
                qualified_name=qualified_name,
                symbol_type=symbol_type,
                span=span,
                metadata={"parse_status": PARSED_STATUS, "parser": "dependency_light_scanner"},
            )
        )
    return chunks


def _js_declaration_bounds(source_text: str, start: int) -> tuple[int, int]:
    brace_index = source_text.find("{", start)
    line_end = source_text.find("\n", start)
    if line_end == -1:
        line_end = len(source_text)
    if brace_index == -1 or brace_index > line_end and "=>" not in source_text[start:line_end]:
        return start, line_end
    if brace_index == -1:
        return start, line_end
    depth = 0
    in_string: str | None = None
    escape = False
    for index in range(brace_index, len(source_text)):
        char = source_text[index]
        if in_string is not None:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == in_string:
                in_string = None
            continue
        if char in {'"', "'", "`"}:
            in_string = char
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return start, index + 1
    return start, len(source_text)


def _offset_inside_ranges(offset: int, ranges: list[tuple[int, int, str]]) -> bool:
    return any(start < offset < end for start, end, _name in ranges)


def _python_symbol_chunks(
    module: ast.Module,
    source_file: CodeSourceFile,
    source_text: str,
    line_index: _LineIndex,
    module_name: str,
) -> list[CodeChunk]:
    chunks: list[CodeChunk] = []
    for node, parent_names in _iter_python_symbols(module):
        symbol_name = node.name
        qualified_name = ".".join([module_name, *parent_names, symbol_name])
        symbol_type = _symbol_type(node, parent_names)
        span = line_index.node_span(node)
        chunks.append(
            CodeChunk(
                chunk_id=_chunk_id(source_file, "symbol", qualified_name),
                chunk_type="symbol",
                text=source_text[span.start_char : span.end_char],
                path=source_file.path,
                language="python",
                source_root_id=source_file.source_root_id,
                sha256=source_file.sha256,
                module_name=module_name,
                symbol_name=symbol_name,
                qualified_name=qualified_name,
                symbol_type=symbol_type,
                span=span,
                metadata={"parse_status": PARSED_STATUS},
            )
        )
    return chunks


def _iter_python_symbols(module: ast.Module) -> list[tuple[PythonSymbolNode, list[str]]]:
    symbols: list[tuple[PythonSymbolNode, list[str]]] = []

    def visit_body(body: list[ast.stmt], parents: list[str]) -> None:
        for statement in body:
            if isinstance(statement, PYTHON_SYMBOL_NODES):
                symbols.append((statement, parents.copy()))
                if isinstance(statement, ast.ClassDef):
                    visit_body(statement.body, [*parents, statement.name])

    visit_body(module.body, [])
    return symbols


def _symbol_type(node: PythonSymbolNode, parents: list[str]) -> str:
    if isinstance(node, ast.ClassDef):
        return "class"
    if parents:
        return "method"
    return "function"


def _empty_result(
    source_file: CodeSourceFile,
    parse_status: str,
    *,
    error: str | None = None,
    metadata: dict[str, object] | None = None,
) -> CodeAstChunkingResult:
    if parse_status not in VALID_PARSE_STATUSES:
        raise ValueError(f"Unsupported parse status: {parse_status}")
    return CodeAstChunkingResult(
        path=source_file.path,
        language=source_file.language,
        source_root_id=source_file.source_root_id,
        sha256=source_file.sha256,
        parser_eligible=source_file.parser_eligible,
        parse_status=parse_status,
        chunks=[],
        symbols=[],
        error=error,
        metadata=metadata or {},
    )


def _decode_source(content: str | bytes) -> str:
    if isinstance(content, str):
        return content
    return content.decode("utf-8")


def _chunk_id(source_file: CodeSourceFile, kind: str, identity: str) -> str:
    stable = (
        f"{source_file.source_root_id}:{source_file.path}:{source_file.sha256}:{kind}:{identity}"
    )
    return hashlib.sha256(stable.encode("utf-8")).hexdigest()[:32]


class _LineIndex:
    def __init__(self, text: str) -> None:
        self.text: str = text
        self.lines: list[str] = text.splitlines(keepends=True)
        self.char_starts: list[int] = []
        self.byte_starts: list[int] = []
        char_offset = 0
        byte_offset = 0
        for line in self.lines:
            self.char_starts.append(char_offset)
            self.byte_starts.append(byte_offset)
            char_offset += len(line)
            byte_offset += len(line.encode("utf-8"))
        if not self.lines:
            self.char_starts.append(0)
            self.byte_starts.append(0)

    def module_span(self) -> CodeSpan:
        end_line = max(len(self.lines), 1)
        end_column = len(self.lines[-1].rstrip("\r\n")) if self.lines else 0
        return CodeSpan(
            start_line=1,
            end_line=end_line,
            start_column=0,
            end_column=end_column,
            start_char=0,
            end_char=len(self.text),
            start_byte=0,
            end_byte=len(self.text.encode("utf-8")),
        )

    def offset_span(self, start_char: int, end_char: int) -> CodeSpan:
        start_line = self._line_number_for_offset(start_char)
        end_line = self._line_number_for_offset(max(end_char - 1, start_char))
        start_column = self._byte_column(start_line, start_char)
        end_column = self._byte_column(end_line, end_char)
        return CodeSpan(
            start_line=start_line,
            end_line=end_line,
            start_column=start_column,
            end_column=end_column,
            start_char=start_char,
            end_char=end_char,
            start_byte=self.byte_starts[start_line - 1] + start_column,
            end_byte=self.byte_starts[end_line - 1] + end_column,
        )

    def node_span(self, node: PythonSymbolNode) -> CodeSpan:
        if (
            not hasattr(node, "lineno")
            or not hasattr(node, "end_lineno")
            or not hasattr(node, "col_offset")
            or not hasattr(node, "end_col_offset")
            or node.end_lineno is None
            or node.end_col_offset is None
        ):
            raise ValueError("Python AST node is missing exact span metadata")
        start_line = node.lineno
        end_line = node.end_lineno
        start_char = self._char_offset(start_line, node.col_offset)
        end_char = self._char_offset(end_line, node.end_col_offset)
        start_byte = self.byte_starts[start_line - 1] + node.col_offset
        end_byte = self.byte_starts[end_line - 1] + node.end_col_offset
        return CodeSpan(
            start_line=start_line,
            end_line=end_line,
            start_column=node.col_offset,
            end_column=node.end_col_offset,
            start_char=start_char,
            end_char=end_char,
            start_byte=start_byte,
            end_byte=end_byte,
        )

    def _char_offset(self, line_number: int, byte_column: int) -> int:
        line = self.lines[line_number - 1]
        prefix = line.encode("utf-8")[:byte_column].decode("utf-8")
        return self.char_starts[line_number - 1] + len(prefix)

    def _line_number_for_offset(self, offset: int) -> int:
        bounded = min(max(offset, 0), len(self.text))
        line_number = 1
        for index, start in enumerate(self.char_starts, start=1):
            if start > bounded:
                break
            line_number = index
        return line_number

    def _byte_column(self, line_number: int, offset: int) -> int:
        line_start = self.char_starts[line_number - 1]
        column_text = self.text[line_start:offset]
        if "\n" in column_text:
            column_text = column_text.rsplit("\n", maxsplit=1)[-1]
        return len(column_text.encode("utf-8"))
