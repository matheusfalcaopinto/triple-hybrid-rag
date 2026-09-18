# pyright: reportMissingImports=false, reportUnknownArgumentType=false, reportUnknownMemberType=false, reportUnknownParameterType=false, reportUnknownVariableType=false

from __future__ import annotations

import hashlib
from pathlib import Path

from triple_hybrid_rag.code_ast_chunker import chunk_code_source_file
from triple_hybrid_rag.code_source_scanner import CodeSourceFile

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_CODEBASE = PROJECT_ROOT / "tests" / "fixtures" / "codebase_sample"


def _source_file(path: str, *, language: str, parser_eligible: bool = True) -> CodeSourceFile:
    fixture_path = SAMPLE_CODEBASE / path
    content = fixture_path.read_bytes()
    return CodeSourceFile(
        path=path,
        size_bytes=len(content),
        sha256=hashlib.sha256(content).hexdigest(),
        language=language,
        parser_eligible=parser_eligible,
        parse_status="degraded" if parser_eligible else "unsupported",
        source_root_id="sample-repo",
    )


def test_python_symbol_chunks_have_exact_spans() -> None:
    relative_path = "python_app/src/sample_app/math_utils.py"
    source_file = _source_file(relative_path, language="python")
    content = (SAMPLE_CODEBASE / relative_path).read_text(encoding="utf-8")

    result = chunk_code_source_file(source_file, content)
    public = result.to_public_dict()

    assert result.parse_status == "parsed"
    assert public["source_root_id"] == "sample-repo"
    assert public["path"] == relative_path
    assert public["sha256"] == source_file.sha256
    assert public["parser_eligible"] is True

    module_chunk = result.chunks[0]
    add_chunk = next(symbol for symbol in result.symbols if symbol.qualified_name.endswith(".add"))

    assert module_chunk.chunk_type == "module_overview"
    assert module_chunk.module_name == "sample_app.math_utils"
    assert module_chunk.qualified_name == "sample_app.math_utils"
    assert add_chunk.qualified_name == "sample_app.math_utils.add"
    assert add_chunk.symbol_name == "add"
    assert add_chunk.symbol_type == "function"
    assert add_chunk.text == (
        "def add(left: int, right: int) -> int:\n"
        '    """Return the sum of two integers."""\n'
        "    return left + right"
    )
    assert add_chunk.span.to_public_dict() == {
        "start_line": 4,
        "end_line": 6,
        "start_column": 0,
        "end_column": 23,
        "start_char": 59,
        "end_char": 163,
        "start_byte": 59,
        "end_byte": 163,
    }


def test_malformed_python_returns_parse_error_without_symbols() -> None:
    relative_path = "python_app/src/sample_app/broken.py"
    source_file = _source_file(relative_path, language="python")
    content = (SAMPLE_CODEBASE / relative_path).read_text(encoding="utf-8")

    result = chunk_code_source_file(source_file, content)

    assert result.parse_status == "parse_error"
    assert result.chunks == []
    assert result.symbols == []
    assert result.error is not None
    assert result.metadata == {"reason": "python_syntax_error"}


def test_ts_dependency_light_scanner_emits_real_symbols() -> None:
    relative_path = "web/app.ts"
    source_file = _source_file(relative_path, language="typescript")
    content = (SAMPLE_CODEBASE / relative_path).read_text(encoding="utf-8")

    result = chunk_code_source_file(source_file, content)
    public = result.to_public_dict()

    assert result.parse_status == "parsed"
    assert [symbol.symbol_name for symbol in result.symbols] == ["greeting"]
    assert [symbol.symbol_type for symbol in result.symbols] == ["constant"]
    assert [chunk.chunk_type for chunk in result.chunks] == ["module_overview", "symbol"]
    assert public["symbols"][0]["qualified_name"] == "web.app.greeting"
    assert result.metadata == {
        "module_name": "web.app",
        "symbol_count": 1,
        "parser": "dependency_light_scanner",
    }


def test_unsupported_file_emits_no_chunks_or_symbols() -> None:
    source_file = CodeSourceFile(
        path="README.md",
        size_bytes=12,
        sha256="abc",
        language=None,
        parser_eligible=False,
        parse_status="unsupported",
        source_root_id="sample-repo",
    )

    result = chunk_code_source_file(source_file, "# Sample\n")

    assert result.parse_status == "unsupported"
    assert result.chunks == []
    assert result.symbols == []
