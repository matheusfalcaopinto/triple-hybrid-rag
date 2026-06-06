from pathlib import Path

from triple_hybrid_rag.tool_validator import (  # pyright: ignore[reportMissingImports]
    SourceLocation,
    ToolSchemaCandidate,
    discover_repository_tool_schemas,
    validate_tool_schema,
    validate_tool_schemas,
)


def _valid_input_schema() -> dict[str, object]:
    return {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "query": {
                "type": "string",
                "description": "User search query.",
                "minLength": 1,
            }
        },
        "required": ["query"],
    }


def test_valid_provider_tool_schemas_pass() -> None:
    source = SourceLocation(Path("tests/fixtures/tools.py"), line=12)
    candidates = [
        ToolSchemaCandidate(
            provider="openai",
            name="search_docs",
            source=source,
            schema={
                "type": "function",
                "function": {
                    "name": "search_docs",
                    "description": "Search indexed documents safely.",
                    "parameters": _valid_input_schema(),
                },
            },
        ),
        ToolSchemaCandidate(
            provider="mcp",
            name="search_docs",
            source=source,
            schema={
                "name": "search_docs",
                "description": "Search indexed documents safely.",
                "input_schema": _valid_input_schema(),
            },
        ),
        ToolSchemaCandidate(
            provider="anthropic",
            name="search_docs",
            source=source,
            schema={
                "name": "search_docs",
                "description": "Search indexed documents safely.",
                "input_schema": _valid_input_schema(),
            },
        ),
    ]

    report = validate_tool_schemas(candidates)

    assert report.valid
    assert report.checked_count == 3
    assert report.errors == ()


def test_invalid_schema_reports_source_line_and_schema_path() -> None:
    candidate = ToolSchemaCandidate(
        provider="openai",
        name="bad_tool",
        source=SourceLocation(Path("tests/fixtures/bad_tools.py"), line=42),
        schema={
            "type": "function",
            "function": {
                "name": "bad_tool",
                "description": "Bad",
                "parameters": {
                    "type": "object",
                    "properties": {"count": {"type": "int"}},
                    "required": ["missing"],
                },
            },
        },
    )

    errors = validate_tool_schema(candidate)
    formatted = [error.format() for error in errors]

    assert any("tests/fixtures/bad_tools.py:42" in error for error in formatted)
    assert any("$.function.description" in error for error in formatted)
    assert any("additionalProperties" in error for error in formatted)
    assert any("Required field 'missing'" in error for error in formatted)
    assert any("properties.count.type" in error for error in formatted)


def test_repository_tool_schemas_are_discovered_with_source_lines() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    candidates = discover_repository_tool_schemas(repo_root)

    report = validate_tool_schemas(candidates)

    assert report.valid
    assert len(candidates) == 24
    assert {candidate.provider for candidate in candidates} == {"openai", "mcp", "anthropic"}
    assert all(candidate.source.line is not None for candidate in candidates)
