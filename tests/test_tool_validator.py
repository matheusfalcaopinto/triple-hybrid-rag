from pathlib import Path

from triple_hybrid_rag.tool_validator import (  # pyright: ignore[reportMissingImports]
    SourceLocation,
    ToolArgumentValidationError,
    ToolSchemaCandidate,
    discover_repository_tool_schemas,
    provider_tool_schemas,
    validate_tool_arguments,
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
    assert {candidate.provider for candidate in candidates} == {"openai", "mcp", "anthropic"}
    names = {candidate.name for candidate in candidates}
    assert names
    assert len(candidates) == len(names) * 3
    assert all(
        {candidate.provider for candidate in candidates if candidate.name == name}
        == {"openai", "mcp", "anthropic"}
        for name in names
    )
    assert all(candidate.source.line is not None for candidate in candidates)


def test_repository_tool_schemas_discovery_uses_installed_package_not_caller_root(
    tmp_path: Path,
) -> None:
    wrong_root = tmp_path / "outside-checkout-wheel-root"

    candidates = discover_repository_tool_schemas(wrong_root)

    report = validate_tool_schemas(candidates)
    assert report.valid
    assert candidates
    assert all(candidate.source.path.name == "mcp_contract.py" for candidate in candidates)
    assert all(wrong_root not in candidate.source.path.parents for candidate in candidates)
    assert all(candidate.source.line is not None for candidate in candidates)


def test_validate_tool_arguments_rejects_unsupported_schema_keywords_fail_closed() -> None:
    schema = {
        "type": "object",
        "properties": {"query": {"type": "string", "pattern": "^a"}},
    }

    try:
        validate_tool_arguments(schema, {"query": "alpha"})
    except ToolArgumentValidationError as exc:
        assert "Unsupported JSON schema keyword" in str(exc)
    else:  # pragma: no cover - defensive assertion
        raise AssertionError("unsupported schema keyword was accepted")


def test_validate_tool_arguments_supports_arrays_booleans_and_nested_objects() -> None:
    schema = {
        "type": "object",
        "additionalProperties": False,
        "properties": {
            "flags": {"type": "array", "items": {"type": "boolean"}, "minItems": 1},
            "options": {
                "type": "object",
                "additionalProperties": False,
                "properties": {"limit": {"type": "integer", "maximum": 3}},
                "required": ["limit"],
            },
        },
        "required": ["flags", "options"],
    }

    assert validate_tool_arguments(schema, {"flags": [True], "options": {"limit": 2}}) == {
        "flags": [True],
        "options": {"limit": 2},
    }
    try:
        validate_tool_arguments(schema, {"flags": [1], "options": {"limit": 2}})
    except ToolArgumentValidationError as exc:
        assert "$ flags" not in str(exc)
        assert "expected boolean" in str(exc)
    else:  # pragma: no cover - defensive assertion
        raise AssertionError("array item type mismatch was accepted")


def test_validate_tool_arguments_rejects_malformed_supported_keywords() -> None:
    invalid_schemas = [
        (
            {
                "type": "object",
                "properties": {"query": {"type": "string", "minLength": "1"}},
            },
            "minLength must be a non-negative integer",
        ),
        (
            {
                "type": "object",
                "properties": {"limit": {"type": "integer", "maximum": "10"}},
            },
            "maximum must be numeric",
        ),
        (
            {
                "type": "object",
                "properties": {"mode": {"type": "string", "enum": ["ok", 1]}},
            },
            "Enum value",
        ),
        (
            {
                "type": "object",
                "properties": {
                    "flags": {"type": "array", "items": {"type": "boolean"}, "minItems": True}
                },
            },
            "minItems must be a non-negative integer",
        ),
    ]

    for schema, message in invalid_schemas:
        try:
            validate_tool_arguments(schema, {})
        except ToolArgumentValidationError as exc:
            assert message in str(exc)
        else:  # pragma: no cover - defensive assertion
            raise AssertionError("malformed supported keyword was accepted")


def test_provider_tool_schemas_project_registry_contracts_without_strict_description() -> None:
    schemas = provider_tool_schemas(
        name="lookup",
        description="Short",
        parameters_schema={"type": "object", "properties": {"query": {"type": "string"}}},
    )

    assert schemas["mcp"]["input_schema"]["type"] == "object"
    assert schemas["openai"]["function"]["name"] == "lookup"
    assert schemas["anthropic"]["input_schema"]["properties"]["query"]["type"] == "string"

    try:
        provider_tool_schemas(
            name="lookup",
            description="Short",
            parameters_schema={"type": "object", "properties": {"query": {"type": "string"}}},
            strict_description=True,
        )
    except ValueError as exc:
        assert "Description must contain" in str(exc)
    else:  # pragma: no cover - defensive assertion
        raise AssertionError("strict provider description validation did not fail")
