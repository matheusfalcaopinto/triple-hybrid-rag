"""Dependency-light validation for LLM tool schema contracts.

The validator checks repository tool contracts against three common provider
surfaces without importing provider SDKs or making network calls:

- OpenAI function-calling tool definitions
- MCP tool schemas
- Anthropic tool-use definitions
"""

from __future__ import annotations

import importlib
import inspect
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

ProviderName = Literal["openai", "mcp", "anthropic"]

VALID_JSON_SCHEMA_TYPES: frozenset[str] = frozenset(
    {"array", "boolean", "integer", "null", "number", "object", "string"}
)
MIN_DESCRIPTION_WORDS = 3


@dataclass(frozen=True)
class SourceLocation:
    """Source location for a discovered tool schema."""

    path: Path
    line: int | None = None

    def format(self) -> str:
        """Format the source location for deterministic CLI output."""

        if self.line is None:
            return str(self.path)
        return f"{self.path}:{self.line}"


@dataclass(frozen=True)
class ToolSchemaCandidate:
    """A provider-specific tool schema ready for validation."""

    provider: ProviderName
    name: str
    schema: dict[str, Any]
    source: SourceLocation


@dataclass(frozen=True)
class ToolValidationError:
    """Validation error with provider, schema path, and source location."""

    provider: ProviderName
    tool_name: str
    message: str
    source: SourceLocation
    schema_path: str = "$"

    def format(self) -> str:
        """Format the error for CLI output."""

        return (
            f"{self.source.format()} [{self.provider}:{self.tool_name}] "
            f"{self.schema_path}: {self.message}"
        )


@dataclass(frozen=True)
class ToolValidationReport:
    """Validation report for one or more tool schemas."""

    checked_count: int
    errors: tuple[ToolValidationError, ...]

    @property
    def valid(self) -> bool:
        """Return whether every checked schema is valid."""

        return not self.errors



def validate_tool_schemas(candidates: list[ToolSchemaCandidate]) -> ToolValidationReport:
    """Validate provider-specific tool schema candidates.

    Args:
        candidates: Tool schemas to validate.

    Returns:
        Report containing the checked count and all validation errors.
    """

    errors: list[ToolValidationError] = []
    for candidate in candidates:
        errors.extend(validate_tool_schema(candidate))
    return ToolValidationReport(checked_count=len(candidates), errors=tuple(errors))


def validate_tool_schema(candidate: ToolSchemaCandidate) -> list[ToolValidationError]:
    """Validate a single provider-specific tool schema."""

    if candidate.provider == "openai":
        return _validate_openai_tool(candidate)
    if candidate.provider == "mcp":
        return _validate_mcp_tool(candidate)
    if candidate.provider == "anthropic":
        return _validate_anthropic_tool(candidate)
    return [
        _error(
            candidate,
            "$",
            f"Unsupported provider: {candidate.provider}",
        )
    ]


def discover_repository_tool_schemas(repo_root: Path) -> list[ToolSchemaCandidate]:
    """Discover repository-owned tool schemas for validation.

    Args:
        repo_root: Repository root. Used for stable source locations.

    Returns:
        Provider-specific candidates projected from the canonical MCP contracts.
    """

    mcp_contract = importlib.import_module("triple_hybrid_rag.mcp_contract")
    contracts = mcp_contract.list_mcp_tool_contracts()
    source_file = Path(inspect.getsourcefile(mcp_contract) or repo_root / "src" / "triple_hybrid_rag" / "mcp_contract.py")
    line_by_tool = _line_numbers_by_tool(source_file, [contract.name for contract in contracts])

    candidates: list[ToolSchemaCandidate] = []
    for contract in contracts:
        source = SourceLocation(path=source_file, line=line_by_tool.get(contract.name))
        mcp_schema = contract.as_dict()
        candidates.append(
            ToolSchemaCandidate(
                provider="mcp",
                name=contract.name,
                schema=mcp_schema,
                source=source,
            )
        )
        candidates.append(
            ToolSchemaCandidate(
                provider="openai",
                name=contract.name,
                schema=to_openai_tool_schema(mcp_schema),
                source=source,
            )
        )
        candidates.append(
            ToolSchemaCandidate(
                provider="anthropic",
                name=contract.name,
                schema=to_anthropic_tool_schema(mcp_schema),
                source=source,
            )
        )
    return candidates


def to_openai_tool_schema(mcp_tool: dict[str, Any]) -> dict[str, Any]:
    """Project an MCP-style tool contract to an OpenAI function tool schema."""

    return {
        "type": "function",
        "function": {
            "name": mcp_tool.get("name"),
            "description": mcp_tool.get("description"),
            "parameters": mcp_tool.get("input_schema"),
        },
    }


def to_anthropic_tool_schema(mcp_tool: dict[str, Any]) -> dict[str, Any]:
    """Project an MCP-style tool contract to an Anthropic tool-use schema."""

    return {
        "name": mcp_tool.get("name"),
        "description": mcp_tool.get("description"),
        "input_schema": mcp_tool.get("input_schema"),
    }


def _validate_openai_tool(candidate: ToolSchemaCandidate) -> list[ToolValidationError]:
    errors: list[ToolValidationError] = []
    schema = candidate.schema
    if schema.get("type") != "function":
        errors.append(_error(candidate, "$.type", "OpenAI tool type must be 'function'."))

    function = schema.get("function")
    if not isinstance(function, dict):
        return [*errors, _error(candidate, "$.function", "OpenAI tool must contain a function object.")]

    errors.extend(_validate_name_description(candidate, function, "$.function"))
    parameters = function.get("parameters")
    if not isinstance(parameters, dict):
        errors.append(_error(candidate, "$.function.parameters", "Function parameters must be an object schema."))
    else:
        errors.extend(_validate_json_schema(candidate, parameters, "$.function.parameters", root=True))
    return errors


def _validate_mcp_tool(candidate: ToolSchemaCandidate) -> list[ToolValidationError]:
    errors = _validate_name_description(candidate, candidate.schema, "$")
    input_schema = candidate.schema.get("input_schema", candidate.schema.get("inputSchema"))
    if not isinstance(input_schema, dict):
        errors.append(_error(candidate, "$.input_schema", "MCP tool must contain an input_schema object."))
    else:
        errors.extend(_validate_json_schema(candidate, input_schema, "$.input_schema", root=True))
    return errors


def _validate_anthropic_tool(candidate: ToolSchemaCandidate) -> list[ToolValidationError]:
    errors = _validate_name_description(candidate, candidate.schema, "$")
    input_schema = candidate.schema.get("input_schema")
    if not isinstance(input_schema, dict):
        errors.append(_error(candidate, "$.input_schema", "Anthropic tool must contain an input_schema object."))
    else:
        errors.extend(_validate_json_schema(candidate, input_schema, "$.input_schema", root=True))
    return errors


def _validate_name_description(
    candidate: ToolSchemaCandidate, schema: dict[str, Any], base_path: str
) -> list[ToolValidationError]:
    errors: list[ToolValidationError] = []
    name = schema.get("name")
    if not isinstance(name, str) or not name.strip():
        errors.append(_error(candidate, f"{base_path}.name", "Tool name is required."))
    elif not _valid_tool_name(name):
        errors.append(
            _error(
                candidate,
                f"{base_path}.name",
                "Tool name must contain only letters, numbers, underscores, or hyphens.",
            )
        )

    description = schema.get("description")
    if not isinstance(description, str) or not _description_complete(description):
        errors.append(
            _error(
                candidate,
                f"{base_path}.description",
                f"Description must contain at least {MIN_DESCRIPTION_WORDS} words.",
            )
        )
    return errors


def _validate_json_schema(
    candidate: ToolSchemaCandidate, schema: dict[str, Any], path: str, *, root: bool = False
) -> list[ToolValidationError]:
    errors: list[ToolValidationError] = []
    schema_type = schema.get("type")
    if isinstance(schema_type, list):
        invalid_types = [value for value in schema_type if value not in VALID_JSON_SCHEMA_TYPES]
        if invalid_types:
            errors.append(_error(candidate, f"{path}.type", f"Invalid JSON schema type(s): {invalid_types}."))
    elif schema_type not in VALID_JSON_SCHEMA_TYPES:
        errors.append(_error(candidate, f"{path}.type", "JSON schema type is required and must be valid."))

    effective_types = set(schema_type if isinstance(schema_type, list) else [schema_type])
    if root and "object" not in effective_types:
        errors.append(_error(candidate, f"{path}.type", "Tool input schema root must be type 'object'."))

    if "object" in effective_types:
        errors.extend(_validate_object_schema(candidate, schema, path, root=root))
    if "array" in effective_types and not isinstance(schema.get("items"), dict):
        errors.append(_error(candidate, f"{path}.items", "Array schemas must define an items schema."))
    if isinstance(schema.get("items"), dict):
        errors.extend(_validate_json_schema(candidate, schema["items"], f"{path}.items"))

    enum_values = schema.get("enum")
    if enum_values is not None and not isinstance(enum_values, list):
        errors.append(_error(candidate, f"{path}.enum", "Enum must be a list when provided."))
    return errors


def _validate_object_schema(
    candidate: ToolSchemaCandidate, schema: dict[str, Any], path: str, *, root: bool
) -> list[ToolValidationError]:
    errors: list[ToolValidationError] = []
    properties = schema.get("properties")
    if root and not isinstance(properties, dict):
        errors.append(_error(candidate, f"{path}.properties", "Object schemas must define properties."))
        properties = {}
    elif not isinstance(properties, dict):
        properties = {}

    required = schema.get("required", [])
    if not isinstance(required, list) or not all(isinstance(field, str) for field in required):
        errors.append(_error(candidate, f"{path}.required", "Required must be a list of property names."))
        required = []

    for required_field in required:
        if required_field not in properties:
            errors.append(
                _error(
                    candidate,
                    f"{path}.required",
                    f"Required field '{required_field}' is not defined in properties.",
                )
            )

    if root and schema.get("additionalProperties") is not False:
        errors.append(
            _error(
                candidate,
                f"{path}.additionalProperties",
                "Tool input schemas must set additionalProperties to false.",
            )
        )

    for property_name, property_schema in properties.items():
        property_path = f"{path}.properties.{property_name}"
        if not isinstance(property_schema, dict):
            errors.append(_error(candidate, property_path, "Property schema must be an object."))
            continue
        errors.extend(_validate_json_schema(candidate, property_schema, property_path))
    return errors


def _line_numbers_by_tool(source_file: Path, tool_names: list[str]) -> dict[str, int]:
    if not source_file.exists():
        return {}

    lines = source_file.read_text(encoding="utf-8").splitlines()
    remaining = set(tool_names)
    line_by_tool: dict[str, int] = {}
    for line_number, line in enumerate(lines, start=1):
        for tool_name in tuple(remaining):
            if f'name="{tool_name}"' in line or f'"name": "{tool_name}"' in line:
                line_by_tool[tool_name] = line_number
                remaining.remove(tool_name)
    return line_by_tool


def _valid_tool_name(name: str) -> bool:
    return all(character.isalnum() or character in {"_", "-"} for character in name)


def _description_complete(description: str) -> bool:
    return len([word for word in description.strip().split() if word]) >= MIN_DESCRIPTION_WORDS


def _error(
    candidate: ToolSchemaCandidate, schema_path: str, message: str
) -> ToolValidationError:
    return ToolValidationError(
        provider=candidate.provider,
        tool_name=candidate.name,
        message=message,
        source=candidate.source,
        schema_path=schema_path,
    )
