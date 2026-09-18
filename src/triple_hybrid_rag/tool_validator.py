"""Dependency-light validation for LLM tool schema contracts.

The validator checks repository tool contracts against three common provider
surfaces without importing provider SDKs or making network calls:

- OpenAI function-calling tool definitions
- MCP tool schemas
- Anthropic tool-use definitions
"""

from __future__ import annotations

import importlib
import importlib.util
import inspect
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

ProviderName = Literal["openai", "mcp", "anthropic"]

VALID_JSON_SCHEMA_TYPES: frozenset[str] = frozenset(
    {"array", "boolean", "integer", "null", "number", "object", "string"}
)
MIN_DESCRIPTION_WORDS = 3

RUNTIME_SCHEMA_KEYS: frozenset[str] = frozenset(
    {
        "type",
        "properties",
        "required",
        "additionalProperties",
        "items",
        "enum",
        "description",
        "title",
        "default",
        "minLength",
        "maxLength",
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "minItems",
        "maxItems",
    }
)


class ToolArgumentValidationError(ValueError):
    """Raised when a structured tool invocation does not match its schema."""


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


def validate_tool_arguments(
    parameters_schema: dict[str, Any], arguments: dict[str, Any]
) -> dict[str, Any]:
    """Validate runtime tool arguments against the supported JSON-schema subset.

    The runtime subset is intentionally fail-closed: unsupported schema
    keywords are rejected instead of being silently ignored, and undeclared
    input fields are rejected unless the schema explicitly opts into
    ``additionalProperties``. The returned mapping is a shallow copy suitable
    for handler dispatch.
    """

    if not isinstance(parameters_schema, dict):
        raise ToolArgumentValidationError("Tool parameters schema must be an object")
    if not isinstance(arguments, dict):
        raise ToolArgumentValidationError("Tool arguments must be an object")
    _validate_supported_runtime_schema(parameters_schema, "$")
    if parameters_schema.get("type") != "object":
        raise ToolArgumentValidationError("Tool parameters schema root must be type=object")
    _validate_value(parameters_schema, arguments, "$")
    return dict(arguments)


def mcp_tool_schema(
    *, name: str, description: str, parameters_schema: dict[str, Any]
) -> dict[str, Any]:
    """Return the registry tool as an MCP-style contract."""

    return {"name": name, "description": description, "input_schema": parameters_schema}


def provider_tool_schemas(
    *,
    name: str,
    description: str,
    parameters_schema: dict[str, Any],
    source: SourceLocation | None = None,
    strict_description: bool = False,
) -> dict[ProviderName, dict[str, Any]]:
    """Project a registry contract to MCP, OpenAI, and Anthropic schemas.

    Existing registry users historically supplied concise descriptions and
    non-strict object schemas. The helper therefore validates the supported
    runtime subset and provider projection shape without retroactively enforcing
    the repository-wide description/additionalProperties policy unless
    ``strict_description`` is requested by a publishing caller.
    """

    del source
    if not isinstance(name, str) or not name.strip() or not _valid_tool_name(name):
        raise ValueError("Tool name must contain only letters, numbers, underscores, or hyphens")
    if strict_description and not _description_complete(description):
        raise ValueError(f"Description must contain at least {MIN_DESCRIPTION_WORDS} words")
    _validate_supported_runtime_schema(parameters_schema, "$")
    if parameters_schema.get("type") != "object":
        raise ValueError("Tool input schema root must be type 'object'")

    mcp = mcp_tool_schema(
        name=name, description=description, parameters_schema=dict(parameters_schema)
    )
    return {
        "mcp": mcp,
        "openai": to_openai_tool_schema(mcp),
        "anthropic": to_anthropic_tool_schema(mcp),
    }


def discover_repository_tool_schemas(repo_root: Path) -> list[ToolSchemaCandidate]:
    """Discover repository-owned tool schemas for validation.

    Args:
        repo_root: Repository root. Used for stable source locations.

    Returns:
        Provider-specific candidates projected from the canonical MCP contracts.
    """

    mcp_contract = importlib.import_module("triple_hybrid_rag.mcp_contract")
    contracts = mcp_contract.list_mcp_tool_contracts()
    source_file = _module_source_path(
        mcp_contract, fallback=repo_root / "src" / "triple_hybrid_rag" / "mcp_contract.py"
    )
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
        return [
            *errors,
            _error(candidate, "$.function", "OpenAI tool must contain a function object."),
        ]

    errors.extend(_validate_name_description(candidate, function, "$.function"))
    parameters = function.get("parameters")
    if not isinstance(parameters, dict):
        errors.append(
            _error(
                candidate, "$.function.parameters", "Function parameters must be an object schema."
            )
        )
    else:
        errors.extend(
            _validate_json_schema(candidate, parameters, "$.function.parameters", root=True)
        )
    return errors


def _validate_mcp_tool(candidate: ToolSchemaCandidate) -> list[ToolValidationError]:
    errors = _validate_name_description(candidate, candidate.schema, "$")
    input_schema = candidate.schema.get("input_schema", candidate.schema.get("inputSchema"))
    if not isinstance(input_schema, dict):
        errors.append(
            _error(candidate, "$.input_schema", "MCP tool must contain an input_schema object.")
        )
    else:
        errors.extend(_validate_json_schema(candidate, input_schema, "$.input_schema", root=True))
    return errors


def _validate_anthropic_tool(candidate: ToolSchemaCandidate) -> list[ToolValidationError]:
    errors = _validate_name_description(candidate, candidate.schema, "$")
    input_schema = candidate.schema.get("input_schema")
    if not isinstance(input_schema, dict):
        errors.append(
            _error(
                candidate, "$.input_schema", "Anthropic tool must contain an input_schema object."
            )
        )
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
            errors.append(
                _error(candidate, f"{path}.type", f"Invalid JSON schema type(s): {invalid_types}.")
            )
    elif schema_type not in VALID_JSON_SCHEMA_TYPES:
        errors.append(
            _error(candidate, f"{path}.type", "JSON schema type is required and must be valid.")
        )

    effective_types = set(schema_type if isinstance(schema_type, list) else [schema_type])
    if root and "object" not in effective_types:
        errors.append(
            _error(candidate, f"{path}.type", "Tool input schema root must be type 'object'.")
        )

    if "object" in effective_types:
        errors.extend(_validate_object_schema(candidate, schema, path, root=root))
    if "array" in effective_types and not isinstance(schema.get("items"), dict):
        errors.append(
            _error(candidate, f"{path}.items", "Array schemas must define an items schema.")
        )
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
        errors.append(
            _error(candidate, f"{path}.properties", "Object schemas must define properties.")
        )
        properties = {}
    elif not isinstance(properties, dict):
        properties = {}

    required = schema.get("required", [])
    if not isinstance(required, list) or not all(isinstance(field, str) for field in required):
        errors.append(
            _error(candidate, f"{path}.required", "Required must be a list of property names.")
        )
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


def _validate_supported_runtime_schema(schema: dict[str, Any], path: str) -> None:
    unsupported = sorted(set(schema) - RUNTIME_SCHEMA_KEYS)
    if unsupported:
        raise ToolArgumentValidationError(
            f"Unsupported JSON schema keyword(s) at {path}: {', '.join(unsupported)}"
        )
    if "$ref" in schema:
        raise ToolArgumentValidationError(f"JSON schema references are not supported at {path}")
    schema_type = schema.get("type")
    if isinstance(schema_type, list):
        for item in schema_type:
            if item not in VALID_JSON_SCHEMA_TYPES:
                raise ToolArgumentValidationError(f"Invalid JSON schema type at {path}.type")
    elif schema_type not in VALID_JSON_SCHEMA_TYPES:
        raise ToolArgumentValidationError(f"JSON schema type is required at {path}")

    effective_types = schema_type if isinstance(schema_type, list) else [schema_type]
    _validate_runtime_keyword_values(schema, path, tuple(effective_types))
    if "object" in effective_types:
        properties = schema.get("properties", {})
        if not isinstance(properties, dict):
            raise ToolArgumentValidationError(f"Object properties must be an object at {path}")
        required = schema.get("required", [])
        if not isinstance(required, list) or not all(isinstance(item, str) for item in required):
            raise ToolArgumentValidationError(f"Required must be a string list at {path}.required")
        for item in required:
            if item not in properties:
                raise ToolArgumentValidationError(
                    f"Required field {item!r} is not defined at {path}.properties"
                )
        additional = schema.get("additionalProperties", False)
        if additional not in (True, False):
            raise ToolArgumentValidationError(
                f"additionalProperties must be true or false at {path}"
            )
        for property_name, property_schema in properties.items():
            if not isinstance(property_name, str):
                raise ToolArgumentValidationError(f"Property names must be strings at {path}")
            if not isinstance(property_schema, dict):
                raise ToolArgumentValidationError(
                    f"Property schema must be an object at {path}.properties.{property_name}"
                )
            _validate_supported_runtime_schema(
                property_schema, f"{path}.properties.{property_name}"
            )
    if "array" in effective_types:
        items = schema.get("items")
        if not isinstance(items, dict):
            raise ToolArgumentValidationError(f"Array items schema is required at {path}.items")
        _validate_supported_runtime_schema(items, f"{path}.items")
    enum = schema.get("enum")
    if enum is not None and not isinstance(enum, list):
        raise ToolArgumentValidationError(f"Enum must be a list at {path}.enum")


def _validate_runtime_keyword_values(
    schema: dict[str, Any], path: str, effective_types: tuple[str, ...]
) -> None:
    for keyword in ("description", "title"):
        if keyword in schema and not isinstance(schema[keyword], str):
            raise ToolArgumentValidationError(f"{keyword} must be a string at {path}.{keyword}")

    for keyword in ("minLength", "maxLength"):
        if keyword in schema and (
            not isinstance(schema[keyword], int)
            or isinstance(schema[keyword], bool)
            or schema[keyword] < 0
        ):
            raise ToolArgumentValidationError(
                f"{keyword} must be a non-negative integer at {path}.{keyword}"
            )

    for keyword in ("minItems", "maxItems"):
        if keyword in schema and (
            not isinstance(schema[keyword], int)
            or isinstance(schema[keyword], bool)
            or schema[keyword] < 0
        ):
            raise ToolArgumentValidationError(
                f"{keyword} must be a non-negative integer at {path}.{keyword}"
            )

    for keyword in ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"):
        if keyword in schema and (
            not isinstance(schema[keyword], int | float) or isinstance(schema[keyword], bool)
        ):
            raise ToolArgumentValidationError(f"{keyword} must be numeric at {path}.{keyword}")

    enum = schema.get("enum")
    if enum is not None:
        if not isinstance(enum, list):
            raise ToolArgumentValidationError(f"Enum must be a list at {path}.enum")
        for index, value in enumerate(enum):
            if not any(_matches_type(type_name, value) for type_name in effective_types):
                raise ToolArgumentValidationError(
                    f"Enum value at {path}.enum[{index}] does not match schema type"
                )


def _validate_value(schema: dict[str, Any], value: Any, path: str) -> None:
    schema_type = schema.get("type")
    accepted_types = tuple(schema_type if isinstance(schema_type, list) else [schema_type])
    if not any(_matches_type(type_name, value) for type_name in accepted_types):
        raise ToolArgumentValidationError(
            f"Invalid value at {path}: expected {', '.join(str(item) for item in accepted_types)}"
        )
    enum = schema.get("enum")
    if enum is not None and value not in enum:
        raise ToolArgumentValidationError(f"Invalid enum value at {path}: {value!r}")

    if isinstance(value, str):
        min_length = schema.get("minLength")
        max_length = schema.get("maxLength")
        if isinstance(min_length, int) and len(value) < min_length:
            raise ToolArgumentValidationError(f"String at {path} is shorter than minLength")
        if isinstance(max_length, int) and len(value) > max_length:
            raise ToolArgumentValidationError(f"String at {path} exceeds maxLength")
    elif isinstance(value, int | float) and not isinstance(value, bool):
        minimum = schema.get("minimum")
        maximum = schema.get("maximum")
        exclusive_minimum = schema.get("exclusiveMinimum")
        exclusive_maximum = schema.get("exclusiveMaximum")
        if isinstance(minimum, int | float) and value < minimum:
            raise ToolArgumentValidationError(f"Number at {path} is below minimum")
        if isinstance(maximum, int | float) and value > maximum:
            raise ToolArgumentValidationError(f"Number at {path} is above maximum")
        if isinstance(exclusive_minimum, int | float) and value <= exclusive_minimum:
            raise ToolArgumentValidationError(f"Number at {path} is not above exclusiveMinimum")
        if isinstance(exclusive_maximum, int | float) and value >= exclusive_maximum:
            raise ToolArgumentValidationError(f"Number at {path} is not below exclusiveMaximum")
    elif isinstance(value, list):
        min_items = schema.get("minItems")
        max_items = schema.get("maxItems")
        if isinstance(min_items, int) and len(value) < min_items:
            raise ToolArgumentValidationError(f"Array at {path} has fewer than minItems")
        if isinstance(max_items, int) and len(value) > max_items:
            raise ToolArgumentValidationError(f"Array at {path} has more than maxItems")
        items = schema.get("items")
        if isinstance(items, dict):
            for index, item in enumerate(value):
                _validate_value(items, item, f"{path}[{index}]")
    elif isinstance(value, dict):
        properties = schema.get("properties", {})
        if not isinstance(properties, dict):
            properties = {}
        required = schema.get("required", [])
        for field in required if isinstance(required, list) else []:
            if field not in value:
                raise ToolArgumentValidationError(f"Missing required field at {path}.{field}")
        if schema.get("additionalProperties", False) is not True:
            extra = sorted(set(value) - set(properties))
            if extra:
                raise ToolArgumentValidationError(
                    f"Unexpected field(s) at {path}: {', '.join(extra)}"
                )
        for field, field_value in value.items():
            field_schema = properties.get(field)
            if isinstance(field_schema, dict):
                _validate_value(field_schema, field_value, f"{path}.{field}")


def _matches_type(type_name: str, value: Any) -> bool:
    if type_name == "object":
        return isinstance(value, dict)
    if type_name == "array":
        return isinstance(value, list)
    if type_name == "string":
        return isinstance(value, str)
    if type_name == "boolean":
        return isinstance(value, bool)
    if type_name == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if type_name == "number":
        return isinstance(value, int | float) and not isinstance(value, bool)
    if type_name == "null":
        return value is None
    return False


def _module_source_path(module: Any, *, fallback: Path) -> Path:
    """Return the installed module source path without assuming a checkout root."""

    source = inspect.getsourcefile(module)
    if source:
        return Path(source)

    spec = importlib.util.find_spec(module.__name__)
    if spec is not None and spec.origin:
        return Path(spec.origin)
    return fallback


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


def _error(candidate: ToolSchemaCandidate, schema_path: str, message: str) -> ToolValidationError:
    return ToolValidationError(
        provider=candidate.provider,
        tool_name=candidate.name,
        message=message,
        source=candidate.source,
        schema_path=schema_path,
    )
