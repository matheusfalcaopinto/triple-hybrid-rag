"""Non-coercing validation for the JSON Schema vocabulary used by root tools.

This covers type, enum, object properties/required/additionalProperties and array
items. Unsupported assertion keywords fail closed instead of being ignored.
Annotations never insert defaults or transform the handler's input.
"""

from __future__ import annotations

import math
from typing import Any

_KEYWORDS = {
    "type", "enum", "properties", "required", "additionalProperties", "items",
    "description", "default", "title", "examples", "$comment",
}
_TYPES = {"object", "array", "string", "number", "integer", "boolean", "null"}


def validate_tool_arguments(arguments: Any, schema: dict[str, Any]) -> str | None:
    """Return a controlled error without exposing caller values or coercing them."""
    try:
        if not _is_json_value(arguments):
            return "tool_arguments_not_json"
        return _validate(arguments, schema, "$")
    except RecursionError:
        return "tool_arguments_not_json"


def _is_json_value(value: Any) -> bool:
    if value is None or type(value) in (str, bool, int):
        return True
    if type(value) is float:
        return math.isfinite(value)
    if type(value) is list:
        return all(_is_json_value(item) for item in value)
    if type(value) is dict:
        return all(type(key) is str and _is_json_value(item) for key, item in value.items())
    return False


def _matches_type(value: Any, expected: str) -> bool:
    if expected == "number":
        return type(value) in (int, float)
    if expected == "integer":
        return type(value) is int or type(value) is float and value.is_integer()
    return {
        "object": type(value) is dict,
        "array": type(value) is list,
        "string": type(value) is str,
        "boolean": type(value) is bool,
        "null": value is None,
    }.get(expected, False)


def _json_equal(left: Any, right: Any) -> bool:
    # Python's True == 1 also affects equality inside dicts and lists.
    if type(left) is bool or type(right) is bool:
        return type(left) is type(right) and bool(left == right)
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(
            _json_equal(value, right[key]) for key, value in left.items()
        )
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(
            _json_equal(a, b) for a, b in zip(left, right, strict=True)
        )
    return bool(left == right)


def _validate(value: Any, schema: Any, path: str) -> str | None:
    if schema is True:
        return None
    if schema is False:
        return f"Invalid tool arguments at {path}: value is not allowed"
    if not isinstance(schema, dict) or schema.keys() - _KEYWORDS:
        return "tool_argument_schema_unsupported"
    if "type" in schema:
        expected = schema["type"]
        types = [expected] if isinstance(expected, str) else expected
        if not isinstance(types, list) or not types or any(
            not isinstance(name, str) or name not in _TYPES for name in types
        ):
            return "tool_argument_schema_unsupported"
        if not any(_matches_type(value, name) for name in types):
            return f"Invalid tool arguments at {path}: expected {' or '.join(types)}"
    if "enum" in schema:
        choices = schema["enum"]
        if not isinstance(choices, list):
            return "tool_argument_schema_unsupported"
        if not any(_json_equal(value, choice) for choice in choices):
            return f"Invalid tool arguments at {path}: value is outside the allowed enum"
    if isinstance(value, dict):
        properties = schema.get("properties", {})
        required = schema.get("required", [])
        extra = schema.get("additionalProperties", True)
        if not isinstance(properties, dict) or not isinstance(required, list) or any(
            not isinstance(name, str) for name in required
        ) or not isinstance(extra, (bool, dict)):
            return "tool_argument_schema_unsupported"
        for name in required:
            if name not in value:
                if path == "$":
                    return f"Missing required parameter: {name}"
                return f"Invalid tool arguments at {path}: missing required property {name}"
        for name, item in value.items():
            if name in properties:
                error = _validate(item, properties[name], f"{path}.{name}")
            elif extra is False:
                # Extra property names belong to the caller, not the trusted schema.
                return f"Invalid tool arguments at {path}: additional properties are not allowed"
            else:
                error = _validate(item, extra, f"{path}.*")
            if error:
                return error
    if isinstance(value, list) and "items" in schema:
        for index, item in enumerate(value):
            error = _validate(item, schema["items"], f"{path}[{index}]")
            if error:
                return error
    return None
