"""Helper assertions for dashboard API contract tests."""

# pyright: reportAny=false, reportExplicitAny=false, reportUnknownVariableType=false, reportUnknownArgumentType=false

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

_SECRET_FIELD_NAMES = {
    "access_token",
    "api_key",
    "apikey",
    "authorization",
    "bearer",
    "client_secret",
    "password",
    "private_key",
    "refresh_token",
    "secret",
}

_SECRET_VALUE_PATTERNS = (
    re.compile(r"\bBearer\s+[A-Za-z0-9._\-+/=]{16,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_\-]{16,}\b"),
    re.compile(r"\bxox[baprs]-[A-Za-z0-9\-]{10,}\b"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{20,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_\-]{35,}\b"),
)


def _payload(response: Any) -> Any:
    if isinstance(response, (dict, list, tuple)):
        return response
    if hasattr(response, "json"):
        try:
            return response.json()
        except Exception as exc:  # pragma: no cover - defensive
            body = getattr(response, "text", "<unavailable>")
            raise AssertionError(f"Response body is not valid JSON: {body}") from exc
    return response


def _response_text(response: Any) -> str:
    text = getattr(response, "text", None)
    if isinstance(text, str):
        return text
    payload = _payload(response)
    return json.dumps(payload, sort_keys=True, default=str)


def _describe_value(value: Any) -> str:
    if isinstance(value, (str, int, float, bool)) or value is None:
        return repr(value)
    return type(value).__name__


def _is_sequence(value: Any) -> bool:
    return isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray))


def _assert_shape(value: Any, schema: Any, path: str, errors: list[str]) -> None:
    if isinstance(schema, tuple) and schema and not isinstance(schema, type):
        if any(_matches_schema(value, option, path, []) for option in schema):
            return
        expected = " or ".join(_schema_name(option) for option in schema)
        errors.append(f"{path}: expected {expected}, got {_describe_value(value)}")
        return

    if isinstance(schema, dict):
        if not isinstance(value, Mapping):
            errors.append(f"{path}: expected object, got {_describe_value(value)}")
            return
        for key, child_schema in schema.items():
            if key not in value:
                errors.append(f"{path}.{key}: missing required key")
                continue
            _assert_shape(value[key], child_schema, f"{path}.{key}", errors)
        return

    if isinstance(schema, list):
        if len(schema) != 1:
            raise ValueError("List schemas must contain exactly one item schema")
        if not isinstance(value, list):
            errors.append(f"{path}: expected list, got {_describe_value(value)}")
            return
        for index, item in enumerate(value):
            _assert_shape(item, schema[0], f"{path}[{index}]", errors)
        return

    if isinstance(schema, type):
        if not isinstance(value, schema):
            errors.append(f"{path}: expected {schema.__name__}, got {_describe_value(value)}")
        return

    if value != schema:
        errors.append(f"{path}: expected {schema!r}, got {_describe_value(value)}")


def _matches_schema(value: Any, schema: Any, path: str, errors: list[str]) -> bool:
    _assert_shape(value, schema, path, errors)
    return not errors


def _schema_name(schema: Any) -> str:
    if isinstance(schema, type):
        return schema.__name__
    return repr(schema)


def assert_status(response: Any, code: int) -> None:
    status_code = getattr(response, "status_code", None)
    if status_code != code:
        body = _response_text(response)
        raise AssertionError(f"Expected status {code}, got {status_code}. Body: {body}")


def assert_json_shape(response: Any, schema: Any) -> None:
    payload = _payload(response)
    errors: list[str] = []
    _assert_shape(payload, schema, "$", errors)
    if errors:
        raise AssertionError("JSON shape mismatch: " + "; ".join(errors))


def _tenant_value_error(path: str, value: Any, tenant_id: str) -> str:
    return f"{path}: expected tenant {tenant_id!r}, got {_describe_value(value)}"


def _assert_tenant_value(value: Any, tenant_id: str, path: str, errors: list[str]) -> None:
    if value is None:
        return
    if isinstance(value, str):
        if value != tenant_id:
            errors.append(_tenant_value_error(path, value, tenant_id))
        return
    if _is_sequence(value):
        for index, item in enumerate(value):
            if item != tenant_id:
                errors.append(_tenant_value_error(f"{path}[{index}]", item, tenant_id))
        return
    if isinstance(value, set):
        for item in sorted(value, key=str):
            if item != tenant_id:
                errors.append(_tenant_value_error(path, item, tenant_id))


def _walk_tenant_fields(value: Any, tenant_id: str, path: str, errors: list[str]) -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            child_path = f"{path}.{key}"
            normalized_key = str(key).lower().replace("-", "_")
            if "tenant" in normalized_key and (
                "id" in normalized_key or normalized_key.endswith("tenants")
            ):
                _assert_tenant_value(child, tenant_id, child_path, errors)
            _walk_tenant_fields(child, tenant_id, child_path, errors)
        return
    if isinstance(value, list):
        for index, child in enumerate(value):
            _walk_tenant_fields(child, tenant_id, f"{path}[{index}]", errors)


def assert_tenant_scoped(response: Any, tenant_id: str) -> None:
    payload = _payload(response)
    errors: list[str] = []
    _walk_tenant_fields(payload, tenant_id, "$", errors)
    if errors:
        raise AssertionError("Tenant scoping mismatch: " + "; ".join(errors))


def _walk_secrets(value: Any, path: str, errors: list[str]) -> None:
    if isinstance(value, Mapping):
        for key, child in value.items():
            child_path = f"{path}.{key}"
            normalized_key = str(key).lower().replace("-", "_")
            if normalized_key in _SECRET_FIELD_NAMES or normalized_key.endswith("_secret"):
                errors.append(f"{child_path}: secret field must be redacted")
            _walk_secrets(child, child_path, errors)
        return
    if isinstance(value, list):
        for index, child in enumerate(value):
            _walk_secrets(child, f"{path}[{index}]", errors)
        return
    if isinstance(value, str):
        for pattern in _SECRET_VALUE_PATTERNS:
            match = pattern.search(value)
            if match is not None:
                errors.append(f"{path}: secret-like value detected ({match.group(0)!r})")
                break


def assert_no_secrets(response: Any) -> None:
    payload = _payload(response)
    errors: list[str] = []
    _walk_secrets(payload, "$", errors)
    if errors:
        raise AssertionError("Secret redaction mismatch: " + "; ".join(errors))
