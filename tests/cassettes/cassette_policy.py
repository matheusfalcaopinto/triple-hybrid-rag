"""VCR cassette policy for HTTP and LLM replay tests.

- Centralizes repository-local cassette storage under ``tests/cassettes``.
- Redacts headers, query parameters, form fields, and JSON body secrets.
- Keeps replay behavior deterministic and safe for CI/no-network runs.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, MutableMapping
from pathlib import Path
from typing import Final, Protocol, cast
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

REDACTION_TOKEN: Final[str] = "<redacted>"
DEFAULT_CASSETTE_DIR: Final[Path] = Path(__file__).resolve().parent

SENSITIVE_HEADER_NAMES: Final[tuple[str, ...]] = (
    "authorization",
    "proxy-authorization",
    "cookie",
    "set-cookie",
    "x-api-key",
    "x-auth-token",
)

SENSITIVE_QUERY_PARAMETER_NAMES: Final[tuple[str, ...]] = (
    "api_key",
    "apikey",
    "access_token",
    "refresh_token",
    "auth",
    "authorization",
    "token",
    "secret",
    "password",
    "client_secret",
)

SENSITIVE_BODY_FIELD_NAMES: Final[tuple[str, ...]] = (
    "api_key",
    "apikey",
    "access_token",
    "refresh_token",
    "auth",
    "authorization",
    "token",
    "secret",
    "password",
    "passwd",
    "cookie",
    "set_cookie",
    "client_secret",
)

BEARER_PATTERN: Final[re.Pattern[str]] = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._\-+=/]+")
SENSITIVE_INLINE_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"(?i)\b(?P<key>api[_-]?key|access[_-]?token|refresh[_-]?token|client[_-]?secret|secret|password|passwd|token|auth|authorization|cookie)\b(?P<suffix>\s*[:=]\s*)(?P<value>[^,;\s\"']+)"
)
OPENAI_STYLE_PATTERN: Final[re.Pattern[str]] = re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b")


class _RequestLike(Protocol):
    uri: object
    headers: Mapping[str, object]
    body: object


def build_vcr_config(cassette_dir: Path | None = None) -> dict[str, object]:
    """Build repository-local VCR configuration.

    Args:
        cassette_dir: Optional override for the cassette root.

    Returns:
        A dictionary suitable for pytest-recording's ``vcr_config`` fixture.
    """

    root = cassette_dir or DEFAULT_CASSETTE_DIR
    return {
        "cassette_library_dir": str(root),
        "decode_compressed_response": True,
        "filter_headers": list(SENSITIVE_HEADER_NAMES),
        "filter_query_parameters": list(SENSITIVE_QUERY_PARAMETER_NAMES),
        "filter_post_data_parameters": list(SENSITIVE_BODY_FIELD_NAMES),
        "before_record_request": before_record_request,
        "before_record_response": before_record_response,
        "record_on_exception": False,
    }


def _normalized_name(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", name.lower())


def _is_sensitive_name(name: str, sensitive_names: tuple[str, ...]) -> bool:
    normalized = _normalized_name(name)
    return any(normalized == _normalized_name(sensitive) for sensitive in sensitive_names)


def _redact_headers(headers: Mapping[str, object]) -> dict[str, object]:
    redacted: dict[str, object] = {}
    for name, value in headers.items():
        if _is_sensitive_name(name, SENSITIVE_HEADER_NAMES):
            if name.lower() in {"authorization", "proxy-authorization"} and isinstance(value, str):
                redacted[name] = BEARER_PATTERN.sub("Bearer <redacted>", value)
            elif name.lower() in {"authorization", "proxy-authorization"} and isinstance(
                value, list
            ):
                value_list = cast(list[object], value)
                redacted_values: list[object] = []
                for item in value_list:
                    if isinstance(item, str):
                        redacted_values.append(BEARER_PATTERN.sub("Bearer <redacted>", item))
                    else:
                        redacted_values.append(REDACTION_TOKEN)
                redacted[name] = redacted_values
            else:
                if isinstance(value, list):
                    value_list = cast(list[object], value)
                    redacted[name] = [REDACTION_TOKEN for _ in value_list]
                else:
                    redacted[name] = REDACTION_TOKEN
            continue

        if isinstance(value, str):
            redacted[name] = redact_text_payload(value)
        elif isinstance(value, bytes):
            redacted[name] = redact_text_payload(value.decode("utf-8", errors="ignore"))
        elif isinstance(value, list):
            value_list = cast(list[object], value)
            redacted_list: list[object] = []
            for item in value_list:
                if isinstance(item, str):
                    redacted_list.append(redact_text_payload(item))
                else:
                    redacted_list.append(item)
            redacted[name] = redacted_list
        else:
            redacted[name] = value

    return redacted


def _redact_query_string(uri: str) -> str:
    split = urlsplit(uri)
    if not split.query:
        return uri

    pairs: list[tuple[str, str]] = []
    for key, value in parse_qsl(split.query, keep_blank_values=True):
        if _is_sensitive_name(key, SENSITIVE_QUERY_PARAMETER_NAMES):
            pairs.append((key, REDACTION_TOKEN))
        else:
            pairs.append((key, value))

    return urlunsplit(split._replace(query=urlencode(pairs, doseq=True)))


def _redact_json_value(value: object) -> object:
    if isinstance(value, dict):
        value_dict = cast(dict[str, object], value)
        redacted_dict: dict[str, object] = {}
        for key, inner in value_dict.items():
            if _is_sensitive_name(key, SENSITIVE_BODY_FIELD_NAMES):
                redacted_dict[key] = REDACTION_TOKEN
            else:
                redacted_dict[key] = _redact_json_value(inner)
        return redacted_dict
    if isinstance(value, list):
        value_list = cast(list[object], value)
        redacted_list: list[object] = []
        for item in value_list:
            redacted_list.append(_redact_json_value(item))
        return redacted_list
    if isinstance(value, str):
        return redact_text_payload(value)
    return value


def redact_text_payload(text: str) -> str:
    """Redact secret-like values from arbitrary text.

    Args:
        text: Input text that may contain credentials or tokens.

    Returns:
        The sanitized text.
    """

    stripped = text.strip()
    if not stripped:
        return text

    try:
        parsed = cast(object, json.loads(text))
    except (TypeError, ValueError):
        redacted = BEARER_PATTERN.sub("Bearer <redacted>", text)
        redacted = OPENAI_STYLE_PATTERN.sub(REDACTION_TOKEN, redacted)
        return SENSITIVE_INLINE_PATTERN.sub(
            lambda match: f"{match.group('key')}{match.group('suffix')}{REDACTION_TOKEN}",
            redacted,
        )

    redacted_json = _redact_json_value(parsed)
    return json.dumps(redacted_json, ensure_ascii=False)


def redact_body(body: object) -> object:
    """Redact a request or response body when possible."""

    if body is None:
        return None
    if isinstance(body, bytes):
        return redact_text_payload(body.decode("utf-8", errors="ignore")).encode("utf-8")
    if isinstance(body, str):
        return redact_text_payload(body)
    return body


def before_record_request(request: _RequestLike) -> _RequestLike:
    """Mutate a VCR request before it is written to disk."""

    request.uri = _redact_query_string(str(request.uri))
    request.headers = _redact_headers(request.headers)
    request.body = redact_body(request.body)
    return request


def before_record_response(response: MutableMapping[str, object]) -> MutableMapping[str, object]:
    """Mutate a VCR response before it is written to disk."""

    headers = response.get("headers")
    if isinstance(headers, Mapping):
        response["headers"] = _redact_headers(cast(Mapping[str, object], headers))

    body = response.get("body")
    if isinstance(body, MutableMapping):
        body_map = cast(MutableMapping[str, object], body)
        body_string = body_map.get("string")
        body_map["string"] = redact_body(body_string)

    return response


__all__ = [
    "DEFAULT_CASSETTE_DIR",
    "REDACTION_TOKEN",
    "before_record_request",
    "before_record_response",
    "build_vcr_config",
    "redact_body",
    "redact_text_payload",
]
