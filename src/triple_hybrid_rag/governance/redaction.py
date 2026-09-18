"""Governance output redaction helpers."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import PurePosixPath
from typing import Any

from triple_hybrid_rag.observability import SECRET_PATTERN, RedactionPolicy, redact_payload

_MESSAGE_KEYS = {"message"}
_SENSITIVE_TEXT_KEYS = {
    "answer",
    "body",
    "comment",
    "content",
    "document",
    "document_text",
    "prompt",
    "query",
    "quoted_text",
    "source_text",
    "span_text",
    "text",
}
_ABSOLUTE_PATH_PATTERN = re.compile(r"(?P<path>(?:/[\w.\-]+){2,}|[A-Za-z]:\\[^\s,;:)\]}]+)")
_INLINE_SECRET_PATTERN = re.compile(r"(?i)\b(?:password|passwd|pwd|credential)\s*[:=]\s*[^\s,;}]+")


def redact_governance_value(value: Any) -> Any:
    """Redact secrets, sensitive text, URLs, and raw absolute paths."""

    return _redact_governance_value(value, key="")


def redact_governance_message(value: str) -> str:
    """Redact sensitive substrings while preserving readable governance prose."""

    return _redact_message(value)


def _redact_governance_value(value: Any, *, key: str) -> Any:
    lowered = key.lower()
    if isinstance(value, Mapping):
        return {
            str(item_key): _redact_governance_value(item_value, key=str(item_key))
            for item_key, item_value in value.items()
        }
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_redact_governance_value(item, key=key) for item in value]
    if isinstance(value, str) and lowered in _MESSAGE_KEYS:
        return _redact_message(value)
    if _is_sensitive_text_key(lowered):
        return _redact_paths(_redact_inline_secrets(redact_payload({key: value})[key]))
    return _redact_paths(_redact_inline_secrets(redact_payload(value)))


def _redact_message(value: str) -> str:
    redacted = _redact_inline_secrets(value)
    return _ABSOLUTE_PATH_PATTERN.sub(_redact_path_match, redacted)


def _redact_inline_secrets(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _redact_inline_secrets(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_redact_inline_secrets(item) for item in value]
    if isinstance(value, str):
        redacted = SECRET_PATTERN.sub("[REDACTED_SECRET]", value)
        return _INLINE_SECRET_PATTERN.sub("[REDACTED_SECRET]", redacted)
    return value


def _is_sensitive_text_key(key: str) -> bool:
    policy = RedactionPolicy()
    return any(
        part == key or key.endswith(f"_{part}") or part in key for part in _SENSITIVE_TEXT_KEYS
    ) or (policy.redact_document_text and key in {"document", "document_text"})


def _redact_paths(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _redact_paths(item) for key, item in value.items()}
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [_redact_paths(item) for item in value]
    if isinstance(value, str) and _looks_like_absolute_path(value):
        return {"redacted": True, "type": "path", "basename": _path_basename(value)}
    return value


def _looks_like_absolute_path(value: str) -> bool:
    normalized = value.replace("\\", "/")
    if normalized.startswith("/") and len(PurePosixPath(normalized).parts) > 2:
        return True
    return len(value) > 2 and value[1:3] == ":\\"


def _redact_path_match(match: re.Match[str]) -> str:
    return _path_basename(match.group("path"))


def _path_basename(value: str) -> str:
    normalized = value.replace("\\", "/")
    return PurePosixPath(normalized).name or "<redacted-path>"


__all__ = ["redact_governance_message", "redact_governance_value"]
