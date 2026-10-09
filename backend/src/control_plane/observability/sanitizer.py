"""Recursive log/debug sanitization for control-plane payloads."""

import re
from collections.abc import Mapping, Sequence
from typing import Any

REDACTED = "[REDACTED]"

_SENSITIVE_KEY_PARTS = (
    "authorization",
    "auth",
    "bearer",
    "secret",
    "token",
    "password",
    "api_key",
    "apikey",
    "refresh",
    "access",
    "recording_url",
    "recordinguri",
    "recording_uri",
    "artifact_uri",
    "source_url",
    "transcript",
    "utterance",
    "tool_args",
    "arguments",
)

_EMAIL_RE = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
_PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d[\d().\-\s]{7,}\d)(?!\w)")
_BEARER_RE = re.compile(r"\bBearer\s+[A-Za-z0-9._~+/=-]+", re.IGNORECASE)
_URL_SECRET_RE = re.compile(r"([?&](?:token|signature|sig|key|secret|auth)=[^&#\s]+)", re.IGNORECASE)


def sanitize_for_logging(value: Any) -> Any:
    """Return a copy safe for logs, metrics exemplars and debug bundles."""
    if isinstance(value, Mapping):
        sanitized: dict[Any, Any] = {}
        for key, item in value.items():
            key_text = str(key).lower()
            if any(part in key_text for part in _SENSITIVE_KEY_PARTS):
                sanitized[key] = REDACTED
            else:
                sanitized[key] = sanitize_for_logging(item)
        return sanitized

    if isinstance(value, str):
        return _sanitize_string(value)

    if isinstance(value, bytes):
        return REDACTED

    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return [sanitize_for_logging(item) for item in value]

    return value


def _sanitize_string(value: str) -> str:
    cleaned = _BEARER_RE.sub(f"Bearer {REDACTED}", value)
    cleaned = _URL_SECRET_RE.sub(lambda match: match.group(0).split("=", 1)[0] + "=" + REDACTED, cleaned)
    cleaned = _EMAIL_RE.sub(REDACTED, cleaned)
    cleaned = _PHONE_RE.sub(REDACTED, cleaned)
    if "recording" in cleaned.lower() and "://" in cleaned:
        return REDACTED
    return cleaned
