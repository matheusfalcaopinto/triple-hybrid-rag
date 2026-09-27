"""Application logging configuration with persistent sanitized JSON logs."""

from __future__ import annotations

import json
import logging
import os
import re
import sys
from datetime import datetime, timezone
from logging import LogRecord
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

_DEFAULT_JSON_PATH = "logs/voice_agent.log"
_HANDLER_MARKER = "_voice_agent_configured_handler"
_LOGURU_SINK_IDS: set[int] = set()
_LOGURU_DEFAULT_REMOVED = False


def configure_logging() -> Path | None:
    """
    Configure root logging for local/runtime use.

    The console handler remains human-readable by default. A rotating JSON log file
    is added at ``logs/voice_agent.log`` unless ``LOG_JSON_FILE`` is explicitly
    set to ``off``, ``false``, ``0`` or ``none``. Empty legacy values fall back
    to the default path.
    """
    log_format_env = os.getenv("LOG_FORMAT", "text").lower()
    log_level_env = os.getenv("LOG_LEVEL", "INFO").upper()
    file_path = _configured_json_path()

    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, log_level_env, logging.INFO))

    for handler in list(root_logger.handlers):
        if getattr(handler, _HANDLER_MARKER, False):
            root_logger.removeHandler(handler)
            handler.close()

    if not _has_stream_handler(root_logger):
        console_handler = logging.StreamHandler(sys.stdout)
        setattr(console_handler, _HANDLER_MARKER, True)
        formatter = _JsonFormatter() if log_format_env == "json" else _TextFormatter()
        console_handler.setFormatter(formatter)
        root_logger.addHandler(console_handler)

    if file_path is not None:
        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = RotatingFileHandler(
            file_path,
            maxBytes=int(os.getenv("LOG_JSON_MAX_BYTES", str(10 * 1024 * 1024))),
            backupCount=int(os.getenv("LOG_JSON_BACKUP_COUNT", "5")),
            encoding="utf-8",
        )
        setattr(file_handler, _HANDLER_MARKER, True)
        file_handler.setFormatter(_JsonFormatter())
        root_logger.addHandler(file_handler)
    _configure_loguru_bridge()

    logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
    return file_path


def _configure_loguru_bridge() -> None:
    global _LOGURU_DEFAULT_REMOVED
    try:
        from loguru import logger as loguru_logger
    except ImportError:
        return

    for sink_id in list(_LOGURU_SINK_IDS):
        try:
            loguru_logger.remove(sink_id)
        except ValueError:
            pass
        _LOGURU_SINK_IDS.discard(sink_id)

    if not _LOGURU_DEFAULT_REMOVED:
        try:
            loguru_logger.remove(0)
        except ValueError:
            pass
        _LOGURU_DEFAULT_REMOVED = True

    sink_id = loguru_logger.add(
        _forward_loguru_message,
        level="INFO",
        backtrace=False,
        diagnose=False,
    )
    _LOGURU_SINK_IDS.add(sink_id)


def _forward_loguru_message(message: Any) -> None:
    record = message.record
    logger_name = str(record.get("name") or "loguru")
    level = record.get("level")
    level_no = int(getattr(level, "no", logging.INFO))
    std_logger = logging.getLogger(logger_name)
    extra = record.get("extra")
    extra_payload = _sanitize_payload(extra) if isinstance(extra, dict) else {}
    exception = record.get("exception")
    exc_info = None
    if exception is not None:
        exc_type = getattr(exception, "type", None)
        exc_value = getattr(exception, "value", None)
        exc_traceback = getattr(exception, "traceback", None)
        if exc_type is not None and exc_value is not None and exc_traceback is not None:
            exc_info = (exc_type, exc_value, exc_traceback)
    std_logger.log(level_no, str(record.get("message", "")), extra=extra_payload, exc_info=exc_info)


_EXTRA_WHITELIST = {
    "call_sid",
    "clip",
    "context_id",
    "duration_ms",
    "event",
    "frame_id",
    "latency_ms",
    "media_source",
    "response_id",
    "trace_id",
    "turn_id",
}


def _record_extra_payload(record: LogRecord) -> dict[str, Any]:
    payload: dict[str, Any] = {}
    for key in _EXTRA_WHITELIST:
        if hasattr(record, key):
            value = getattr(record, key)
            if value not in (None, "", []):
                payload[key] = _sanitize_payload(value)
    return payload


def _configured_json_path() -> Path | None:
    raw = os.getenv("LOG_JSON_FILE")
    if raw is None or raw.strip() == "":
        return Path(_DEFAULT_JSON_PATH)
    normalized = raw.strip()
    if normalized.lower() in {"0", "false", "none", "off"}:
        return None
    return Path(normalized)


def _has_stream_handler(root_logger: logging.Logger) -> bool:
    return any(
        isinstance(handler, logging.StreamHandler)
        and not isinstance(handler, RotatingFileHandler)
        and not getattr(handler, _HANDLER_MARKER, False)
        for handler in root_logger.handlers
    )


class _TextFormatter(logging.Formatter):
    def format(self, record: LogRecord) -> str:
        timestamp = datetime.fromtimestamp(record.created, timezone.utc).isoformat()
        return (
            f"{timestamp} - {record.name} - {record.levelname} - "
            f"{_redact_text(record.getMessage())}"
        )


class _JsonFormatter(logging.Formatter):
    def format(self, record: LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, timezone.utc).isoformat(),
            "logger": record.name,
            "level": record.levelname,
            "message": _redact_text(record.getMessage()),
        }

        trace_payload = getattr(record, "trace_payload", None)
        if isinstance(trace_payload, dict):
            payload["trace_payload"] = _sanitize_payload(trace_payload)
        payload.update(_record_extra_payload(record))

        if record.exc_info:
            payload["exception"] = _redact_text(self.formatException(record.exc_info))

        return json.dumps(payload, ensure_ascii=False)


_BEARER_PATTERN = re.compile(
    r"(?i)(\"?authorization\"?\s*[:=]\s*\"?Bearer\s+)([^\"',;\s}]+)"
)
_SECRET_PATTERN = re.compile(
    r"(?i)(\"?(?:api[_-]?key|token|secret|password)\"?\s*[:=]\s*\"?)([^\"',;\s}]+)"
)


def _redact_text(value: str) -> str:
    value = _BEARER_PATTERN.sub(r"\1<redacted>", value)
    return _SECRET_PATTERN.sub(r"\1<redacted>", value)


_SENSITIVE_KEYS = {
    "api_key",
    "authorization",
    "headers",
    "password",
    "raw_audio",
    "secret",
    "system_prompt",
    "token",
}


def _sanitize_payload(value: Any) -> Any:
    if isinstance(value, dict):
        sanitized: dict[str, Any] = {}
        for key, item in value.items():
            key_str = str(key)
            if any(sensitive in key_str.lower() for sensitive in _SENSITIVE_KEYS):
                sanitized[key_str] = "<redacted>"
            else:
                sanitized[key_str] = _sanitize_payload(item)
        return sanitized
    if isinstance(value, list):
        return [_sanitize_payload(item) for item in value]
    if isinstance(value, bytes):
        return f"<{len(value)} bytes>"
    if isinstance(value, str):
        return _redact_text(value)
    return value
