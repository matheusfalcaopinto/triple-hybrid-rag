from __future__ import annotations

import json
import logging
from pathlib import Path


def _remove_voice_agent_handlers() -> None:
    root = logging.getLogger()
    for handler in list(root.handlers):
        if getattr(handler, "_voice_agent_configured_handler", False):
            root.removeHandler(handler)
            handler.close()
    try:
        from loguru import logger as loguru_logger

        from voice_agent import logging_config
    except ImportError:
        return
    for sink_id in list(logging_config._LOGURU_SINK_IDS):  # noqa: SLF001
        try:
            loguru_logger.remove(sink_id)
        except ValueError:
            pass
        logging_config._LOGURU_SINK_IDS.discard(sink_id)  # noqa: SLF001


def test_configure_logging_adds_rotating_json_file_and_redacts_secrets(monkeypatch, tmp_path):
    from voice_agent.logging_config import configure_logging

    _remove_voice_agent_handlers()
    log_path = tmp_path / "voice_agent.log"
    monkeypatch.setenv("LOG_JSON_FILE", str(log_path))
    monkeypatch.setenv("LOG_LEVEL", "INFO")
    monkeypatch.setenv("LOG_FORMAT", "text")

    try:
        configure_logging()
        logger = logging.getLogger("voice_agent.tests.logging")
        logger.info(
            'request Authorization: Bearer std-secret token=super-secret "password": "pw"',
            extra={
                "trace_payload": {
                    "event": "unit_test",
                    "headers": {"authorization": "Bearer abc"},
                    "nested": {"api_key": "secret", "safe": "ok"},
                }
            },
        )
        from loguru import logger as loguru_logger

        loguru_logger.info(
            'provider Authorization: Bearer provider-secret "token": "provider-token"'
        )
        loguru_logger.complete()

        for handler in logging.getLogger().handlers:
            handler.flush()

        log_text = log_path.read_text(encoding="utf-8")
        assert "std-secret" not in log_text
        assert "super-secret" not in log_text
        assert "provider-secret" not in log_text
        assert "provider-token" not in log_text
        row = json.loads(log_text.splitlines()[0])
        assert "Authorization: Bearer <redacted>" in row["message"]
        assert "token=<redacted>" in row["message"]
        assert '"password": "<redacted>"' in row["message"]
        assert row["trace_payload"]["headers"] == "<redacted>"
        assert row["trace_payload"]["nested"]["api_key"] == "<redacted>"
        assert row["trace_payload"]["nested"]["safe"] == "ok"
    finally:
        _remove_voice_agent_handlers()



def test_loguru_bridge_preserves_exception_traceback(monkeypatch, tmp_path):
    from voice_agent.logging_config import configure_logging

    _remove_voice_agent_handlers()
    log_path = tmp_path / "voice_agent.log"
    monkeypatch.setenv("LOG_JSON_FILE", str(log_path))
    monkeypatch.setenv("LOG_LEVEL", "INFO")
    monkeypatch.setenv("LOG_FORMAT", "text")

    try:
        configure_logging()
        from loguru import logger as loguru_logger

        try:
            _ = 1 / 0
        except ZeroDivisionError:
            loguru_logger.exception(
                'provider failed Authorization: Bearer exception-secret "token": "exception-token"'
            )
        loguru_logger.complete()

        for handler in logging.getLogger().handlers:
            handler.flush()

        log_text = log_path.read_text(encoding="utf-8")
        assert "exception-secret" not in log_text
        assert "exception-token" not in log_text
        row = json.loads(log_text.splitlines()[0])
        assert row["message"] == (
            'provider failed Authorization: Bearer <redacted> "token": "<redacted>"'
        )
        assert "exception" in row
        assert "ZeroDivisionError" in row["exception"]
        assert "test_loguru_bridge_preserves_exception_traceback" in row["exception"]
    finally:
        _remove_voice_agent_handlers()

def test_configure_logging_uses_default_file_when_env_missing(monkeypatch, tmp_path):
    from voice_agent.logging_config import configure_logging

    _remove_voice_agent_handlers()
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("LOG_JSON_FILE", raising=False)
    monkeypatch.setenv("LOG_FORMAT", "text")

    try:
        path = configure_logging()
        assert path == Path("logs/voice_agent.log")
        logging.getLogger("voice_agent.tests.logging").info("default file")
        for handler in logging.getLogger().handlers:
            handler.flush()
        assert (tmp_path / "logs" / "voice_agent.log").exists()
    finally:
        _remove_voice_agent_handlers()


def test_configure_logging_uses_default_file_when_env_is_empty(monkeypatch, tmp_path):
    from voice_agent.logging_config import configure_logging

    for empty_value in ("", "   "):
        _remove_voice_agent_handlers()
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("LOG_JSON_FILE", empty_value)
        monkeypatch.setenv("LOG_FORMAT", "text")
        try:
            path = configure_logging()
            assert path == Path("logs/voice_agent.log")
            logging.getLogger("voice_agent.tests.logging").info("empty env default")
            for handler in logging.getLogger().handlers:
                handler.flush()
            assert (tmp_path / "logs" / "voice_agent.log").exists()
        finally:
            _remove_voice_agent_handlers()
            (tmp_path / "logs" / "voice_agent.log").unlink(missing_ok=True)


def test_configure_logging_can_disable_file_handler(monkeypatch, tmp_path):
    from voice_agent.logging_config import configure_logging

    _remove_voice_agent_handlers()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("LOG_JSON_FILE", "off")
    monkeypatch.setenv("LOG_FORMAT", "text")

    try:
        path = configure_logging()
        logging.getLogger("voice_agent.tests.logging").info("no file")
        assert path is None
        assert not (tmp_path / "logs" / "voice_agent.log").exists()
        assert not any(
            getattr(handler, "baseFilename", "").endswith("voice_agent.log")
            for handler in logging.getLogger().handlers
        )
    finally:
        _remove_voice_agent_handlers()
