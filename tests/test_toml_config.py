"""Tests for TOML config support.

TOML values override .env values, but environment variables override TOML.
Missing TOML file is handled gracefully.
"""

from pathlib import Path

from triple_hybrid_rag.config import RAGConfig, reset_settings

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _write_toml(path: Path, data: dict) -> Path:
    """Write a TOML file with the given data."""
    lines = []
    for k, v in data.items():
        if isinstance(v, str):
            lines.append(f'{k} = "{v}"')
        elif isinstance(v, bool):
            lines.append(f"{k} = {'true' if v else 'false'}")
        elif isinstance(v, (int, float)):
            lines.append(f"{k} = {v}")
        elif v is None:
            lines.append(f"{k} = ''''")
    path.write_text("\n".join(lines) + "\n")
    return path


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_toml_overrides_dotenv(monkeypatch, tmp_path):
    """TOML values should override .env values when both present."""
    toml_file = tmp_path / "override.toml"
    _write_toml(toml_file, {"openai_model": "toml-model"})

    # Point RAGConfig to our temp TOML file
    monkeypatch.setitem(RAGConfig.model_config, "toml_file", str(toml_file))
    reset_settings()

    config = RAGConfig()
    # .env has OPENAI_MODEL=deepseek-v4-flash, TOML has toml-model → TOML wins
    assert config.openai_model == "toml-model"


def test_env_overrides_toml(monkeypatch, tmp_path):
    """Environment variables should override TOML values."""
    toml_file = tmp_path / "env_override.toml"
    _write_toml(toml_file, {"openai_model": "toml-model"})

    monkeypatch.setitem(RAGConfig.model_config, "toml_file", str(toml_file))
    monkeypatch.setenv("OPENAI_MODEL", "env-model")
    reset_settings()

    config = RAGConfig()
    # env var wins over TOML
    assert config.openai_model == "env-model"


def test_missing_toml_file_is_ok(monkeypatch):
    """Missing TOML file should not raise an error; defaults/.env should apply."""
    monkeypatch.setitem(RAGConfig.model_config, "toml_file", "/nonexistent/path/config.toml")
    reset_settings()

    # Should not raise FileNotFoundError
    config = RAGConfig()
    # .env has OPENAI_MODEL=deepseek-v4-flash
    assert config.openai_model == "deepseek-v4-flash"
    # Default for log_level is INFO
    assert config.log_level == "INFO"


def test_toml_overrides_default(monkeypatch, tmp_path):
    """TOML sets a value not in .env; should override the default."""
    toml_file = tmp_path / "default_override.toml"
    # log_level defaults to "INFO" in the Field definition
    _write_toml(toml_file, {"log_level": "DEBUG"})

    monkeypatch.setitem(RAGConfig.model_config, "toml_file", str(toml_file))
    reset_settings()

    config = RAGConfig()
    assert config.log_level == "DEBUG"


def test_empty_toml_file_is_ok(monkeypatch, tmp_path):
    """An empty TOML file should not cause errors."""
    toml_file = tmp_path / "empty.toml"
    toml_file.write_text("")

    monkeypatch.setitem(RAGConfig.model_config, "toml_file", str(toml_file))
    reset_settings()

    config = RAGConfig()
    # Should still load .env values
    assert config.openai_model == "deepseek-v4-flash"


def test_toml_does_not_override_init_kwargs(monkeypatch, tmp_path):
    """Explicit __init__ kwargs should have highest priority."""
    toml_file = tmp_path / "init_override.toml"
    _write_toml(toml_file, {"log_level": "ERROR"})

    monkeypatch.setitem(RAGConfig.model_config, "toml_file", str(toml_file))
    reset_settings()

    config = RAGConfig(log_level="CRITICAL")
    assert config.log_level == "CRITICAL"


def test_rag_config_toml_path_field():
    """The rag_config_toml_path field should have the expected default."""
    config = RAGConfig()
    assert config.rag_config_toml_path == "triple-hybrid-rag.toml"


def test_rag_config_toml_path_env_override(monkeypatch):
    """Setting RAG_CONFIG_TOML_PATH env var should change the field value."""
    monkeypatch.setenv("RAG_CONFIG_TOML_PATH", "/custom/path/thr.toml")
    reset_settings()

    config = RAGConfig()
    assert config.rag_config_toml_path == "/custom/path/thr.toml"
